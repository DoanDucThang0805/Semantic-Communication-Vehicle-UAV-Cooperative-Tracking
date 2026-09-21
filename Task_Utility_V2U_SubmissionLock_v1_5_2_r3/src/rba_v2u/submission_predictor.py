from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.metrics import brier_score_loss, mean_absolute_error, mean_squared_error, roc_auc_score

from .schema import assert_no_policy_leakage
from .submission_features import BOX_FEATURE_COLUMNS


# v1.5 removes only absolute scene coordinates.  All retained variables are
# available at the communication decision instant and have a direct receiver,
# sender, object-geometry, or relative-link interpretation.
SUBMISSION_FEATURE_COLUMNS = [
    "receiver_cov_trace",
    "receiver_pos_std",
    "receiver_vel_std",
    "track_age",
    "track_missed",
    "time_since_external",
    "receiver_track_present",
    "association_distance_m",
    "innovation_norm",
    "nis",
    "candidate_sigma_pos",
    "candidate_sigma_vel",
    "candidate_confidence",
    "receiver_speed",
    "candidate_speed",
    "relative_speed",
    "candidate_range_m",
    "candidate_length",
    "candidate_width",
    "candidate_height",
    "candidate_yaw_sin",
    "candidate_yaw_cos",
    "sender_receiver_distance",
] + BOX_FEATURE_COLUMNS

REMOVED_ABSOLUTE_GEOMETRY = ["candidate_x", "candidate_y", "candidate_z"]


def _safe_spearman(y: np.ndarray, score: np.ndarray) -> float | None:
    y = np.asarray(y, dtype=float)
    score = np.asarray(score, dtype=float)
    if len(y) < 3 or np.allclose(y, y[0]) or np.allclose(score, score[0]):
        return None
    value = spearmanr(y, score).statistic
    return None if value is None or not np.isfinite(value) else float(value)


def _safe_auroc(y_binary: np.ndarray, score: np.ndarray) -> float | None:
    y_binary = np.asarray(y_binary, dtype=int)
    score = np.asarray(score, dtype=float)
    if len(np.unique(y_binary)) != 2:
        return None
    return float(roc_auc_score(y_binary, score))


def sequence_balanced_weights(table: pd.DataFrame) -> np.ndarray:
    """Equal total training weight for every sequence.

    Long sequences otherwise dominate tree split criteria.  The normalization
    gives mean sample weight one, so estimator regularization remains on a
    comparable numerical scale across folds.
    """
    if table.empty:
        return np.array([], dtype=float)
    counts = table.sequence_id.astype(str).value_counts()
    n_seq = len(counts)
    n = len(table)
    raw = table.sequence_id.astype(str).map(lambda s: n / (n_seq * counts[s])).to_numpy(float)
    return raw / max(float(np.mean(raw)), 1e-12)


def per_sequence_validity(table: pd.DataFrame, prediction_col: str = "prediction") -> pd.DataFrame:
    rows = []
    for seq, group in table.groupby(table.sequence_id.astype(str), sort=True):
        y = group.temporal_utility.to_numpy(float)
        p = group[prediction_col].to_numpy(float)
        benefit = (y > 0.0).astype(int)
        rows.append({
            "sequence_id": str(seq),
            "n_candidates": int(len(group)),
            "beneficial_fraction": float(benefit.mean()) if len(group) else np.nan,
            "mean_temporal_utility": float(np.mean(y)) if len(group) else np.nan,
            "mean_prediction": float(np.mean(p)) if len(group) else np.nan,
            "spearman": _safe_spearman(y, p),
            "auroc_beneficial": _safe_auroc(benefit, p),
        })
    return pd.DataFrame(rows)


def evaluate_submission_predictions(
    y: np.ndarray,
    prediction: np.ndarray,
    beneficial_probability: np.ndarray | None = None,
) -> dict:
    y = np.asarray(y, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    benefit = (y > 0.0).astype(int)
    probability = None if beneficial_probability is None else np.asarray(beneficial_probability, dtype=float)
    out = {
        "spearman": _safe_spearman(y, prediction),
        "auroc_beneficial": _safe_auroc(benefit, prediction),
        "mae": float(mean_absolute_error(y, prediction)),
        "rmse": float(np.sqrt(mean_squared_error(y, prediction))),
        "beneficial_fraction": float(benefit.mean()) if len(benefit) else np.nan,
        "n_candidates": int(len(y)),
    }
    if probability is not None:
        out["classifier_auroc"] = _safe_auroc(benefit, probability)
        out["brier_beneficial"] = float(brier_score_loss(benefit, probability)) if len(np.unique(benefit)) == 2 else np.nan
    return out


def calibration_table(
    target: np.ndarray,
    prediction: np.ndarray,
    beneficial_probability: np.ndarray,
    bins: int = 10,
) -> pd.DataFrame:
    table = pd.DataFrame({
        "target": np.asarray(target, dtype=float),
        "prediction": np.asarray(prediction, dtype=float),
        "beneficial_probability": np.asarray(beneficial_probability, dtype=float),
    }).dropna()
    if table.empty:
        return pd.DataFrame()
    q = max(1, min(int(bins), int(table.prediction.nunique()), len(table)))
    table["bin"] = 0 if q == 1 else pd.qcut(table.prediction, q=q, labels=False, duplicates="drop")
    rows = []
    for bid, g in table.groupby("bin", sort=True):
        err = g.prediction.to_numpy(float) - g.target.to_numpy(float)
        rows.append({
            "bin": int(bid),
            "n_candidates": int(len(g)),
            "prediction_min": float(g.prediction.min()),
            "prediction_max": float(g.prediction.max()),
            "mean_prediction": float(g.prediction.mean()),
            "mean_temporal_utility": float(g.target.mean()),
            "mean_beneficial_probability": float(g.beneficial_probability.mean()),
            "beneficial_fraction": float((g.target > 0.0).mean()),
            "mae": float(np.mean(np.abs(err))),
            "rmse": float(np.sqrt(np.mean(err * err))),
        })
    return pd.DataFrame(rows)


@dataclass
class SubmissionPredictorConfig:
    n_estimators: int = 400
    max_depth: int = 10
    min_samples_leaf: int = 20
    max_features: float = 0.65
    n_jobs: int = 2
    min_scale: float = 1e-3


class ArithmeticLeafMagnitude:
    """Log-target tree partitions with weighted original-unit means at leaves.

    The log transform controls partitioning only. Prediction averages arithmetic
    means, avoiding the Jensen bias of exp(mean(log(magnitude))). No validation
    or held-out rows enter either the partitions or the leaf estimates.
    """

    def __init__(self, forest, scale):
        self.forest = forest
        self.scale = float(scale)

    def fit(self, X, magnitude, sample_weight):
        magnitude = np.asarray(magnitude, dtype=float)
        sample_weight = np.asarray(sample_weight, dtype=float)
        self.forest.fit(X, np.log1p(magnitude / self.scale), sample_weight=sample_weight)
        self.forest.n_jobs = 1
        values = np.asarray(X, dtype=np.float32)
        self.leaf_means_ = []
        for tree in self.forest.estimators_:
            leaves = tree.apply(values)
            size = tree.tree_.node_count
            mass = np.bincount(leaves, weights=sample_weight, minlength=size)
            sums = np.bincount(leaves, weights=sample_weight * magnitude, minlength=size)
            self.leaf_means_.append(np.divide(sums, mass, out=np.zeros(size), where=mass > 0))
        return self

    def predict(self, X):
        values = np.asarray(X, dtype=np.float32)
        total = np.zeros(len(values), dtype=float)
        if len(values):
            for tree, means in zip(self.forest.estimators_, self.leaf_means_):
                total += means[tree.apply(values)]
            total /= len(self.forest.estimators_)
        return total

    @property
    def feature_importances_(self):
        return self.forest.feature_importances_


class TemporalHurdlePredictor:
    """Estimate signed utility with explicit negative/zero/positive states.

    score = P(u>0|x) E[u|u>0,x] - P(u<0|x) E[-u|u<0,x].
    Magnitude leaf values are weighted arithmetic means in original units.
    """

    def __init__(self, config: SubmissionPredictorConfig, seed: int = 20260728):
        self.config = config
        self.seed = int(seed)
        self.feature_columns = list(SUBMISSION_FEATURE_COLUMNS)
        self.medians_: dict[str, float] = {}
        self.pos_scale_: float = 1.0
        self.neg_scale_: float = 1.0
        self.pos_constant_: float = 0.0
        self.neg_constant_: float = 0.0
        self.classifier_ = None
        self.pos_regressor_ = None
        self.neg_regressor_ = None

    def _new_classifier(self):
        c = self.config
        return ExtraTreesClassifier(
            n_estimators=int(c.n_estimators),
            max_depth=int(c.max_depth),
            min_samples_leaf=int(c.min_samples_leaf),
            max_features=float(c.max_features),
            random_state=self.seed,
            n_jobs=int(c.n_jobs),
        )

    def _new_regressor(self, offset: int):
        c = self.config
        return ExtraTreesRegressor(
            n_estimators=int(c.n_estimators),
            max_depth=int(c.max_depth),
            min_samples_leaf=int(c.min_samples_leaf),
            max_features=float(c.max_features),
            random_state=self.seed + int(offset),
            n_jobs=int(c.n_jobs),
        )

    def _prepare(self, X: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        assert_no_policy_leakage(self.feature_columns)
        missing = [c for c in self.feature_columns if c not in X.columns]
        if missing:
            raise ValueError(f"Missing submission features: {missing}")
        out = X[self.feature_columns].astype(float).replace([np.inf, -np.inf], np.nan).copy()
        if fit:
            self.medians_ = {
                c: (float(out[c].median()) if np.isfinite(out[c].median()) else 0.0)
                for c in self.feature_columns
            }
        if not self.medians_:
            raise RuntimeError("Submission predictor has not been fitted.")
        for c in self.feature_columns:
            out[c] = out[c].fillna(self.medians_[c])
        return out

    @staticmethod
    def _scale(values: np.ndarray, minimum: float) -> float:
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values) & (values > 0)]
        if len(values) == 0:
            return float(minimum)
        return float(max(np.median(values), minimum))

    def fit(self, X: pd.DataFrame, y: np.ndarray, sequence_ids: np.ndarray | pd.Series):
        y = np.asarray(y, dtype=float)
        if y.ndim != 1 or len(y) != len(X) or len(sequence_ids) != len(X) or not len(y):
            raise ValueError("Features, target and sequence IDs must have matching nonempty lengths.")
        if not np.isfinite(y).all() or pd.isna(np.asarray(sequence_ids)).any():
            raise ValueError("Training targets must be finite and sequence IDs must be present.")
        # Refit must not keep experts from an earlier, differently signed fold.
        self.classifier_ = self.pos_regressor_ = self.neg_regressor_ = None
        self.pos_constant_ = self.neg_constant_ = 0.0
        Xp = self._prepare(X, fit=True)
        meta = pd.DataFrame({"sequence_id": pd.Series(sequence_ids).astype(str).to_numpy()})
        weights = sequence_balanced_weights(meta)
        states = np.sign(y).astype(int)
        self.classifier_ = self._new_classifier()
        self.classifier_.fit(Xp, states, sample_weight=weights)
        self.classifier_.n_jobs = 1

        pos = y > 0.0
        neg = y < 0.0
        self.pos_scale_ = self._scale(y[pos], self.config.min_scale)
        self.neg_scale_ = self._scale(-y[neg], self.config.min_scale)
        self.pos_constant_ = float(np.average(y[pos], weights=weights[pos])) if pos.any() else 0.0
        self.neg_constant_ = float(np.average(-y[neg], weights=weights[neg])) if neg.any() else 0.0

        if int(pos.sum()) >= max(50, self.config.min_samples_leaf * 2):
            self.pos_regressor_ = ArithmeticLeafMagnitude(self._new_regressor(101), self.pos_scale_)
            self.pos_regressor_.fit(Xp.loc[pos], y[pos], sample_weight=weights[pos])
        if int(neg.sum()) >= max(50, self.config.min_samples_leaf * 2):
            self.neg_regressor_ = ArithmeticLeafMagnitude(self._new_regressor(202), self.neg_scale_)
            self.neg_regressor_.fit(Xp.loc[neg], -y[neg], sample_weight=weights[neg])
        return self

    def _state_probabilities(self, Xp):
        if self.classifier_ is None:
            raise RuntimeError("Submission predictor has not been fitted.")
        out = np.zeros((len(Xp), 3), dtype=float)
        if len(Xp):
            probabilities = self.classifier_.predict_proba(Xp)
            for col, state in enumerate(self.classifier_.classes_):
                out[:, int(state) + 1] = probabilities[:, col]
        return out

    def predict_beneficial_probability(self, X: pd.DataFrame) -> np.ndarray:
        return self._state_probabilities(self._prepare(X))[:, 2]

    def _positive_magnitude(self, Xp: pd.DataFrame) -> np.ndarray:
        if self.pos_regressor_ is None:
            return np.full(len(Xp), max(self.pos_constant_, 0.0), dtype=float)
        return self.pos_regressor_.predict(Xp)

    def _negative_magnitude(self, Xp: pd.DataFrame) -> np.ndarray:
        if self.neg_regressor_ is None:
            return np.full(len(Xp), max(self.neg_constant_, 0.0), dtype=float)
        return self.neg_regressor_.predict(Xp)

    def predict_components(self, X: pd.DataFrame) -> pd.DataFrame:
        Xp = self._prepare(X, fit=False)
        probability = self._state_probabilities(Xp)
        pos = self._positive_magnitude(Xp)
        neg = self._negative_magnitude(Xp)
        return pd.DataFrame({
            "harmful_probability": probability[:, 0],
            "zero_probability": probability[:, 1],
            "beneficial_probability": probability[:, 2],
            "positive_magnitude": pos, "negative_magnitude": neg,
            "prediction": probability[:, 2] * pos - probability[:, 0] * neg,
        }, index=X.index)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.predict_components(X).prediction.to_numpy(float)

    @property
    def feature_importances_(self) -> np.ndarray:
        parts = []
        if self.classifier_ is not None:
            parts.append(np.asarray(self.classifier_.feature_importances_, dtype=float))
        if self.pos_regressor_ is not None:
            parts.append(np.asarray(self.pos_regressor_.feature_importances_, dtype=float))
        if self.neg_regressor_ is not None:
            parts.append(np.asarray(self.neg_regressor_.feature_importances_, dtype=float))
        if not parts:
            return np.full(len(self.feature_columns), np.nan)
        arr = np.mean(parts, axis=0)
        return arr / max(float(arr.sum()), 1e-12)


def config_from_dict(cfg: dict) -> SubmissionPredictorConfig:
    p = cfg["submission_predictor"]
    return SubmissionPredictorConfig(
        n_estimators=int(p["n_estimators"]),
        max_depth=int(p["max_depth"]),
        min_samples_leaf=int(p["min_samples_leaf"]),
        max_features=float(p["max_features"]),
        n_jobs=int(p.get("n_jobs", 2)),
        min_scale=float(p.get("min_scale", 1e-3)),
    )


def fit_submission_predictor(labels: pd.DataFrame, cfg: dict, seed: int | None = None):
    assert_no_policy_leakage(SUBMISSION_FEATURE_COLUMNS)
    if labels.empty:
        raise ValueError("Submission predictor training table is empty.")
    if cfg['submission_predictor'].get('name') != 'temporal_sequence_risk_ensemble_v1_5_2_r3':
        raise ValueError('Use the r3 predictor configuration with the r3 training factory.')
    from .submission_risk import SequenceRiskUtilityEnsemble
    if cfg['submission_predictor'].get('robust_blend_weight', .5) != .5:
        raise ValueError('The r3 weight prior is fixed at 50/50; mixture weights are learned on inner train folds.')
    model = SequenceRiskUtilityEnsemble(
        config_from_dict(cfg), seed=int(cfg["seed"] if seed is None else seed),
        inner_folds=cfg['submission_predictor'].get('ensemble_inner_folds', 3),
        direct_max_iter=cfg['submission_predictor'].get('direct_max_iter', 160))
    model.fit(
        labels[SUBMISSION_FEATURE_COLUMNS],
        labels.temporal_utility.to_numpy(float),
        labels.sequence_id.astype(str),
    )
    return model


def feature_importance_table(model: TemporalHurdlePredictor) -> pd.DataFrame:
    table = pd.DataFrame({
        "feature": model.feature_columns,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    if hasattr(model, 'direct_'):
        table['scope'] = 'two_ExtraTrees_heads_only_excludes_direct_regressor'
    return table
