from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, roc_auc_score

from .codec import ObjectSemanticCodec
from .experiment import _evaluation_ground_truth, _evaluation_tracks
from .schema import assert_no_policy_leakage
from .task_experiment import apply_external_updates, codec_roundtrip_candidate, make_tracker
from .task_utility import TaskUtilityWeights, frame_tracking_components, task_loss
from .temporal_features import BOX_FEATURE_COLUMNS, temporal_features


# The temporal predictor is intentionally restricted to quantities available at
# the decision instant.  Channel variables are omitted because the locked v1.4
# claim is task utility under a bit budget, not channel-adaptive scheduling.
TEMPORAL_FEATURE_COLUMNS = [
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
    "candidate_x",
    "candidate_y",
    "candidate_z",
    "candidate_length",
    "candidate_width",
    "candidate_height",
    "candidate_yaw_sin",
    "candidate_yaw_cos",
    "sender_receiver_distance",
    "frame_candidate_count",
    "candidate_distance_percentile_in_frame",
] + BOX_FEATURE_COLUMNS


@dataclass(frozen=True)
class TemporalLabelConfig:
    horizon_frames: int = 5
    gamma: float = 0.9


def _safe_spearman(y: np.ndarray, score: np.ndarray) -> float | None:
    if len(y) < 3 or np.allclose(y, y[0]) or np.allclose(score, score[0]):
        return None
    value = spearmanr(y, score).statistic
    return None if value is None or not np.isfinite(value) else float(value)


def _safe_auroc(y_binary: np.ndarray, score: np.ndarray) -> float | None:
    if len(np.unique(y_binary)) != 2:
        return None
    return float(roc_auc_score(y_binary, score))


def temporal_candidate_utility(
    tracker,
    row: dict,
    sequence_obs: pd.DataFrame,
    sequence_gt: pd.DataFrame,
    frame_ids: list[int],
    frame_pos: int,
    previous_mapping: dict[str, int],
    cfg: dict,
    codec: ObjectSemanticCodec,
    weights: TaskUtilityWeights,
    horizon_frames: int,
    gamma: float,
) -> float:
    """Discounted tracking consequence of one 208-bit remote object update.

    The base and counterfactual branches receive the same future ego detections
    and no future UAV messages.  Ground truth is used only to form the offline
    supervision target.  The actual update is encode->decode through the locked
    208-bit codec before entering the counterfactual receiver.
    """
    if horizon_frames < 1 or not 0.0 < float(gamma) <= 1.0:
        raise ValueError("Invalid temporal label parameters.")
    base = copy.deepcopy(tracker)
    with_update = copy.deepcopy(tracker)
    apply_external_updates(with_update, [codec_roundtrip_candidate(codec, row)], cfg)
    map_base = dict(previous_mapping)
    map_update = dict(previous_mapping)
    total = 0.0
    max_pos = min(len(frame_ids), frame_pos + int(horizon_frames))
    for pos in range(frame_pos, max_pos):
        fid = int(frame_ids[pos])
        if pos > frame_pos:
            base.predict()
            with_update.predict()
            future = sequence_obs[sequence_obs.frame_id == fid]
            ego = [
                r._asdict()
                for r in future[future.agent_id == 1].itertuples(index=False)
            ]
            base.update_batch(ego, external=False)
            with_update.update_batch(ego, external=False)
        gt_frame = sequence_gt[sequence_gt.frame_id == fid]
        base_snapshot = _evaluation_tracks(base.snapshot(), cfg)
        update_snapshot = _evaluation_tracks(with_update.snapshot(), cfg)
        base_comp, next_base = frame_tracking_components(
            base_snapshot, gt_frame, map_base, cfg
        )
        update_comp, next_update = frame_tracking_components(
            update_snapshot, gt_frame, map_update, cfg
        )
        gain = task_loss(base_comp, weights) - task_loss(update_comp, weights)
        total += (float(gamma) ** (pos - frame_pos)) * float(gain)
        map_base = next_base
        map_update = next_update
    return float(total)


def build_temporal_labels_for_sequence(
    observations: pd.DataFrame,
    ground_truth: pd.DataFrame,
    cfg: dict,
    codec: ObjectSemanticCodec,
    weights: TaskUtilityWeights,
    sequence_id: str,
    label_cfg: TemporalLabelConfig,
) -> pd.DataFrame:
    """Create rate-independent temporal labels on a receiver-only roll-in.

    A vehicle-only roll-in is used deliberately: labels do not depend on a
    learned or oracle communication policy, so the same supervision table can
    train and audit every deployable scheduler.  The final replay determines
    whether the learned value generalizes to policy-induced receiver states.
    """
    assert_no_policy_leakage(TEMPORAL_FEATURE_COLUMNS)
    seq = str(sequence_id)
    seq_obs = observations[observations.sequence_id.astype(str) == seq].copy()
    eval_gt = _evaluation_ground_truth(ground_truth, cfg)
    seq_gt = eval_gt[eval_gt.sequence_id.astype(str) == seq].copy()
    if seq_obs.empty and seq_gt.empty:
        return pd.DataFrame()
    tracker = make_tracker(cfg)
    previous_mapping: dict[str, int] = {}
    frame_ids = sorted(
        set(seq_obs.frame_id.astype(int)) | set(seq_gt.frame_id.astype(int))
    )
    rows: list[dict] = []
    candidate_index = 0
    for frame_pos, frame_id in enumerate(frame_ids):
        frame = seq_obs[seq_obs.frame_id == frame_id]
        gt_frame = seq_gt[seq_gt.frame_id == frame_id]
        tracker.predict()
        ego = [r._asdict() for r in frame[frame.agent_id == 1].itertuples(index=False)]
        tracker.update_batch(ego, external=False)
        helpers = [r._asdict() for r in frame[frame.agent_id == 2].itertuples(index=False)]
        for local_idx, row in enumerate(helpers):
            features = temporal_features(
                tracker, codec_roundtrip_candidate(codec, row), helpers, codec.payload_bits
            )
            utility = temporal_candidate_utility(
                tracker=tracker,
                row=row,
                sequence_obs=seq_obs,
                sequence_gt=seq_gt,
                frame_ids=frame_ids,
                frame_pos=frame_pos,
                previous_mapping=previous_mapping,
                cfg=cfg,
                codec=codec,
                weights=weights,
                horizon_frames=label_cfg.horizon_frames,
                gamma=label_cfg.gamma,
            )
            rows.append(
                {
                    "split": str(row.get("split", "")),
                    "sequence_id": seq,
                    "frame_id": int(frame_id),
                    "timestamp": str(row.get("timestamp", frame_id)),
                    "candidate_index": int(candidate_index),
                    "frame_candidate_index": int(local_idx),
                    "source_object_id": str(row.get("source_object_id", "")),
                    **{name: float(features[name]) for name in TEMPORAL_FEATURE_COLUMNS},
                    "temporal_utility": float(utility),
                    "beneficial_temporal": int(utility > 0.0),
                    "harmful_temporal": int(utility < 0.0),
                    "horizon_frames": int(label_cfg.horizon_frames),
                    "gamma": float(label_cfg.gamma),
                    "label_rollin": "receiver_only",
                    "packet_bits": int(codec.payload_bits),
                }
            )
            candidate_index += 1
        # The label roll-in remains vehicle-only.  Previous GT-to-track mapping
        # is updated from that same receiver state for the next temporal label.
        current_snapshot = _evaluation_tracks(tracker.snapshot(), cfg)
        _, previous_mapping = frame_tracking_components(
            current_snapshot, gt_frame, previous_mapping, cfg
        )
    return pd.DataFrame(rows)


def _build_model(family: str, cfg: dict, seed: int):
    family = str(family)
    tcfg = cfg["temporal_predictor"]
    if family == "random_forest":
        p = tcfg["random_forest"]
        return RandomForestRegressor(
            n_estimators=int(p["n_estimators"]),
            max_depth=None if p.get("max_depth") is None else int(p["max_depth"]),
            min_samples_leaf=int(p["min_samples_leaf"]),
            max_features=p.get("max_features", 1.0),
            random_state=int(seed),
            n_jobs=int(p.get("n_jobs", -1)),
        )
    if family == "extra_trees":
        p = tcfg["extra_trees"]
        return ExtraTreesRegressor(
            n_estimators=int(p["n_estimators"]),
            max_depth=None if p.get("max_depth") is None else int(p["max_depth"]),
            min_samples_leaf=int(p["min_samples_leaf"]),
            max_features=p.get("max_features", 1.0),
            random_state=int(seed),
            n_jobs=int(p.get("n_jobs", -1)),
        )
    raise ValueError(f"Unknown temporal predictor family: {family}")


def evaluate_temporal_predictions(y: np.ndarray, pred: np.ndarray) -> dict:
    y = np.asarray(y, dtype=float)
    pred = np.asarray(pred, dtype=float)
    labels = (y > 0.0).astype(int)
    return {
        "spearman": _safe_spearman(y, pred),
        "auroc_beneficial": _safe_auroc(labels, pred),
        "mae": float(mean_absolute_error(y, pred)),
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),
        "beneficial_fraction": float(labels.mean()) if len(labels) else np.nan,
        "n_candidates": int(len(y)),
    }


class SignedUtilityRegressor:
    """Fit trees in asinh space; emit signed utility in the original units.

    Scale and sequence weights use training rows only. This is a registered
    training objective change, not a change to labels, AUROC, or PASS gates.
    """

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y, sample_weight=None):
        y = np.asarray(y, dtype=float)
        nonzero = np.abs(y[y != 0.0])
        self.scale_ = max(float(np.median(nonzero)) if len(nonzero) else 1.0, 1e-6)
        self.estimator.fit(X, np.arcsinh(y / self.scale_), sample_weight=sample_weight)
        return self

    def predict(self, X):
        return self.scale_ * np.sinh(self.estimator.predict(X))

    @property
    def feature_importances_(self):
        return self.estimator.feature_importances_


def fit_temporal_family(
    train: pd.DataFrame,
    cfg: dict,
    family: str,
    seed: int | None = None,
):
    assert_no_policy_leakage(TEMPORAL_FEATURE_COLUMNS)
    if train.empty:
        raise ValueError("Temporal model training table is empty.")
    seed = int(cfg["seed"] if seed is None else seed)
    model = _build_model(family, cfg, seed)
    settings = cfg["temporal_predictor"]
    transform = settings.get("target_transform", "identity")
    if transform == "asinh_train_median":
        model = SignedUtilityRegressor(model)
    elif transform != "identity":
        raise ValueError(f"Unknown target transform: {transform}")
    weights = None
    if settings.get("sequence_balanced", False):
        counts = train.groupby("sequence_id")["sequence_id"].transform("size")
        weights = (1.0 / counts).to_numpy(float)
        weights = weights / weights.mean()
    model.fit(train[TEMPORAL_FEATURE_COLUMNS], train["temporal_utility"], sample_weight=weights)
    # Training may use threads; tiny online batches should not create pools.
    estimator = model.estimator if isinstance(model, SignedUtilityRegressor) else model
    estimator.n_jobs = 1
    return model


def fit_and_select_temporal_model(
    labels: pd.DataFrame,
    cfg: dict,
    output_dir: Path,
) -> tuple[object, str, pd.DataFrame, pd.DataFrame]:
    """Fit a pre-registered small model family and select only on validation.

    Selection order is locked: Spearman (higher), AUROC (higher), RMSE (lower).
    No downstream AMOTA value is used to choose the predictor family.
    """
    train = labels[labels.split.astype(str) == "train"].copy()
    val = labels[labels.split.astype(str) == "val"].copy()
    if train.empty or val.empty:
        raise ValueError("Temporal model selection requires train and val labels.")
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    predictions = val[
        ["sequence_id", "frame_id", "candidate_index", "frame_candidate_index", "temporal_utility"]
    ].copy()
    models = {}
    for family in cfg["temporal_predictor"]["candidate_families"]:
        model = fit_temporal_family(train, cfg, family)
        pred = model.predict(val[TEMPORAL_FEATURE_COLUMNS])
        metrics = evaluate_temporal_predictions(val["temporal_utility"].to_numpy(float), pred)
        rows.append({"family": family, **metrics})
        predictions[f"prediction_{family}"] = pred
        models[family] = model
        joblib.dump(
            {
                "model": model,
                "family": family,
                "features": TEMPORAL_FEATURE_COLUMNS,
                "horizon_frames": int(cfg["temporal_utility"]["horizon_frames"]),
                "gamma": float(cfg["temporal_utility"]["gamma"]),
            },
            output_dir / f"candidate_model_{family}.joblib",
        )
    report = pd.DataFrame(rows)
    rank = report.copy()
    rank["_spearman"] = rank["spearman"].fillna(-np.inf)
    rank["_auroc"] = rank["auroc_beneficial"].fillna(-np.inf)
    rank = rank.sort_values(
        ["_spearman", "_auroc", "rmse", "family"],
        ascending=[False, False, True, True],
    )
    selected_family = str(rank.iloc[0]["family"])
    selected_model = models[selected_family]
    joblib.dump(
        {
            "model": selected_model,
            "family": selected_family,
            "features": TEMPORAL_FEATURE_COLUMNS,
            "selection_rule": "validation_spearman_then_auroc_then_rmse",
            "horizon_frames": int(cfg["temporal_utility"]["horizon_frames"]),
            "gamma": float(cfg["temporal_utility"]["gamma"]),
            "report": report.to_dict(orient="records"),
        },
        output_dir / "temporal_model_selected.joblib",
    )
    return selected_model, selected_family, report, predictions


def calibration_table(
    target: np.ndarray,
    prediction: np.ndarray,
    bins: int = 10,
) -> pd.DataFrame:
    table = pd.DataFrame({"target": target, "prediction": prediction}).dropna()
    if table.empty:
        return pd.DataFrame()
    q = max(1, min(int(bins), int(table.prediction.nunique()), len(table)))
    if q == 1:
        table["bin"] = 0
    else:
        table["bin"] = pd.qcut(table.prediction, q=q, labels=False, duplicates="drop")
    rows = []
    for bid, g in table.groupby("bin", sort=True):
        err = g.prediction.to_numpy(float) - g.target.to_numpy(float)
        rows.append(
            {
                "bin": int(bid),
                "n_candidates": int(len(g)),
                "prediction_min": float(g.prediction.min()),
                "prediction_max": float(g.prediction.max()),
                "mean_prediction": float(g.prediction.mean()),
                "mean_temporal_utility": float(g.target.mean()),
                "beneficial_fraction": float((g.target > 0.0).mean()),
                "mae": float(np.mean(np.abs(err))),
                "rmse": float(np.sqrt(np.mean(err * err))),
            }
        )
    return pd.DataFrame(rows)


def feature_importance_table(model) -> pd.DataFrame:
    values = getattr(model, "feature_importances_", None)
    if values is None:
        return pd.DataFrame({"feature": TEMPORAL_FEATURE_COLUMNS, "importance": np.nan})
    out = pd.DataFrame({"feature": TEMPORAL_FEATURE_COLUMNS, "importance": values})
    return out.sort_values("importance", ascending=False).reset_index(drop=True)
