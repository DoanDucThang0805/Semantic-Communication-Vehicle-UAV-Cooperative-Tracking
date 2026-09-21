"""r3 train-only, sequence-crossfitted utility ensemble.

Weights minimize Huber utility error plus sign logistic loss. This is a utility
score, not an assertion that the composite is an unbiased conditional mean.
Outer validation, outer OOF held-out labels and AMOTA never enter fitting.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingRegressor

from .submission_blend import FixedUtilityBlend
from .submission_predictor import sequence_balanced_weights
from .submission_shrinkage import signed_prior_means

COMPONENTS = ('robust_prediction', 'arithmetic_prediction', 'direct_prediction', 'prior_prediction')
BASE_WEIGHTS = np.array([.5, .5, 0., 0.])


def fit_utility_weights(y, scores, sample_weights):
    """Fixed objective: Huber(delta=1) + .25 sign logistic + .05 prior penalty."""
    y, scores, sw = [np.asarray(a, dtype=float) for a in (y, scores, sample_weights)]
    if (y.ndim != 1 or not len(y) or scores.shape != (len(y), 4) or sw.shape != y.shape
            or not all(np.isfinite(a).all() for a in (y, scores, sw)) or (sw <= 0).any()):
        raise ValueError('Finite aligned targets, four scores and positive weights are required.')
    sw = sw / sw.sum()
    nonzero = y != 0
    magnitude = np.abs(y[nonzero])
    if nonzero.any():
        order = np.argsort(magnitude, kind='stable')
        cdf = np.cumsum(sw[nonzero][order]) / sw[nonzero].sum()
        scale = max(float(magnitude[order][np.searchsorted(cdf, .5)]), .05)
    else:
        scale = .05
    a, target = scores / scale, y / scale
    sign_weights = sw[nonzero] / sw[nonzero].sum() if nonzero.any() else np.zeros(0)
    signs = np.sign(y[nonzero])

    def objective(w):
        predicted = a @ w
        error = predicted - target
        absolute = np.abs(error)
        loss = float(sw @ np.where(absolute <= 1, .5 * error ** 2, absolute - .5))
        gradient = a.T @ (sw * np.clip(error, -1., 1.))
        if nonzero.any():
            margin = signs * predicted[nonzero]
            loss += .25 * float(sign_weights @ np.logaddexp(0., -margin))
            gradient += .25 * a[nonzero].T @ (-sign_weights * signs * expit(-margin))
        loss += .05 * float(np.sum((w - BASE_WEIGHTS) ** 2))
        gradient += .1 * (w - BASE_WEIGHTS)
        return loss, gradient

    result = minimize(objective, BASE_WEIGHTS.copy(), jac=True, method='SLSQP',
                      bounds=[(0., 1.)] * 4,
                      constraints={'type': 'eq', 'fun': lambda w: w.sum() - 1.,
                                   'jac': lambda w: np.ones(4)},
                      options={'maxiter': 500, 'ftol': 1e-10})
    if not result.success or not np.isfinite(result.x).all():
        # Stop rather than silently report an unfitted or posthoc substituted mixture.
        raise RuntimeError(f'r3 utility weight optimization failed: {result.message}')
    w = np.maximum(result.x, 0.)
    w /= w.sum()
    fitted_loss = objective(w)[0]
    baseline_loss = objective(BASE_WEIGHTS)[0]
    if fitted_loss > baseline_loss + 1e-8:
        raise RuntimeError('r3 weight optimization worsened its registered objective.')
    return w, {'scale': scale, 'objective': 'sequence_weighted_huber_plus_sign_logistic',
               'huber_delta': 1., 'sign_loss_weight': .25, 'weight_penalty': .05,
               'loss_before': baseline_loss, 'loss_after': fitted_loss,
               'optimizer_success': True, 'optimizer_iterations': int(result.nit)}


class SequenceRiskUtilityEnsemble(FixedUtilityBlend):
    def __init__(self, config, seed=20260728, inner_folds=3, direct_max_iter=160):
        super().__init__(config, seed)
        if inner_folds != 3 or int(direct_max_iter) < 1:
            raise ValueError('r3 requires three inner sequence folds and positive direct_max_iter.')
        self.inner_folds = inner_folds
        self.direct_max_iter = int(direct_max_iter)
        self.weights_ = self.direct_ = None
        self.direct_medians_ = None
        self.inner_fold_audit_ = []

    def _fit_direct(self, X, y, seq, seed):
        clean = X[self.feature_columns].replace([np.inf, -np.inf], np.nan)
        medians = clean.median().fillna(0.)
        model = HistGradientBoostingRegressor(
            loss='squared_error', learning_rate=.05, max_iter=self.direct_max_iter,
            max_leaf_nodes=15, max_depth=None, min_samples_leaf=30,
            l2_regularization=10., early_stopping=False, random_state=seed)
        weights = sequence_balanced_weights(pd.DataFrame({'sequence_id': seq}))
        model.fit(clean.fillna(medians), y, sample_weight=weights)
        return model, medians

    def _direct_predict(self, model, medians, X):
        if not len(X):
            return np.zeros(0)
        clean = X[self.feature_columns].replace([np.inf, -np.inf], np.nan).fillna(medians)
        return model.predict(clean)

    def fit(self, X, y, sequence_ids):
        self.weights_ = self.direct_ = self.direct_medians_ = None
        self.robust_ = self.arithmetic_ = None
        self.inner_fold_audit_ = []
        self.weight_fit_audit_ = None
        y, seq = np.asarray(y, dtype=float), np.asarray(sequence_ids)
        if (y.ndim != 1 or seq.ndim != 1 or not len(y) or len(X) != len(y) or len(seq) != len(y)
                or not np.isfinite(y).all() or pd.isna(seq).any()):
            raise ValueError('Nonempty aligned features, finite targets and sequence IDs are required.')
        seq = seq.astype(str)
        self.training_sequence_ids_ = sorted(set(seq))
        ordered = sorted(set(seq), key=lambda s: hashlib.sha256(
            f'{self.seed}|r3_utility_ensemble|{s}'.encode()).hexdigest())
        if len(ordered) < self.inner_folds:
            raise ValueError('r3 needs at least three independent training sequences.')
        scores = np.full((len(y), 4), np.nan)
        for fold in range(self.inner_folds):
            held = set(ordered[fold::self.inner_folds])
            test = np.isin(seq, list(held))
            train = ~test
            tr, te = np.flatnonzero(train), np.flatnonzero(test)
            inner_seed = self.seed + 1000 + fold
            inner = FixedUtilityBlend(self.config, inner_seed).fit(X.iloc[tr], y[tr], seq[tr])
            direct, medians = self._fit_direct(X.iloc[tr], y[tr], seq[tr], inner_seed)
            parts = inner.predict_components(X.iloc[te])
            positive, negative = signed_prior_means(y[tr], seq[tr])
            scores[te] = np.column_stack([
                parts.robust_prediction, parts.arithmetic_prediction,
                self._direct_predict(direct, medians, X.iloc[te]),
                parts.beneficial_probability * positive - parts.harmful_probability * negative])
            self.inner_fold_audit_.append({
                'fold': fold, 'seed': inner_seed, 'train_sequences': sorted(set(seq[tr])),
                'held_out_sequences': sorted(held), 'n_train': len(tr), 'n_held_out': len(te),
                'positive_prior': positive, 'negative_prior': negative,
                'heads_initialized_from_scratch': True,
            })
        sw = sequence_balanced_weights(pd.DataFrame({'sequence_id': seq}))
        weights, self.weight_fit_audit_ = fit_utility_weights(y, scores, sw)
        super().fit(X, y, seq)
        direct, medians = self._fit_direct(X, y, seq, self.seed)
        self.positive_prior_, self.negative_prior_ = signed_prior_means(y, seq)
        self.direct_, self.direct_medians_, self.weights_ = direct, medians, weights
        return self

    def predict_components(self, X):
        if self.weights_ is None:
            raise RuntimeError('r3 ensemble has not completed fitting.')
        parts = super().predict_components(X)
        parts['unshrunk_prediction'] = parts.prediction
        parts['direct_prediction'] = self._direct_predict(self.direct_, self.direct_medians_, X)
        parts['prior_prediction'] = (parts.beneficial_probability * self.positive_prior_
                                     - parts.harmful_probability * self.negative_prior_)
        parts['prediction'] = parts[list(COMPONENTS)].to_numpy(float) @ self.weights_
        # Base probabilities/magnitudes are diagnostics of the two hurdle heads.
        # The final score additionally contains a signed direct regressor.
        return parts

    def training_audit(self):
        if self.weights_ is None:
            raise RuntimeError('r3 ensemble has not completed fitting.')
        return {'model': 'SequenceRiskUtilityEnsemble', 'status': 'inner_sequence_crossfit',
                'weights': dict(zip(COMPONENTS, self.weights_.tolist())),
                'inner_folds': self.inner_folds, 'training_sequences': self.training_sequence_ids_,
                'folds': self.inner_fold_audit_, 'weight_fit': self.weight_fit_audit_,
                'positive_prior': self.positive_prior_, 'negative_prior': self.negative_prior_,
                'direct_max_iter': self.direct_max_iter,
                'feature_preprocessing': 'train_median_imputation_no_scaler_tree_models',
                'probability_columns': 'diagnostic_average_of_hurdle_heads_not_final_score_identity',
                'feature_importance_scope': 'two_ExtraTrees_heads_only_excludes_direct_regressor',
                'uses_AMOTA_or_outer_evaluation': False}

    def shrinkage_audit(self):
        """Compatibility with inherited pipeline artifact names; schema is explicit."""
        return self.training_audit()
