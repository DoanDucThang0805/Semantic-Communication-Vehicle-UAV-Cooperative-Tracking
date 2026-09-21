"""Train-only sequence-crossfitted shrinkage of magnitude-dependent utility.

This estimates one regularized coefficient from predictions on inner held-out
sequences. Outer validation/test targets, AMOTA and prior release models are
never inputs. The two feature views and their 50/50 combination remain fixed.
"""
from __future__ import annotations

import hashlib
import numpy as np

from .submission_blend import FixedUtilityBlend
from .submission_predictor import sequence_balanced_weights
import pandas as pd


def signed_prior_means(y, sequence_ids):
    y = np.asarray(y, dtype=float)
    weights = sequence_balanced_weights(pd.DataFrame({'sequence_id': sequence_ids}))
    pos, neg = y > 0., y < 0.
    return (float(np.average(y[pos], weights=weights[pos])) if pos.any() else 0.,
            float(np.average(-y[neg], weights=weights[neg])) if neg.any() else 0.)


def fit_local_weight(y, local, prior, weights, ridge_fraction=.1):
    """Minimize weighted squared utility error plus a penalty toward beta=1.

    score = prior + beta * (local - prior), 0 <= beta <= 1.
    Penalty = ridge_fraction * E[(local-prior)^2] * (beta-1)^2.
    The scale of this penalty follows the utility units automatically.
    """
    y, local, prior, weights = [np.asarray(a, dtype=float) for a in (y, local, prior, weights)]
    if (y.ndim != 1 or any(a.shape != y.shape for a in (local, prior, weights))
            or not len(y) or not all(np.isfinite(a).all() for a in (y, local, prior, weights))
            or (weights <= 0).any() or not np.isfinite(ridge_fraction) or ridge_fraction < 0):
        raise ValueError('Finite aligned targets/scores, positive weights and nonnegative ridge are required.')
    delta = local - prior
    energy = float(np.average(delta ** 2, weights=weights))
    if energy <= 1e-12:
        return 1.
    ridge = ridge_fraction * energy
    numerator = float(np.average(delta * (y - prior), weights=weights)) + ridge
    return float(np.clip(numerator / (energy + ridge), 0., 1.))


class SequenceShrunkBlend(FixedUtilityBlend):
    def __init__(self, config, seed=20260728, inner_folds=3, ridge_fraction=.1):
        super().__init__(config, seed)
        if inner_folds != 3 or ridge_fraction != .1:
            raise ValueError('Registered r2 uses three inner folds and ridge_fraction=0.1.')
        self.inner_folds = inner_folds
        self.ridge_fraction = ridge_fraction
        self.local_weight_ = None
        self.positive_prior_ = self.negative_prior_ = None
        self.inner_fold_audit_ = []

    def fit(self, X, y, sequence_ids):
        self.robust_ = self.arithmetic_ = None
        self.local_weight_ = None
        self.positive_prior_ = self.negative_prior_ = None
        self.inner_fold_audit_ = []
        y = np.asarray(y, dtype=float)
        seq = np.asarray(sequence_ids)
        if (y.ndim != 1 or seq.ndim != 1 or not len(y) or len(X) != len(y) or len(seq) != len(y)
                or not np.isfinite(y).all() or pd.isna(seq).any()):
            raise ValueError('Nonempty aligned features, finite targets and present sequence IDs are required.')
        seq = seq.astype(str)
        ordered = sorted(set(seq), key=lambda s: hashlib.sha256(
            f'{self.seed}|magnitude_shrinkage|{s}'.encode()).hexdigest())
        self.training_sequence_ids_ = sorted(set(seq))
        coefficient = 1.
        if len(ordered) >= self.inner_folds:
            local, prior = np.full(len(y), np.nan), np.full(len(y), np.nan)
            for fold in range(self.inner_folds):
                held = set(ordered[fold::self.inner_folds])
                test = np.array([s in held for s in seq])
                train = ~test
                inner = FixedUtilityBlend(self.config, self.seed + 1000 + fold).fit(
                    X.iloc[np.flatnonzero(train)], y[train], seq[train])
                parts = inner.predict_components(X.iloc[np.flatnonzero(test)])
                positive, negative = signed_prior_means(y[train], seq[train])
                local[test] = parts.prediction.to_numpy(float)
                prior[test] = (parts.beneficial_probability * positive
                               - parts.harmful_probability * negative).to_numpy(float)
                self.inner_fold_audit_.append({
                    'fold': fold, 'train_sequences': sorted(set(seq[train])),
                    'held_out_sequences': sorted(held), 'n_train': int(train.sum()),
                    'n_held_out': int(test.sum()), 'positive_prior': positive, 'negative_prior': negative,
                })
            weights = sequence_balanced_weights(pd.DataFrame({'sequence_id': seq}))
            coefficient = fit_local_weight(y, local, prior, weights, self.ridge_fraction)
            self.shrinkage_fit_status_ = 'inner_sequence_crossfit'
        else:
            # No row-wise substitution when independent sequences are unavailable.
            self.shrinkage_fit_status_ = 'insufficient_sequences_keep_unshrunk'
        positive, negative = signed_prior_means(y, seq)
        super().fit(X, y, seq)
        self.positive_prior_, self.negative_prior_ = positive, negative
        self.local_weight_ = coefficient
        return self

    def predict_components(self, X):
        if self.local_weight_ is None:
            raise RuntimeError('Shrinkage model has not completed fitting.')
        parts = super().predict_components(X)
        parts['unshrunk_prediction'] = parts.prediction
        parts['prior_prediction'] = (parts.beneficial_probability * self.positive_prior_
                                     - parts.harmful_probability * self.negative_prior_)
        parts['magnitude_local_weight'] = self.local_weight_
        for column, mean in [('positive_magnitude', self.positive_prior_),
                             ('negative_magnitude', self.negative_prior_)]:
            parts[column] = self.local_weight_ * parts[column] + (1. - self.local_weight_) * mean
        parts['prediction'] = (parts.beneficial_probability * parts.positive_magnitude
                               - parts.harmful_probability * parts.negative_magnitude)
        return parts

    def shrinkage_audit(self):
        if self.local_weight_ is None:
            raise RuntimeError('Shrinkage model has not completed fitting.')
        return {'status': self.shrinkage_fit_status_, 'local_weight': self.local_weight_,
                'positive_prior': self.positive_prior_, 'negative_prior': self.negative_prior_,
                'ridge_fraction': self.ridge_fraction, 'inner_folds': self.inner_folds,
                'training_sequences': self.training_sequence_ids_, 'folds': self.inner_fold_audit_,
                'objective': 'sequence_weighted_inner_OOF_squared_utility_error',
                'uses_AMOTA_or_outer_evaluation': False}
