"""Fixed two-view utility blend registered before the v1.5.2 evaluation.

The log head is a robust utility proxy, not an arithmetic conditional mean.
Both heads fit only the supplied training sequences; no saved v1.5/v1.5.1
models, predictions, or validation metrics enter fitting or blend weights.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .submission_predictor import (
    BOX_FEATURE_COLUMNS, SUBMISSION_FEATURE_COLUMNS, TemporalHurdlePredictor,
    evaluate_submission_predictions,
)

CORE_FEATURE_COLUMNS = [f for f in SUBMISSION_FEATURE_COLUMNS if f not in BOX_FEATURE_COLUMNS]


class RobustCorePredictor(TemporalHurdlePredictor):
    """v1.5's 23-feature/log view with v1.5.1's zero/weight/refit fixes."""

    def __init__(self, config, seed=20260728):
        super().__init__(config, seed)
        self.feature_columns = list(CORE_FEATURE_COLUMNS)

    @staticmethod
    def _log_magnitude(expert, constant, scale, Xp):
        if expert is None:
            return np.full(len(Xp), max(constant, 0.), dtype=float)
        if not len(Xp):
            return np.zeros(0, dtype=float)
        z = np.maximum(expert.forest.predict(Xp), 0.)
        return scale * np.expm1(z)

    def _positive_magnitude(self, Xp):
        return self._log_magnitude(self.pos_regressor_, self.pos_constant_, self.pos_scale_, Xp)

    def _negative_magnitude(self, Xp):
        return self._log_magnitude(self.neg_regressor_, self.neg_constant_, self.neg_scale_, Xp)


class FixedUtilityBlend:
    """Equal-weight blend; weights are constants, never fit on evaluated data."""

    def __init__(self, config, seed=20260728):
        self.config = config
        self.seed = int(seed)
        self.feature_columns = list(SUBMISSION_FEATURE_COLUMNS)
        self.robust_ = None
        self.arithmetic_ = None

    def fit(self, X, y, sequence_ids):
        # Invalidate both previous heads even if the new fit raises an error.
        self.robust_ = self.arithmetic_ = None
        robust = RobustCorePredictor(self.config, self.seed).fit(X, y, sequence_ids)
        arithmetic = TemporalHurdlePredictor(self.config, self.seed).fit(X, y, sequence_ids)
        self.robust_, self.arithmetic_ = robust, arithmetic
        return self

    def _require_fitted(self):
        if self.robust_ is None or self.arithmetic_ is None:
            raise RuntimeError('Both v1.5.2 blend heads must be fitted.')

    def predict_components(self, X):
        self._require_fitted()
        a = self.robust_.predict_components(X)
        b = self.arithmetic_.predict_components(X)
        out = pd.DataFrame(index=X.index)
        for field in ('beneficial_probability', 'zero_probability', 'harmful_probability'):
            out[field] = .5 * (a[field] + b[field])
        for magnitude, probability in [('positive_magnitude', 'beneficial_probability'),
                                       ('negative_magnitude', 'harmful_probability')]:
            contribution = .5 * (a[probability] * a[magnitude] + b[probability] * b[magnitude])
            # Conditional proxies chosen to preserve the signed mixture identity.
            denominator = out[probability].to_numpy(float)
            out[magnitude] = np.divide(contribution.to_numpy(float), denominator,
                                       out=np.zeros(len(X)), where=denominator > 0)
        out['prediction'] = .5 * (a.prediction + b.prediction)
        out['robust_prediction'] = a.prediction
        out['arithmetic_prediction'] = b.prediction
        out['robust_beneficial_probability'] = a.beneficial_probability
        out['arithmetic_beneficial_probability'] = b.beneficial_probability
        out['head_absolute_disagreement'] = np.abs(a.prediction - b.prediction)
        return out

    def predict(self, X):
        return self.predict_components(X).prediction.to_numpy(float)

    def predict_beneficial_probability(self, X):
        self._require_fitted()
        return .5 * (self.robust_.predict_beneficial_probability(X)
                     + self.arithmetic_.predict_beneficial_probability(X))

    @property
    def feature_importances_(self):
        self._require_fitted()
        robust = pd.Series(self.robust_.feature_importances_, index=self.robust_.feature_columns)
        arithmetic = pd.Series(self.arithmetic_.feature_importances_, index=self.arithmetic_.feature_columns)
        return (.5 * (robust.reindex(self.feature_columns, fill_value=0.) + arithmetic)).to_numpy(float)


def branch_metrics(predictions):
    """Diagnostics only: never used for selection, gates, or online routing."""
    rows = []
    selected = ('risk_ensemble' if 'direct_prediction' in predictions else
                'shrunk_blend' if 'unshrunk_prediction' in predictions else 'fixed_blend')
    branches = [
        (selected, 'prediction', 'beneficial_probability'),
        ('robust_core', 'robust_prediction', 'robust_beneficial_probability'),
        ('arithmetic_box', 'arithmetic_prediction', 'arithmetic_beneficial_probability'),
    ]
    if 'unshrunk_prediction' in predictions:
        branches.append(('unshrunk_blend', 'unshrunk_prediction', 'beneficial_probability'))
    if selected == 'risk_ensemble':
        branches.extend([('direct_utility', 'direct_prediction', 'beneficial_probability'),
                         ('signed_prior', 'prior_prediction', 'beneficial_probability')])
    for name, score, probability in branches:
        rows.append({'branch': name, 'used_for_gate': name == selected,
                     'probability_scope': ('hurdle_diagnostic_not_branch_probability'
                                           if name in ('risk_ensemble', 'direct_utility', 'signed_prior')
                                           else 'hurdle_probability'),
                     **evaluate_submission_predictions(
                         predictions.temporal_utility.to_numpy(float),
                         predictions[score].to_numpy(float), predictions[probability].to_numpy(float))})
    return pd.DataFrame(rows)
