import copy
from pathlib import Path
import sys
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from rba_v2u.submission_blend import FixedUtilityBlend, CORE_FEATURE_COLUMNS, branch_metrics
from rba_v2u.submission_predictor import (
    SUBMISSION_FEATURE_COLUMNS, BOX_FEATURE_COLUMNS, SubmissionPredictorConfig, fit_submission_predictor,
)


def data():
    X = pd.DataFrame(np.zeros((200, len(SUBMISSION_FEATURE_COLUMNS))), columns=SUBMISSION_FEATURE_COLUMNS)
    y = np.array([1.] * 50 + [9.] * 50 + [-2.] * 50 + [0.] * 50)
    return X, y, np.repeat(['a', 'b', 'c', 'd'], 50)


def model():
    return FixedUtilityBlend(SubmissionPredictorConfig(n_estimators=8, min_samples_leaf=2, n_jobs=1), seed=11)


class SubmissionBlendTests(unittest.TestCase):
    def test_blend_is_exact_half_of_independent_head_scores(self):
        X, y, seq = data()
        m = model().fit(X, y, seq)
        parts = m.predict_components(X.iloc[:3])
        self.assertLess(parts.robust_prediction.iloc[0], parts.arithmetic_prediction.iloc[0])
        np.testing.assert_allclose(parts.prediction, .5 * (parts.robust_prediction + parts.arithmetic_prediction))
        np.testing.assert_allclose(parts.prediction,
                                   parts.beneficial_probability * parts.positive_magnitude
                                   - parts.harmful_probability * parts.negative_magnitude)
        np.testing.assert_allclose(parts[['harmful_probability', 'zero_probability', 'beneficial_probability']].sum(axis=1), 1.)

    def test_zero_mass_is_not_charged_as_harm_in_either_head(self):
        X, _, _ = data()
        y = np.array([2.] * 20 + [0.] * 60 + [-1.] * 20)
        m = model().fit(X.iloc[:100], y, ['a'] * 100)
        parts = m.predict_components(X.iloc[:1]).iloc[0]
        self.assertAlmostEqual(parts.robust_prediction, .2)
        self.assertAlmostEqual(parts.arithmetic_prediction, .2)
        self.assertAlmostEqual(parts.prediction, .2)

    def test_core_view_excludes_box_features_and_both_exclude_absolute_xyz(self):
        X, y, seq = data()
        m = model().fit(X, y, seq)
        self.assertEqual(len(m.robust_.feature_columns), 23)
        self.assertEqual(len(m.arithmetic_.feature_columns), 34)
        self.assertFalse(set(BOX_FEATURE_COLUMNS) & set(CORE_FEATURE_COLUMNS))
        for head in [m.robust_, m.arithmetic_]:
            self.assertFalse({'candidate_x', 'candidate_y', 'candidate_z'} & set(head.feature_columns))
        changed = X.iloc[:2].copy()
        changed[BOX_FEATURE_COLUMNS] = 1e6
        np.testing.assert_array_equal(m.robust_.predict(changed), m.robust_.predict(X.iloc[:2]))
        self.assertEqual(len(m.feature_importances_), 34)

    def test_train_preprocessing_is_unchanged_by_extreme_queries(self):
        X, y, seq = data()
        X.iloc[:100, 0] = 2.
        X.iloc[100:, 0] = 4.
        m = model().fit(X, y, seq)
        before = [(copy.deepcopy(h.medians_), h.pos_scale_, h.neg_scale_) for h in (m.robust_, m.arithmetic_)]
        query = X.iloc[:3].copy(); query.iloc[:, 0] = [np.nan, 1e10, -1e10]
        self.assertTrue(np.isfinite(m.predict(query)).all())
        self.assertEqual(before, [(h.medians_, h.pos_scale_, h.neg_scale_) for h in (m.robust_, m.arithmetic_)])

    def test_refit_zero_and_invalid_input_cannot_retain_previous_heads(self):
        X, y, seq = data()
        m = model().fit(X, y, seq)
        m.fit(X.iloc[:5], np.zeros(5), ['new'] * 5)
        np.testing.assert_array_equal(m.predict(X.iloc[:2]), np.zeros(2))
        with self.assertRaises(ValueError):
            m.fit(X.iloc[:2], np.array([np.nan, 1.]), ['new'] * 2)
        with self.assertRaises(RuntimeError): m.predict(X.iloc[:2])

    def test_serialization_empty_queries_and_index_alignment(self):
        X, y, seq = data(); m = model().fit(X, y, seq)
        query = X.iloc[:3].copy(); query.index = [42, 42, 17]
        parts = m.predict_components(query)
        self.assertEqual(parts.index.tolist(), [42, 42, 17])
        self.assertEqual(m.predict(X.iloc[:0]).shape, (0,))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'blend.joblib'; joblib.dump(m, path)
            np.testing.assert_array_equal(m.predict(query), joblib.load(path).predict(query))

    def test_factory_rejects_posthoc_weight_and_branch_report_is_diagnostic(self):
        X, y, seq = data()
        labels = X.assign(sequence_id=seq, temporal_utility=y)
        cfg = yaml.safe_load((ROOT / 'configs/task_utility_submission_lock_v1_5_2_r3.yaml').read_text())
        cfg['submission_predictor']['n_estimators'] = 8
        cfg['submission_predictor']['n_jobs'] = 1
        cfg['submission_predictor']['direct_max_iter'] = 8
        m = fit_submission_predictor(labels, cfg)
        report = branch_metrics(m.predict_components(X).assign(temporal_utility=y))
        self.assertEqual(report.loc[report.used_for_gate, 'branch'].tolist(), ['risk_ensemble'])
        cfg['submission_predictor']['robust_blend_weight'] = .6
        with self.assertRaises(ValueError): fit_submission_predictor(labels, cfg)


if __name__ == '__main__':
    unittest.main()
