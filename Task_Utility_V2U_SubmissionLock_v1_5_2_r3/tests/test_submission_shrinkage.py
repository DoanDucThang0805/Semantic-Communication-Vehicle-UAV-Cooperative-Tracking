from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from rba_v2u.submission_blend import FixedUtilityBlend
from rba_v2u.submission_predictor import SUBMISSION_FEATURE_COLUMNS, SubmissionPredictorConfig
from rba_v2u.submission_shrinkage import SequenceShrunkBlend, fit_local_weight, signed_prior_means


def dataset():
    rng = np.random.default_rng(41)
    X = pd.DataFrame(rng.normal(size=(120, 34)), columns=SUBMISSION_FEATURE_COLUMNS)
    y = np.array([-2., 0., 1., 4.] * 30)
    seq = np.repeat([f's{i}' for i in range(6)], 20)
    return X, y, seq


def model():
    return SequenceShrunkBlend(SubmissionPredictorConfig(n_estimators=4, min_samples_leaf=2, n_jobs=1), seed=17)


class SubmissionShrinkageTests(unittest.TestCase):
    def test_closed_form_reduces_overstated_magnitude_and_respects_bounds(self):
        b = fit_local_weight([1., 1.], [2., 2.], [0., 0.], [1., 1.])
        self.assertAlmostEqual(b, 6. / 11.)
        self.assertLess(np.mean((b * 2 - 1) ** 2), 1.)
        self.assertEqual(fit_local_weight([9.], [1.], [0.], [1.]), 1.)
        self.assertEqual(fit_local_weight([-9.], [1.], [0.], [1.]), 0.)
        self.assertEqual(fit_local_weight([9.], [1.], [1.], [1.]), 1.)
        self.assertAlmostEqual(b, fit_local_weight([10., 10.], [20., 20.], [0., 0.], [1., 1.]))

    def test_solver_rejects_nonfinite_or_invalid_weights(self):
        for weights in [[0.], [-1.], [np.nan]]:
            with self.assertRaises(ValueError): fit_local_weight([1.], [2.], [0.], weights)
        with self.assertRaises(ValueError): fit_local_weight([np.nan], [2.], [0.], [1.])

    def test_prior_means_respect_sequence_weights(self):
        pos, neg = signed_prior_means([10.] * 2 + [1.] * 8, ['short'] * 2 + ['long'] * 8)
        self.assertAlmostEqual(pos, 5.5)
        self.assertEqual(neg, 0.)

    def test_actual_inner_fit_never_receives_held_out_sequences(self):
        X, y, seq = dataset()
        real_fit = FixedUtilityBlend.fit
        observed = []
        def record(instance, features, target, sequences):
            observed.append(set(sequences))
            return real_fit(instance, features, target, sequences)
        with patch.object(FixedUtilityBlend, 'fit', record):
            m = model().fit(X, y, seq)
        audit = m.shrinkage_audit()
        self.assertEqual(len(observed), 4)  # three inner fits and one final training fit
        held = []
        for index, fold in enumerate(audit['folds']):
            self.assertEqual(observed[index], set(fold['train_sequences']))
            self.assertFalse(observed[index] & set(fold['held_out_sequences']))
            self.assertEqual(observed[index] | set(fold['held_out_sequences']), set(seq))
            held.extend(fold['held_out_sequences'])
        self.assertEqual(sorted(held), sorted(set(seq)))
        self.assertEqual(observed[-1], set(seq))

    def test_predictions_preserve_identity_and_never_refit_calibration(self):
        X, y, seq = dataset(); m = model().fit(X, y, seq)
        before = m.shrinkage_audit()
        query = X.iloc[:3].copy(); query.iloc[0, 0] = 1e10; query.iloc[1, 0] = np.nan
        query.index = [4, 4, 1]
        parts = m.predict_components(query)
        np.testing.assert_allclose(parts.prediction,
            m.local_weight_ * parts.unshrunk_prediction + (1. - m.local_weight_) * parts.prior_prediction)
        np.testing.assert_allclose(parts.prediction,
            parts.beneficial_probability * parts.positive_magnitude - parts.harmful_probability * parts.negative_magnitude)
        self.assertEqual(before, m.shrinkage_audit())
        self.assertEqual(parts.index.tolist(), [4, 4, 1])
        self.assertEqual(m.predict(X.iloc[:0]).shape, (0,))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'model'; joblib.dump(m, path)
            np.testing.assert_array_equal(m.predict(query), joblib.load(path).predict(query))

    def test_small_sequence_count_does_not_replace_sequence_split_with_rows(self):
        X, y, seq = dataset(); m = model().fit(X.iloc[:20], y[:20], seq[:20])
        self.assertEqual(m.local_weight_, 1.)
        self.assertEqual(m.inner_fold_audit_, [])
        self.assertEqual(m.shrinkage_fit_status_, 'insufficient_sequences_keep_unshrunk')

    def test_refit_all_zero_and_failed_refit_discard_old_calibration(self):
        X, y, seq = dataset(); m = model().fit(X, y, seq)
        m.fit(X, np.zeros(len(y)), seq)
        np.testing.assert_array_equal(m.predict(X.iloc[:3]), np.zeros(3))
        with self.assertRaises(ValueError): m.fit(X.iloc[:2], [np.nan, 1.], seq[:2])
        with self.assertRaises(RuntimeError): m.predict(X.iloc[:2])

    def test_shrinkage_regularization_and_split_count_are_registered(self):
        with self.assertRaises(ValueError): SequenceShrunkBlend(model().config, inner_folds=2)
        with self.assertRaises(ValueError): SequenceShrunkBlend(model().config, ridge_fraction=.5)


if __name__ == '__main__':
    unittest.main()
