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
sys.path.insert(0, str(ROOT / 'tools'))
from rba_v2u.causal_observations import audit_causal_velocities, causal_detector_velocities
from rba_v2u.submission_predictor import SUBMISSION_FEATURE_COLUMNS, SubmissionPredictorConfig
from rba_v2u.submission_risk import COMPONENTS, SequenceRiskUtilityEnsemble, fit_utility_weights
from run_submission_lock_pipeline import gates_from_tables


def observations():
    return pd.DataFrame(dict(sequence_id=['a'] * 4 + ['b'], agent_id=[1] * 5,
                             sender_track_id=[1, 1, 1, 2, 1], frame_id=[0, 1, 3, 1, 3],
                             x=[0., 1., 5., 100., 1000.], y=[0., 0., -2., 8., 9.]))


def training():
    rng = np.random.default_rng(9)
    X = pd.DataFrame(rng.normal(size=(180, len(SUBMISSION_FEATURE_COLUMNS))), columns=SUBMISSION_FEATURE_COLUMNS)
    y = np.clip(X.innovation_norm.to_numpy(), -2., 2.)
    return X, y, np.repeat(['a', 'b', 'c', 'd', 'e', 'f'], 30)


def model():
    return SequenceRiskUtilityEnsemble(
        SubmissionPredictorConfig(n_estimators=8, min_samples_leaf=2, n_jobs=1),
        seed=11, direct_max_iter=12)


class CausalVelocityTests(unittest.TestCase):
    def test_irregular_gaps_first_frame_and_group_boundaries(self):
        result = causal_detector_velocities(observations())
        np.testing.assert_allclose(result.vx, [0., 10., 20., 0., 0.])
        np.testing.assert_allclose(result.vy, [0., 0., -10., 0., 0.])
        self.assertTrue(audit_causal_velocities(result)['pass'])

    def test_prefix_invariant_to_future_and_ground_truth_metadata(self):
        raw = observations().assign(source_object_id=['gt1'] * 5)
        full = causal_detector_velocities(raw)
        prefix = causal_detector_velocities(raw[raw.frame_id <= 1])
        pd.testing.assert_frame_equal(full.loc[prefix.index], prefix)
        changed = raw.copy()
        changed.loc[changed.frame_id > 1, ['x', 'y']] = 1e8
        changed.source_object_id = 'different_gt'
        actual = causal_detector_velocities(changed)
        np.testing.assert_array_equal(full.loc[prefix.index, ['vx', 'vy']], actual.loc[prefix.index, ['vx', 'vy']])

    def test_order_duplicate_index_and_original_table_unchanged(self):
        raw = observations().iloc[[2, 0, 4, 3, 1]].copy()
        raw.index = [8, 8, 4, 4, 1]
        before = raw.copy(deep=True)
        result = causal_detector_velocities(raw)
        pd.testing.assert_frame_equal(raw, before)
        np.testing.assert_allclose(result.vx, [20., 0., 0., 0., 10.])
        self.assertEqual(raw.index.tolist(), result.index.tolist())

    def test_future_velocities_and_invalid_tracks_are_rejected(self):
        raw = observations()
        with self.assertRaises(ValueError):
            audit_causal_velocities(raw.assign(vx=99., vy=99.))
        with self.assertRaises(ValueError):
            causal_detector_velocities(pd.concat([raw, raw.iloc[:1]]))
        with self.assertRaises(ValueError):
            causal_detector_velocities(raw, frame_dt=0.)


class RiskEnsembleTests(unittest.TestCase):
    def test_weight_fit_prefers_useful_head_and_remains_on_simplex(self):
        y = np.tile([-1., 1.], 30)
        scores = np.column_stack([-y, np.zeros(len(y)), y, -.5 * y])
        w, audit = fit_utility_weights(y, scores, np.ones(len(y)))
        # The penalty intentionally retains some prior weight; demand a useful
        # selected score rather than an arbitrary near-one coefficient.
        self.assertGreater(w[2], .5)
        self.assertTrue(((scores @ w) * y > 0).all())
        self.assertTrue((w >= 0).all())
        self.assertAlmostEqual(w.sum(), 1.)
        self.assertLess(audit['loss_after'], audit['loss_before'])
        for bad in (np.full(len(y), np.nan), np.zeros(len(y))):
            with self.assertRaises(ValueError): fit_utility_weights(y, scores, bad)

    def test_inner_sequence_separation_and_queries_do_not_change_training(self):
        X, y, seq = training()
        X.iloc[0, 0] = np.nan
        m = model().fit(X, y, seq)
        audit = copy.deepcopy(m.training_audit())
        held_all = []
        for fold in audit['folds']:
            train, held = set(fold['train_sequences']), set(fold['held_out_sequences'])
            self.assertFalse(train & held)
            self.assertEqual(train | held, set(seq))
            held_all.extend(held)
        self.assertEqual(sorted(held_all), sorted(set(seq)))
        query = X.iloc[:4].copy()
        query.iloc[:, 0] = [np.nan, np.inf, 1e12, -1e12]
        medians = m.direct_medians_.copy()
        parts = m.predict_components(query)
        self.assertTrue(np.isfinite(parts.prediction).all())
        np.testing.assert_allclose(parts.prediction, parts[list(COMPONENTS)].to_numpy() @ m.weights_)
        self.assertEqual(audit, m.training_audit())
        pd.testing.assert_series_equal(medians, m.direct_medians_)
        self.assertEqual(m.predict(X.iloc[:0]).shape, (0,))

    def test_determinism_serialization_and_invalid_refit(self):
        X, y, seq = training()
        m = model().fit(X, y, seq)
        other = model().fit(X, y, seq)
        np.testing.assert_array_equal(m.weights_, other.weights_)
        query = X.iloc[:3].copy(); query.index = [7, 7, 1]
        self.assertEqual(m.predict_components(query).index.tolist(), [7, 7, 1])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.joblib'
            joblib.dump(m, path)
            np.testing.assert_array_equal(m.predict(query), joblib.load(path).predict(query))
        with self.assertRaises(ValueError): m.fit(X, y, ['single'] * len(y))
        with self.assertRaises(RuntimeError): m.predict(query)

    def test_all_zero_refit_has_no_stale_experts(self):
        X, y, seq = training()
        m = model().fit(X, y, seq).fit(X, np.zeros(len(y)), seq)
        np.testing.assert_array_equal(m.predict(X.iloc[:3]), np.zeros(3))


class CombinedGateTests(unittest.TestCase):
    def test_oof_pass_does_not_mask_fixed_validation_failure(self):
        cfg = yaml.safe_load((ROOT / 'configs/task_utility_submission_lock_v1_5_2_r3.yaml').read_text())
        primary = pd.DataFrame([{'baseline': b, 'method': 'temporal_tu', 'metric': 'AMOTA',
                                 'mean_difference': .2, 'ci_low': .1, 'ci_high': .3,
                                 'n_sequences': 10, 'rate_bps_target': 140.}
                                for b in cfg['temporal_lock']['primary_competitors']])
        frontier = primary.assign(metric='normalized_achieved_frontier_AMOTA')
        metrics = pd.DataFrame([{'selected': True, 'spearman': .3, 'auroc_beneficial': .65}])
        oof = {'spearman': .3, 'auroc_beneficial': .65}
        failed = primary.copy(); failed.loc[0, 'ci_low'] = -.01
        _, decision = gates_from_tables(cfg, metrics, failed, frontier, oof, primary, frontier, None, None, None)
        self.assertTrue(decision['pdf_OOF_gates_pass'])
        self.assertFalse(decision['fixed_validation_and_oof_pass'])
        self.assertFalse(decision['method_locked'])
        _, decision = gates_from_tables(cfg, metrics, primary, frontier, oof, primary, frontier, None, None, None)
        self.assertTrue(decision['method_locked'])
        self.assertFalse(decision['fresh_external_confirmation_pass'])


if __name__ == '__main__':
    unittest.main()
