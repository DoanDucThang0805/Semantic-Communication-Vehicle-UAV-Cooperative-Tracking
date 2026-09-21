import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'tools'))
from rba_v2u.submission_predictor import (
    SUBMISSION_FEATURE_COLUMNS, SubmissionPredictorConfig, TemporalHurdlePredictor,
)
from rba_v2u.codec import CodecConfig, ObjectSemanticCodec
from rba_v2u.task_experiment import replay_budget_policy
from rba_v2u.task_utility import TaskUtilityWeights
from rba_v2u.temporal_learning import TemporalLabelConfig, build_temporal_labels_for_sequence
from run_task_utility_fixture import build_tables
from run_submission_lock_pipeline import (
    achieved_frontier_auc_pairs, audit_label_provenance, protect_output,
    save_stage, sha256_file, stage_ok, validate_locked_protocol,
)


def features(n):
    return pd.DataFrame(np.zeros((n, len(SUBMISSION_FEATURE_COLUMNS))), columns=SUBMISSION_FEATURE_COLUMNS)


def model():
    return TemporalHurdlePredictor(SubmissionPredictorConfig(n_estimators=8, min_samples_leaf=2, n_jobs=1), seed=11)


class SubmissionLockV151Tests(unittest.TestCase):
    def test_zero_mass_contributes_zero_not_harm(self):
        y = np.array([2.] * 20 + [0.] * 60 + [-1.] * 20)
        X = features(len(y))
        m = model().fit(X, y, ['s'] * len(y))
        parts = m.predict_components(X.iloc[:1]).iloc[0]
        self.assertAlmostEqual(parts.beneficial_probability, .2)
        self.assertAlmostEqual(parts.zero_probability, .6)
        self.assertAlmostEqual(parts.harmful_probability, .2)
        self.assertAlmostEqual(parts.prediction, .2)
        self.assertLess(.2 * 2 - (1 - .2) * 1, 0.)  # v1.5 would reject this update.

    def test_original_unit_leaf_mean_avoids_inverse_log_bias(self):
        y = np.array([1.] * 50 + [9.] * 50 + [-2.] * 100)
        X = features(len(y))
        m = model().fit(X, y, ['s'] * len(y))
        self.assertIsNotNone(m.pos_regressor_)
        parts = m.predict_components(X.iloc[:1]).iloc[0]
        self.assertAlmostEqual(parts.positive_magnitude, 5.)
        self.assertAlmostEqual(parts.negative_magnitude, 2.)
        self.assertAlmostEqual(parts.prediction, y.mean())
        inverse_log = m.pos_scale_ * np.expm1(np.log1p(y[y > 0] / m.pos_scale_).mean())
        self.assertLess(inverse_log, parts.positive_magnitude)

    def test_sequence_weighted_fallback(self):
        y = np.array([10.] * 2 + [1.] * 8)
        m = model().fit(features(10), y, ['short'] * 2 + ['long'] * 8)
        self.assertIsNone(m.pos_regressor_)
        self.assertAlmostEqual(m.predict(features(1))[0], 5.5)

    def test_sequence_weighted_leaf_means(self):
        y = np.array([10.] * 20 + [1.] * 80)
        m = model().fit(features(100), y, ['short'] * 20 + ['long'] * 80)
        self.assertIsNotNone(m.pos_regressor_)
        self.assertAlmostEqual(m.predict(features(1))[0], 5.5)

    def test_refit_discards_old_experts_and_all_zero_is_valid(self):
        m = model().fit(features(120), np.array([1.] * 60 + [-1.] * 60), ['a'] * 120)
        self.assertIsNotNone(m.neg_regressor_)
        m.fit(features(5), np.zeros(5), ['b'] * 5)
        self.assertIsNone(m.pos_regressor_)
        self.assertIsNone(m.neg_regressor_)
        np.testing.assert_array_equal(m.predict(features(4)), np.zeros(4))
        np.testing.assert_array_equal(m.predict_components(features(4)).zero_probability, np.ones(4))

    def test_imputation_and_scale_do_not_fit_on_predictions(self):
        X = features(4)
        X.iloc[:, 0] = [1., np.nan, 3., 5.]
        m = model().fit(X, np.array([1., 2., -1., 0.]), ['a'] * 4)
        before = (dict(m.medians_), m.pos_scale_, m.neg_scale_)
        query = features(2)
        query.iloc[:, 0] = [np.nan, 1e9]
        self.assertTrue(np.isfinite(m.predict(query)).all())
        self.assertEqual(before, (m.medians_, m.pos_scale_, m.neg_scale_))
        self.assertEqual(m.medians_[SUBMISSION_FEATURE_COLUMNS[0]], 3.)

    def test_invalid_target_is_rejected_and_serialization_preserves_prediction(self):
        with self.assertRaises(ValueError):
            model().fit(features(2), np.array([1., np.nan]), ['a', 'a'])
        m = model().fit(features(4), np.array([1., 2., 0., -3.]), ['a'] * 4)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.joblib'
            joblib.dump(m, path)
            np.testing.assert_array_equal(m.predict(features(2)), joblib.load(path).predict(features(2)))

    def test_checkpoint_bytes_and_signature_are_required(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact, checkpoint = root / 'model', root / 'cp.json'
            artifact.write_text('complete')
            save_stage(checkpoint, 'one', [artifact])
            self.assertTrue(stage_ok(checkpoint, 'one', [artifact], True))
            self.assertFalse(stage_ok(checkpoint, 'two', [artifact], True))
            artifact.write_text('truncated')
            self.assertFalse(stage_ok(checkpoint, 'one', [artifact], True))
            (root / 'T0_run_signature.json').write_text(json.dumps({'run_signature': 'one'}))
            with self.assertRaises(ValueError):
                protect_output(root, {'run_signature': 'two'})

    def test_label_reuse_needs_input_code_and_table_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'labels.csv'
            path.write_text('y\n1\n')
            ctx = {'input': 'one', 'code': 'one'}
            with self.assertRaises(ValueError):
                audit_label_provenance(path, ctx)
            Path(str(path) + '.provenance.json').write_text(json.dumps({'context': ctx, 'labels_sha256': sha256_file(path)}))
            audit_label_provenance(path, ctx)
            with self.assertRaises(ValueError):
                audit_label_provenance(path, {'input': 'different', 'code': 'one'})
            path.write_text('y\n9\n')
            with self.assertRaises(ValueError):
                audit_label_provenance(path, ctx)

    def test_frontier_reports_excluded_sequence_without_extrapolation(self):
        rows = [dict(sequence_id='gap', policy=p, bitrate_bps=x, AMOTA=1.)
                for p, xs in [('temporal_tu', [20., 40.]), ('uncertainty', [80., 140.])]
                for x in xs]
        a, b, support = achieved_frontier_auc_pairs(pd.DataFrame(rows), 'temporal_tu', 'uncertainty', 'AMOTA')
        self.assertEqual(len(a), 0)
        self.assertEqual(len(b), 0)
        self.assertFalse(support[0]['included'])
        self.assertEqual(support[0]['exclusion_reason'], 'no_positive_common_bitrate_span')

    def test_offline_online_features_match_despite_changed_ground_truth(self):
        cfg = yaml.safe_load((ROOT / 'configs/task_utility_submission_lock_v1_5_1.yaml').read_text())
        codec = ObjectSemanticCodec(CodecConfig(**cfg['codec']))
        class Recorder:
            def __init__(self): self.batches = []
            def predict(self, X):
                self.batches.append(X.copy())
                return np.ones(len(X))
        with tempfile.TemporaryDirectory() as directory:
            op, gp = build_tables(Path(directory))
            obs, gt = pd.read_csv(op), pd.read_csv(gp)
            seq = obs.sequence_id.iloc[0]
            obs, gt = obs[obs.sequence_id == seq], gt[gt.sequence_id == seq]
            labels = build_temporal_labels_for_sequence(obs, gt, cfg, codec, TaskUtilityWeights(1.,1.,0.,1.), seq, TemporalLabelConfig())
            spy = Recorder()
            replay_budget_policy('temporal_tu', obs, gt.assign(x=gt.x + 1000), cfg, codec, 0., model=spy, feature_columns=SUBMISSION_FEATURE_COLUMNS)
            pd.testing.assert_frame_equal(pd.concat(spy.batches, ignore_index=True), labels[SUBMISSION_FEATURE_COLUMNS].reset_index(drop=True))

    def test_protocol_rejects_lower_auroc_and_changed_target(self):
        cfg = yaml.safe_load((ROOT / 'configs/task_utility_submission_lock_v1_5_1.yaml').read_text())
        validate_locked_protocol(cfg)
        for section, key, value in [('temporal_lock', 'minimum_auroc', .60), ('temporal_utility', 'lambda_id', 1.)]:
            changed = copy.deepcopy(cfg)
            changed[section][key] = value
            with self.assertRaises(ValueError): validate_locked_protocol(changed)


if __name__ == '__main__':
    unittest.main()
