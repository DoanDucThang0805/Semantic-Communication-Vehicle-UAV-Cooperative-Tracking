import copy
import json
import tempfile
import unittest
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from run_task_utility_fixture import build_tables
from run_temporal_lock_pipeline import (
    gates_from_tables, protect_output, save_stage, stage_ok, validate_locked_protocol,
)
from rba_v2u.codec import CodecConfig, ObjectSemanticCodec
from rba_v2u.task_experiment import replay_budget_policy
from rba_v2u.task_utility import TaskUtilityWeights
from rba_v2u.temporal_learning import (
    TEMPORAL_FEATURE_COLUMNS, SignedUtilityRegressor, TemporalLabelConfig,
    build_temporal_labels_for_sequence, fit_temporal_family,
)


class RecordingPredictor:
    def __init__(self):
        self.batches = []

    def predict(self, X):
        self.batches.append(X.copy())
        return np.ones(len(X))


class TemporalLockV142Tests(unittest.TestCase):
    def setUp(self):
        self.cfg = yaml.safe_load((ROOT / "configs/task_utility_temporal_lock_v1_4_2.yaml").read_text())
        self.codec = ObjectSemanticCodec(CodecConfig(**self.cfg["codec"]))

    def test_locked_gates_cannot_be_lowered(self):
        validate_locked_protocol(self.cfg)
        for key, value in [("minimum_auroc", 0.59), ("minimum_spearman", 0.1),
                           ("primary_rate_bps", 300), ("crossfit_folds", 3)]:
            cfg = copy.deepcopy(self.cfg)
            cfg["temporal_lock"][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_locked_protocol(cfg)

    def test_output_signature_mismatch_preserves_old_result(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "T0_run_signature.json"
            path.write_text(json.dumps({"run_signature": "old"}))
            with self.assertRaises(ValueError):
                protect_output(root, {"run_signature": "new"})
            self.assertEqual(json.loads(path.read_text())["run_signature"], "old")

    def test_resume_checks_signature_and_artifact_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifact, checkpoint = root / "model.joblib", root / "checkpoint.json"
            artifact.write_bytes(b"model version one")
            save_stage(checkpoint, "signature", [artifact])
            self.assertTrue(stage_ok(checkpoint, "signature", [artifact], True))
            self.assertFalse(stage_ok(checkpoint, "different", [artifact], True))
            artifact.write_bytes(b"incomplete model")
            self.assertFalse(stage_ok(checkpoint, "signature", [artifact], True))

    def test_gate_rejects_missing_baseline_sequence_or_wrong_rate(self):
        comps = self.cfg["temporal_lock"]["primary_competitors"]
        primary = pd.DataFrame([dict(method="temporal_tu", baseline=b, metric="AMOTA",
                                    rate_bps_target=140., n_sequences=25,
                                    mean_difference=.2, ci_low=.1, ci_high=.3) for b in comps])
        frontier = primary.assign(metric="normalized_achieved_frontier_AMOTA")
        report = pd.DataFrame([dict(selected=True, spearman=.3, auroc_beneficial=.7)])
        def decision(table):
            return gates_from_tables(self.cfg, report, primary.assign(n_sequences=10),
                                     frontier.assign(n_sequences=10),
                                     dict(spearman=.3, auroc_beneficial=.7), table, frontier,
                                     None, None, None)[1]
        self.assertTrue(decision(primary)["method_locked"])
        bad_tables = [primary.iloc[:-1], pd.concat([primary.iloc[:3], primary.iloc[:1]]),
                      primary.assign(n_sequences=24), primary.assign(rate_bps_target=300),
                      primary.assign(ci_low=0.), primary.assign(ci_high=np.nan)]
        for table in bad_tables:
            self.assertFalse(decision(table)["method_locked"])

    def test_original_failed_predictor_stays_failed(self):
        report = pd.DataFrame([dict(selected=True, spearman=.232, auroc_beneficial=.577)])
        gates, decision = gates_from_tables(
            self.cfg, report, pd.DataFrame(), pd.DataFrame(),
            dict(spearman=.268, auroc_beneficial=.597), pd.DataFrame(), pd.DataFrame(),
            None, None, None,
        )
        self.assertEqual(decision["status"], "METHOD_NOT_LOCKED")
        self.assertFalse(gates.loc[gates.gate.isin(["T2", "T5"]), "pass"].any())

    def test_training_transform_uses_only_fit_rows_and_returns_signed_units(self):
        from sklearn.tree import DecisionTreeRegressor
        X = pd.DataFrame({"x": np.arange(5)})
        y = np.array([-10., -.02, 0., .02, 10.])
        model = SignedUtilityRegressor(DecisionTreeRegressor(random_state=0)).fit(X, y)
        self.assertAlmostEqual(model.scale_, np.median(np.abs(y[y != 0.])))
        np.testing.assert_allclose(model.predict(X), y, atol=1e-12)
        scale = model.scale_
        model.predict(pd.DataFrame({"x": [100000.]}))
        self.assertEqual(model.scale_, scale)

    def test_online_and_label_features_match_and_ignore_gt(self):
        with tempfile.TemporaryDirectory() as directory:
            op, gp = build_tables(Path(directory))
            obs, gt = pd.read_csv(op), pd.read_csv(gp)
            seq = str(obs.sequence_id.iloc[0])
            obs, gt = obs[obs.sequence_id == seq], gt[gt.sequence_id == seq]
            weights = TaskUtilityWeights(fn=1, fp=1, ids=0, localization=1)
            labels = build_temporal_labels_for_sequence(
                obs, gt, self.cfg, self.codec, weights, seq, TemporalLabelConfig())
            changed_gt = gt.copy()
            changed_gt["x"] += 1000.
            spy = RecordingPredictor()
            _, _, decisions = replay_budget_policy(
                "temporal_tu", obs, changed_gt, self.cfg, self.codec, 0.,
                model=spy, feature_columns=TEMPORAL_FEATURE_COLUMNS,
                collect_decisions=True,
            )
            online = pd.concat(spy.batches, ignore_index=True)
            pd.testing.assert_frame_equal(online, labels[TEMPORAL_FEATURE_COLUMNS].reset_index(drop=True))
            self.assertEqual(decisions.selected.sum(), 0)
            self.cfg["temporal_predictor"]["extra_trees"]["n_estimators"] = 5
            model = fit_temporal_family(labels, self.cfg, "extra_trees")
            self.assertIsInstance(model, SignedUtilityRegressor)
            self.assertTrue(np.isfinite(model.predict(online)).all())

    def test_channel_stress_keeps_exact_selections_without_rescoring(self):
        with tempfile.TemporaryDirectory() as directory:
            op, gp = build_tables(Path(directory))
            obs, gt = pd.read_csv(op), pd.read_csv(gp)
            obs["p_loss"], obs["delay_ms"] = 0., 0.
            spy = RecordingPredictor()
            clean, _, fixed = replay_budget_policy(
                "temporal_tu", obs, gt, self.cfg, self.codec, 140.,
                model=spy, feature_columns=TEMPORAL_FEATURE_COLUMNS, collect_decisions=True,
            )
            self.assertGreater(clean["n_sent"], 0)
            obs["delay_ms"] = 300.
            late, _, decisions = replay_budget_policy(
                "temporal_tu", obs, gt, self.cfg, self.codec, 140.,
                model=None, feature_columns=TEMPORAL_FEATURE_COLUMNS, collect_decisions=True,
                policy_options={"fixed_decisions": fixed},
            )
            self.assertEqual(late["n_delivered"], 0)
            self.assertEqual(late["n_sent"], clean["n_sent"])
            pd.testing.assert_series_equal(fixed.selected, decisions.selected)


if __name__ == "__main__":
    unittest.main()
