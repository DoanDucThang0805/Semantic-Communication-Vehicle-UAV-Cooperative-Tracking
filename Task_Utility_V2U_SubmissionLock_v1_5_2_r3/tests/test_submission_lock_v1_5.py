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
from rba_v2u.codec import CodecConfig, ObjectSemanticCodec
from rba_v2u.schema import assert_no_policy_leakage
from rba_v2u.submission_predictor import (
    REMOVED_ABSOLUTE_GEOMETRY,
    SUBMISSION_FEATURE_COLUMNS,
    evaluate_submission_predictions,
    fit_submission_predictor,
    sequence_balanced_weights,
)
from rba_v2u.task_utility import TaskUtilityWeights
from rba_v2u.temporal_learning import TemporalLabelConfig, build_temporal_labels_for_sequence


class SubmissionLockV15Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = yaml.safe_load(
            (ROOT / "configs/task_utility_submission_lock_v1_5_2_r3.yaml").read_text(encoding="utf-8")
        )
        cls.cfg["submission_predictor"]["n_estimators"] = 20
        cls.cfg["submission_predictor"]["max_depth"] = 6
        cls.cfg["submission_predictor"]["min_samples_leaf"] = 2
        cls.cfg["submission_predictor"]["n_jobs"] = 1
        cls.cfg['submission_predictor']['direct_max_iter'] = 8
        cls.codec = ObjectSemanticCodec(CodecConfig(**cls.cfg["codec"]))
        cls.weights = TaskUtilityWeights(fn=1.0, fp=1.0, ids=0.0, localization=1.0)

    def test_feature_policy_is_deployable_and_removes_absolute_xyz(self):
        assert_no_policy_leakage(SUBMISSION_FEATURE_COLUMNS)
        for name in REMOVED_ABSOLUTE_GEOMETRY:
            self.assertNotIn(name, SUBMISSION_FEATURE_COLUMNS)
        self.assertIn("sender_receiver_distance", SUBMISSION_FEATURE_COLUMNS)
        self.assertIn("innovation_norm", SUBMISSION_FEATURE_COLUMNS)

    def test_sequence_balancing_equalizes_total_weight(self):
        table = pd.DataFrame({"sequence_id": ["a"] * 2 + ["b"] * 8})
        w = sequence_balanced_weights(table)
        self.assertAlmostEqual(float(w[:2].sum()), float(w[2:].sum()), places=9)
        self.assertAlmostEqual(float(w.mean()), 1.0, places=9)

    def test_hurdle_predictor_fit_predict(self):
        rng = np.random.default_rng(3)
        n = 300
        X = pd.DataFrame({c: rng.normal(size=n) for c in SUBMISSION_FEATURE_COLUMNS})
        y = 0.4 * X["innovation_norm"].to_numpy() - 0.2 * X["candidate_sigma_pos"].to_numpy() + rng.normal(scale=0.2, size=n)
        labels = X.copy()
        labels["sequence_id"] = np.repeat([f"s{i}" for i in range(6)], n // 6)
        labels["temporal_utility"] = y
        model = fit_submission_predictor(labels, self.cfg)
        pred = model.predict(labels[SUBMISSION_FEATURE_COLUMNS])
        prob = model.predict_beneficial_probability(labels[SUBMISSION_FEATURE_COLUMNS])
        metrics = evaluate_submission_predictions(y, pred, prob)
        self.assertEqual(len(pred), n)
        self.assertTrue(np.isfinite(pred).all())
        self.assertTrue(((prob >= 0.0) & (prob <= 1.0)).all())
        self.assertGreater(metrics["spearman"], 0.2)

    def test_model_accepts_real_temporal_label_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            obs_path, gt_path = build_tables(Path(directory))
            obs, gt = pd.read_csv(obs_path), pd.read_csv(gt_path)
            tables = []
            for seq in sorted(obs.sequence_id.astype(str).unique())[:3]:
                table = build_temporal_labels_for_sequence(
                    obs, gt, self.cfg, self.codec, self.weights, seq,
                    TemporalLabelConfig(horizon_frames=5, gamma=0.9),
                )
                tables.append(table)
            labels = pd.concat(tables, ignore_index=True)
            # The tiny fixture can be one-sided. Inject a deterministic sign mirror
            # only for this software-interface test; scientific runs never do this.
            if len(np.unique((labels.temporal_utility > 0).astype(int))) < 2:
                mirror = labels.copy()
                mirror["sequence_id"] = mirror.sequence_id.astype(str) + "_mirror"
                mirror["temporal_utility"] = -mirror.temporal_utility - 1e-3
                labels = pd.concat([labels, mirror], ignore_index=True)
            model = fit_submission_predictor(labels, self.cfg)
            pred = model.predict(labels[SUBMISSION_FEATURE_COLUMNS])
            self.assertEqual(len(pred), len(labels))


if __name__ == "__main__":
    unittest.main()
