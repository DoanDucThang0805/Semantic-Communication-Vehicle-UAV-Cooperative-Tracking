import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from run_task_utility_fixture import build_tables
from rba_v2u.codec import CodecConfig, ObjectSemanticCodec
from rba_v2u.experiment import assign_dev_splits
from rba_v2u.task_experiment import replay_budget_policy, replay_oracle_task_policy
from rba_v2u.task_utility import TASK_UTILITY_FEATURE_COLUMNS, TaskUtilityWeights
from rba_v2u.tracker import CVTracker


class ConstantNegativeModel:
    def predict(self, table):
        return -np.ones(len(table), dtype=float)


class ShiftedDecodeCodec(ObjectSemanticCodec):
    """Make decoded packets observably different from detector rows."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.encode_calls = 0
        self.decode_calls = 0

    def encode(self, message):
        self.encode_calls += 1
        return super().encode(message)

    def decode(self, payload):
        self.decode_calls += 1
        message = super().decode(payload)
        message["x"] += 1000.0
        return message


class D1D2DiagnosticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        out = Path(cls.tmp.name)
        obs_path, gt_path = build_tables(out)
        cls.obs = pd.read_csv(obs_path)
        cls.gt = pd.read_csv(gt_path)
        cls.obs, cls.gt, _ = assign_dev_splits(cls.obs, cls.gt)
        cls.obs = cls.obs[cls.obs.split == "test"].copy()
        cls.gt = cls.gt[cls.gt.split == "test"].copy()
        cls.cfg = yaml.safe_load((ROOT / "configs/task_utility_final.yaml").read_text())
        cls.codec = ObjectSemanticCodec(CodecConfig(**cls.cfg["codec"]))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_d2_exact_budget_disables_positive_score_abstention(self):
        model = ConstantNegativeModel()
        base, _, _ = replay_budget_policy(
            "tu_update", self.obs, self.gt, self.cfg, self.codec, 140.0,
            model=model, feature_columns=TASK_UTILITY_FEATURE_COLUMNS,
            collect_tracks=False, collect_decisions=False,
            policy_options={"positive_only": True},
        )
        exact, _, _ = replay_budget_policy(
            "tu_update", self.obs, self.gt, self.cfg, self.codec, 140.0,
            model=model, feature_columns=TASK_UTILITY_FEATURE_COLUMNS,
            collect_tracks=False, collect_decisions=False,
            policy_options={"positive_only": False},
        )
        self.assertEqual(base["n_sent"], 0)
        self.assertGreater(exact["n_sent"], 0)
        self.assertEqual(exact["packet_bits"], 208)

    def test_d1_oracle_is_marked_diagnostic_and_keeps_208_bits(self):
        result, _, decisions = replay_oracle_task_policy(
            self.obs, self.gt, self.cfg, self.codec, 140.0,
            TaskUtilityWeights(fn=1.0, fp=1.0, ids=0.0, localization=1.0),
            collect_tracks=False, collect_decisions=True, positive_only=True,
        )
        self.assertTrue(result["diagnostic_only"])
        self.assertTrue(result["uses_ground_truth_online"])
        self.assertEqual(result["packet_bits"], 208)
        self.assertIn("oracle_utility", decisions.columns)
        self.assertTrue(decisions["uses_ground_truth_online"].all())

    def test_d1_scores_decoded_208_bit_packets(self):
        codec = ShiftedDecodeCodec(self.codec.cfg)
        result, _, decisions = replay_oracle_task_policy(
            self.obs, self.gt, self.cfg, codec, 140.0,
            TaskUtilityWeights(fn=1.0, fp=1.0, ids=0.0, localization=1.0),
            collect_tracks=False, collect_decisions=True, positive_only=True,
        )
        # Shifting every decoded candidate outside the evaluation range makes
        # every hypothetical update a no-op. If D1 scored raw detector rows,
        # positive oracle utilities would remain and packets would be sent.
        self.assertTrue(np.allclose(decisions["oracle_utility"], 0.0))
        self.assertEqual(result["n_sent"], 0)
        self.assertGreaterEqual(codec.encode_calls, result["n_candidates"])
        self.assertGreaterEqual(codec.decode_calls, result["n_candidates"])

    def test_d2_feature_definition_matches_locked_run_1(self):
        self.assertIn("message_bits_ratio", TASK_UTILITY_FEATURE_COLUMNS)
        tracker = CVTracker(
            dt=0.1,
            process_accel_std=1.2,
            initial_position_std=4.0,
            initial_velocity_std=3.0,
            association_threshold_m=5.0,
            max_missed_frames=8,
        )
        base = {
            "x": 1.0, "y": 2.0, "vx": 0.5, "vy": -0.25,
            "sigma_pos": 0.8, "sigma_vel": 1.1,
            "class_name": "vehicle", "z": 0.0,
            "length": 4.0, "width": 2.0, "height": 1.5,
            "yaw": 0.0, "confidence": 0.9,
            "snr_db": 10.0, "p_loss": 0.0, "delay_ms": 20.0,
            "agent_distance_m": 30.0,
        }
        tracker.update_one(base, external=False, allow_spawn=True)
        tracker.predict()
        candidate = dict(base)
        candidate.update({"x": 2.2, "y": 1.3, "vx": 0.1, "vy": 0.4})
        track, _ = tracker.nearest_track(candidate)
        measurement, measurement_cov = tracker._measurement(candidate)
        innovation = measurement - track.x
        expected_nis = float(
            innovation.T @ np.linalg.solve(track.P + measurement_cov, innovation)
        )
        features = tracker.feature_for(candidate, 208.0 / 1200.0)
        self.assertAlmostEqual(features["innovation_norm"], float(np.linalg.norm(innovation)))
        self.assertAlmostEqual(features["nis"], expected_nis)
        self.assertAlmostEqual(features["message_bits_ratio"], 208.0 / 1200.0)


if __name__ == "__main__":
    unittest.main()
