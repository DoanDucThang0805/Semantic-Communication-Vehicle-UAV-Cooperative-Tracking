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


class ConstantNegativeModel:
    def predict(self, table):
        return -np.ones(len(table), dtype=float)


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


if __name__ == "__main__":
    unittest.main()
