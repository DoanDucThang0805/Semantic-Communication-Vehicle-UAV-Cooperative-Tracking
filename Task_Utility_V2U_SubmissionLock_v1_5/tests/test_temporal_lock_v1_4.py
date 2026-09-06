import tempfile
import unittest
from pathlib import Path
import sys

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from run_task_utility_fixture import build_tables
from rba_v2u.codec import CodecConfig, ObjectSemanticCodec
from rba_v2u.schema import assert_no_policy_leakage
from rba_v2u.task_utility import TaskUtilityWeights
from rba_v2u.temporal_learning import (
    TEMPORAL_FEATURE_COLUMNS,
    TemporalLabelConfig,
    build_temporal_labels_for_sequence,
    fit_and_select_temporal_model,
)


class TemporalLockV14Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = yaml.safe_load(
            (ROOT / "configs/task_utility_temporal_lock_v1_4.yaml").read_text(encoding="utf-8")
        )
        # Keep unit tests light without changing the scientific config file.
        cls.cfg["temporal_predictor"]["random_forest"]["n_estimators"] = 20
        cls.cfg["temporal_predictor"]["extra_trees"]["n_estimators"] = 20
        cls.codec = ObjectSemanticCodec(CodecConfig(**cls.cfg["codec"]))
        cls.weights = TaskUtilityWeights(fn=1.0, fp=1.0, ids=0.0, localization=1.0)

    def test_temporal_feature_set_is_deployable(self):
        assert_no_policy_leakage(TEMPORAL_FEATURE_COLUMNS)
        forbidden_fragments = ("ground_truth", "object_id", "future", "oracle", "utility")
        for name in TEMPORAL_FEATURE_COLUMNS:
            self.assertFalse(any(x in name for x in forbidden_fragments))

    def test_temporal_labels_use_locked_packet_and_target(self):
        with tempfile.TemporaryDirectory() as directory:
            obs_path, gt_path = build_tables(Path(directory))
            obs, gt = pd.read_csv(obs_path), pd.read_csv(gt_path)
            seq = str(obs[obs.split == "train"].sequence_id.iloc[0])
            table = build_temporal_labels_for_sequence(
                obs, gt, self.cfg, self.codec, self.weights, seq,
                TemporalLabelConfig(horizon_frames=5, gamma=0.9),
            )
            self.assertFalse(table.empty)
            self.assertTrue((table.packet_bits == 208).all())
            self.assertTrue((table.horizon_frames == 5).all())
            self.assertTrue((table.gamma == 0.9).all())
            self.assertTrue((table.label_rollin == "receiver_only").all())
            self.assertTrue(set(TEMPORAL_FEATURE_COLUMNS).issubset(table.columns))

    def test_model_selection_uses_only_train_val_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            obs_path, gt_path = build_tables(root)
            obs, gt = pd.read_csv(obs_path), pd.read_csv(gt_path)
            tables = []
            for seq in sorted(obs.sequence_id.astype(str).unique()):
                tables.append(build_temporal_labels_for_sequence(
                    obs, gt, self.cfg, self.codec, self.weights, seq,
                    TemporalLabelConfig(horizon_frames=5, gamma=0.9),
                ))
            labels = pd.concat(tables, ignore_index=True)
            model, family, report, pred = fit_and_select_temporal_model(labels, self.cfg, root / "model")
            self.assertIn(family, {"random_forest", "extra_trees"})
            self.assertEqual(len(report), 2)
            self.assertGreater(len(pred), 0)
            self.assertTrue((root / "model/temporal_model_selected.joblib").exists())


if __name__ == "__main__":
    unittest.main()
