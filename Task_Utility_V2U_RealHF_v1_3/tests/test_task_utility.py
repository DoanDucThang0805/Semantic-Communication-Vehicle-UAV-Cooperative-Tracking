import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rba_v2u.task_utility import (
    TaskUtilityWeights,
    TokenBucket,
    frame_tracking_components,
    gaussian_kld_ecd,
    utility_from_gain_components,
)
from rba_v2u.tracker import CVTracker


class TaskUtilityTests(unittest.TestCase):
    def test_token_bucket_obeys_rate_and_packet_size(self):
        bucket = TokenBucket(
            rate_bps=208.0,
            frame_dt=0.1,
            capacity_bits=832.0,
            packet_bits=208,
            initial_fraction=0.0,
        )
        sent = 0
        for _ in range(100):
            bucket.replenish()
            if bucket.available_packets() > 0:
                bucket.consume(1)
                sent += 1
        self.assertEqual(sent, 10)

    def test_task_utility_gain_formula(self):
        table = pd.DataFrame([
            {"n_gt": 2, "gain_fn": 1, "gain_fp": 0, "gain_ids": -1, "gain_localization": 0.4}
        ])
        w = TaskUtilityWeights(fn=1.0, fp=1.0, ids=0.5, localization=1.0)
        value = utility_from_gain_components(table, w)[0]
        self.assertAlmostEqual(value, (1.0 - 0.5 + 0.4) / 2.0)

    def test_frame_tracking_components_count_id_change(self):
        gt = pd.DataFrame([
            {
                "object_id": "g1", "class_name": "car", "x": 0.0, "y": 0.0, "z": 0.0,
                "length": 4.0, "width": 2.0, "height": 1.5, "yaw": 0.0,
            }
        ])
        tracks = [
            {
                "track_id": 2, "class_name": "vehicle", "x": 0.0, "y": 0.0, "z": 0.0,
                "length": 4.0, "width": 2.0, "height": 1.5, "yaw": 0.0,
                "confidence": 1.0,
            }
        ]
        cfg = {
            "tracking_evaluation": {
                "gt_classes": ["car", "truck"],
                "prediction_classes": ["vehicle", "car", "truck"],
                "min_iou": 0.25,
                "evaluation_range_xy": [-15, -80, 100, 80],
            }
        }
        comp, mapping = frame_tracking_components(tracks, gt, {"g1": 1}, cfg)
        self.assertEqual(comp["ids"], 1)
        self.assertEqual(comp["fn"], 0)
        self.assertEqual(comp["fp"], 0)
        self.assertEqual(mapping["g1"], 2)

    def test_kld_ecd_are_finite_and_normalized(self):
        tracker = CVTracker(dt=0.1)
        row = {
            "x": 0.0, "y": 0.0, "vx": 0.0, "vy": 0.0,
            "sigma_pos": 1.0, "sigma_vel": 1.0,
            "class_name": "vehicle", "z": 0.0, "length": 4.0, "width": 2.0,
            "height": 1.5, "yaw": 0.0, "confidence": 0.9,
        }
        tracker.update_one(row, external=False, allow_spawn=True)
        kld, ecd = gaussian_kld_ecd(tracker, row)
        self.assertTrue(np.isfinite(kld) and np.isfinite(ecd))
        self.assertGreaterEqual(kld, 0.0)
        self.assertLess(kld, 1.0)
        self.assertGreaterEqual(ecd, 0.0)
        self.assertLess(ecd, 1.0)


if __name__ == "__main__":
    unittest.main()
