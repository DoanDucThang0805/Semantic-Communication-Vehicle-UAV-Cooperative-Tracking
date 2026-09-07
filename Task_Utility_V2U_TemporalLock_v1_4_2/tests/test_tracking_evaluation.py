import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rba_v2u.tracking_evaluation import (
    TrackingEvalConfig,
    _match_iou_matrix,
    evaluate_tracking,
    oriented_box_iou_3d,
)


def box(**overrides):
    values = {
        "x": 0.0,
        "y": 0.0,
        "z": 0.0,
        "length": 4.0,
        "width": 2.0,
        "height": 2.0,
        "yaw": 0.0,
    }
    values.update(overrides)
    return pd.Series(values)


class TrackingEvaluationTests(unittest.TestCase):
    def test_oriented_3d_iou(self):
        self.assertAlmostEqual(oriented_box_iou_3d(box(), box()), 1.0)
        self.assertAlmostEqual(oriented_box_iou_3d(box(), box(x=10.0)), 0.0)
        self.assertAlmostEqual(oriented_box_iou_3d(box(), box(x=2.0)), 1.0 / 3.0)
        self.assertAlmostEqual(oriented_box_iou_3d(box(), box(z=1.0)), 1.0 / 3.0)
        rotated = box(x=0.3, y=-0.2, yaw=0.73)
        self.assertAlmostEqual(oriented_box_iou_3d(rotated, rotated), 1.0)
        other = box(x=0.7, y=0.4, yaw=-0.41)
        self.assertAlmostEqual(
            oriented_box_iou_3d(rotated, other),
            oriented_box_iou_3d(other, rotated),
        )

    def test_perfect_trajectory_has_perfect_metrics(self):
        tracks = []
        truth = []
        for frame_id in range(200):
            common = {
                "sequence_id": "s1",
                "frame_id": frame_id,
                "x": frame_id * 0.1,
                "y": 0.0,
                "z": 0.0,
                "length": 4.0,
                "width": 2.0,
                "height": 2.0,
                "yaw": 0.0,
            }
            tracks.append(
                {
                    **common,
                    "track_id": 1,
                    "class_name": "vehicle",
                    "confidence": 0.9,
                }
            )
            truth.append({**common, "object_id": "car-1", "class_name": "car"})
            # Non-vehicle GT must not enter the V2U4Real vehicle benchmark.
            truth.append(
                {
                    **common,
                    "object_id": "cyclist-1",
                    "class_name": "cyclist",
                    "y": 10.0,
                }
            )
        summary, curve = evaluate_tracking(
            pd.DataFrame(tracks), pd.DataFrame(truth), TrackingEvalConfig()
        )
        self.assertEqual(summary["MOTA"], 100.0)
        self.assertEqual(summary["MOTP"], 100.0)
        self.assertEqual(summary["MT"], 100.0)
        self.assertEqual(summary["ML"], 0.0)
        self.assertAlmostEqual(summary["AMOTA"], 100.0)
        self.assertAlmostEqual(summary["AMOTP"], 100.0)
        self.assertAlmostEqual(summary["sAMOTA"], 100.0)
        self.assertEqual(summary["n_gt_boxes"], 200)
        self.assertEqual(len(curve), 40)

    def test_identity_switch_is_counted(self):
        tracks = []
        truth = []
        for frame_id in range(200):
            common = {
                "sequence_id": "s1",
                "frame_id": frame_id,
                "x": frame_id * 0.05,
                "y": 0.0,
                "z": 0.0,
                "length": 4.0,
                "width": 2.0,
                "height": 2.0,
                "yaw": 0.0,
            }
            tracks.append(
                {
                    **common,
                    "track_id": 1 if frame_id < 100 else 2,
                    "class_name": "vehicle",
                    "confidence": 0.9,
                }
            )
            truth.append({**common, "object_id": "car-1", "class_name": "truck"})
        summary, _ = evaluate_tracking(
            pd.DataFrame(tracks), pd.DataFrame(truth), TrackingEvalConfig()
        )
        self.assertEqual(summary["IDS"], 1)
        self.assertEqual(summary["FRAG"], 1)
        self.assertAlmostEqual(summary["MOTA"], 99.5)

    def test_iou_gate_is_applied_before_hungarian_assignment(self):
        # An invalid edge can otherwise make the globally cheapest assignment
        # hide two valid matches. AB3DMOT gates that edge before Hungarian.
        ious = np.array([[0.627, 0.407], [0.449, 0.237]])
        matches = _match_iou_matrix(ious, min_iou=0.25)
        self.assertEqual([(gt, pred) for gt, pred, _ in matches], [(0, 1), (1, 0)])


if __name__ == "__main__":
    unittest.main()
