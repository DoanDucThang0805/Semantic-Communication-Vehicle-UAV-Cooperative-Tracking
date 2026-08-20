import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rba_v2u.task_utility import (
    TASK_UTILITY_FEATURE_COLUMNS,
    TaskUtilityWeights,
    TokenBucket,
    frame_tracking_components,
    gaussian_kld_ecd,
    utility_from_gain_components,
)
from rba_v2u.codec import CodecConfig, ObjectSemanticCodec
from rba_v2u.task_experiment import (
    build_task_candidates,
    counterfactual_event_tables,
)
from rba_v2u.tracker import CVTracker


class TaskUtilityTests(unittest.TestCase):
    @staticmethod
    def _codec():
        return ObjectSemanticCodec(
            CodecConfig(128, 40, 20, 16, 12, 12, 12, 8, 8, 3, 24, 32)
        )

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

    def test_nis_matches_full_matrix_definition(self):
        tracker = CVTracker(dt=0.1)
        initial = {
            "x": 0.0, "y": 0.0, "vx": 1.0, "vy": -0.5,
            "sigma_pos": 0.7, "sigma_vel": 0.9,
            "class_name": "vehicle", "z": 0.0, "length": 4.0,
            "width": 2.0, "height": 1.5, "yaw": 0.0, "confidence": 0.9,
            "snr_db": 10.0, "p_loss": 0.0, "delay_ms": 20.0,
            "agent_distance_m": 30.0,
        }
        tracker.update_one(initial, external=False, allow_spawn=True)
        tracker.predict()
        candidate = {**initial, "x": 0.8, "y": -0.2, "vx": 1.7, "vy": 0.3}
        track = tracker.tracks[0]
        measurement, measurement_cov = tracker._measurement(candidate)
        innovation = measurement - track.x
        expected = float(
            innovation.T @ np.linalg.solve(track.P + measurement_cov, innovation)
        )
        features = tracker.feature_for(candidate, 208 / 1200.0)
        self.assertAlmostEqual(features["nis"], expected)
        self.assertAlmostEqual(features["innovation_norm"], np.linalg.norm(innovation))

    def test_counterfactual_uses_codec_and_external_reference_history(self):
        class CountingCodec(ObjectSemanticCodec):
            def __init__(self, cfg):
                super().__init__(cfg)
                self.encode_calls = 0
                self.decode_calls = 0

            def encode(self, message):
                self.encode_calls += 1
                return super().encode(message)

            def decode(self, payload):
                self.decode_calls += 1
                return super().decode(payload)

        codec = CountingCodec(self._codec().cfg)
        common = {
            "split": "train", "sequence_id": "s", "timestamp": "0.0",
            "class_name": "vehicle", "z": 0.8, "length": 4.2, "width": 1.8,
            "height": 1.6, "yaw": 0.0, "vx": 1.0, "vy": 0.0,
            "sigma_pos": 0.7, "sigma_vel": 0.8, "confidence": 0.9,
            "agent_distance_m": 30.0, "snr_db": 10.0, "p_loss": 0.0,
            "delay_ms": 20.0, "delivery_u": 0.9,
        }
        observations = []
        truth = []
        for frame_id in (0, 1):
            x = float(frame_id) * 0.1
            truth.append({
                "split": "train", "sequence_id": "s", "frame_id": frame_id,
                "timestamp": str(frame_id), "object_id": "g", "class_name": "car",
                "x": x, "y": 0.0, "z": 0.8, "length": 4.2, "width": 1.8,
                "height": 1.6, "yaw": 0.0, "vx": 1.0, "vy": 0.0,
            })
            observations.extend([
                {**common, "frame_id": frame_id, "timestamp": str(frame_id),
                 "agent_id": 1, "source_object_id": "g", "sender_track_id": 1,
                 "x": x + 0.2, "y": 0.0},
                {**common, "frame_id": frame_id, "timestamp": str(frame_id),
                 "agent_id": 2, "source_object_id": "g", "sender_track_id": 2,
                 "x": x, "y": 0.0},
            ])
        cfg = {
            "dataset": {"frame_dt": 0.1, "evaluation_range_xy": [-15, -80, 100, 80]},
            "tracker": {
                "process_accel_std": 1.2, "initial_position_std": 4.0,
                "initial_velocity_std": 3.0, "association_center_threshold_m": 5.0,
                "max_missed_frames": 8,
            },
            "tracking_evaluation": {
                "gt_classes": ["car", "truck"],
                "prediction_classes": ["vehicle", "car", "truck"],
                "min_iou": 0.25, "evaluation_range_xy": [-15, -80, 100, 80],
            },
        }
        candidates = build_task_candidates(
            pd.DataFrame(observations), pd.DataFrame(truth), cfg, codec
        )
        self.assertEqual(codec.encode_calls, 2)
        self.assertEqual(codec.decode_calls, 2)
        self.assertGreaterEqual(candidates.iloc[0]["time_since_external"], 10_000)
        self.assertLess(candidates.iloc[1]["time_since_external"], 10_000)
        self.assertIn("message_bits_ratio", TASK_UTILITY_FEATURE_COLUMNS)
        self.assertIn("source_object_id", candidates.columns)
        self.assertIn("candidate_is_occlusion_exit", candidates.columns)

    def test_counterfactual_events_are_independent_and_report_zero_coverage(self):
        candidates = pd.DataFrame(
            [
                {
                    "sequence_id": "s",
                    "frame_id": 1,
                    "frame_candidate_index": 0,
                    "utility_task": 1.0,
                    "gain_fn": 1.0,
                    "gain_fp": 0.0,
                    "gain_ids": 1.0,
                    "gain_localization": 0.2,
                    "candidate_recovers_gt": 1,
                    "candidate_is_occlusion_exit": 1,
                },
                {
                    "sequence_id": "s",
                    "frame_id": 2,
                    "frame_candidate_index": 0,
                    "utility_task": 0.0,
                    "gain_fn": 0.0,
                    "gain_fp": 0.0,
                    "gain_ids": 0.0,
                    "gain_localization": 0.0,
                    "candidate_recovers_gt": 0,
                    "candidate_is_occlusion_exit": 0,
                },
            ]
        )
        examples, coverage = counterfactual_event_tables(candidates)
        categories = set(examples["event_category"])
        self.assertIn("track_recovery", categories)
        self.assertIn("occlusion_exit", categories)
        self.assertIn("identity_risk_correction", categories)
        self.assertIn("localization_correction", categories)
        self.assertIn("redundant_update", categories)
        harmful = coverage[coverage.event_category == "harmful_update"].iloc[0]
        self.assertEqual(int(harmful.n_eligible_candidates), 0)
        self.assertFalse(bool(harmful.has_representative_example))


if __name__ == "__main__":
    unittest.main()
