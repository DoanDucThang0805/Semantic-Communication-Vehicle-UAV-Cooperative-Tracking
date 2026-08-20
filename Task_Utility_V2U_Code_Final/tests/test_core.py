import io
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import zstandard as zstd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from rba_v2u.codec import CodecConfig, FloatObjectCodec, ObjectSemanticCodec
from rba_v2u.experiment import (
    _evaluation_ground_truth,
    _match_metrics,
    replay_policy,
    validate_preassigned_sequence_splits,
)
from rba_v2u.geometry import pose_to_pose, transform_center_yaw
from rba_v2u.resource_plan import ArchiveEntry, pair_archives, select_protocol
from rba_v2u.schema import POLICY_FEATURE_COLUMNS, assert_no_policy_leakage
from rba_v2u.tracker import CVTracker
from rba_v2u.v2u4real import safe_extract_archive
from convert_opencood_npy import (
    add_causal_detector_velocities,
    join_export_index,
    load_predictions,
    match_offline_ids,
)
from run_task_utility_experiments import audit_locked_inputs, file_sha256


class CoreTests(unittest.TestCase):
    def test_locked_input_integrity_accepts_exact_files_and_rejects_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            observations_path = root / "observations.parquet"
            ground_truth_path = root / "ground_truth.parquet"
            observations = pd.DataFrame(
                {
                    "split": ["train", "test"],
                    "agent_id": [1, 2],
                }
            )
            ground_truth = pd.DataFrame({"split": ["train", "test"]})
            observations.to_parquet(observations_path, index=False)
            ground_truth.to_parquet(ground_truth_path, index=False)
            expected = {
                "input_integrity": {
                    "observations_sha256": file_sha256(observations_path),
                    "ground_truth_sha256": file_sha256(ground_truth_path),
                    "observations_rows": 2,
                    "ground_truth_rows": 2,
                    "test_observations_rows": 1,
                    "observations_by_agent": {1: 1, 2: 1},
                }
            }
            report = audit_locked_inputs(
                observations_path,
                ground_truth_path,
                observations,
                ground_truth,
                expected,
            )
            self.assertEqual(report["locked_input_check"], "pass")
            expected["input_integrity"]["observations_rows"] = 3
            with self.assertRaises(ValueError):
                audit_locked_inputs(
                    observations_path,
                    ground_truth_path,
                    observations,
                    ground_truth,
                    expected,
                )

    def test_detector_velocity_is_causal(self):
        base = pd.DataFrame([
            {"sequence_id": "s", "agent_id": 1, "sender_track_id": 1,
             "frame_id": 0, "x": 0.0, "y": 0.0},
            {"sequence_id": "s", "agent_id": 1, "sender_track_id": 1,
             "frame_id": 1, "x": 1.0, "y": 0.5},
        ])
        first = add_causal_detector_velocities(base, frame_dt=0.1)
        extended = pd.concat([
            base,
            pd.DataFrame([{"sequence_id": "s", "agent_id": 1,
                           "sender_track_id": 1, "frame_id": 2,
                           "x": 100.0, "y": -100.0}]),
        ], ignore_index=True)
        second = add_causal_detector_velocities(extended, frame_dt=0.1)
        np.testing.assert_allclose(first[["vx", "vy"]], second.loc[:1, ["vx", "vy"]])
        self.assertEqual(first.loc[0, "vx"], 0.0)
        self.assertAlmostEqual(first.loc[1, "vx"], 10.0)

    def test_task_run_requires_locked_preassigned_splits(self):
        observations = pd.DataFrame([
            {"sequence_id": "train-s", "split": "train"},
            {"sequence_id": "val-s", "split": "val"},
            {"sequence_id": "test-s", "split": "test"},
        ])
        truth = observations.copy()
        _, _, protocol = validate_preassigned_sequence_splits(
            observations, truth, {"train": 1, "val": 1, "test": 1}
        )
        self.assertEqual(protocol, "locked_preassigned_sequence_split")
        with self.assertRaises(ValueError):
            validate_preassigned_sequence_splits(
                observations[observations.split != "test"], truth,
                {"train": 1, "val": 1, "test": 1},
            )

    @staticmethod
    def _tracker_row(x: float, y: float) -> dict:
        return {
            "x": x,
            "y": y,
            "z": 0.0,
            "vx": 0.0,
            "vy": 0.0,
            "sigma_pos": 0.5,
            "sigma_vel": 0.5,
            "class_name": "vehicle",
            "length": 4.0,
            "width": 1.8,
            "height": 1.5,
            "yaw": 0.0,
            "confidence": 0.9,
        }

    def test_tracker_retires_tracks_on_empty_detector_frames(self):
        tracker = CVTracker(dt=0.1, max_missed_frames=2)
        tracker.update_batch([self._tracker_row(0.0, 0.0)], external=False)
        for _ in range(3):
            tracker.predict()
            tracker.update_batch([], external=False)
        self.assertEqual(tracker.tracks, [])

    def test_distance_gate_precedes_hungarian_assignment(self):
        # Raw Hungarian selects the zero-length diagonal plus an invalid
        # 5.66-m edge.  Gating first preserves the two valid 4-m edges.
        tracker = CVTracker(dt=0.1, association_threshold_m=5.0)
        tracker.update_batch(
            [self._tracker_row(4.0, 0.0), self._tracker_row(0.0, 0.0)],
            external=False,
        )
        tracker.update_batch(
            [self._tracker_row(0.0, 4.0), self._tracker_row(0.0, 0.0)],
            external=False,
        )
        self.assertEqual(len(tracker.tracks), 2)

        tracks = [{"x": 4.0, "y": 0.0}, {"x": 0.0, "y": 0.0}]
        truth = pd.DataFrame(
            [{"x": 0.0, "y": 4.0}, {"x": 0.0, "y": 0.0}]
        )
        _, matched, fp, fn = _match_metrics(tracks, truth, threshold=5.0)
        self.assertEqual((matched, fp, fn), (2, 0, 0))

        states = [{"x": 4.0, "y": 0.0}, {"x": 0.0, "y": 0.0}]
        ids = match_offline_ids(
            states,
            pd.DataFrame(
                [
                    {"object_id": "north", "x": 0.0, "y": 4.0},
                    {"object_id": "origin", "x": 0.0, "y": 0.0},
                ]
            ),
            threshold=5.0,
        )
        self.assertEqual(ids, ["origin", "north"])

    def test_vehicle_utility_gt_uses_locked_class_and_range(self):
        ground_truth = pd.DataFrame(
            [
                {"class_name": "car", "x": 0.0, "y": 0.0},
                {"class_name": "truck", "x": 10.0, "y": 0.0},
                {"class_name": "cyclist", "x": 1.0, "y": 0.0},
                {"class_name": "car", "x": 101.0, "y": 0.0},
            ]
        )
        cfg = {
            "tracking_evaluation": {
                "gt_classes": ["car", "truck"],
                "evaluation_range_xy": [-15.0, -80.0, 100.0, 80.0],
            }
        }
        selected = _evaluation_ground_truth(ground_truth, cfg)
        self.assertEqual(selected["class_name"].tolist(), ["car", "truck"])

    def test_all_late_learned_batch_matches_per_candidate_path(self):
        class ConstantModel:
            def predict(self, rows):
                return np.ones(len(rows), dtype=float)

        cfg = {
            "seed": 7,
            "dataset": {"frame_dt": 0.1},
            "channel": {"message_deadline_ms": 120},
            "tracker": {
                "process_accel_std": 1.2,
                "initial_position_std": 4.0,
                "initial_velocity_std": 3.0,
                "association_center_threshold_m": 5.0,
                "max_missed_frames": 8,
            },
        }
        common = {
            "split": "test",
            "sequence_id": "s1",
            "frame_id": 0,
            "timestamp": "0.0",
            "class_name": "car",
            "z": 0.0,
            "length": 4.0,
            "width": 1.8,
            "height": 1.5,
            "yaw": 0.0,
            "vx": 0.0,
            "vy": 0.0,
            "confidence": 0.9,
            "sigma_pos": 1.0,
            "sigma_vel": 1.0,
            "snr_db": 10.0,
            "p_loss": 1.0,
            "delay_ms": 300.0,
            "agent_distance_m": 20.0,
            "delivery_u": 0.5,
        }
        observations = pd.DataFrame(
            [
                {
                    **common,
                    "agent_id": 1,
                    "sender_track_id": 1,
                    "source_object_id": "ego",
                    "x": 0.0,
                    "y": 0.0,
                },
                {
                    **common,
                    "agent_id": 2,
                    "sender_track_id": 2,
                    "source_object_id": "helper-a",
                    "x": 0.2,
                    "y": 0.0,
                },
                {
                    **common,
                    "agent_id": 2,
                    "sender_track_id": 3,
                    "source_object_id": "helper-b",
                    "x": 0.4,
                    "y": 0.0,
                },
            ]
        )
        ground_truth = pd.DataFrame(
            [{"sequence_id": "s1", "frame_id": 0, "object_id": "gt", "x": 0.0, "y": 0.0}]
        )
        codec = ObjectSemanticCodec(CodecConfig(128, 40, 20, 16, 12, 12, 12, 8, 8, 3, 24, 32))
        batched = replay_policy(
            "learned", observations, ground_truth, cfg, codec, ConstantModel(), 0.5
        )
        per_candidate_cfg = {
            **cfg,
            "channel": {"message_deadline_ms": 1000},
        }
        per_candidate = replay_policy(
            "learned",
            observations,
            ground_truth,
            per_candidate_cfg,
            codec,
            ConstantModel(),
            0.5,
        )
        self.assertEqual(batched, per_candidate)

    def test_no_policy_leakage(self):
        assert_no_policy_leakage(POLICY_FEATURE_COLUMNS)
        with self.assertRaises(ValueError):
            assert_no_policy_leakage(POLICY_FEATURE_COLUMNS + ["source_object_id"])

    def test_pose_convention(self):
        transform = pose_to_pose([10, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0])
        center, yaw = transform_center_yaw(np.array([1, 2, 0]), 0.0, transform)
        np.testing.assert_allclose(center[:2], [11, 2], atol=1e-6)
        self.assertAlmostEqual(yaw, 0.0)

    def test_codec_roundtrip_and_no_gt_id(self):
        cfg = CodecConfig(128, 40, 20, 16, 12, 12, 12, 8, 8, 3, 24, 32)
        codec = ObjectSemanticCodec(cfg)
        message = dict(sender_track_id=9, class_name="car", x=2.0, y=-1.0, z=0.5,
                       length=4.2, width=1.8, height=1.6, yaw=0.2, vx=3.0, vy=0.0,
                       confidence=0.9, sigma_pos=1.0, sigma_vel=0.8,
                       source_object_id="MUST_NOT_BE_ENCODED")
        payload = codec.encode(message)
        decoded = codec.decode(payload)
        self.assertEqual(len(payload) * 8, codec.payload_bits)
        self.assertNotIn("source_object_id", decoded)
        self.assertAlmostEqual(decoded["x"], message["x"], delta=0.01)

        float_codec = FloatObjectCodec()
        float_payload = float_codec.encode(message)
        float_decoded = float_codec.decode(float_payload)
        self.assertEqual(len(float_payload) * 8, 448)
        self.assertNotIn("source_object_id", float_decoded)
        self.assertEqual(float_decoded["sender_track_id"], message["sender_track_id"])
        self.assertEqual(float_decoded["class_name"], message["class_name"])
        self.assertAlmostEqual(float_decoded["x"], message["x"], places=5)

    def test_resource_plan_keeps_complete_sequence_pairs(self):
        entries = []
        for split, count in (("val", 6), ("test", 8)):
            for index in range(count):
                for agent in (1, 2):
                    entries.append(
                        ArchiveEntry(
                            split,
                            f"scene-{index:02d}",
                            agent,
                            f"{split}/scene-{index:02d}__agent-{agent}.tar.zst",
                            100 + agent,
                        )
                    )
        inventory = pair_archives(entries)
        selected_a = select_protocol(inventory, "pilot", seed=7)
        selected_b = select_protocol(inventory, "pilot", seed=7)
        pd.testing.assert_frame_equal(selected_a, selected_b)
        self.assertEqual(len(selected_a), 14)
        self.assertTrue(
            selected_a.archive_agent_1.str.contains("agent-1").all()
        )
        self.assertTrue(
            selected_a.archive_agent_2.str.contains("agent-2").all()
        )
        self.assertFalse(
            (
                (selected_a.official_split == "test")
                & (selected_a.role != "test")
            ).any()
        )

    def test_safe_ouster_only_stream_extraction(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive_dir = root / "val"
            archive_dir.mkdir()
            tar_path = root / "source.tar"
            members = {
                "wrapper/1/yaml/ouster/0001.yaml": b"lidar_pose: [0,0,0,0,0,0]\n",
                "wrapper/1/ouster/0001.pcd": b"VERSION .7\n",
                "wrapper/1/camera0/0001.jpg": b"not-an-image",
            }
            with tarfile.open(tar_path, "w") as tar:
                for name, content in members.items():
                    info = tarfile.TarInfo(name)
                    info.size = len(content)
                    tar.addfile(info, io.BytesIO(content))
            archive = archive_dir / "scene-a__agent-1.tar.zst"
            compressor = zstd.ZstdCompressor()
            with tar_path.open("rb") as source, archive.open("wb") as target:
                compressor.copy_stream(source, target)
            report = safe_extract_archive(
                archive, root / "dataset", ouster_only=True
            )
            target = root / "dataset" / "val" / "scene-a" / "1"
            self.assertTrue((target / "yaml/ouster/0001.yaml").exists())
            self.assertTrue((target / "ouster/0001.pcd").exists())
            self.assertFalse((target / "camera0/0001.jpg").exists())
            self.assertEqual(report["extracted_files"], 2)

    def test_six_digit_detection_cache_and_keyed_join(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            boxes = np.zeros((1, 8, 3), dtype=np.float32)
            scores = np.array([0.75], dtype=np.float32)
            np.save(root / "000012_pred.npy", boxes)
            np.save(root / "000012_score.npy", scores)
            loaded_boxes, loaded_scores = load_predictions(root, 12)
            np.testing.assert_array_equal(loaded_boxes, boxes)
            np.testing.assert_array_equal(loaded_scores, scores)
            export = root / "export.csv"
            pd.DataFrame(
                {
                    "sequence_id": ["s1"],
                    "timestamp": ["0.100"],
                    "global_index": [12],
                    "coordinate_frame": ["agent1_ego"],
                }
            ).to_csv(export, index=False)
            frame_index = pd.DataFrame(
                {
                    "sequence_id": ["s1"],
                    "timestamp": ["0.100"],
                    "global_index": [99],
                }
            )
            joined = join_export_index(frame_index, export)
            self.assertEqual(int(joined.loc[0, "prediction_index"]), 12)
            self.assertEqual(
                joined.loc[0, "prediction_coordinate_frame"], "agent1_ego"
            )


if __name__ == "__main__":
    unittest.main()
