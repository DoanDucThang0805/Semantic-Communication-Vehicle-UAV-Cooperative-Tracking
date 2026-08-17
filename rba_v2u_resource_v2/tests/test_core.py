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

from rba_v2u.codec import CodecConfig, ObjectSemanticCodec
from rba_v2u.geometry import pose_to_pose, transform_center_yaw
from rba_v2u.resource_plan import ArchiveEntry, pair_archives, select_protocol
from rba_v2u.schema import POLICY_FEATURE_COLUMNS, assert_no_policy_leakage
from rba_v2u.v2u4real import safe_extract_archive
from convert_opencood_npy import join_export_index, load_predictions


class CoreTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
