import io
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import yaml
try:
    import zstandard as zstd
except ImportError:
    zstd = None
import subprocess

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from run_task_utility_fixture import build_tables
from rba_v2u.advanced_diagnostics import (
    replay_sequential_set_oracle,
    replay_temporal_oracle,
)
from rba_v2u.codec import CodecConfig, ObjectSemanticCodec
from rba_v2u.task_experiment import apply_external_updates, make_tracker
from rba_v2u.task_utility import TaskUtilityWeights
from rba_v2u.v2u4real import safe_extract_archive


class RealHFV13Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = yaml.safe_load(
            (ROOT / "configs/task_utility_realhf_v1_3.yaml").read_text(encoding="utf-8")
        )
        cls.codec = ObjectSemanticCodec(CodecConfig(**cls.cfg["codec"]))
        cls.weights = TaskUtilityWeights(fn=1.0, fp=1.0, ids=0.0, localization=1.0)

    @staticmethod
    def _row(x, y, sender_id=1):
        return {
            "sender_track_id": sender_id,
            "class_name": "vehicle",
            "x": float(x), "y": float(y), "z": 0.8,
            "length": 4.2, "width": 1.8, "height": 1.6, "yaw": 0.0,
            "vx": 0.0, "vy": 0.0, "confidence": 0.9,
            "sigma_pos": 0.7, "sigma_vel": 0.8,
            "snr_db": 10.0, "p_loss": 0.0, "delay_ms": 20.0,
            "agent_distance_m": 30.0, "delivery_u": 0.9,
        }

    def test_hf_remote_archive_path_normalizes_to_official_tree(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tar_path = root / "source.tar"
            members = {
                "wrapper/1/yaml/ouster/000001.yaml": b"lidar_pose: [0,0,0,0,0,0]\nvehicles: {}\n",
                "wrapper/1/ouster/000001.pcd": b"VERSION .7\n",
                "wrapper/1/camera/left/000001.jpg": b"x",
            }
            with tarfile.open(tar_path, "w") as tar:
                for name, content in members.items():
                    info = tarfile.TarInfo(name)
                    info.size = len(content)
                    tar.addfile(info, io.BytesIO(content))
            local_archive = root / "hf_cache_blob.tar.zst"
            if zstd is not None:
                with tar_path.open("rb") as src, local_archive.open("wb") as dst:
                    zstd.ZstdCompressor().copy_stream(src, dst)
            else:
                with local_archive.open("wb") as dst:
                    subprocess.run(["zstd", "-q", "-c", str(tar_path)], stdout=dst, check=True)
            report = safe_extract_archive(
                local_archive,
                root / "dataset",
                ouster_only=True,
                remote_path="train/scene-x__agent-1.tar.zst",
            )
            target = root / "dataset/train/scene-x/1"
            self.assertTrue((target / "yaml/ouster/000001.yaml").exists())
            self.assertTrue((target / "ouster/000001.pcd").exists())
            self.assertFalse((target / "camera/left/000001.jpg").exists())
            self.assertEqual(report["extracted_files"], 2)

    def test_real_hf_protocol_excludes_official_val_and_test_in_development(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = []
            for split, count in (("train", 8), ("val", 4), ("test", 4)):
                for i in range(count):
                    rows.append({
                        "official_split": split,
                        "sequence_id": f"{split}-s{i:02d}",
                        "archive_agent_1": f"{split}/{split}-s{i:02d}__agent-1.tar.zst",
                        "archive_agent_2": f"{split}/{split}-s{i:02d}__agent-2.tar.zst",
                        "agent_1_bytes": 100,
                        "agent_2_bytes": 80,
                        "compressed_bytes": 180,
                        "hf_revision": "abc123",
                    })
            inventory = root / "HF_sequence_pairs.csv"
            pd.DataFrame(rows).to_csv(inventory, index=False)
            out = root / "plan"
            subprocess.run(
                [
                    sys.executable, str(ROOT / "tools/plan_real_hf_protocol.py"),
                    "--inventory", str(inventory),
                    "--stage", "development",
                    "--train-count", "8",
                    "--output", str(out),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            manifest = pd.read_csv(out / "protocol_manifest.csv")
            self.assertEqual(set(manifest.official_split), {"train"})
            self.assertEqual(set(manifest.role), {"train", "val"})
            self.assertNotIn("test", set(manifest.role))

    def test_batch_external_association_is_not_sequential_double_update(self):
        tracker = make_tracker(self.cfg)
        tracker.update_batch([self._row(0.0, 0.0, 1)], external=False)
        self.assertEqual(len(tracker.tracks), 1)
        apply_external_updates(
            tracker,
            [self._row(0.1, 0.0, 10), self._row(0.2, 0.0, 11)],
            self.cfg,
        )
        # Hungarian gives at most one remote observation to the existing track;
        # the other observation is handled as an unmatched observation instead
        # of silently updating the same track twice in list order.
        self.assertEqual(len(tracker.tracks), 2)

    def test_d3_d4_diagnostics_keep_208_bits_and_are_gt_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            obs_path, gt_path = build_tables(root)
            obs = pd.read_csv(obs_path)
            gt = pd.read_csv(gt_path)
            obs = obs[obs.split == "val"].copy()
            gt = gt[gt.split == "val"].copy()

            d3, _, _ = replay_sequential_set_oracle(
                obs, gt, self.cfg, self.codec, 140.0, self.weights, positive_only=True
            )
            d4, _, _ = replay_temporal_oracle(
                obs, gt, self.cfg, self.codec, 140.0, self.weights,
                horizon_frames=3, gamma=0.9, positive_only=True,
            )
            for result in (d3, d4):
                self.assertTrue(result["diagnostic_only"])
                self.assertTrue(result["uses_ground_truth_online"])
                self.assertEqual(result["packet_bits"], 208)
                self.assertGreater(result["n_frames"], 0)


if __name__ == "__main__":
    unittest.main()
