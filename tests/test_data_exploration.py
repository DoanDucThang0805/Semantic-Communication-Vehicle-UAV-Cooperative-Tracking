"""Tests for the lightweight PCD/YAML exploration helpers."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/thangcode/data_exploration"))

from explore_pcd_yaml import (  # noqa: E402
    matching_yaml_path,
    parse_objects,
    points_inside_box,
)
from thangcode.utils.pcd_io import decode_rgb_float, read_pcd  # noqa: E402


class DataExplorationTests(unittest.TestCase):
    """Verify PCD parsing, packed RGB and YAML box interpretation."""

    def test_decode_pcl_packed_rgb(self):
        packed = np.array([(13 << 16) | (51 << 8) | 128], dtype="<u4")
        encoded = packed.view("<f4")
        np.testing.assert_array_equal(
            decode_rgb_float(encoded), np.array([[13, 51, 128]], dtype=np.uint8)
        )

    def test_read_binary_pcd_with_dynamic_fields(self):
        dtype = np.dtype(
            [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<f4")]
        )
        values = np.zeros(2, dtype=dtype)
        values["x"] = [1.0, 2.0]
        values["y"] = [-1.0, -2.0]
        values["z"] = [0.5, 1.5]
        header = (
            b"VERSION .7\nFIELDS x y z rgb\nSIZE 4 4 4 4\n"
            b"TYPE F F F F\nCOUNT 1 1 1 1\nWIDTH 2\nHEIGHT 1\n"
            b"VIEWPOINT 0 0 0 1 0 0 0\nPOINTS 2\nDATA binary\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.pcd"
            path.write_bytes(header + values.tobytes())
            cloud = read_pcd(path)
        self.assertEqual(cloud.fields, ["x", "y", "z", "rgb"])
        self.assertEqual(cloud.n_points, 2)
        np.testing.assert_allclose(
            cloud.as_xyz(), [[1.0, -1.0, 0.5], [2.0, -2.0, 1.5]]
        )

    def test_pcd_yaml_pairing_uses_identical_timestamp(self):
        pcd = Path("sequence/1/ouster/1752740121.4.pcd")
        self.assertEqual(
            matching_yaml_path(pcd),
            Path("sequence/1/yaml/ouster/1752740121.4.yaml"),
        )

    def test_parse_and_count_points_inside_oriented_box(self):
        content = {
            "vehicles": {
                "car-1": {
                    "location": [1.0, 2.0, 0.0],
                    "center": [0.5, 0.0, 0.0],
                    "extent": [4.0, 2.0, 2.0],
                    "angle": [0.0, 90.0, 0.0],
                    "obj_type": "Car",
                    "speed": 3.0,
                }
            }
        }
        objects = parse_objects(content)
        self.assertEqual(len(objects), 1)
        np.testing.assert_allclose(objects[0].center, [1.5, 2.0, 0.0])
        points = np.array(
            [
                [1.5, 2.0, 0.0],
                [1.5, 3.9, 0.0],
                [3.0, 2.0, 0.0],
            ]
        )
        self.assertEqual(points_inside_box(points, objects[0]), 2)


if __name__ == "__main__":
    unittest.main()
