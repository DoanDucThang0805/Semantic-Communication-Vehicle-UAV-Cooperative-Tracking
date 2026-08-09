"""Kiểm tra tầng đọc dữ liệu ``thangcode.dataset``.

Dùng file PCD/YAML tổng hợp tạo tại chỗ, không phụ thuộc dataset thật đã tải,
để test chạy được trên máy chưa có dữ liệu.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thangcode.dataset import (  # noqa: E402
    decode_rgb_float,
    matching_yaml_path,
    object_centers,
    parse_objects,
    points_inside_box,
    read_pcd,
)


class PcdReadingTests(unittest.TestCase):
    """Đọc PCD phải theo đúng header, không hard-code schema."""

    def test_decode_pcl_packed_rgb(self):
        """RGB của PCL nằm trong bit pattern của float32, không phải giá trị số."""
        packed = np.array([(13 << 16) | (51 << 8) | 128], dtype="<u4")
        encoded = packed.view("<f4")
        np.testing.assert_array_equal(
            decode_rgb_float(encoded), np.array([[13, 51, 128]], dtype=np.uint8)
        )

    def test_read_binary_pcd_with_dynamic_fields(self):
        dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<f4")])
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
        np.testing.assert_allclose(cloud.as_xyz(), [[1.0, -1.0, 0.5], [2.0, -2.0, 1.5]])


class LayoutTests(unittest.TestCase):
    """Quy tắc ghép PCD với YAML theo timestamp."""

    def test_pcd_yaml_pairing_uses_identical_timestamp(self):
        pcd = Path("sequence/1/ouster/1752740121.4.pcd")
        self.assertEqual(
            matching_yaml_path(pcd),
            Path("sequence/1/yaml/ouster/1752740121.4.yaml"),
        )


class AnnotationTests(unittest.TestCase):
    """Phân tích trường ``vehicles`` và hình học bounding box."""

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
        # Tâm thật = location + center offset.
        np.testing.assert_allclose(objects[0].center, [1.5, 2.0, 0.0])

        points = np.array([[1.5, 2.0, 0.0], [1.5, 3.9, 0.0], [3.0, 2.0, 0.0]])
        self.assertEqual(points_inside_box(points, objects[0]), 2)

    def test_malformed_annotation_is_skipped_not_fatal(self):
        content = {
            "vehicles": {
                "bad": {"location": [1.0, 2.0]},  # thiếu extent/angle, sai shape
                "good": {
                    "location": [0.0, 0.0, 0.0],
                    "extent": [4.0, 2.0, 2.0],
                    "angle": [0.0, 0.0, 0.0],
                    "obj_type": "Car",
                },
            }
        }
        objects = parse_objects(content)
        self.assertEqual([obj.object_id for obj in objects], ["good"])

    def test_object_centers_handles_empty_list(self):
        """Trả về mảng đúng shape để nơi gọi không phải xử lý riêng."""
        self.assertEqual(object_centers([]).shape, (0, 3))



class GroundTruthMergeTests(unittest.TestCase):
    """Gộp nhãn 2 agent phải dùng hình học, không tin ID chéo agent."""

    @staticmethod
    def _object(object_id: str, x: float, y: float):
        from thangcode.dataset import AnnotatedObject

        return AnnotatedObject(
            object_id=object_id,
            class_name="Car",
            center=np.array([x, y, 0.0]),
            dimensions=np.array([4.0, 2.0, 2.0]),
            yaw_rad=0.0,
            speed_mps=None,
        )

    def test_duplicate_object_is_not_counted_twice_despite_different_ids(self):
        """Đây là lỗi mà bản sửa nhắm tới: ID khác nhau nhưng cùng vật thể."""
        from thangcode.dataset import merge_ground_truth

        ego = [self._object("7", 10.0, 0.0)]
        uav = [self._object("999", 10.4, 0.0)]  # cùng chỗ, ID hoàn toàn khác
        truth = merge_ground_truth(ego, uav, np.array([[10.4, 0.0, 0.0]]))

        self.assertEqual(len(truth), 1)
        self.assertEqual(truth[0].source, "ego")

    def test_uav_only_object_is_kept(self):
        from thangcode.dataset import merge_ground_truth

        ego = [self._object("7", 10.0, 0.0)]
        uav = [self._object("7", 80.0, 40.0)]  # trùng ID nhưng khác hẳn vị trí
        truth = merge_ground_truth(ego, uav, np.array([[80.0, 40.0, 0.0]]))

        self.assertEqual(len(truth), 2)
        self.assertEqual(sorted(o.source for o in truth), ["ego", "uav_only"])

    def test_truth_ids_are_numeric_and_stable_across_frames(self):
        """motmetrics cần ID số; ID phải giữ nguyên qua các frame để đo ID switch."""
        from thangcode.dataset import merge_ground_truth

        first = merge_ground_truth([self._object("38", 5.0, 1.0)], [], np.zeros((0, 3)))
        second = merge_ground_truth([self._object("38", 5.2, 1.1)], [], np.zeros((0, 3)))

        self.assertIsInstance(first[0].truth_id, int)
        self.assertEqual(first[0].truth_id, second[0].truth_id)

    def test_uav_ids_do_not_collide_with_ego_ids(self):
        from thangcode.dataset import merge_ground_truth

        truth = merge_ground_truth(
            [self._object("5", 0.0, 0.0)],
            [self._object("5", 90.0, 0.0)],
            np.array([[90.0, 0.0, 0.0]]),
        )
        self.assertEqual(len({obj.truth_id for obj in truth}), 2)

    def test_nearest_truth_looks_up_by_geometry(self):
        from thangcode.dataset import merge_ground_truth, nearest_truth

        truth = merge_ground_truth(
            [self._object("1", 0.0, 0.0), self._object("2", 30.0, 0.0)],
            [], np.zeros((0, 3)),
        )
        found = nearest_truth(truth, np.array([30.5, 0.2]))
        self.assertIsNotNone(found)
        self.assertAlmostEqual(found.x, 30.0)
        self.assertIsNone(nearest_truth(truth, np.array([500.0, 500.0])))

if __name__ == "__main__":
    unittest.main()
