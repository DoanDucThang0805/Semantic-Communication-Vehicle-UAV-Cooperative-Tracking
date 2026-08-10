"""Kiểm tra bộ voxel hoá thay thế ``spconv`` trong ``thangcode.detector``.

Đây là phần duy nhất của đường đi detector được cài lại thay vì dùng code
chính thức, nên phải kiểm tra kỹ: sai quy ước toạ độ thì mạng vẫn chạy nhưng
cho ra hộp ở sai vị trí một cách âm thầm.

Test không cần GPU, không cần checkpoint, không cần dataset -- chỉ kiểm tra
tính chất của phép gom điểm vào lưới ô.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thangcode.detector.voxelize import PillarVoxelizer  # noqa: E402

# Cấu hình thật của checkpoint PointPillar late-fusion chính thức.
VOXEL_SIZE = [0.4, 0.4, 8.0]
COORS_RANGE = [-100.8, -80.0, -4.0, 100.8, 80.0, 4.0]


def _voxelizer(**overrides) -> PillarVoxelizer:
    params = {
        "voxel_size": VOXEL_SIZE,
        "coors_range": COORS_RANGE,
        "max_points_per_voxel": 32,
        "max_num_voxels": 70000,
    }
    params.update(overrides)
    return PillarVoxelizer(**params)


class GridGeometryTests(unittest.TestCase):
    """Lưới phải khớp đúng ``grid_size`` mà model chính thức khai báo."""

    def test_grid_size_matches_official_scatter_config(self):
        """Config checkpoint khai báo grid_size [504, 400, 1] cho scatter."""
        np.testing.assert_array_equal(_voxelizer().grid_size, [504, 400, 1])


class CoordinateConventionTests(unittest.TestCase):
    """Toạ độ ô phải theo thứ tự [z, y, x] -- quy ước của spconv."""

    def test_coordinates_are_ordered_z_y_x(self):
        """Xác nhận qua PillarVFE: coords[:,3]*voxel_x, coords[:,2]*voxel_y.

        Đặt một điểm ở góc dương của cả x lẫn y. Nếu trả về [x, y, z] thì cột
        đầu sẽ lớn; đúng quy ước [z, y, x] thì cột đầu (z) phải bằng 0.
        """
        voxelizer = _voxelizer()
        # x gần biên phải, y gần biên trên, z giữa dải.
        point = np.array([[100.0, 79.0, 0.0, 0.5]], dtype=np.float32)
        batch = voxelizer(point)

        self.assertEqual(len(batch), 1)
        z_index, y_index, x_index = batch.coordinates[0]
        self.assertEqual(z_index, 0)  # chỉ có 1 lớp theo z
        self.assertEqual(x_index, int((100.0 + 100.8) / 0.4))
        self.assertEqual(y_index, int((79.0 + 80.0) / 0.4))

    def test_recovered_centre_matches_original_point(self):
        """Dựng lại tâm ô từ toạ độ phải trùng điểm gốc trong sai số một ô.

        Đây chính là phép tính mà ``PillarVFE`` thực hiện để lấy ``f_center``.
        """
        voxelizer = _voxelizer()
        point = np.array([[12.3, -45.6, 1.0, 0.2]], dtype=np.float32)
        batch = voxelizer(point)
        _, y_index, x_index = batch.coordinates[0]

        recovered_x = x_index * 0.4 + 0.4 / 2 + COORS_RANGE[0]
        recovered_y = y_index * 0.4 + 0.4 / 2 + COORS_RANGE[1]
        self.assertLess(abs(recovered_x - 12.3), 0.4)
        self.assertLess(abs(recovered_y - (-45.6)), 0.4)


class GroupingTests(unittest.TestCase):
    """Gom điểm, đếm điểm và các giới hạn dung lượng."""

    def test_points_in_same_cell_share_one_voxel(self):
        voxelizer = _voxelizer()
        # 3 điểm cách nhau dưới 0,4 m -> cùng một ô.
        points = np.array(
            [[0.05, 0.05, 0.0, 0.1], [0.10, 0.10, 0.0, 0.2], [0.15, 0.15, 0.0, 0.3]],
            dtype=np.float32,
        )
        batch = voxelizer(points)
        self.assertEqual(len(batch), 1)
        self.assertEqual(int(batch.num_points[0]), 3)

    def test_distant_points_land_in_different_voxels(self):
        voxelizer = _voxelizer()
        points = np.array(
            [[0.0, 0.0, 0.0, 0.1], [50.0, 20.0, 0.0, 0.2]], dtype=np.float32
        )
        self.assertEqual(len(voxelizer(points)), 2)

    def test_points_outside_range_are_dropped(self):
        voxelizer = _voxelizer()
        points = np.array(
            [
                [0.0, 0.0, 0.0, 0.1],       # trong miền
                [500.0, 0.0, 0.0, 0.2],     # ngoài theo x
                [0.0, 0.0, 99.0, 0.3],      # ngoài theo z
            ],
            dtype=np.float32,
        )
        batch = voxelizer(points)
        self.assertEqual(len(batch), 1)
        self.assertEqual(int(batch.num_points[0]), 1)

    def test_points_per_voxel_is_capped(self):
        voxelizer = _voxelizer(max_points_per_voxel=4)
        points = np.tile(np.array([[0.1, 0.1, 0.0, 0.5]], dtype=np.float32), (20, 1))
        batch = voxelizer(points)
        self.assertEqual(int(batch.num_points[0]), 4)
        self.assertEqual(batch.voxels.shape[1], 4)

    def test_voxel_count_is_capped(self):
        voxelizer = _voxelizer(max_num_voxels=5)
        points = np.array(
            [[i * 1.0, 0.0, 0.0, 0.1] for i in range(20)], dtype=np.float32
        )
        self.assertEqual(len(voxelizer(points)), 5)

    def test_empty_and_all_out_of_range_inputs(self):
        voxelizer = _voxelizer()
        for points in (
            np.zeros((0, 4), dtype=np.float32),
            np.array([[999.0, 999.0, 999.0, 0.1]], dtype=np.float32),
        ):
            batch = voxelizer(points)
            self.assertEqual(len(batch), 0)
            self.assertEqual(batch.voxels.shape[1:], (32, 4))

    def test_padding_is_zero_beyond_actual_points(self):
        """Ô chưa đầy phải được đệm 0; PillarVFE dựa vào điều này để lấy trung bình."""
        voxelizer = _voxelizer()
        points = np.array([[0.1, 0.1, 0.0, 0.7]], dtype=np.float32)
        batch = voxelizer(points)
        np.testing.assert_allclose(batch.voxels[0, 0], [0.1, 0.1, 0.0, 0.7], atol=1e-6)
        np.testing.assert_allclose(batch.voxels[0, 1:], 0.0)

    def test_rejects_malformed_input(self):
        voxelizer = _voxelizer()
        with self.assertRaises(ValueError):
            voxelizer(np.zeros((10, 2), dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
