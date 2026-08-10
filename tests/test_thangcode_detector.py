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



class ModelAndConfigTests(unittest.TestCase):
    """Kiến trúc và cấu hình phải khớp checkpoint chính thức."""

    CHECKPOINT_DIR = ROOT / "pointpillar/late_fusion-20260806T075520Z-1-001/late_fusion"

    def _has_checkpoint(self) -> bool:
        return self.CHECKPOINT_DIR.is_dir() and any(self.CHECKPOINT_DIR.glob("*.pth"))

    def test_config_derives_grid_and_anchor_parameters(self):
        """YAML chỉ ghi tham số gốc; grid_size và W/H phải tự suy ra."""
        if not self._has_checkpoint():
            self.skipTest("Chưa có checkpoint PointPillar trong pointpillar/")
        from thangcode.detector.config import load_detector_config, resolve_config_path

        params = load_detector_config(resolve_config_path(self.CHECKPOINT_DIR))
        np.testing.assert_array_equal(
            params["model"]["args"]["point_pillar_scatter"]["grid_size"], [504, 400, 1]
        )
        anchor_args = params["postprocess"]["anchor_args"]
        self.assertEqual(anchor_args["W"], 504)
        self.assertEqual(anchor_args["H"], 400)
        self.assertEqual(params["postprocess"]["GT_RANGE"], [-15, -80, -4, 100, 80, 4])

    def test_architecture_loads_official_weights_strictly(self):
        """strict=True: lệch một tham số là hỏng, không im lặng chạy sai."""
        if not self._has_checkpoint():
            self.skipTest("Chưa có checkpoint PointPillar trong pointpillar/")
        from thangcode.detector import PointPillarDetector

        detector = PointPillarDetector(model_dir=self.CHECKPOINT_DIR, device="cpu")
        self.assertTrue(detector.checkpoint_path.name.endswith(".pth"))
        self.assertEqual(detector.order, "hwl")

    def test_rejects_non_late_fusion_checkpoint(self):
        """Mục 3.1 yêu cầu đúng late-fusion; checkpoint khác phải bị từ chối."""
        import tempfile

        import yaml as yaml_module

        from thangcode.detector.config import load_detector_config

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text(
                yaml_module.safe_dump({"fusion": {"core_method": "EarlyFusionDataset"}}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_detector_config(path)


class BoxGeometryTests(unittest.TestCase):
    """Hình học hộp: đỉnh, lọc và NMS."""

    def test_axis_aligned_box_corners(self):
        """Hộp không xoay: kích thước bao phải đúng bằng tham số khai báo."""
        import torch

        from thangcode.detector.boxes import boxes_to_corners_3d

        # order='hwl' -> [x, y, z, h, w, l, yaw]
        box = torch.tensor([[0.0, 0.0, 0.0, 1.5, 2.0, 4.0, 0.0]])
        corners = boxes_to_corners_3d(box, order="hwl")

        self.assertEqual(tuple(corners.shape), (1, 8, 3))
        extent = corners[0].max(dim=0).values - corners[0].min(dim=0).values
        np.testing.assert_allclose(extent.numpy(), [4.0, 2.0, 1.5], atol=1e-5)
        np.testing.assert_allclose(corners[0].mean(dim=0).numpy(), [0, 0, 0], atol=1e-5)

    def test_rotated_box_keeps_its_footprint_area(self):
        import torch

        from thangcode.detector.boxes import boxes_to_corners_3d

        box = torch.tensor([[0.0, 0.0, 0.0, 1.5, 2.0, 4.0, np.pi / 2]])
        corners = boxes_to_corners_3d(box, order="hwl")
        extent = corners[0].max(dim=0).values - corners[0].min(dim=0).values
        # Xoay 90 độ thì chiều dài và rộng đổi chỗ.
        np.testing.assert_allclose(extent.numpy(), [2.0, 4.0, 1.5], atol=1e-5)

    def test_nms_removes_duplicate_and_keeps_distinct(self):
        import torch

        from thangcode.detector.boxes import boxes_to_corners_3d, nms_rotated

        boxes = torch.tensor(
            [
                [0.0, 0.0, 0.0, 1.5, 2.0, 4.0, 0.0],   # điểm cao nhất
                [0.1, 0.05, 0.0, 1.5, 2.0, 4.0, 0.0],  # gần trùng -> phải bị loại
                [40.0, 0.0, 0.0, 1.5, 2.0, 4.0, 0.0],  # xa hẳn -> phải giữ
            ]
        )
        corners = boxes_to_corners_3d(boxes, order="hwl")
        scores = torch.tensor([0.9, 0.8, 0.7])
        keep = nms_rotated(corners, scores, threshold=0.15)
        self.assertEqual(sorted(keep.tolist()), [0, 2])

    def test_range_mask_filters_boxes_outside_evaluation_area(self):
        import torch

        from thangcode.detector.boxes import boxes_to_corners_3d, mask_within_range

        boxes = torch.tensor(
            [
                [10.0, 0.0, -1.0, 1.5, 2.0, 4.0, 0.0],    # trong miền
                [-50.0, 0.0, -1.0, 1.5, 2.0, 4.0, 0.0],   # ngoài theo x
            ]
        )
        corners = boxes_to_corners_3d(boxes, order="hwl")
        mask = mask_within_range(corners, [-15, -80, -4, 100, 80, 4])
        self.assertEqual(mask.tolist(), [True, False])


class CloudTransformTests(unittest.TestCase):
    """Đưa point cloud sang hệ khác trước khi vào detector.

    Đây là bước bắt buộc của mục 3.1 và là chỗ dễ hỏng âm thầm nhất: nếu bỏ
    quên, detector không nhận được điểm nào từ UAV mà vẫn chạy trơn tru.
    """

    def test_transform_preserves_intensity_channel(self):
        from thangcode.core import pose_to_pose
        from thangcode.detector import transform_cloud_to_ego

        points = np.array([[1.0, 2.0, 3.0, 0.42], [4.0, 5.0, 6.0, 0.13]], dtype=np.float32)
        transform = pose_to_pose([10, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0])
        moved = transform_cloud_to_ego(points, transform)

        self.assertEqual(moved.shape, points.shape)
        np.testing.assert_allclose(moved[:, 3], points[:, 3])
        # Dịch thuần tuý 10 m theo x.
        np.testing.assert_allclose(moved[:, 0], points[:, 0] + 10.0, atol=1e-5)

    def test_uav_cloud_only_enters_detector_range_after_transform(self):
        """Tái hiện đúng cái bẫy: UAV bay cao nên hệ riêng của nó nằm ngoài miền.

        Không transform -> 0 điểm dùng được -> detector trả rỗng mà không lỗi.
        """
        from thangcode.core import pose_to_pose
        from thangcode.detector import count_points_in_range, transform_cloud_to_ego

        lidar_range = [-100.8, -80.0, -4.0, 100.8, 80.0, 4.0]
        # Điểm mặt đường nhìn từ UAV bay cao 50 m: trong hệ UAV nằm ở z ~ -50,
        # nằm ngoài hẳn miền z ∈ [-4, 4] mà detector chấp nhận.
        uav_points = np.array(
            [[5.0, 1.0, -50.0, 0.3], [8.0, -2.0, -50.0, 0.4]], dtype=np.float32
        )
        self.assertEqual(count_points_in_range(uav_points, lidar_range), 0)

        # Cảm biến UAV nằm cách gốc hệ xe 50 m; sau khi quy về hệ xe, các điểm
        # mặt đường trở về quanh z = 0 và lọt vào miền.
        uav_pose = [0.0, 0.0, 50.0, 0.0, 0.0, 0.0]
        ego_pose = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        moved = transform_cloud_to_ego(uav_points, pose_to_pose(uav_pose, ego_pose))
        self.assertEqual(count_points_in_range(moved, lidar_range), 2)


if __name__ == "__main__":
    unittest.main()
