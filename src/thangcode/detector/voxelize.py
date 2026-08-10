"""Chia point cloud thành các "trụ" (pillar) để đưa vào PointPillar.

Vì sao module này tồn tại: pipeline chính thức dùng ``SpVoxelPreprocessor``,
vốn gọi ``spconv.utils.Point2VoxelCPU3d``. Nhưng ``spconv`` **chỉ có wheel cho
x86_64**, trong khi máy chạy thí nghiệm này là ARM (aarch64, NVIDIA GB10), nên
không cài được qua pip.

Điều quan trọng: ``spconv`` ở đây **không** tham gia tính toán mạng. Đọc
``opencood/models/point_pillar.py`` thấy model chỉ gồm ``PillarVFE``,
``PointPillarScatter`` và ``BaseBEVBackbone`` -- toàn bộ là tích chập 2D
thường của PyTorch. ``spconv`` chỉ làm đúng một việc: **gom điểm vào lưới ô**,
một phép biến đổi tất định chạy trên CPU (chính tên hàm ``Point2VoxelCPU3d``
đã nói vậy). Vì thế cài lại bằng NumPy là thay thế tương đương, không phải
xấp xỉ.

Quy ước phải khớp chính xác, nếu không detector cho kết quả rác:

* toạ độ ô trả về theo thứ tự **``[z, y, x]``** (đảo so với xyz). Xác nhận qua
  ``PillarVFE.forward``: ``coords[:, 3]`` nhân với ``voxel_x``, ``coords[:, 2]``
  với ``voxel_y``, ``coords[:, 1]`` với ``voxel_z`` (cột 0 là chỉ số batch,
  được thêm sau ở bước collate);
* điểm nằm ngoài ``coors_range`` bị loại;
* mỗi ô giữ tối đa ``max_points_per_voxel`` điểm, lấy theo thứ tự điểm xuất
  hiện trong file;
* tổng số ô bị chặn ở ``max_num_voxels``, ưu tiên ô nào được chạm tới trước.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class VoxelBatch:
    """Kết quả voxel hoá một point cloud.

    Attributes:
        voxels: ``(n_voxels, max_points_per_voxel, n_features)`` -- các điểm
            trong từng ô, phần thiếu được đệm 0.
        coordinates: ``(n_voxels, 3)`` chỉ số ô theo thứ tự ``[z, y, x]``.
        num_points: ``(n_voxels,)`` số điểm thật trong từng ô.
    """

    voxels: np.ndarray
    coordinates: np.ndarray
    num_points: np.ndarray

    def __len__(self) -> int:
        return len(self.coordinates)


class PillarVoxelizer:
    """Gom điểm vào lưới ô, thay thế ``spconv.utils.Point2VoxelCPU3d``.

    Tham số lấy thẳng từ mục ``preprocess`` trong config của checkpoint chính
    thức, nên không có hằng số nào tự đặt ra ở đây.
    """

    def __init__(
        self,
        voxel_size: list[float],
        coors_range: list[float],
        max_points_per_voxel: int,
        max_num_voxels: int,
        num_point_features: int = 4,
    ):
        """Khởi tạo bộ voxel hoá.

        Args:
            voxel_size: Kích thước ô ``[vx, vy, vz]`` (m).
            coors_range: Miền không gian ``[x_min, y_min, z_min, x_max, y_max, z_max]``.
            max_points_per_voxel: Số điểm tối đa giữ lại trong một ô.
            max_num_voxels: Số ô tối đa của một frame.
            num_point_features: Số kênh của mỗi điểm (PointPillar dùng 4:
                x, y, z, intensity).
        """
        self.voxel_size = np.asarray(voxel_size, dtype=np.float32)
        self.coors_range = np.asarray(coors_range, dtype=np.float32)
        self.max_points_per_voxel = int(max_points_per_voxel)
        self.max_num_voxels = int(max_num_voxels)
        self.num_point_features = int(num_point_features)

        extent = self.coors_range[3:6] - self.coors_range[0:3]
        # Làm tròn thay vì floor, khớp cách opencood tính grid_size.
        self.grid_size = np.round(extent / self.voxel_size).astype(np.int64)

    def __call__(self, points: np.ndarray) -> VoxelBatch:
        """Voxel hoá một point cloud.

        Args:
            points: ``(n_points, num_point_features)``; 3 cột đầu là x, y, z.

        Returns:
            :class:`VoxelBatch` sẵn sàng đưa vào ``PillarVFE``.
        """
        points = np.asarray(points, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] < 3:
            raise ValueError(f"Point cloud phải có shape (N, >=3), nhận {points.shape}")
        points = points[:, : self.num_point_features]

        inside = np.all(
            (points[:, :3] >= self.coors_range[0:3])
            & (points[:, :3] < self.coors_range[3:6]),
            axis=1,
        )
        points = points[inside]
        if len(points) == 0:
            return VoxelBatch(
                voxels=np.zeros(
                    (0, self.max_points_per_voxel, self.num_point_features),
                    dtype=np.float32,
                ),
                coordinates=np.zeros((0, 3), dtype=np.int32),
                num_points=np.zeros((0,), dtype=np.int32),
            )

        # Chỉ số ô theo xyz, rồi đảo thành zyx cho khớp quy ước phía sau.
        indices_xyz = np.floor(
            (points[:, :3] - self.coors_range[0:3]) / self.voxel_size
        ).astype(np.int64)
        np.clip(indices_xyz, 0, self.grid_size - 1, out=indices_xyz)
        indices_zyx = indices_xyz[:, ::-1]

        # Gộp 3 chỉ số thành một khoá duy nhất để nhóm nhanh bằng np.unique.
        flat_key = (
            indices_xyz[:, 2] * self.grid_size[1] * self.grid_size[0]
            + indices_xyz[:, 1] * self.grid_size[0]
            + indices_xyz[:, 0]
        )
        # ``return_index`` cho vị trí điểm đầu tiên chạm vào mỗi ô; sắp theo đó
        # để thứ tự ô trùng với thứ tự spconv duyệt điểm.
        _, first_seen, inverse = np.unique(
            flat_key, return_index=True, return_inverse=True
        )
        order = np.argsort(first_seen, kind="stable")
        rank_of_voxel = np.empty(len(order), dtype=np.int64)
        rank_of_voxel[order] = np.arange(len(order))
        voxel_of_point = rank_of_voxel[inverse]

        n_voxels = min(len(order), self.max_num_voxels)
        voxels = np.zeros(
            (n_voxels, self.max_points_per_voxel, self.num_point_features),
            dtype=np.float32,
        )
        num_points = np.zeros(n_voxels, dtype=np.int32)

        keep = voxel_of_point < n_voxels
        for point, voxel_index in zip(points[keep], voxel_of_point[keep]):
            slot = num_points[voxel_index]
            if slot >= self.max_points_per_voxel:
                continue
            voxels[voxel_index, slot] = point
            num_points[voxel_index] = slot + 1

        first_point_of_voxel = first_seen[order][:n_voxels]
        coordinates = indices_zyx[first_point_of_voxel].astype(np.int32)
        return VoxelBatch(
            voxels=voxels, coordinates=coordinates, num_points=num_points
        )
