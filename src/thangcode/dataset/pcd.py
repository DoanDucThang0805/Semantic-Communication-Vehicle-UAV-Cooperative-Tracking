"""Đọc file point cloud ``.pcd`` bằng thư viện chuẩn ``pypcd4``.

Module chỉ là một lớp mỏng bọc quanh :class:`pypcd4.PointCloud` để giữ nguyên
API cũ (``PointCloud``/``read_pcd``/``summarize``/``decode_rgb_float``) mà các
script khác trong ``thangcode`` đang
dùng -- nhờ vậy đổi backend mà không phải sửa nơi gọi. ``pypcd4`` tự xử lý
đúng chuẩn PCD ASCII/binary/binary_compressed, đã có sẵn ``decode_rgb`` cho
field ``rgb`` đóng gói kiểu PCL, và được cộng đồng point-cloud dùng rộng rãi
hơn hẳn một reader tự viết.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pypcd4 import PointCloud as _Pypcd4PointCloud


@dataclass
class PointCloud:
    """Point cloud đã đọc từ file PCD, giữ cùng hình dạng dữ liệu như trước.

    Attributes:
        fields: Tên các trường theo đúng thứ tự trong header.
        counts: Số phần tử của mỗi trường trên một điểm.
        width: Chiều rộng logical của cloud.
        height: Chiều cao logical; bằng 1 với cloud không có tổ chức dạng ảnh.
        n_points: Tổng số điểm khai báo trong header.
        data_format: ``ascii``, ``binary`` hoặc ``binary_compressed``.
        points: Ánh xạ tên trường sang mảng NumPy có ``n_points`` hàng.
    """

    fields: list[str]
    counts: list[int]
    width: int
    height: int
    n_points: int
    data_format: str
    points: dict[str, np.ndarray]

    def as_xyz(self) -> np.ndarray:
        """Trả về tọa độ x/y/z dưới dạng ma trận shape ``(N, 3)``."""
        return np.column_stack([self.points["x"], self.points["y"], self.points["z"]])


def decode_rgb_float(rgb_as_float: np.ndarray) -> np.ndarray:
    """Giải mã trường RGB đóng gói kiểu PCL thành mảng ``(N, 3)`` uint8.

    Uỷ quyền cho ``pypcd4.PointCloud.decode_rgb`` -- không tự cài lại phép
    diễn giải bit để tránh lệch chuẩn với thư viện.
    """
    packed = np.ascontiguousarray(rgb_as_float, dtype="<f4").reshape(-1, 1)
    return _Pypcd4PointCloud.decode_rgb(packed)


def read_pcd(path: Path) -> PointCloud:
    """Đọc một file PCD (ascii/binary/binary_compressed) bằng ``pypcd4``.

    Trả về :class:`PointCloud` với cùng schema mà code cũ trong dự án đang
    dùng, để các script trong ``thangcode.scripts``
    và test không cần đổi gì khi backend đổi.
    """
    path = Path(path)
    pc = _Pypcd4PointCloud.from_path(path)
    meta = pc.metadata

    points: dict[str, np.ndarray] = {}
    for name in meta.fields:
        column = pc.numpy((name,))  # shape (n_points, 1)
        points[name] = np.asarray(column).reshape(-1)

    return PointCloud(
        fields=list(meta.fields),
        counts=list(meta.count),
        width=int(meta.width),
        height=int(meta.height),
        n_points=int(meta.points),
        data_format=str(meta.data.value),
        points=points,
    )


def summarize(cloud: PointCloud) -> dict:
    """Tạo thống kê gọn về hình học và các field phổ biến của point cloud."""
    xyz = cloud.as_xyz()
    finite = np.isfinite(xyz).all(axis=1)
    summary = {
        "fields": cloud.fields,
        "data_format": cloud.data_format,
        "width": cloud.width,
        "height": cloud.height,
        "n_points": cloud.n_points,
        "n_finite_points": int(finite.sum()),
        "n_nan_points": int((~finite).sum()),
        "x_range_m": [float(np.nanmin(xyz[:, 0])), float(np.nanmax(xyz[:, 0]))],
        "y_range_m": [float(np.nanmin(xyz[:, 1])), float(np.nanmax(xyz[:, 1]))],
        "z_range_m": [float(np.nanmin(xyz[:, 2])), float(np.nanmax(xyz[:, 2]))],
        "range_m_p99": float(
            np.nanpercentile(np.linalg.norm(xyz[finite], axis=1), 99)
        ),
    }
    if "rgb" in cloud.points:
        rgb = decode_rgb_float(cloud.points["rgb"])
        summary["rgb_decoded_sample"] = rgb[:5].tolist()
        summary["rgb_unique_values"] = int(
            len(np.unique(rgb.view([("", "u1")] * 3)))
        )
    if "intensity" in cloud.points:
        intensity = cloud.points["intensity"][finite]
        summary["intensity_range"] = [
            float(np.nanmin(intensity)),
            float(np.nanmax(intensity)),
        ]
    return summary
