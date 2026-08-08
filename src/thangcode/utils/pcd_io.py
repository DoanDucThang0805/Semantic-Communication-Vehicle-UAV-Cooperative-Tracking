"""Bộ đọc PCD nhẹ dùng cho các script khám phá dữ liệu V2U4Real.

Module chỉ phụ thuộc NumPy, không cần PCL, pypcd4 hay Open3D để đọc dữ liệu.
Nó hỗ trợ ``DATA ascii`` và ``DATA binary`` với các khai báo PCD chuẩn
``FIELDS/SIZE/TYPE/COUNT``. ``binary_compressed`` được phát hiện nhưng chưa
giải nén vì các file đã khảo sát trong dataset hiện tại đều dùng binary thường.

Trường ``rgb`` theo convention PCL được lưu dưới dạng pattern bit của float32;
dùng :func:`decode_rgb_float` để chuyển nó thành ba kênh uint8 R/G/B.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

_TYPE_MAP = {
    ("F", 4): "<f4",
    ("F", 8): "<f8",
    ("U", 1): "u1",
    ("U", 2): "<u2",
    ("U", 4): "<u4",
    ("I", 1): "i1",
    ("I", 2): "<i2",
    ("I", 4): "<i4",
}


@dataclass
class PointCloud:
    """Point cloud đã được parse từ một file PCD.

    Attributes:
        fields: Tên các trường theo đúng thứ tự trong header.
        counts: Số phần tử của mỗi trường trên một điểm.
        width: Chiều rộng logical của cloud.
        height: Chiều cao logical; bằng 1 với cloud không có tổ chức dạng ảnh.
        n_points: Tổng số điểm khai báo trong header.
        data_format: ``ascii`` hoặc ``binary``.
        points: Ánh xạ tên trường sang mảng NumPy có ``n_points`` hàng.
    """

    fields: list[str]
    counts: list[int]
    width: int
    height: int
    n_points: int
    data_format: str
    # Mỗi value có shape (n_points,) hoặc (n_points, count).
    points: dict[str, np.ndarray]

    def as_xyz(self) -> np.ndarray:
        """Trả về tọa độ x/y/z dưới dạng ma trận shape ``(N, 3)``."""
        return np.column_stack([self.points["x"], self.points["y"], self.points["z"]])


def decode_rgb_float(rgb_as_float: np.ndarray) -> np.ndarray:
    """Giải mã trường RGB đóng gói kiểu PCL thành mảng ``(N, 3)`` uint8.

    Đây là phép diễn giải lại bit, không phải ép kiểu số học. Ví dụ float rất
    nhỏ ``1.212e-39`` có thể mang pattern bit tương ứng với RGB ``[13, 51, 128]``.
    """
    packed = np.ascontiguousarray(rgb_as_float, dtype="<f4").view("<u4")
    r = (packed >> 16) & 0xFF
    g = (packed >> 8) & 0xFF
    b = packed & 0xFF
    return np.column_stack([r, g, b]).astype(np.uint8)


def read_pcd(path: Path) -> PointCloud:
    """Đọc một file PCD ASCII hoặc binary thành :class:`PointCloud`.

    Header được dùng để dựng structured dtype động, vì vậy reader không giả
    định file luôn chỉ có x/y/z/rgb. Mọi field hợp lệ đều được giữ lại.
    """
    path = Path(path)
    with path.open("rb") as stream:
        header: dict[str, str] = {}
        while True:
            line = stream.readline()
            if not line:
                raise ValueError(f"Unexpected EOF while reading PCD header: {path}")
            text = line.decode("ascii", errors="strict").strip()
            if not text or text.startswith("#"):
                continue
            key, _, value = text.partition(" ")
            header[key] = value.strip()
            if key == "DATA":
                break
        data_start = stream.tell()

    fields = header["FIELDS"].split()
    sizes = [int(v) for v in header["SIZE"].split()]
    types = header["TYPE"].split()
    counts = [int(v) for v in header["COUNT"].split()]
    header_lengths = {len(fields), len(sizes), len(types), len(counts)}
    if len(header_lengths) != 1:
        raise ValueError(f"Inconsistent PCD field declarations: {path}")
    width = int(header["WIDTH"])
    height = int(header["HEIGHT"])
    n_points = int(header["POINTS"])
    if width * height != n_points:
        raise ValueError(
            f"PCD WIDTH*HEIGHT does not equal POINTS ({width}*{height}!={n_points}): {path}"
        )
    data_format = header["DATA"].lower()

    dtype_fields = []
    for name, size, kind, count in zip(fields, sizes, types, counts):
        np_type = _TYPE_MAP.get((kind, size))
        if np_type is None:
            raise ValueError(f"Unsupported PCD field type {kind}{size*8} for '{name}'")
        dtype_fields.append((name, np_type, count) if count > 1 else (name, np_type))
    dtype = np.dtype(dtype_fields)

    if data_format == "binary":
        raw = np.fromfile(path, dtype=dtype, count=n_points, offset=data_start)
    elif data_format == "ascii":
        raw = np.loadtxt(path, dtype=dtype, skiprows=_count_header_lines(path))
    elif data_format.startswith("binary_compressed"):
        raise NotImplementedError(
            f"binary_compressed PCD is not handled by this lightweight reader: {path}"
        )
    else:
        raise ValueError(f"Unknown DATA format '{data_format}' in {path}")

    raw = np.atleast_1d(raw)
    if len(raw) != n_points:
        raise ValueError(
            f"PCD contains {len(raw)} records but header declares {n_points}: {path}"
        )
    points = {name: np.asarray(raw[name]) for name in fields}
    return PointCloud(fields, counts, width, height, n_points, data_format, points)


def _count_header_lines(path: Path) -> int:
    """Đếm số dòng header trước phần dữ liệu ASCII."""
    n = 0
    with path.open("rb") as stream:
        while True:
            line = stream.readline()
            n += 1
            if line.decode("ascii", errors="strict").strip().startswith("DATA"):
                break
    return n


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
