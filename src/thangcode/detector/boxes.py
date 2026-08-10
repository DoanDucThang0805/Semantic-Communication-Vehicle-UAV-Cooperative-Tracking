"""Tiện ích hình học hộp 3D dùng cho hậu xử lý đầu ra detector.

Viết riêng cho ``thangcode`` để gói này không phụ thuộc vào repo ``V2U4Real``.
Hành vi phải khớp bản chính thức, nếu không hộp sẽ sai vị trí hoặc lọt/bị loại
sai. Các quy ước lấy từ đọc code gốc:

* hộp mô tả bằng ``[x, y, z, h, w, l, yaw]`` khi ``order='hwl'`` (thứ tự này là
  của cấu hình checkpoint), tâm ở giữa hộp;
* 8 đỉnh sinh theo mẫu cố định rồi xoay quanh trục z;
* lọc bỏ hộp quá lớn (>6 m mỗi chiều ngang) và hộp có z bất thường -- đây là
  hai bộ lọc vệ sinh mà pipeline gốc áp dụng trước NMS.
"""
from __future__ import annotations

import numpy as np
import torch

# Mẫu 8 đỉnh của hộp đơn vị, trước khi nhân kích thước và xoay.
_CORNER_TEMPLATE = (
    torch.tensor(
        [
            [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, -1],
            [1, -1, 1], [1, 1, 1], [-1, 1, 1], [-1, -1, 1],
        ],
        dtype=torch.float32,
    )
    / 2.0
)


def rotate_points_along_z(points: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Xoay tập điểm quanh trục z.

    Args:
        points: ``(n, k, 3)``.
        angle: ``(n,)`` góc quay (radian).

    Returns:
        Tensor cùng shape với ``points``.
    """
    cosine, sine = torch.cos(angle), torch.sin(angle)
    zeros = angle.new_zeros(points.shape[0])
    ones = angle.new_ones(points.shape[0])
    rotation = torch.stack(
        (cosine, sine, zeros, -sine, cosine, zeros, zeros, zeros, ones), dim=1
    ).view(-1, 3, 3).float()
    return torch.matmul(points[:, :, 0:3].float(), rotation)


def boxes_to_corners_3d(boxes: torch.Tensor, order: str = "hwl") -> torch.Tensor:
    """Đổi hộp tham số hoá thành 8 đỉnh.

    Args:
        boxes: ``(n, 7)``. Với ``order='hwl'`` là ``[x, y, z, h, w, l, yaw]``.
        order: ``'hwl'`` hoặc ``'lwh'``, theo cấu hình checkpoint.

    Returns:
        ``(n, 8, 3)`` toạ độ đỉnh.
    """
    if order not in {"hwl", "lwh"}:
        raise ValueError(f"Thứ tự hộp không hỗ trợ: {order!r}")
    # Chuẩn hoá về [x, y, z, dx, dy, dz, yaw]: hoán vị h<->l khi order='hwl'.
    boxes_ = boxes[:, [0, 1, 2, 5, 4, 3, 6]] if order == "hwl" else boxes

    template = _CORNER_TEMPLATE.to(boxes_.device).to(boxes_.dtype)
    corners = boxes_[:, None, 3:6].repeat(1, 8, 1) * template[None, :, :]
    corners = rotate_points_along_z(corners.view(-1, 8, 3), boxes_[:, 6]).view(-1, 8, 3)
    return corners + boxes_[:, None, 0:3]


def corners_to_standup_2d(corners: torch.Tensor) -> torch.Tensor:
    """Hộp bao trục toạ độ ``[x_min, y_min, x_max, y_max]`` của từng hộp 3D."""
    standup = torch.zeros((corners.shape[0], 4), device=corners.device)
    standup[:, 0] = corners[:, :, 0].min(dim=1).values
    standup[:, 1] = corners[:, :, 1].min(dim=1).values
    standup[:, 2] = corners[:, :, 0].max(dim=1).values
    standup[:, 3] = corners[:, :, 1].max(dim=1).values
    return standup


def keep_reasonable_size(corners: torch.Tensor) -> torch.Tensor:
    """Loại hộp có bề ngang bất hợp lý (> 6 m) -- gần như chắc chắn là rác."""
    x_len = corners[:, :, 0].max(dim=1).values - corners[:, :, 0].min(dim=1).values
    y_len = corners[:, :, 1].max(dim=1).values - corners[:, :, 1].min(dim=1).values
    z_len = corners[:, :, 2].max(dim=1).values - corners[:, :, 2].min(dim=1).values
    # z_len đưa vào phép AND để loại hộp dẹt hoàn toàn (chiều cao bằng 0).
    return torch.logical_and(torch.logical_and(x_len <= 6, y_len <= 6), z_len.bool())


def keep_reasonable_height(corners: torch.Tensor) -> torch.Tensor:
    """Loại hộp nằm quá thấp hoặc quá cao so với mặt đường."""
    z_min = corners[:, :, 2].min(dim=1).values
    z_max = corners[:, :, 2].max(dim=1).values
    return torch.logical_and(z_min >= -3, z_max <= 1)


def mask_within_range(corners: torch.Tensor, limit_range: list[float]) -> torch.Tensor:
    """Giữ lại hộp nằm trọn trong miền đánh giá.

    Args:
        corners: ``(n, 8, 3)``.
        limit_range: ``[x_min, y_min, z_min, x_max, y_max, z_max]``.
    """
    if corners.numel() == 0:
        return torch.zeros((corners.shape[0],), dtype=torch.bool, device=corners.device)
    lower = torch.as_tensor(
        limit_range[:3], dtype=corners.dtype, device=corners.device
    ).reshape(1, 1, -1)
    upper = torch.as_tensor(
        limit_range[3:6], dtype=corners.dtype, device=corners.device
    ).reshape(1, 1, -1)
    inside = torch.all(corners >= lower, dim=-1) & torch.all(corners <= upper, dim=-1)
    return torch.all(inside, dim=-1)


def nms_rotated(corners: torch.Tensor, scores: torch.Tensor, threshold: float) -> np.ndarray:
    """Loại hộp trùng lặp bằng NMS trên đa giác đáy có hướng.

    Dùng đa giác thật (4 đỉnh đáy) thay vì hộp bao trục toạ độ, nên hai xe đỗ
    chéo nhau không bị coi là trùng chỉ vì hộp bao của chúng giao nhau.

    Args:
        corners: ``(n, 8, 3)``; 4 đỉnh đầu là mặt đáy.
        scores: ``(n,)`` độ tin cậy.
        threshold: Ngưỡng IoU để coi là trùng.

    Returns:
        Mảng chỉ số các hộp được giữ, sắp theo score giảm dần.
    """
    from shapely.geometry import Polygon

    if corners.shape[0] == 0:
        return np.array([], dtype=np.int32)

    corners_np = corners.detach().cpu().numpy()
    scores_np = scores.detach().cpu().numpy()
    polygons = [Polygon([(box[i, 0], box[i, 1]) for i in range(4)]) for box in corners_np]

    # Chặn ở 1000 hộp điểm cao nhất, khớp giới hạn của pipeline gốc.
    order = scores_np.argsort()[::-1][:1000]
    keep: list[int] = []
    while len(order) > 0:
        best = order[0]
        keep.append(int(best))
        if len(order) == 1:
            break
        rest = order[1:]
        overlaps = np.array(
            [
                polygons[best].intersection(polygons[j]).area
                / union if (union := polygons[best].union(polygons[j]).area) > 0
                else 0.0
                for j in rest
            ],
            dtype=np.float32,
        )
        order = rest[overlaps <= threshold]
    return np.array(keep, dtype=np.int32)
