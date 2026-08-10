"""Đổi đầu ra thô của mạng thành danh sách hộp 3D kèm độ tin cậy.

Viết riêng cho ``thangcode``, không import gì từ repo ``V2U4Real``.

Mạng không dự đoán hộp trực tiếp. Nó dự đoán **độ lệch** so với một lưới hộp
mẫu cố định gọi là *anchor*. Vì vậy hậu xử lý gồm ba việc:

1. :func:`generate_anchors` -- dựng lưới anchor: tại mỗi ô trên ảnh BEV đặt
   sẵn vài hộp mẫu (ở đây 2 hộp, xoay 0° và 90°) có kích thước xe con điển hình;
2. :func:`deltas_to_boxes` -- cộng độ lệch mạng dự đoán vào anchor để ra hộp
   thật. Độ lệch vị trí được chuẩn hoá theo đường chéo anchor, còn kích thước
   ở dạng log, nên phải nghịch đảo đúng cách;
3. :func:`decode_detections` -- lọc theo ngưỡng điểm, chuyển sang 8 đỉnh, bỏ
   hộp phi lý, chạy NMS và cắt theo miền đánh giá.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from . import boxes as box_ops


def generate_anchors(anchor_args: dict, order: str) -> np.ndarray:
    """Dựng lưới hộp mẫu phủ toàn bộ vùng quan sát.

    Args:
        anchor_args: Mục ``postprocess.anchor_args`` sau khi đã dẫn xuất thêm
            ``W``, ``H``, ``vw``, ``vh`` (xem :mod:`thangcode.detector.config`).
        order: ``'hwl'`` hoặc ``'lhw'`` -- thứ tự 3 chiều kích thước.

    Returns:
        ``(H//2, W//2, anchor_num, 7)``.
    """
    width, height = anchor_args["W"], anchor_args["H"]
    length_m, width_m, height_m = anchor_args["l"], anchor_args["w"], anchor_args["h"]
    rotations = [math.radians(angle) for angle in anchor_args["r"]]
    anchor_num = anchor_args["num"]
    if anchor_num != len(rotations):
        raise ValueError("Số anchor phải khớp số góc quay khai báo")

    voxel_w, voxel_h = anchor_args["vw"], anchor_args["vh"]
    lidar_range = anchor_args["cav_lidar_range"]
    # Anchor thưa hơn lưới voxel 2 lần vì backbone giảm độ phân giải 2 lần.
    stride = anchor_args.get("feature_stride", 2)

    xs = np.linspace(lidar_range[0] + voxel_w, lidar_range[3] - voxel_w, width // stride)
    ys = np.linspace(lidar_range[1] + voxel_h, lidar_range[4] - voxel_h, height // stride)
    center_x, center_y = np.meshgrid(xs, ys)
    center_x = np.tile(center_x[..., np.newaxis], anchor_num)
    center_y = np.tile(center_y[..., np.newaxis], anchor_num)
    center_z = np.ones_like(center_x) * -1.0

    box_w = np.ones_like(center_x) * width_m
    box_l = np.ones_like(center_x) * length_m
    box_h = np.ones_like(center_x) * height_m
    yaw = np.ones_like(center_x)
    for index in range(anchor_num):
        yaw[..., index] = rotations[index]

    if order == "hwl":
        return np.stack([center_x, center_y, center_z, box_h, box_w, box_l, yaw], axis=-1)
    if order == "lhw":
        return np.stack([center_x, center_y, center_z, box_l, box_h, box_w, yaw], axis=-1)
    raise ValueError(f"Thứ tự hộp không hỗ trợ: {order!r}")


def deltas_to_boxes(deltas: torch.Tensor, anchors: torch.Tensor) -> torch.Tensor:
    """Cộng độ lệch mạng dự đoán vào anchor để ra hộp thật.

    Args:
        deltas: ``(1, 7*anchor_num, H, W)`` -- bản đồ hồi quy ``rm``.
        anchors: ``(H, W, anchor_num, 7)``.

    Returns:
        ``(1, H*W*anchor_num, 7)``.
    """
    batch_size = deltas.shape[0]
    deltas = deltas.permute(0, 2, 3, 1).contiguous().view(batch_size, -1, 7)

    anchors_flat = anchors.view(-1, 7).float().to(deltas.device)
    # Đường chéo đáy anchor, dùng chuẩn hoá độ lệch vị trí: hộp lớn thì cùng
    # một giá trị delta tương ứng dịch chuyển xa hơn.
    diagonal = torch.sqrt(anchors_flat[:, 4] ** 2 + anchors_flat[:, 5] ** 2)
    diagonal = diagonal.repeat(batch_size, 2, 1).transpose(1, 2)
    anchors_flat = anchors_flat.repeat(batch_size, 1, 1)

    result = torch.zeros_like(deltas)
    result[..., [0, 1]] = deltas[..., [0, 1]] * diagonal + anchors_flat[..., [0, 1]]
    result[..., [2]] = deltas[..., [2]] * anchors_flat[..., [3]] + anchors_flat[..., [2]]
    # Kích thước dự đoán ở dạng log nên phải mũ hoá trước khi nhân anchor.
    result[..., [3, 4, 5]] = torch.exp(deltas[..., [3, 4, 5]]) * anchors_flat[..., [3, 4, 5]]
    result[..., 6] = deltas[..., 6] + anchors_flat[..., 6]
    return result


def decode_detections(
    psm: torch.Tensor,
    rm: torch.Tensor,
    anchors: torch.Tensor,
    score_threshold: float,
    nms_threshold: float,
    order: str,
    gt_range: list[float],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chuyển đầu ra mạng thành hộp cuối cùng.

    Args:
        psm: Bản đồ phân loại ``(1, anchor_num, H, W)`` (chưa qua sigmoid).
        rm: Bản đồ hồi quy ``(1, 7*anchor_num, H, W)``.
        anchors: Lưới anchor ``(H, W, anchor_num, 7)``.
        score_threshold: Bỏ hộp có điểm thấp hơn ngưỡng này.
        nms_threshold: Ngưỡng IoU để loại hộp trùng.
        order: Thứ tự kích thước hộp trong cấu hình.
        gt_range: Miền đánh giá ``[x_min, y_min, z_min, x_max, y_max, z_max]``.

    Returns:
        ``(corners, scores)`` với corners ``(n, 8, 3)``. Rỗng nếu không còn hộp
        nào sau lọc -- đây là kết quả hợp lệ.
    """
    device = psm.device
    empty = (
        torch.zeros((0, 8, 3), device=device),
        torch.zeros((0,), device=device),
    )

    probability = torch.sigmoid(psm.permute(0, 2, 3, 1)).reshape(1, -1)
    all_boxes = deltas_to_boxes(rm, anchors)

    mask = probability > score_threshold
    boxes = torch.masked_select(all_boxes[0], mask.unsqueeze(2).repeat(1, 1, 7)[0]).view(-1, 7)
    scores = torch.masked_select(probability[0], mask[0])
    if len(boxes) == 0:
        return empty

    corners = box_ops.boxes_to_corners_3d(boxes, order=order)

    keep = torch.logical_and(
        box_ops.keep_reasonable_size(corners), box_ops.keep_reasonable_height(corners)
    )
    corners, scores = corners[keep], scores[keep]
    if len(corners) == 0:
        return empty

    keep_indices = box_ops.nms_rotated(corners, scores, nms_threshold)
    if len(keep_indices) == 0:
        return empty
    keep_tensor = torch.as_tensor(keep_indices, dtype=torch.long, device=device)
    corners, scores = corners[keep_tensor], scores[keep_tensor]

    within = box_ops.mask_within_range(corners, gt_range)
    return corners[within], scores[within]
