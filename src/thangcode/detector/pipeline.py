"""Chạy trọn mục 3.1 cho một frame: 2 agent, cùng detector, cùng hệ tọa độ.

Đây là nơi ghép đủ các mảnh của mục 3.1 bản thảo::

    Z^a = g_ω(X^a),   a ∈ {receiver, sender}

theo đúng thứ tự mà ``LateFusionDataset`` chính thức thực hiện:

1. đọc point cloud thô của từng agent;
2. **đưa point cloud của UAV về hệ tọa độ của xe** -- làm trước khi vào
   detector, không phải sau;
3. chạy **cùng một** detector với **cùng bộ trọng số** riêng cho từng agent;
4. trả về hộp của từng agent, chưa hợp nhất chéo agent.

Vì sao bước 2 bắt buộc phải làm trước: detector chỉ nhận điểm trong miền
``cav_lidar_range``, với z ∈ [-4, 4] m. UAV bay cao nên trong hệ tọa độ riêng
của nó, mặt đất nằm ở z ≈ -50 m. Đo trên dữ liệu thật::

    hệ UAV : 94.018 điểm, z ∈ [-50,7; 10,1]  ->  0 điểm trong miền
    hệ ego : 94.018 điểm, z ∈ [ -5,2; 55,5]  ->  56.491 điểm trong miền

Tức là bỏ bước transform thì detector **không nhận được điểm nào** từ UAV và
nhánh này trả về rỗng -- hỏng âm thầm, không báo lỗi.

Về kênh cường độ: file PCD của dataset lưu độ phản xạ trong trường ``rgb``
đóng gói kiểu PCL. Ở agent 2 đó là thang xám thật; ở agent 1 nó là hằng số nên
không mang thông tin. Cách đọc ở đây (kênh R chia 255) khớp với cách pipeline
chính thức lấy ``pcd.colors[:, 0]`` qua Open3D.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..core.geometry import pose_to_pose, transform_points
from ..dataset import decode_rgb_float, load_yaml, read_pcd
from .pointpillar import Detections, PointPillarDetector


@dataclass(frozen=True)
class FrameDetections:
    """Kết quả phát hiện của cả 2 agent tại một frame, cùng hệ tọa độ xe.

    Attributes:
        ego: Hộp do xe tự phát hiện.
        uav: Hộp do UAV phát hiện, **đã ở hệ tọa độ xe**.
        agent_distance_m: Khoảng cách giữa 2 agent, dùng làm đặc trưng kênh.
        n_uav_points_used: Số điểm UAV thực sự lọt vào miền detector sau khi
            transform -- bằng 0 là dấu hiệu transform hoặc pose có vấn đề.
    """

    ego: Detections
    uav: Detections
    agent_distance_m: float
    n_uav_points_used: int


def load_points_xyzi(pcd_path: Path) -> np.ndarray:
    """Đọc point cloud thành mảng ``(n, 4)`` gồm x, y, z, cường độ.

    Cường độ lấy từ kênh R của trường ``rgb`` và chuẩn hoá về [0, 1], khớp
    cách pipeline chính thức đọc file. Nếu file không có ``rgb`` thì cường độ
    đặt 0 -- vẫn chạy được vì kênh này ít ảnh hưởng tới PointPillar.
    """
    cloud = read_pcd(pcd_path)
    xyz = cloud.as_xyz()
    if "rgb" in cloud.points:
        intensity = decode_rgb_float(cloud.points["rgb"])[:, 0:1].astype(np.float32) / 255.0
    else:
        intensity = np.zeros((len(xyz), 1), dtype=np.float32)
    return np.hstack([xyz, intensity]).astype(np.float32)


def transform_cloud_to_ego(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """Đưa point cloud sang hệ tọa độ khác, giữ nguyên cột cường độ.

    Args:
        points: ``(n, 4)`` gồm x, y, z, cường độ.
        transform: Ma trận 4x4 từ :func:`~thangcode.core.geometry.pose_to_pose`.
    """
    moved = transform_points(points[:, :3], transform)
    return np.hstack([moved, points[:, 3:]]).astype(np.float32)


def count_points_in_range(points: np.ndarray, lidar_range: list[float]) -> int:
    """Đếm số điểm nằm trong miền mà detector chấp nhận.

    Dùng để phát hiện sớm trường hợp transform sai: nếu con số này bằng 0 thì
    detector sẽ trả về rỗng mà không báo lỗi gì.
    """
    lower = np.asarray(lidar_range[0:3], dtype=np.float32)
    upper = np.asarray(lidar_range[3:6], dtype=np.float32)
    return int(np.all((points[:, :3] >= lower) & (points[:, :3] < upper), axis=1).sum())


def detect_frame(detector: PointPillarDetector, frame) -> FrameDetections:
    """Chạy detector cho cả 2 agent của một frame, trả kết quả trong hệ xe.

    Args:
        detector: Detector đã nạp checkpoint.
        frame: :class:`~thangcode.dataset.FramePair` -- một thời điểm mà cả 2
            agent đều có dữ liệu.

    Returns:
        :class:`FrameDetections`, cả 2 nhánh đã cùng hệ tọa độ xe.
    """
    ego_points = load_points_xyzi(frame.ego_pcd)
    uav_points = load_points_xyzi(frame.uav_pcd)

    transform = pose_to_pose(
        load_yaml(frame.uav_yaml)["lidar_pose"],
        load_yaml(frame.ego_yaml)["lidar_pose"],
    )
    # Bước bắt buộc: chuyển hệ TRƯỚC khi đưa vào detector.
    uav_points_in_ego = transform_cloud_to_ego(uav_points, transform)

    return FrameDetections(
        ego=detector.detect(ego_points),
        uav=detector.detect(uav_points_in_ego),
        agent_distance_m=float(np.linalg.norm(transform[:2, 3])),
        n_uav_points_used=count_points_in_range(uav_points_in_ego, detector.lidar_range),
    )
