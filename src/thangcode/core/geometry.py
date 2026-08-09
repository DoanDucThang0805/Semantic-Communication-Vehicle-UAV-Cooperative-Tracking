"""Chuyển tọa độ điểm 3D từ hệ LiDAR của agent này sang hệ LiDAR của agent khác.

Dùng khi cần đưa dữ liệu của 2 agent (xe và UAV) về **chung 1 hệ quy chiếu**
để so sánh hay chồng lên nhau -- ví dụ bài toán cụ thể đang giải:
point cloud UAV đo được nằm trong hệ tọa độ riêng của UAV, muốn biết nó ứng
với vị trí nào trong hệ tọa độ của xe thì phải transform qua module này. Xem
ví dụ thực tế ở ``thangcode.scripts.check_transform`` (transform toàn bộ point
cloud UAV, rồi overlay lên point cloud xe để kiểm tra bằng mắt).

Cách dùng::

    transform = pose_to_pose(pose_uav, pose_ego)        # ma trận 4x4
    points_uav_trong_he_ego = transform_points(points_uav_xyz, transform)

Input là ``lidar_pose = [x, y, z, roll, yaw, pitch]`` (mét, độ) -- lấy thẳng
từ trường ``lidar_pose`` trong file YAML của mỗi agent, mô tả vị trí + hướng
của LiDAR đó trong không gian. Phép xoay theo thứ tự ZYX (yaw quanh Z trước,
rồi pitch quanh Y, rồi roll quanh X) -- đây là quy ước NED mà dataset V2U4Real
dùng, đã xác nhận đúng qua 2 nguồn độc lập trong
``tests/test_thangcode_geometry.py``: pipeline gốc (``rba_v2u.geometry``) và
source thật của tác giả (``V2U4Real/opencood/utils/transformation_utils.py``).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation


def pose_to_world(pose: list[float] | np.ndarray) -> np.ndarray:
    """Bước trung gian: đổi pose 6 số thành ma trận 4x4, dùng bên trong
    :func:`pose_to_pose`. Ít khi cần gọi hàm này trực tiếp -- muốn transform
    điểm từ agent này sang agent khác thì dùng thẳng ``pose_to_pose``.

    Args:
        pose: 6 số theo đúng thứ tự lidar_pose của V2U4Real, độ cho 3 góc.

    Returns:
        Ma trận 4x4: nhân với 1 điểm ở hệ tọa độ riêng của agent (dạng tọa độ
        thuần nhất) sẽ ra tọa độ điểm đó trong hệ world/global.
    """
    x, y, z, roll, yaw, pitch = (float(v) for v in pose)
    rotation = Rotation.from_euler("ZYX", [yaw, pitch, roll], degrees=True)
    transform = np.eye(4)
    transform[:3, :3] = rotation.as_matrix()
    transform[:3, 3] = [x, y, z]
    return transform


def pose_to_pose(
    source_pose: list[float] | np.ndarray,
    target_pose: list[float] | np.ndarray,
) -> np.ndarray:
    """Tính ma trận 4x4 để chuyển 1 điểm từ hệ tọa độ của ``source_pose``
    sang hệ tọa độ của ``target_pose``. Đây là hàm chính, dùng khi muốn biết
    "1 điểm mà agent A đo được thì tương ứng vị trí nào trong hệ của agent B".

    Ví dụ: muốn đưa point cloud UAV về hệ tọa độ của xe thì gọi
    ``pose_to_pose(pose_uav, pose_ego)``, rồi đem ma trận trả về truyền vào
    :func:`transform_points`.

    Args:
        source_pose: ``lidar_pose`` của agent đang chứa điểm cần chuyển đi.
        target_pose: ``lidar_pose`` của agent muốn quy điểm đó về.

    Returns:
        Ma trận 4x4 ``target_to_world^-1 @ source_to_world`` -- không nghịch
        đảo tường minh mà dùng ``np.linalg.solve`` cho ổn định số học.
    """
    source_to_world = pose_to_world(source_pose)
    target_to_world = pose_to_world(target_pose)
    return np.linalg.solve(target_to_world, source_to_world)


def transform_points(points_xyz: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """Áp ma trận 4x4 (lấy từ :func:`pose_to_pose`) lên 1 tập điểm để đổi
    chúng sang hệ tọa độ khác -- dùng cho cả point cloud (hàng chục nghìn
    điểm) lẫn 1 điểm đơn lẻ (tâm object).

    Args:
        points_xyz: Mảng điểm ``(N, 3)``, hệ tọa độ nguồn (trước transform).
        transform: Ma trận 4x4 từ :func:`pose_to_pose`.

    Returns:
        Mảng điểm ``(N, 3)`` mới, đã ở hệ tọa độ đích.
    """
    points_xyz = np.asarray(points_xyz, dtype=float)
    homogeneous = np.column_stack([points_xyz, np.ones(len(points_xyz))])
    return (transform @ homogeneous.T).T[:, :3]
