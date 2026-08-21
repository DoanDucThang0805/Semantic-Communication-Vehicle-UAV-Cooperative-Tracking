from __future__ import annotations

import math

import numpy as np
from scipy.spatial.transform import Rotation


def pose_to_world(pose: list[float] | np.ndarray) -> np.ndarray:
    """Match the V2U4Real/OpenCOOD NED pose convention.

    Pose order is [x, y, z, roll, yaw, pitch] in degrees. Rotation uses ZYX
    with [yaw, pitch, roll], matching the official transformation utility.
    """
    x, y, z, roll, yaw, pitch = [float(v) for v in pose]
    rotation = Rotation.from_euler(
        "ZYX", [yaw, pitch, roll], degrees=True
    ).as_matrix()
    transform = np.eye(4)
    transform[:3, :3] = rotation
    transform[:3, 3] = [x, y, z]
    return transform


def pose_to_pose(
    source_pose: list[float] | np.ndarray,
    target_pose: list[float] | np.ndarray,
) -> np.ndarray:
    source_to_world = pose_to_world(source_pose)
    target_to_world = pose_to_world(target_pose)
    return np.linalg.solve(target_to_world, source_to_world)


def transform_center_yaw(
    center: np.ndarray, yaw_rad: float, transform: np.ndarray
) -> tuple[np.ndarray, float]:
    point = np.r_[np.asarray(center, dtype=float), 1.0]
    transformed = (transform @ point)[:3]
    heading = transform[:3, :3] @ np.array(
        [math.cos(yaw_rad), math.sin(yaw_rad), 0.0]
    )
    transformed_yaw = math.atan2(heading[1], heading[0])
    return transformed, wrap_angle(transformed_yaw)


def wrap_angle(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def center_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(a)[:2] - np.asarray(b)[:2]))

