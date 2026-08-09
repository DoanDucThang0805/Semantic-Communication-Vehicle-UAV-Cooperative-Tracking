"""Đọc annotation V2U4Real từ file YAML đi kèm mỗi frame LiDAR.

Mỗi thời điểm đo của một agent có 2 file cùng tên timestamp::

    <sequence>/<agent>/ouster/1752740121.4.pcd        <- điểm phản xạ LiDAR
    <sequence>/<agent>/yaml/ouster/1752740121.4.yaml  <- pose + annotation

File YAML chứa ``lidar_pose`` (vị trí/hướng cảm biến), ``ego_speed``,
calibration camera, và quan trọng nhất là ``vehicles`` -- danh sách vật thể
được gắn nhãn. Module này chuyển ``vehicles`` thành các
:class:`AnnotatedObject` dễ dùng.

Hệ tọa độ: tâm object trong YAML nằm **cùng hệ LiDAR local của agent đó** với
các điểm trong file PCD tương ứng. Muốn so annotation của 2 agent với nhau thì
phải transform trước bằng ``thangcode.core.geometry``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml


@dataclass(frozen=True)
class AnnotatedObject:
    """Một vật thể được gắn nhãn trong một frame.

    Attributes:
        object_id: ID annotation trong sequence. Đây là metadata nhãn -- dùng
            để **chấm điểm**, không được đưa vào thuật toán association hay
            tracking (detector thật không có ID này).
        class_name: Loại vật thể, ví dụ ``Car``, ``Truck``, ``Cyclist``.
        center: Tâm bounding box ``[x, y, z]`` trong hệ LiDAR local, đơn vị mét.
        dimensions: Kích thước đầy đủ ``[length, width, height]``, đơn vị mét.
        yaw_rad: Góc quay quanh trục z, radian.
        speed_mps: Tốc độ ghi trong nhãn (m/s); ``None`` nếu YAML không có.
    """

    object_id: str
    class_name: str
    center: np.ndarray
    dimensions: np.ndarray
    yaw_rad: float
    speed_mps: float | None


def load_yaml(path: Path) -> dict:
    """Đọc YAML và bảo đảm nút gốc là một mapping.

    Dùng ``yaml.safe_load`` để không thực thi Python object tùy ý có thể nằm
    trong YAML không đáng tin cậy.

    Raises:
        ValueError: Nếu nội dung gốc của YAML không phải dictionary.
    """
    with Path(path).open("r", encoding="utf-8") as stream:
        content = yaml.safe_load(stream)
    if not isinstance(content, dict):
        raise ValueError(f"YAML root must be a mapping: {path}")
    return content


def parse_objects(content: dict) -> list[AnnotatedObject]:
    """Chuyển trường ``vehicles`` trong YAML thành danh sách object.

    Một annotation V2U4Real có dạng::

        vehicles:
          '38':
            location: [x, y, z]
            center: [dx, dy, dz]
            extent: [length, width, height]
            angle: [roll, yaw, pitch]
            obj_type: Car
            speed: 21.7

    Tâm box thực tế là ``location + center``. Theo convention V2U4Real/OpenCOOD,
    yaw nằm ở ``angle[1]`` và tính bằng độ, nên hàm đổi sang radian.

    Annotation thiếu vector bắt buộc hoặc sai shape sẽ bị bỏ qua thay vì làm
    hỏng cả frame.

    Raises:
        ValueError: Nếu ``vehicles`` tồn tại nhưng không phải mapping.
    """
    objects: list[AnnotatedObject] = []
    vehicles = content.get("vehicles", {}) or {}
    if not isinstance(vehicles, dict):
        raise ValueError("YAML field 'vehicles' must be a mapping")

    for object_id, item in vehicles.items():
        if not isinstance(item, dict):
            continue
        try:
            location = np.asarray(item["location"], dtype=float)
            center_offset = np.asarray(item.get("center", [0.0, 0.0, 0.0]), dtype=float)
            dimensions = np.asarray(item["extent"], dtype=float)
            angles = np.asarray(item["angle"], dtype=float)
        except (KeyError, TypeError, ValueError):
            continue
        if any(
            array.shape != (3,)
            for array in (location, center_offset, dimensions, angles)
        ):
            continue

        speed = item.get("speed")
        objects.append(
            AnnotatedObject(
                object_id=str(object_id),
                class_name=str(item.get("obj_type", "unknown")),
                center=location + center_offset,
                dimensions=dimensions,
                yaw_rad=math.radians(float(angles[1])),
                speed_mps=None if speed is None else float(speed),
            )
        )
    return objects


def object_centers(objects: list[AnnotatedObject]) -> np.ndarray:
    """Gom tâm của một danh sách object thành mảng ``(N, 3)``.

    Trả về mảng rỗng đúng shape khi danh sách trống, để nơi gọi không phải
    xử lý trường hợp đặc biệt trước khi đưa vào association/transform.
    """
    if not objects:
        return np.zeros((0, 3), dtype=float)
    return np.array([obj.center for obj in objects], dtype=float)


def points_inside_box(xyz: np.ndarray, obj: AnnotatedObject) -> int:
    """Đếm số điểm LiDAR nằm trong một bounding box có hướng yaw.

    Cách kiểm tra: đưa gốc về tâm box, quay ngược ``-yaw`` để các cạnh box
    song song với trục, rồi so ``abs(local) <= dimensions / 2``.

    Đây là phép kiểm tra trực quan cho việc ghép PCD/YAML, không phải metric
    detector: vật thể bị che khuất hoặc phản xạ kém vẫn có thể có rất ít điểm
    dù box hoàn toàn đúng.
    """
    valid_xyz = xyz[np.isfinite(xyz).all(axis=1)]
    cosine = math.cos(obj.yaw_rad)
    sine = math.sin(obj.yaw_rad)
    local_to_lidar = np.array(
        [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]]
    )
    # Với vector hàng, nhân bên phải bằng R tương đương R.T @ v cho vector cột,
    # tức đúng phép quay ngược cần dùng ở đây.
    local = (valid_xyz - obj.center) @ local_to_lidar
    inside = np.all(np.abs(local) <= obj.dimensions / 2.0 + 1e-9, axis=1)
    return int(inside.sum())
