"""Logic lõi của bài toán -- thuần tính toán, không đọc/ghi đĩa.

Chuỗi xử lý đi theo đúng thứ tự này:

1. ``geometry``    -- đưa quan sát của UAV về hệ tọa độ của xe;
2. ``association`` -- xác định object nào của UAV là cùng vật thể với object
   nào của xe (và quan trọng hơn: object nào **chỉ** UAV thấy);
3. ``tracking``    -- theo dõi từng vật thể qua thời gian, duy trì "niềm tin"
   của xe gồm vị trí, độ bất định và thời gian kể từ tin UAV gần nhất.
"""

from .association import (
    DEFAULT_GATE_M,
    AssociationResult,
    associate_objects,
    center_distance_matrix,
)
from .geometry import pose_to_pose, pose_to_world, transform_points
from .tracking import NEVER_UPDATED_EXTERNALLY, KalmanTracker, Track

__all__ = [
    "DEFAULT_GATE_M",
    "NEVER_UPDATED_EXTERNALLY",
    "AssociationResult",
    "KalmanTracker",
    "Track",
    "associate_objects",
    "center_distance_matrix",
    "pose_to_pose",
    "pose_to_world",
    "transform_points",
]
