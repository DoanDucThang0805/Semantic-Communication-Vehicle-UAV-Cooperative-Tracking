"""Chạy detector để sinh quan sát -- hiện thực mục 3.1 bản thảo.

Toàn bộ đường đi từ point cloud tới hộp 3D được viết trong gói này, **không
import gì từ repo ``V2U4Real``**:

* ``config``      -- đọc YAML của checkpoint, dẫn xuất grid_size/anchor/GT_RANGE;
* ``voxelize``    -- gom điểm vào lưới ô (thay ``spconv``, vốn không có wheel
  cho ARM); phép biến đổi tất định, không tham gia tính toán mạng;
* ``model``       -- kiến trúc PointPillar (PillarVFE, scatter, BEV backbone);
* ``boxes``       -- hình học hộp 3D: đỉnh, lọc, NMS trên đa giác có hướng;
* ``postprocess`` -- sinh anchor, giải mã độ lệch thành hộp, lọc theo miền;
* ``pointpillar`` -- nối tất cả lại, nạp checkpoint chính thức và chạy suy luận
  riêng cho từng agent với **cùng bộ trọng số**;
* ``cache``       -- đọc lại kết quả detector đã lưu ra đĩa, để các bước sau
  không phải chạy lại mạng;
* ``pipeline``    -- chạy trọn mục 3.1 cho một frame: đọc point cloud 2 agent,
  **đưa point cloud UAV về hệ tọa độ xe trước khi vào detector**, rồi trả hộp
  của từng agent (chưa hợp nhất).

Khác biệt cốt lõi so với phần trước của dự án: quan sát không còn lấy từ nhãn
(``annotation_proxy``) mà từ detector thật, đúng công thức ``Z = g_ω(X)``.
"""

from .cache import CachedFrame, DetectionCache
from .config import GT_RANGE_TEST, GT_RANGE_TRAIN_VAL, load_detector_config
from .model import PointPillar
from .pipeline import (
    FrameDetections,
    count_points_in_range,
    detect_frame,
    load_points_xyzi,
    transform_cloud_to_ego,
)
from .pointpillar import Detections, PointPillarDetector
from .voxelize import PillarVoxelizer, VoxelBatch

__all__ = [
    "GT_RANGE_TEST",
    "GT_RANGE_TRAIN_VAL",
    "CachedFrame",
    "DetectionCache",
    "Detections",
    "FrameDetections",
    "count_points_in_range",
    "detect_frame",
    "load_points_xyzi",
    "transform_cloud_to_ego",
    "PillarVoxelizer",
    "PointPillar",
    "PointPillarDetector",
    "VoxelBatch",
    "load_detector_config",
]
