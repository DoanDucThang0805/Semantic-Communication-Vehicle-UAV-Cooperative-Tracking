"""Chạy detector chính thức để sinh quan sát -- hiện thực mục 3.1 bản thảo.

* ``voxelize``    -- gom điểm vào lưới ô (thay ``spconv``, vốn không có wheel
  cho ARM); phép biến đổi tất định, không tham gia tính toán mạng;
* ``pointpillar`` -- nạp checkpoint PointPillar late-fusion chính thức, chạy
  riêng cho từng agent với **cùng bộ trọng số**, hậu xử lý singleton và trả về
  hộp **trước khi** hợp nhất chéo agent.

Khác biệt cốt lõi so với phần trước của dự án: quan sát không còn lấy từ nhãn
(``annotation_proxy``) mà từ detector thật, đúng công thức ``Z = g_ω(X)``.
"""

from .pointpillar import Detections, PointPillarDetector
from .voxelize import PillarVoxelizer, VoxelBatch

__all__ = [
    "Detections",
    "PillarVoxelizer",
    "PointPillarDetector",
    "VoxelBatch",
]
