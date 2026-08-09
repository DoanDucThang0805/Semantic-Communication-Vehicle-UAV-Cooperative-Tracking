"""Đọc dữ liệu V2U4Real từ đĩa và hiểu cấu trúc thư mục của nó.

* ``pcd``        -- đọc point cloud ``.pcd`` (qua thư viện chuẩn ``pypcd4``);
* ``annotation`` -- đọc nhãn ``.yaml`` thành :class:`AnnotatedObject`;
* ``layout``      -- biết dataset nằm ở đâu, ghép frame 2 agent theo timestamp;
* ``groundtruth`` -- gộp nhãn 2 agent thành tập vật thể có thật, dùng hình học
  thay vì ID (ID không nhất quán giữa 2 agent ở nhiều sequence).

Chỉ xử lý LiDAR Ouster, đúng phạm vi thí nghiệm đã khoá của dự án.
"""

from .annotation import (
    AnnotatedObject,
    load_yaml,
    object_centers,
    parse_objects,
    points_inside_box,
)
from .groundtruth import (
    DEDUPE_GATE_M,
    TruthObject,
    merge_ground_truth,
    nearest_truth,
)
from .layout import (
    DATASET_ROOT,
    EGO_AGENT,
    OUTPUT_ROOT,
    PROJECT_ROOT,
    UAV_AGENT,
    FramePair,
    available_splits,
    iter_paired_frames,
    longest_sequence,
    matching_yaml_path,
    paired_frames,
    sample_pcd,
    sequences,
)
from .pcd import PointCloud, decode_rgb_float, read_pcd, summarize

__all__ = [
    "DATASET_ROOT",
    "DEDUPE_GATE_M",
    "TruthObject",
    "merge_ground_truth",
    "nearest_truth",
    "EGO_AGENT",
    "OUTPUT_ROOT",
    "PROJECT_ROOT",
    "UAV_AGENT",
    "AnnotatedObject",
    "FramePair",
    "PointCloud",
    "available_splits",
    "decode_rgb_float",
    "iter_paired_frames",
    "load_yaml",
    "longest_sequence",
    "matching_yaml_path",
    "object_centers",
    "paired_frames",
    "parse_objects",
    "points_inside_box",
    "read_pcd",
    "sample_pcd",
    "sequences",
    "summarize",
]
