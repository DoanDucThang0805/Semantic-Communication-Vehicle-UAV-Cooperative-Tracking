"""Đọc cấu hình đi kèm checkpoint và dẫn xuất các tham số phụ thuộc.

Viết riêng cho ``thangcode`` thay vì gọi ``opencood.hypes_yaml.yaml_utils``.

File YAML của checkpoint chỉ ghi tham số gốc (kích thước voxel, miền LiDAR,
kích thước anchor...). Một số tham số khác **suy ra được** từ chúng và bắt buộc
phải có trước khi dựng mạng:

* ``grid_size``  -- số ô lưới BEV theo x/y/z, cho ``PointPillarScatter``;
* ``W``/``H``/``D`` và ``vw``/``vh``/``vd`` -- cho bước sinh anchor.

Ngoài ra ``GT_RANGE`` (miền giữ lại hộp dự đoán) không nằm trong file YAML mà
được chèn lúc chạy tuỳ chế độ. Giá trị chép nguyên từ
``V2U4Real/opencood/data_utils/datasets/__init__.py``.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import yaml

# Miền giữ lại hộp dự đoán. Val giữ toàn bộ tầm LiDAR; test thu hẹp phía sau xe
# vì vùng đó ít được đánh giá.
GT_RANGE_TRAIN_VAL = [-100.8, -80, -4, 100.8, 80, 4]
GT_RANGE_TEST = [-15, -80, -4, 100, 80, 4]

_TEST_MODES = {"test", "predict", "inference"}


def resolve_config_path(model_dir: Path, config_name: str | None = None) -> Path:
    """Tìm file cấu hình đi kèm checkpoint.

    Chấp nhận cả ``config.yaml`` (tên chuẩn của opencood) lẫn tên khác, miễn là
    trong thư mục chỉ có duy nhất một file ``.yaml``.
    """
    model_dir = Path(model_dir)
    if config_name:
        path = model_dir / config_name
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    default = model_dir / "config.yaml"
    if default.is_file():
        return default
    candidates = sorted(model_dir.glob("*.yaml"))
    if len(candidates) != 1:
        raise FileNotFoundError(
            f"Không xác định được file cấu hình trong {model_dir}: {candidates}"
        )
    return candidates[0]


def load_detector_config(config_path: Path, mode: str = "test") -> dict:
    """Đọc YAML của checkpoint và bổ sung các tham số dẫn xuất.

    Args:
        config_path: File cấu hình trong thư mục checkpoint.
        mode: ``"test"`` hoặc ``"val"``; quyết định ``GT_RANGE``.

    Returns:
        Dict cấu hình đã đủ để dựng mạng và hậu xử lý.

    Raises:
        ValueError: Nếu checkpoint không phải cấu hình late-fusion -- mục 3.1
            bản thảo yêu cầu đúng loại này.
    """
    with Path(config_path).open("r", encoding="utf-8") as stream:
        params = yaml.safe_load(stream)

    core_method = str(params.get("fusion", {}).get("core_method", ""))
    if "late" not in core_method.lower():
        raise ValueError(
            f"Checkpoint không phải late-fusion (fusion.core_method={core_method!r}). "
            "Mục 3.1 bản thảo yêu cầu đúng checkpoint late-fusion."
        )

    lidar_range = params["preprocess"]["cav_lidar_range"]
    voxel_size = params["preprocess"]["args"]["voxel_size"]

    grid_size = np.round(
        (np.array(lidar_range[3:6]) - np.array(lidar_range[0:3])) / np.array(voxel_size)
    ).astype(np.int64)
    params["model"]["args"]["point_pillar_scatter"]["grid_size"] = grid_size

    anchor_args = params["postprocess"]["anchor_args"]
    anchor_args["vw"], anchor_args["vh"], anchor_args["vd"] = voxel_size
    anchor_args["W"] = math.ceil((lidar_range[3] - lidar_range[0]) / voxel_size[0])
    anchor_args["H"] = math.ceil((lidar_range[4] - lidar_range[1]) / voxel_size[1])
    anchor_args["D"] = math.ceil((lidar_range[5] - lidar_range[2]) / voxel_size[2])

    params["postprocess"]["GT_RANGE"] = (
        GT_RANGE_TEST if mode.lower() in _TEST_MODES else GT_RANGE_TRAIN_VAL
    )
    return params
