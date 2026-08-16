"""checkpoint_loader.py — Nạp checkpoint PointPillar late-fusion chính thức.

Thuộc: Nhóm 0, WI-0.1 (work_breakdown.md).
Định nghĩa/công thức gốc: bản thảo mục 3.1 — "The implementation reuses the
official V2U4Real PointPillar late-fusion checkpoint. The two agents
therefore use shared weights omega; they are not separately trained
detectors."

Vai trò:
    Đọc cấu hình (hypes) và trọng số của checkpoint PointPillar chính thức,
    dựng model ở chế độ suy luận. Đây là bước nền cho WI-1.1
    (detector_export.py) — nơi model này được chạy trên từng agent để sinh
    detection cache.

    KHÔNG huấn luyện lại detector ở bất kỳ đâu trong dự án (bản thảo mục
    3.1 và hướng dẫn tối ưu tài nguyên mục 1, quyết định 1) — module này chỉ
    load và đặt model về chế độ eval.

Phụ thuộc module nội bộ:
    main_code.core.paths (định vị thư mục checkpoint và file cấu hình),
    main_code.data.opencood_bootstrap (chuẩn bị import opencood).

Không được phụ thuộc ngược:
    Không subpackage nào ngoài main_code.data được import module này —
    tracking/features/labels/policy không được biết gì về detector hay
    opencood (feature_plan.md mục 0).

Ràng buộc dữ liệu:
    Không áp dụng — module không đọc dữ liệu sequence, chỉ đọc checkpoint.
    Trọng số dùng chung cho cả agent 1 và agent 2 (shared weights).

Tác dụng phụ:
    Gọi bootstrap_opencood() (chèn sys.path, vá matplotlib) và đọc file từ
    đĩa. Không ghi gì ra đĩa, không sửa checkpoint.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from main_code.core.paths import (
    resolve_detector_checkpoint_dir,
    resolve_model_config_path,
)
from main_code.data.opencood_bootstrap import bootstrap_opencood

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LoadedDetector:
    """Detector PointPillar đã nạp trọng số, kèm siêu dữ liệu để truy vết.

    Ràng buộc:
        `model` đã ở chế độ eval và đã chuyển sang `device`. Không được gọi
        bất kỳ hàm huấn luyện nào lên nó (bản thảo mục 3.1: tái sử dụng
        checkpoint, không huấn luyện lại).
    """

    model: Any
    """Đối tượng model của opencood (lớp PointPillar), đã ở chế độ eval."""

    hypes: dict[str, Any]
    """Toàn bộ cấu hình đọc từ file YAML của checkpoint (preprocess,
    postprocess, anchor... — WI-1.1 cần để chạy đúng pipeline chính thức)."""

    epoch: int
    """Số epoch của trọng số được nạp, do opencood suy ra từ tên file
    `net_epochN.pth`. Ghi lại để báo cáo tái lập được."""

    model_dir: Path
    """Thư mục checkpoint đã dùng."""

    config_path: Path
    """File YAML cấu hình đã dùng (có thể là `config.yaml` hoặc tên khác
    do model zoo đặt — xem resolve_model_config_path)."""

    device: str
    """Thiết bị model đang nằm trên đó ("cpu" hoặc "cuda")."""


def load_detector_hypes(model_dir: Path | None = None) -> dict[str, Any]:
    """Đọc cấu hình (hypes) của checkpoint PointPillar từ file YAML.

    Dùng `opencood.hypes_yaml.yaml_utils.load_yaml` với đường dẫn tường minh
    (tham số `opt=None`), nên KHÔNG cần nhân bản file cấu hình thành
    `config.yaml` như quy ước mặc định của opencood — tránh có hai bản cấu
    hình dễ lệch nhau về sau.

    Tham số:
        model_dir: Thư mục checkpoint. Mặc định (None) sẽ tự tìm bằng
            resolve_detector_checkpoint_dir().

    Trả về:
        Dict cấu hình đầy đủ của model (các khóa chính: model, preprocess,
        postprocess, fusion, lidar_type...).

    Ngoại lệ:
        FileNotFoundError / ValueError: lan truyền từ resolve_* nếu không
            định vị được thư mục checkpoint hoặc file cấu hình.
    """
    bootstrap_opencood()
    from opencood.hypes_yaml import yaml_utils

    thu_muc = model_dir if model_dir is not None else resolve_detector_checkpoint_dir()
    duong_dan_config = resolve_model_config_path(thu_muc)
    return yaml_utils.load_yaml(str(duong_dan_config), None)


def load_pretrained_detector(
    model_dir: Path | None = None,
    device: str = "cpu",
) -> LoadedDetector:
    """Dựng model PointPillar và nạp trọng số đã huấn luyện sẵn, ở chế độ eval.

    Quy trình đúng theo opencood chính thức:
        1. Đọc hypes từ YAML của checkpoint.
        2. `train_utils.create_model(hypes)` dựng kiến trúc PointPillar.
        3. `train_utils.load_saved_model(model_dir, model)` nạp file
           `net_epochN.pth` có N lớn nhất trong thư mục.
        4. Chuyển model sang `device` và gọi `.eval()`.

    Tham số:
        model_dir: Thư mục checkpoint. Mặc định (None) tự tìm bằng
            resolve_detector_checkpoint_dir().
        device: "cpu" hoặc "cuda". Mặc định "cpu" để hàm chạy được cả trên
            máy không có GPU (ví dụ khi chạy test); WI-1.1 sẽ truyền "cuda".

    Trả về:
        LoadedDetector — model đã sẵn sàng suy luận, kèm hypes/epoch/đường
        dẫn để ghi vào báo cáo tái lập.

    Ngoại lệ:
        FileNotFoundError / ValueError: nếu không định vị được checkpoint
            hoặc file cấu hình.
        AssertionError: lan truyền từ `load_saved_model` nếu thư mục
            checkpoint không tồn tại.

    Ràng buộc:
        Model trả về CHỈ dùng để suy luận. Cả agent 1 và agent 2 dùng chung
        đúng đối tượng model này (shared weights — bản thảo mục 3.1), không
        tạo hai model riêng.
    """
    bootstrap_opencood()
    from opencood.tools import train_utils

    thu_muc = model_dir if model_dir is not None else resolve_detector_checkpoint_dir()
    duong_dan_config = resolve_model_config_path(thu_muc)
    hypes = load_detector_hypes(thu_muc)

    model = train_utils.create_model(hypes)
    epoch, model = train_utils.load_saved_model(str(thu_muc), model)

    model.to(device)
    model.eval()

    logger.info(
        "Đã nạp detector PointPillar: epoch=%d, device=%s, config=%s",
        epoch,
        device,
        duong_dan_config.name,
    )
    return LoadedDetector(
        model=model,
        hypes=hypes,
        epoch=int(epoch),
        model_dir=thu_muc,
        config_path=duong_dan_config,
        device=device,
    )
