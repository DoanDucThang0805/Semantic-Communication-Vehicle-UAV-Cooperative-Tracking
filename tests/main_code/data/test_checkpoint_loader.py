"""test_checkpoint_loader.py — Kiểm tra WI-0.1 (nạp checkpoint PointPillar).

Thuộc: Nhóm 0, WI-0.1 (work_breakdown.md).

Vai trò:
    Xác nhận điều kiện qua của WI-0.1: dựng được model PointPillar từ
    checkpoint chính thức và nạp đúng trọng số đã huấn luyện (không phải
    trọng số khởi tạo ngẫu nhiên), đồng thời bản vá tương thích matplotlib
    trong opencood_bootstrap thực sự làm opencood import được.

    Các test này cần checkpoint thật trên đĩa nên sẽ tự bỏ qua (skip) nếu
    không tìm thấy — để bộ test vẫn chạy được trên máy chưa tải model zoo.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from main_code.core import paths  # noqa: E402
from main_code.data.checkpoint_loader import (  # noqa: E402
    load_detector_hypes,
    load_pretrained_detector,
)
from main_code.data.opencood_bootstrap import bootstrap_opencood  # noqa: E402


def _bo_qua_neu_thieu_checkpoint() -> Path:
    """Trả về thư mục checkpoint, hoặc skip test nếu máy chưa có checkpoint."""
    try:
        return paths.resolve_detector_checkpoint_dir()
    except (FileNotFoundError, ValueError) as loi:
        pytest.skip(f"Không có checkpoint PointPillar trên máy này: {loi}")


def test_bootstrap_giup_import_duoc_opencood() -> None:
    """Sau bootstrap, các module opencood cần dùng phải import được.

    Trong đó `base_postprocessor` là module vốn vỡ vì matplotlib.cm.get_cmap
    đã bị gỡ — test này chính là bằng chứng bản vá hoạt động (module đó sẽ
    cần cho WI-1.3 gt_extractor).
    """
    bootstrap_opencood()

    from opencood.data_utils.post_processor.base_postprocessor import (  # noqa: F401
        BasePostprocessor,
    )
    from opencood.hypes_yaml import yaml_utils  # noqa: F401
    from opencood.tools import train_utils  # noqa: F401


def test_bootstrap_goi_nhieu_lan_khong_loi() -> None:
    """bootstrap_opencood phải idempotent (gọi lặp không cộng dồn/không lỗi)."""
    bootstrap_opencood()
    bootstrap_opencood()
    so_lan_xuat_hien = sys.path.count(str(paths.V2U4REAL_REPO_DIR))
    assert so_lan_xuat_hien == 1


def test_load_hypes_doc_dung_cau_hinh_point_pillar() -> None:
    """hypes đọc từ checkpoint phải là cấu hình PointPillar late-fusion, LiDAR Ouster."""
    _bo_qua_neu_thieu_checkpoint()
    hypes = load_detector_hypes()

    assert hypes["model"]["core_method"] == "point_pillar"
    assert hypes["fusion"]["core_method"] == "LateFusionDataset"
    # Ràng buộc phạm vi dự án: chỉ xử lý Ouster (feature_plan.md mục 0).
    assert hypes["lidar_type"] == "ouster"


def test_load_detector_nap_dung_trong_so_da_huan_luyen() -> None:
    """Model phải nạp được trọng số thật từ net_epochN.pth, ở chế độ eval.

    Kiểm tra "trọng số thật" bằng cách so với một model dựng mới chưa nạp
    trọng số: nếu hai bên bằng nhau thì việc nạp đã không có tác dụng.
    """
    _bo_qua_neu_thieu_checkpoint()
    import torch

    from opencood.tools import train_utils

    detector = load_pretrained_detector(device="cpu")

    assert detector.epoch > 0
    assert detector.device == "cpu"
    assert detector.model.training is False, "Model phải ở chế độ eval"

    model_chua_nap = train_utils.create_model(detector.hypes)
    trong_so_da_nap = detector.model.pillar_vfe.pfn_layers[0].linear.weight
    trong_so_ngau_nhien = model_chua_nap.pillar_vfe.pfn_layers[0].linear.weight
    assert not torch.allclose(trong_so_da_nap, trong_so_ngau_nhien), (
        "Trọng số sau khi nạp trùng với trọng số khởi tạo ngẫu nhiên — "
        "nghĩa là load_saved_model đã không nạp được checkpoint."
    )


def test_load_detector_ghi_lai_duong_dan_de_truy_vet() -> None:
    """LoadedDetector phải ghi lại model_dir/config_path để báo cáo tái lập được."""
    thu_muc = _bo_qua_neu_thieu_checkpoint()
    detector = load_pretrained_detector(device="cpu")

    assert detector.model_dir == thu_muc
    assert detector.config_path.is_file()
    assert detector.config_path.suffix == ".yaml"
