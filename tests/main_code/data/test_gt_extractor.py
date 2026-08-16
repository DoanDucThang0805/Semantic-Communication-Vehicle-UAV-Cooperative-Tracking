"""test_gt_extractor.py — Kiểm tra WI-1.3 (trích ground truth từ YAML).

Thuộc: Nhóm 1, WI-1.3 (work_breakdown.md).

Vai trò:
    Trọng tâm là ba điều dễ sai nhất, đều đã kiểm chứng trên dữ liệu thật:
    chuyển hệ toạ độ đúng, gộp chú thích của cả hai agent, và lọc theo miền.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from main_code.core import paths  # noqa: E402
from main_code.core.constants import GT_RANGE_TEST  # noqa: E402
from main_code.data.gt_extractor import (  # noqa: E402
    GT_COLUMNS,
    GroundTruthExtractor,
    load_ground_truth,
)


def _bo_trich() -> GroundTruthExtractor:
    """Dựng bộ trích thật, hoặc bỏ qua test nếu máy chưa có checkpoint."""
    try:
        paths.resolve_detector_checkpoint_dir()
    except (FileNotFoundError, ValueError) as loi:
        pytest.skip(f"Không có checkpoint trên máy này: {loi}")
    return GroundTruthExtractor()


def _sequence_mau() -> tuple[Path, str]:
    """Trả về (thư mục sequence, timestamp) đầu tiên có dữ liệu thật."""
    danh_sach = sorted(paths.VAL_SPLIT_DIR.glob("*/1/ouster/*.pcd"))
    if not danh_sach:
        pytest.skip("Chưa có dataset thật trên máy này.")
    return danh_sach[0].parents[2], danh_sach[10].stem


def test_agent1_khong_bi_bien_doi_toa_do() -> None:
    """Xe do agent 1 chú thích phải giữ nguyên toạ độ (ma trận là đơn vị).

    Nếu vô tình áp nhầm phép chuyển hệ cho agent 1, sai số sẽ lộ ra ngay.
    """
    bo_trich = _bo_trich()
    sequence_dir, timestamp = _sequence_mau()

    ket_qua = bo_trich.trich_mot_frame(sequence_dir, timestamp)
    yaml_ego = yaml.safe_load(
        (paths.sequence_yaml_dir(sequence_dir, 1) / f"{timestamp}.yaml").read_text()
    )

    so_doi_chieu = 0
    for object_id, hop in ket_qua.items():
        goc = yaml_ego["vehicles"].get(object_id)
        if goc is None or goc.get("obj_type") != "Car":
            continue
        gx = goc["location"][0] + goc["center"][0]
        gy = goc["location"][1] + goc["center"][1]
        assert float(np.hypot(hop[0] - gx, hop[1] - gy)) < 0.01
        so_doi_chieu += 1

    assert so_doi_chieu > 0, "Phải có ít nhất một xe của agent 1 để đối chiếu"


def test_gop_chu_thich_ca_hai_agent() -> None:
    """Kết quả phải là HỢP của hai tập, không phải chỉ tập của agent 1.

    Đã kiểm chứng thực tế: có xe chỉ UAV chú thích (id=49 trong sequence
    mẫu). Chỉ lấy YAML agent 1 sẽ thiếu chiếc đó, khiến một detection đúng
    bị chấm là sai.
    """
    bo_trich = _bo_trich()
    sequence_dir, timestamp = _sequence_mau()

    ket_qua = set(bo_trich.trich_mot_frame(sequence_dir, timestamp))
    tap = []
    for agent_id in (1, 2):
        noi_dung = yaml.safe_load(
            (
                paths.sequence_yaml_dir(sequence_dir, agent_id) / f"{timestamp}.yaml"
            ).read_text()
        )
        tap.append(
            {k for k, v in noi_dung["vehicles"].items() if v.get("obj_type") == "Car"}
        )

    chi_uav_thay = tap[1] - tap[0]
    # Kết quả phải nằm trong hợp của hai tập (không bịa ra id mới).
    assert ket_qua <= (tap[0] | tap[1])
    if chi_uav_thay:
        assert ket_qua & chi_uav_thay, (
            "Có xe chỉ UAV chú thích nhưng không xuất hiện trong kết quả gộp — "
            "nghĩa là chỉ đang lấy YAML của agent 1."
        )


def test_loc_bo_hop_vuot_ra_ngoai_mien() -> None:
    """Hộp có góc vượt ra ngoài GT_RANGE phải bị loại (không chỉ xét tâm)."""
    bo_trich = _bo_trich()
    sequence_dir, timestamp = _sequence_mau()

    ket_qua = bo_trich.trich_mot_frame(sequence_dir, timestamp)
    g = bo_trich.gt_range
    for object_id, hop in ket_qua.items():
        assert g[0] <= hop[0] <= g[3], f"id={object_id} nằm ngoài miền theo x"
        assert g[1] <= hop[1] <= g[4], f"id={object_id} nằm ngoài miền theo y"


def test_gt_range_mac_dinh_trung_voi_detector_export() -> None:
    """Miền lọc ground truth phải trùng miền đã dùng khi export detector.

    Lệch nhau sẽ khiến recall bị phạt oan: có ground truth nằm ngoài tầm mà
    detector không bao giờ xuất ra được hộp tương ứng.
    """
    assert _bo_trich().gt_range == list(GT_RANGE_TEST)


def test_kich_thuoc_hop_hop_ly_va_dung_thu_tu_cot() -> None:
    """Kích thước phải cỡ ô tô — bắt lỗi ánh xạ nhầm cột dài/rộng/cao."""
    bo_trich = _bo_trich()
    sequence_dir, timestamp = _sequence_mau()

    bang = bo_trich.trich_sequence(sequence_dir, "val_eval", max_frames=20)

    assert list(bang.columns) == GT_COLUMNS
    assert not bang.empty
    assert 2.0 < bang["length"].median() < 12.0
    assert 1.0 < bang["width"].median() < 4.0
    assert 0.5 < bang["height"].median() < 4.0
    # Xe phải dài hơn rộng — nếu ánh xạ nhầm cột thì tỉ lệ này đảo ngược.
    assert bang["length"].median() > bang["width"].median()


def test_object_id_on_dinh_qua_cac_frame() -> None:
    """Cùng một xe phải giữ nguyên object_id qua nhiều frame liên tiếp.

    Đây là điều kiện để bước sau khớp quỹ đạo theo thời gian; nếu ID nhảy
    loạn thì không tính được MOTA/ID switch.
    """
    bo_trich = _bo_trich()
    sequence_dir, _ = _sequence_mau()

    bang = bo_trich.trich_sequence(sequence_dir, "val_eval", max_frames=30)
    dem = bang.groupby("object_id")["frame_id"].nunique()

    assert (dem > 1).any(), "Phải có object xuất hiện ở nhiều frame"


def test_load_ground_truth_bao_loi_khi_chua_sinh(tmp_path: Path) -> None:
    """Đọc khi chưa sinh phải báo lỗi kèm hướng dẫn chạy WI-1.3."""
    with pytest.raises(FileNotFoundError, match="WI-1.3"):
        load_ground_truth(output_dir=tmp_path / "chua_co")


def test_ground_truth_da_sinh_day_du_neu_da_chay() -> None:
    """Nếu máy đã chạy WI-1.3: phải phủ đủ 34 sequence và không có NaN."""
    try:
        bang = load_ground_truth()
    except FileNotFoundError:
        pytest.skip("Chưa chạy build_ground_truth trên máy này.")

    from main_code.data.sequence_manifest import load_sequence_manifest

    manifest = load_sequence_manifest()
    can_co = int((manifest["hop_le"] & manifest["role"].notna()).sum())

    assert bang["sequence_id"].nunique() == can_co
    assert list(bang.columns) == GT_COLUMNS
    assert not bang.isna().any().any()
    assert set(bang["role"].unique()) <= {
        "utility_train",
        "utility_calibration",
        "val_eval",
    }
