"""test_detector_export.py — Kiểm tra WI-1.1 (export detector + cache).

Thuộc: Nhóm 1, WI-1.1 (work_breakdown.md).

Vai trò:
    Kiểm tra phần logic không cần GPU (chuyển hộp thành bảng, ghi nguyên tử,
    liệt kê frame), cộng một test chạy thật quy mô nhỏ và một test kiểm tra
    cache đầy đủ nếu máy đã chạy export.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from main_code.core import paths  # noqa: E402
from main_code.data.detector_export import (  # noqa: E402
    CACHE_DIRNAME,
    DETECTION_COLUMNS,
    SUMMARY_FILENAME,
    SequenceExportStats,
    _ghi_nguyen_tu,
    _hop_thanh_bang,
)
from main_code.data.sequence_manifest import liet_ke_frame_dung_duoc  # noqa: E402


def _hop_vuong(tam_x: float, tam_y: float, dai: float, rong: float, cao: float):
    """Dựng 8 góc của một hộp thẳng trục (yaw = 0) để kiểm tra ánh xạ cột.

    Thứ tự góc theo quy ước của `box_utils.corner_to_center`: 4 góc mặt trên
    trước (theo chiều kim đồng hồ), rồi 4 góc mặt dưới tương ứng.
    """
    nx, ny, nz = dai / 2, rong / 2, cao / 2
    return np.array(
        [
            [
                [tam_x + nx, tam_y + ny, +nz],
                [tam_x + nx, tam_y - ny, +nz],
                [tam_x - nx, tam_y - ny, +nz],
                [tam_x - nx, tam_y + ny, +nz],
                [tam_x + nx, tam_y + ny, -nz],
                [tam_x + nx, tam_y - ny, -nz],
                [tam_x - nx, tam_y - ny, -nz],
                [tam_x - nx, tam_y + ny, -nz],
            ]
        ],
        dtype=np.float32,
    )


def test_hop_thanh_bang_anh_xa_dung_dai_rong_cao() -> None:
    """Cột length/width/height phải đúng, không lẫn lộn thứ tự h-w-l.

    `corner_to_center(order='hwl')` trả về [x, y, z, h, w, l, yaw]; nếu ánh
    xạ nhầm thì xe dài 5 m sẽ thành "cao 5 m" — sai lệch này rất khó phát
    hiện ở các bước sau nên phải chốt bằng test.
    """
    try:
        from main_code.data.opencood_bootstrap import bootstrap_opencood

        bootstrap_opencood()
    except FileNotFoundError as loi:
        pytest.skip(f"Không có repo V2U4Real: {loi}")

    goc = _hop_vuong(tam_x=10.0, tam_y=-3.0, dai=5.0, rong=2.0, cao=1.5)
    cac_dong = _hop_thanh_bang(
        goc, np.array([0.9], np.float32), "seq_a", "utility_train", 7, "1752740121.4", 2
    )

    assert len(cac_dong) == 1
    dong = cac_dong[0]
    assert dong["x"] == pytest.approx(10.0, abs=1e-3)
    assert dong["y"] == pytest.approx(-3.0, abs=1e-3)
    assert dong["length"] == pytest.approx(5.0, abs=1e-3)
    assert dong["width"] == pytest.approx(2.0, abs=1e-3)
    assert dong["height"] == pytest.approx(1.5, abs=1e-3)
    assert dong["sequence_id"] == "seq_a"
    assert dong["role"] == "utility_train"
    assert dong["frame_id"] == 7
    assert dong["agent_id"] == 2
    assert dong["confidence"] == pytest.approx(0.9)


def test_hop_thanh_bang_tra_rong_khi_khong_co_hop() -> None:
    """Frame không phát hiện được gì phải trả danh sách rỗng, không lỗi."""
    cac_dong = _hop_thanh_bang(
        np.zeros((0, 8, 3), np.float32),
        np.zeros((0,), np.float32),
        "seq_a",
        "val_eval",
        0,
        "1.0",
        1,
    )
    assert cac_dong == []


def test_ghi_nguyen_tu_khong_de_lai_file_do_dang(tmp_path: Path) -> None:
    """Ghi xong phải có đúng file đích, không còn file tạm."""
    bang = pd.DataFrame([{c: 0 for c in DETECTION_COLUMNS}])
    duong_dan = tmp_path / "con" / "seq.parquet"

    _ghi_nguyen_tu(bang, duong_dan)

    assert duong_dan.is_file()
    assert not list(tmp_path.rglob("*.tmp"))
    assert list(pd.read_parquet(duong_dan).columns) == DETECTION_COLUMNS


def test_thong_ke_tinh_dung_so_hop_moi_frame() -> None:
    """detections_per_frame phải cộng cả 2 agent rồi chia số frame."""
    tk = SequenceExportStats("s", "val_eval", 10, 26, 34, 1.0)
    assert tk.detections_per_frame == pytest.approx(6.0)

    # Không chia cho 0 khi sequence rỗng.
    assert SequenceExportStats("s", "val_eval", 0, 0, 0, 0.0).detections_per_frame == 0


def test_liet_ke_frame_khop_giua_audit_va_export() -> None:
    """Hàm liệt kê frame dùng chung phải khớp số frame mà audit đã ghi.

    Đây là điểm dễ lệch: nếu export lặp trên tập frame khác với tập mà audit
    đã kiểm, số liệu báo cáo sẽ sai mà không ai phát hiện.
    """
    try:
        from main_code.data.sequence_manifest import load_sequence_manifest

        manifest = load_sequence_manifest()
    except FileNotFoundError:
        pytest.skip("Chưa chạy WI-1.0 trên máy này.")

    hop_le = manifest[manifest["hop_le"] & (manifest["role"] != "")]
    if hop_le.empty:
        pytest.skip("Manifest không có sequence hợp lệ nào.")

    dong = hop_le.iloc[0]
    sequence_dir = paths.split_dir_for_role(dong["role"]) / dong["sequence_id"]
    assert len(liet_ke_frame_dung_duoc(sequence_dir)) == int(dong["n_frame_dung_duoc"])


def test_cache_day_du_va_hop_ly_neu_da_chay_export() -> None:
    """Nếu máy đã chạy export: cache phải phủ đủ sequence và số liệu hợp lý.

    Kiểm tra các bất biến mà một lỗi hệ toạ độ hoặc lỗi tiền xử lý sẽ phá
    vỡ: kích thước hộp phải cỡ ô tô, điểm tin cậy phải trên ngưỡng official,
    và cả hai agent đều phải có phát hiện.
    """
    thu_muc = paths.WORK_DIR / CACHE_DIRNAME
    duong_dan_summary = thu_muc / SUMMARY_FILENAME
    if not duong_dan_summary.is_file():
        pytest.skip("Chưa chạy detector export trên máy này.")

    from main_code.data.sequence_manifest import load_sequence_manifest

    manifest = load_sequence_manifest()
    so_sequence_can_co = int(
        (manifest["hop_le"] & (manifest["role"] != "")).sum()
    )
    tom_tat = pd.read_csv(duong_dan_summary)
    if len(tom_tat) < so_sequence_can_co:
        pytest.skip(
            f"Export đang chạy dở ({len(tom_tat)}/{so_sequence_can_co} sequence)."
        )

    assert len(list(thu_muc.glob("*.parquet"))) == so_sequence_can_co
    assert (tom_tat["n_detections_agent1"] > 0).all(), "Có sequence agent 1 không phát hiện gì"
    assert (tom_tat["n_detections_agent2"] > 0).all(), "Có sequence agent 2 không phát hiện gì"

    mau = pd.read_parquet(sorted(thu_muc.glob("*.parquet"))[0])
    assert list(mau.columns) == DETECTION_COLUMNS
    assert set(mau["agent_id"].unique()) == {1, 2}
    # Kích thước xe hơi hợp lý — bắt lỗi ánh xạ nhầm cột dài/rộng/cao.
    assert 2.0 < mau["length"].median() < 10.0
    assert 1.0 < mau["width"].median() < 4.0
    assert 0.5 < mau["height"].median() < 4.0
    # Ngưỡng điểm official là 0.2, không hộp nào được thấp hơn.
    assert mau["confidence"].min() >= 0.2
