"""test_constants.py — Kiểm tra constants.py (WI-0.2 mở rộng).

Thuộc: Nhóm 0, WI-0.2 (work_breakdown.md, mục "Chuẩn code khi triển khai").

Vai trò:
    Xác nhận các tham số đã khóa có đúng giá trị trích từ bản thảo, và các
    tham số chưa khóa raise NotImplementedError thay vì trả về giá trị đoán
    mò khi bị truy cập.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from main_code.core import constants


def test_tham_so_da_khoa_dung_gia_tri_ban_thao() -> None:
    """Vài tham số mốc phải khớp đúng số nêu trong bản thảo."""
    assert constants.FRAME_DT_SECONDS == 0.1
    assert constants.UAV_ASSOCIATION_GATE_METERS == 5.0
    assert constants.TRACK_MAX_MISSED_FRAMES == 8
    assert constants.MISS_PENALTY_METERS == 10.0
    assert constants.BENEFICIAL_THRESHOLD_METERS == 0.02
    assert constants.CHANNEL_DEADLINE_MS == 120.0
    assert constants.THRESHOLD_QUANTILE == 0.7
    assert constants.EXPERIMENT_SEED == 20260728
    assert constants.RF_N_ESTIMATORS == 80
    assert constants.RF_MAX_DEPTH == 9
    assert constants.RF_MIN_SAMPLES_LEAF == 15


def test_ti_le_chia_sequence_cong_du_25() -> None:
    """utility_train (17) + utility_calibration (8) phải bằng đúng 25 sequence."""
    tong = (
        constants.UTILITY_TRAIN_SEQUENCE_COUNT
        + constants.UTILITY_CALIBRATION_SEQUENCE_COUNT
    )
    assert tong == 25


@pytest.mark.parametrize(
    "ten_tham_so",
    [
        "PROCESS_NOISE_ACCEL_VARIANCE",
        "INITIAL_TRACK_COVARIANCE",
        "INNOVATION_NORM_BOUND",
        "NIS_BOUND",
    ],
)
def test_tham_so_chua_khoa_raise_khi_truy_cap(ten_tham_so: str) -> None:
    """Truy cập tham số chưa khóa phải raise NotImplementedError, không trả số."""
    with pytest.raises(NotImplementedError):
        getattr(constants, ten_tham_so)


def test_truy_cap_ten_khong_ton_tai_raise_attribute_error() -> None:
    """Tên hoàn toàn không tồn tại (không nằm trong _CHUA_KHOA) phải raise AttributeError."""
    with pytest.raises(AttributeError):
        _ = constants.TEN_KHONG_TON_TAI
