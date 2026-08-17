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


def test_khong_con_tham_so_nao_chua_khoa() -> None:
    """Đến WI-3.8 thì danh sách 'chưa khóa' phải RỖNG.

    `PROCESS_NOISE_ACCEL_STD`, `INITIAL_POSITION_STD`, `INITIAL_VELOCITY_STD`
    khóa ở WI-2.1 (đo từ ground truth); `INNOVATION_NORM_BOUND` và
    `NIS_BOUND` khóa ở WI-3.7/3.8 (đo từ phân bố khoảng cách thật).
    """
    assert constants._CHUA_KHOA == {}


def test_co_che_chan_tham_so_chua_khoa_van_hoat_dong() -> None:
    """Cơ chế PEP 562 vẫn phải chặn được, để lần sau thêm tham số mới còn dùng lại.

    Danh sách rỗng không có nghĩa là cơ chế đã chết — kiểm bằng một tên bịa.
    """
    constants._CHUA_KHOA["TEN_BIA_DE_THU"] = "chỉ dùng trong test"
    try:
        with pytest.raises(NotImplementedError):
            constants.TEN_BIA_DE_THU  # noqa: B018
    finally:
        del constants._CHUA_KHOA["TEN_BIA_DE_THU"]


def test_hai_chan_innovation_khoa_o_nhom_3() -> None:
    """`INNOVATION_NORM_BOUND` chọn từ số đo; `NIS_BOUND` là hệ quả số học của nó."""
    assert constants.INNOVATION_NORM_BOUND == 50.0

    # NIS_BOUND KHÔNG phải tham số tự do — phải luôn bằng công thức dẫn xuất.
    mong_doi = constants.INNOVATION_NORM_BOUND**2 / (
        constants.INITIAL_POSITION_STD**2 + constants.SENDER_POSITION_SIGMA_FLOOR**2
    )
    assert constants.NIS_BOUND == pytest.approx(mong_doi)
    assert constants.NIS_BOUND == pytest.approx(615.3846, abs=1e-3)


def test_tham_so_khoa_o_wi_2_1_dung_gia_tri_da_do() -> None:
    """Ba tham số khóa ở WI-2.1 phải khớp số đo từ ground truth.

    Không phải số phỏng đoán: `PROCESS_NOISE_ACCEL_STD` lấy ở phân vị 68%
    của gia tốc đo trên 40.033 hộp ground truth (sau khi làm trơn quỹ đạo),
    `INITIAL_VELOCITY_STD` chọn để +-2 sigma phủ dải tốc độ quan sát được
    (phân vị 99,9% là 33 m/s).
    """
    assert constants.PROCESS_NOISE_ACCEL_STD == 1.5
    assert constants.INITIAL_POSITION_STD == 2.0
    assert constants.INITIAL_VELOCITY_STD == 15.0
    # Bất định vận tốc ban đầu phải lớn hơn hẳn vị trí (chưa biết gì về vận tốc).
    assert constants.INITIAL_VELOCITY_STD > constants.INITIAL_POSITION_STD


def test_truy_cap_ten_khong_ton_tai_raise_attribute_error() -> None:
    """Tên hoàn toàn không tồn tại (không nằm trong _CHUA_KHOA) phải raise AttributeError."""
    with pytest.raises(AttributeError):
        _ = constants.TEN_KHONG_TON_TAI
