"""test_sender.py — Kiểm tra WI-3.9 .. WI-3.12 (nhóm C).

Thuộc: Nhóm 3 (work_breakdown.md).

Vai trò:
    Ba trong bốn feature nhóm này chỉ là đọc thẳng, nên test tập trung vào
    đúng hai chỗ có thể sai: feature 10 lấy nhầm thuộc tính (9,44% số dòng),
    và feature 12 bỏ sót trục z (thành phần chi phối khoảng cách UAV-xe).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from main_code.core.constants import (
    INITIAL_VELOCITY_STD,
    SENDER_POSITION_SIGMA_FLOOR,
    SENDER_VELOCITY_SIGMA_FLOOR,
)
from main_code.features.sender import (
    feature_9_candidate_sigma_pos,
    feature_10_candidate_sigma_vel,
    feature_11_candidate_confidence,
    feature_12_sender_receiver_distance,
)
from main_code.tracking.measurement import do_bat_dinh_sender, tao_do_luong


def test_feature_9_dung_cong_thuc_khoa_cua_ban_thao() -> None:
    """`sigma_p = max{0,25 ; 2,5(1-c)}`."""
    do = tao_do_luong(x=0.0, y=0.0, confidence=0.5, velocity=[1.0, 1.0])
    assert feature_9_candidate_sigma_pos(do) == pytest.approx(1.25)

    cao = tao_do_luong(x=0.0, y=0.0, confidence=0.95, velocity=[1.0, 1.0])
    assert feature_9_candidate_sigma_pos(cao) == pytest.approx(
        SENDER_POSITION_SIGMA_FLOOR
    )


def test_feature_9_khong_bi_anh_huong_boi_nhanh_chua_biet_van_toc() -> None:
    """WI-2.2 chỉ nới thành phần vận tốc — vị trí luôn đúng công thức."""
    for velocity in (None, [3.0, 4.0]):
        do = tao_do_luong(x=0.0, y=0.0, confidence=0.4, velocity=velocity)
        assert feature_9_candidate_sigma_pos(do) == pytest.approx(
            do_bat_dinh_sender(0.4)[0]
        )


def test_feature_10_KHONG_lay_gia_tri_da_noi_rong() -> None:
    """CHỐT LỖI TỪNG SUÝT XẢY RA: 9,44% dòng sẽ mang 15,0 nếu lấy nhầm.

    `Measurement.sigma_vel` bị nới lên 15 m/s khi chưa ước lượng được vận
    tốc — đúng cho `R` của bộ lọc, nhưng SAI cho feature, vì bản thảo mục
    3.2 khoá `sigma_v = max{0,5 ; sigma_p}` và đó mới là con số bên gửi
    thực sự truyền đi (Bảng 3).
    """
    chua_biet = tao_do_luong(x=0.0, y=0.0, confidence=0.5, velocity=None)

    assert feature_10_candidate_sigma_vel(chua_biet) == pytest.approx(1.25)
    assert feature_10_candidate_sigma_vel(chua_biet) != pytest.approx(
        INITIAL_VELOCITY_STD
    )
    # Chốt luôn rằng thuộc tính kia THỰC SỰ khác — nếu ai đó "sửa cho gọn"
    # bằng cách bỏ `sigma_vel_ban_thao` thì test này đỏ.
    assert chua_biet.sigma_vel == pytest.approx(INITIAL_VELOCITY_STD)


def test_feature_10_khong_phu_thuoc_da_biet_van_toc_hay_chua() -> None:
    """Cùng confidence thì cùng giá trị, bất kể ước lượng được vận tốc hay không."""
    a = tao_do_luong(x=0.0, y=0.0, confidence=0.3, velocity=None)
    b = tao_do_luong(x=0.0, y=0.0, confidence=0.3, velocity=[9.0, 9.0])

    assert feature_10_candidate_sigma_vel(a) == pytest.approx(
        feature_10_candidate_sigma_vel(b)
    )


@pytest.mark.parametrize("confidence", [0.0, 0.2, 0.374, 0.6, 0.9, 1.0])
def test_feature_10_luon_trong_mien_cua_cong_thuc_ban_thao(confidence: float) -> None:
    """Phải luôn nằm trong [0,5 ; 2,5] — miền của `max{0,5 ; max{0,25; 2,5(1-c)}}`."""
    do = tao_do_luong(x=0.0, y=0.0, confidence=confidence, velocity=None)
    gia_tri = feature_10_candidate_sigma_vel(do)

    assert SENDER_VELOCITY_SIGMA_FLOOR <= gia_tri <= 2.5


def test_feature_11_doc_thang_khong_bien_doi() -> None:
    """Điểm tin cậy giữ nguyên, không chuẩn hoá lại."""
    do = tao_do_luong(x=0.0, y=0.0, confidence=0.371, velocity=[1.0, 0.0])
    assert feature_11_candidate_confidence(do) == pytest.approx(0.371)


def test_feature_11_van_phan_biet_duoc_khi_feature_9_da_bao_hoa() -> None:
    """Lý do giữ cả 3 feature 9/10/11 dù chúng cùng suy từ `c`.

    Với `c >= 0,9`, `sigma_p` bão hoà ở sàn 0,25 nên feature 9 mất khả năng
    phân biệt. Feature 11 thì không.
    """
    a = tao_do_luong(x=0.0, y=0.0, confidence=0.90, velocity=[1.0, 0.0])
    b = tao_do_luong(x=0.0, y=0.0, confidence=0.99, velocity=[1.0, 0.0])

    assert feature_9_candidate_sigma_pos(a) == pytest.approx(
        feature_9_candidate_sigma_pos(b)
    )
    assert feature_11_candidate_confidence(a) != pytest.approx(
        feature_11_candidate_confidence(b)
    )


def test_feature_12_la_chuan_Euclid_3_chieu() -> None:
    """Tính tay: 3-4-12 cho khoảng cách 13."""
    r = np.array([0.0, 0.0, 0.0])
    s = np.array([3.0, 4.0, 12.0])

    assert feature_12_sender_receiver_distance(r, s) == pytest.approx(13.0)


def test_feature_12_KHONG_bo_truc_z() -> None:
    """CHỐT: UAV bay cao ~40 m nên trục z là thành phần CHI PHỐI.

    Bỏ z sẽ biến 'UAV ở xa hay gần' thành 'UAV lệch ngang bao nhiêu' — mất
    luôn khả năng phân biệt UAV bay thấp bám sát với UAV bay cao quan sát
    rộng.
    """
    r = np.array([0.0, 0.0, 0.0])
    s = np.array([3.0, 4.0, 40.0])

    khoang_cach = feature_12_sender_receiver_distance(r, s)

    assert khoang_cach == pytest.approx(np.sqrt(9 + 16 + 1600))
    assert khoang_cach != pytest.approx(5.0)  # KHÔNG phải khoảng cách 2D


def test_feature_12_nhan_ca_pose_6_phan_tu_cua_yaml() -> None:
    """YAML cho `[x, y, z, roll, pitch, yaw]` — chỉ phần tịnh tiến được dùng."""
    r6 = np.array([0.0, 0.0, 0.0, -179.3, -34.2, 2.1])
    s6 = np.array([3.0, 4.0, 12.0, -179.1, -31.8, 3.2])

    assert feature_12_sender_receiver_distance(r6, s6) == pytest.approx(13.0)


def test_feature_12_khop_so_do_that_tu_du_lieu() -> None:
    """Đối chiếu một frame thật của sequence 2025-07-17-17-42_5."""
    r = np.array([63.6768104808, -30.2462593817, -2.0576308976])
    s = np.array([75.76535246279998, -40.42294795449999, -46.3280609849])

    assert feature_12_sender_receiver_distance(r, s) == pytest.approx(47.0, abs=0.5)


def test_feature_12_doi_xung_va_khong_am() -> None:
    """Khoảng cách không phụ thuộc thứ tự hai agent."""
    rng = np.random.default_rng(13)
    for _ in range(50):
        r, s = rng.uniform(-100, 100, 3), rng.uniform(-100, 100, 3)
        a = feature_12_sender_receiver_distance(r, s)
        assert a == pytest.approx(feature_12_sender_receiver_distance(s, r))
        assert a >= 0.0


def test_feature_12_bao_loi_voi_pose_thieu_phan_tu() -> None:
    """Pose thiếu toạ độ là dữ liệu hỏng, phải chặn tại biên."""
    with pytest.raises(ValueError, match="pose"):
        feature_12_sender_receiver_distance(np.zeros(2), np.zeros(3))
