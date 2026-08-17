"""test_innovation.py — Kiểm tra WI-3.7, WI-3.8 (nhóm B).

Thuộc: Nhóm 3 (work_breakdown.md).

Vai trò:
    Hai chỗ dễ sai nhất của cả Nhóm 3 nằm ở đây:
    (1) nhầm feature 8 với NIS chuẩn `nu^T S^-1 nu` — cả hai đều cho ra "một
        số dương trông hợp lý" nên không có phép kiểm tự nhiên nào bắt được;
    (2) xử lý sai ca "không có track hợp lệ" — chiếm 19,2% dữ liệu.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from main_code.core.constants import (
    INITIAL_POSITION_STD,
    INNOVATION_NORM_BOUND,
    NIS_BOUND,
    SENDER_POSITION_SIGMA_FLOOR,
    UAV_ASSOCIATION_GATE_METERS,
)
from main_code.features.innovation import feature_7_innovation_norm, feature_8_nis
from main_code.features.receiver_belief import feature_2_position_std
from main_code.tracking.kalman_update import nis_day_du
from main_code.tracking.measurement import tao_do_luong
from main_code.tracking.receiver_tracker import khoi_tao_track

# ---------------------------------------------------------------------------
# WI-3.7 — innovation_norm
# ---------------------------------------------------------------------------


def test_feature_7_dung_khoang_cach_tu_association() -> None:
    """Có track: lấy thẳng khoảng cách mà WI-2.4 đã tính, không tính lại."""
    track = khoi_tao_track(1, position=[0.0, 0.0])

    assert feature_7_innovation_norm(track, 2.34) == pytest.approx(2.34)


def test_feature_7_tinh_truc_tiep_trung_voi_khoang_cach_co_san() -> None:
    """Hai đường tính phải cho cùng một số — nếu lệch thì có lỗi ở WI-2.4."""
    track = khoi_tao_track(1, position=[10.0, 20.0])
    candidate = np.array([13.0, 24.0])
    khoang_cach = 5.0  # 3-4-5

    a = feature_7_innovation_norm(track, khoang_cach)
    b = feature_7_innovation_norm(track, None, candidate_position=candidate)

    assert a == pytest.approx(b)


def test_feature_7_khong_co_track_thi_KEP_chu_khong_thay_bang_hang_so() -> None:
    """Giữ được thông tin 'lệch bao nhiêu' cho 97,7% nhóm ngoài gate.

    Bản thảo mục 4.1 chỉ yêu cầu "bounded large innovation". Kẹp thoả cả
    hai chữ mà vẫn không vứt bỏ chênh lệch giữa lệch 6 m và lệch 60 m.
    """
    assert feature_7_innovation_norm(None, 17.89) == pytest.approx(17.89)
    assert feature_7_innovation_norm(None, 36.03) == pytest.approx(36.03)


def test_feature_7_bi_chan_tren() -> None:
    """Vượt chặn thì phải bị kẹp — đúng chữ 'bounded' của bản thảo."""
    assert feature_7_innovation_norm(None, 67.28) == pytest.approx(
        INNOVATION_NORM_BOUND
    )
    assert feature_7_innovation_norm(None, 1e9) == pytest.approx(INNOVATION_NORM_BOUND)


def test_feature_7_danh_sach_track_rong_dung_dung_chan() -> None:
    """Không tồn tại khoảng cách nào để nói tới thì dùng thẳng giá trị chặn."""
    assert feature_7_innovation_norm(None, None) == pytest.approx(INNOVATION_NORM_BOUND)


def test_feature_7_nhanh_co_track_khong_bao_gio_bi_chan() -> None:
    """Trong gate 5 m thì luôn <= 5, nên chặn 50 m không bao giờ ràng buộc."""
    track = khoi_tao_track(1, position=[0.0, 0.0])
    for d in np.linspace(0.0, UAV_ASSOCIATION_GATE_METERS, 20):
        assert feature_7_innovation_norm(track, float(d)) == pytest.approx(d)


def test_feature_7_luon_nam_trong_mien_hop_le() -> None:
    """Mọi đầu vào đều phải cho giá trị thuộc [0, bound]."""
    rng = np.random.default_rng(5)
    for _ in range(200):
        d = float(rng.uniform(0, 500))
        v = feature_7_innovation_norm(None, d)
        assert 0.0 <= v <= INNOVATION_NORM_BOUND


def test_feature_7_bao_loi_voi_vi_tri_sai_kich_thuoc() -> None:
    """Đầu vào sai shape phải chặn ngay tại biên."""
    track = khoi_tao_track(1, position=[0.0, 0.0])
    with pytest.raises(ValueError, match="candidate_position"):
        feature_7_innovation_norm(track, None, candidate_position=np.zeros(3))


# ---------------------------------------------------------------------------
# WI-3.8 — nis (dạng XẤP XỈ của bản thảo)
# ---------------------------------------------------------------------------


def test_feature_8_dung_cong_thuc_xap_xi_ban_thao() -> None:
    """`||dp||^2 / (sigma_r^2 + sigma_c^2)` — tính tay được."""
    # 3^2 / (1^2 + 1^2) = 9/2 = 4,5
    assert feature_8_nis(3.0, 1.0, 1.0) == pytest.approx(4.5)


def test_feature_8_KHAC_HAN_nis_chuan_4_chieu() -> None:
    """CHỐT: feature 8 KHÔNG phải `nu^T S^-1 nu`.

    Hai đại lượng này đều dương và cùng bậc độ lớn nên rất dễ dùng nhầm mà
    không có gì báo lỗi. Chốt bằng một ví dụ mà chúng khác nhau rõ rệt.
    """
    track = khoi_tao_track(1, position=[0.0, 0.0], covariance=np.eye(4))
    do = tao_do_luong(x=1.0, y=0.0, confidence=0.9, velocity=[5.0, 0.0])

    chuan = nis_day_du(track, do)  # dùng cả 4 chiều và ma trận S thật
    xap_xi = feature_8_nis(
        innovation_norm=1.0,
        position_std=feature_2_position_std(track),
        candidate_sigma_pos=do.sigma_pos,
    )

    assert chuan != pytest.approx(xap_xi)
    # Dạng chuẩn cộng thêm phần vận tốc nên lớn hơn hẳn ở ví dụ này.
    assert chuan > xap_xi


def test_feature_8_mau_so_khong_bao_gio_bang_0() -> None:
    """Sàn 0,25 m của bản thảo bảo đảm mẫu số > 0 — không cần epsilon vá."""
    # Track hội tụ hoàn hảo (P = 0) vẫn chia được nhờ sàn của candidate.
    gia_tri = feature_8_nis(1.0, 0.0, SENDER_POSITION_SIGMA_FLOOR)

    assert np.isfinite(gia_tri)
    assert gia_tri == pytest.approx(1.0 / SENDER_POSITION_SIGMA_FLOOR**2)


def test_feature_8_bao_loi_khi_sigma_candidate_khong_duong() -> None:
    """Vi phạm sàn bản thảo nghĩa là dữ liệu vào hỏng — phải raise, không vá."""
    with pytest.raises(ValueError, match="candidate_sigma_pos"):
        feature_8_nis(1.0, 1.0, 0.0)
    with pytest.raises(ValueError, match="candidate_sigma_pos"):
        feature_8_nis(1.0, 1.0, -0.5)


def test_feature_8_bi_chan_tren_boi_NIS_BOUND() -> None:
    """Chặn phải thực sự có hiệu lực khi bị ép giá trị lớn."""
    assert feature_8_nis(1e6, 0.0, SENDER_POSITION_SIGMA_FLOOR) == pytest.approx(
        NIS_BOUND
    )


def test_NIS_BOUND_la_chan_TOAN_CUC_that_su() -> None:
    """Không đầu vào hợp lệ nào vượt được chặn — chốt phép suy luận ở constants.py.

    Quét toàn miền giá trị mà hệ thống có thể sinh ra: innovation từ 0 tới
    chặn, position_std từ 0 tới P0, sigma_candidate từ sàn tới trần.
    """
    for inn in np.linspace(0.0, INNOVATION_NORM_BOUND, 40):
        for p_std in np.linspace(0.0, INITIAL_POSITION_STD, 20):
            for s_c in np.linspace(SENDER_POSITION_SIGMA_FLOOR, 2.5, 20):
                assert feature_8_nis(float(inn), float(p_std), float(s_c)) <= NIS_BOUND


def test_feature_8_gia_tri_lon_nhat_dat_dung_tai_diem_suy_luan() -> None:
    """Cực đại của nhánh không-có-track phải khớp đúng công thức dẫn xuất."""
    cuc_dai = feature_8_nis(
        innovation_norm=INNOVATION_NORM_BOUND,
        position_std=INITIAL_POSITION_STD,
        candidate_sigma_pos=SENDER_POSITION_SIGMA_FLOOR,
    )

    assert cuc_dai == pytest.approx(NIS_BOUND)


def test_feature_8_tang_theo_innovation_va_giam_theo_do_bat_dinh() -> None:
    """Hai tính chất đơn điệu — nếu sai thì feature nói ngược ý nghĩa."""
    assert feature_8_nis(2.0, 1.0, 1.0) > feature_8_nis(1.0, 1.0, 1.0)
    assert feature_8_nis(2.0, 2.0, 1.0) < feature_8_nis(2.0, 1.0, 1.0)
    assert feature_8_nis(2.0, 1.0, 2.0) < feature_8_nis(2.0, 1.0, 1.0)


def test_feature_8_khong_am() -> None:
    """Tử số là bình phương, mẫu số dương, nên kết quả luôn >= 0."""
    rng = np.random.default_rng(9)
    for _ in range(200):
        v = feature_8_nis(
            float(rng.uniform(0, 50)),
            float(rng.uniform(0, 15)),
            float(rng.uniform(0.25, 2.5)),
        )
        assert v >= 0.0
