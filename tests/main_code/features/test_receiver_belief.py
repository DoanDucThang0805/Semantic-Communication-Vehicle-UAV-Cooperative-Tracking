"""test_receiver_belief.py — Kiểm tra Nhóm 3 nhóm A (WI-3.1 ..).

Thuộc: Nhóm 3 (work_breakdown.md).

Vai trò:
    Trọng tâm là ca biên "không có track hợp lệ" — chiếm **19,2%** UAV
    candidate trên dữ liệu thật, nên nếu xử lý sai thì gần 1/5 tập huấn
    luyện hỏng. Cũng chốt luôn điểm ta cố ý làm khác bản tham chiếu, để
    lần sau đọc lại không ai "sửa cho giống rba_v2u".
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from main_code.core.constants import (
    INITIAL_POSITION_STD,
    INITIAL_VELOCITY_STD,
    NEVER_RECEIVED_EXTERNAL_UPDATE,
)
from main_code.features.receiver_belief import (
    feature_1_receiver_cov_trace,
    feature_2_position_std,
    feature_3_velocity_std,
    feature_4_track_age,
    feature_5_time_since_external_update,
    feature_6_receiver_speed,
    hiep_phuong_sai_hien_hanh,
)
from main_code.tracking.lifecycle import danh_dau_da_cap_nhat
from main_code.tracking.receiver_tracker import (
    du_doan,
    hiep_phuong_sai_khoi_tao,
    khoi_tao_track,
)


def test_lay_dung_hiep_phuong_sai_cua_track() -> None:
    """Có track thì phải trả về đúng P của track đó."""
    P = np.diag([1.0, 2.0, 3.0, 4.0])
    track = khoi_tao_track(1, position=[0.0, 0.0], covariance=P)

    np.testing.assert_allclose(hiep_phuong_sai_hien_hanh(track), P)


def test_khong_co_track_thi_dung_P0() -> None:
    """Bản thảo mục 4.1: không có track hợp lệ thì dùng 'initial receiver uncertainty'."""
    np.testing.assert_allclose(
        hiep_phuong_sai_hien_hanh(None), hiep_phuong_sai_khoi_tao()
    )


def test_tra_ve_ban_sao_khong_lo_tham_chieu_vao_tracker_that() -> None:
    """Sửa mảng trả về KHÔNG được làm hỏng niềm tin của tracker thật.

    Nếu lỡ trả về tham chiếu, một phép tính đặc trưng vô hại có thể âm thầm
    ghi đè `P` của track đang chạy — hỏng cả nhãn lẫn quỹ đạo mà không có
    dấu hiệu gì.
    """
    track = khoi_tao_track(1, position=[0.0, 0.0])
    goc = track.covariance.copy()

    lay_ra = hiep_phuong_sai_hien_hanh(track)
    lay_ra[0, 0] = 999.0

    np.testing.assert_array_equal(track.covariance, goc)


def test_feature_1_bang_vet_day_du_cua_P() -> None:
    """`tr(P)` là vết đầy đủ 4x4, cộng cả vị trí lẫn vận tốc (bản thảo Bảng 2)."""
    P = np.diag([1.0, 2.0, 3.0, 4.0])
    track = khoi_tao_track(1, position=[0.0, 0.0], covariance=P)

    assert feature_1_receiver_cov_trace(track) == pytest.approx(10.0)


def test_feature_1_bo_qua_phan_tu_ngoai_duong_cheo() -> None:
    """Vết chỉ cộng đường chéo — số hạng tương quan không được lọt vào."""
    P = np.diag([1.0, 1.0, 1.0, 1.0]).astype(float)
    P[0, 2] = P[2, 0] = 0.5
    track = khoi_tao_track(1, position=[0.0, 0.0], covariance=P)

    assert feature_1_receiver_cov_trace(track) == pytest.approx(4.0)


def test_feature_1_khong_co_track_dung_VET_DAY_DU_cua_P0() -> None:
    """CHỐT ĐIỂM LỆCH CÓ CHỦ ĐÍCH so với `src/rba_v2u`.

    Bản tham chiếu (`tracker.py:108`) chỉ lấy phần vị trí `2*sigma_p^2` = 8,0.
    Ta lấy vết đầy đủ của `P0` = 2*2^2 + 2*15^2 = 458,0, vì bản thảo mục 4.1
    nói gán "the initial receiver uncertainty" (tức cả `P0`), và vì ở nhánh
    có track thì cùng cột này lấy vết đầy đủ — một cột không thể mang hai
    định nghĩa.
    """
    mong_doi = 2 * INITIAL_POSITION_STD**2 + 2 * INITIAL_VELOCITY_STD**2

    assert feature_1_receiver_cov_trace(None) == pytest.approx(mong_doi)
    assert feature_1_receiver_cov_trace(None) == pytest.approx(458.0)
    # Chốt rõ: KHÔNG phải cách của bản tham chiếu.
    assert feature_1_receiver_cov_trace(None) != pytest.approx(
        2 * INITIAL_POSITION_STD**2
    )


def test_feature_1_luon_duong() -> None:
    """`P` là hiệp phương sai nên vết luôn dương, với mọi track."""
    rng = np.random.default_rng(11)
    for _ in range(50):
        track = khoi_tao_track(1, position=rng.uniform(-50, 50, 2))
        for _ in range(int(rng.integers(0, 20))):
            track = du_doan(track)
        assert feature_1_receiver_cov_trace(track) > 0.0


def test_feature_1_tang_khi_track_bi_bo_khong_cap_nhat() -> None:
    """Không cập nhật thì niềm tin phải loãng dần — đây là tín hiệu bài báo cần.

    Nếu `tr(P)` không tăng theo thời gian mất dấu thì feature 1 vô dụng:
    nó sẽ không phân biệt được track vừa được nhìn thấy với track đã trôi
    tự do 8 frame.
    """
    track = khoi_tao_track(1, position=[0.0, 0.0])
    truoc = feature_1_receiver_cov_trace(track)

    for _ in range(8):
        track = du_doan(track)
        sau = feature_1_receiver_cov_trace(track)
        assert sau > truoc
        truoc = sau


def test_feature_1_tra_ve_kieu_float_thuan_python() -> None:
    """Phải là `float` chuẩn, không phải `np.float64` — để ghi Parquet không lệch kiểu."""
    assert type(feature_1_receiver_cov_trace(None)) is float
    track = khoi_tao_track(1, position=[0.0, 0.0])
    assert type(feature_1_receiver_cov_trace(track)) is float


def test_feature_1_la_ham_thuan() -> None:
    """Không được sửa track đầu vào."""
    track = khoi_tao_track(1, position=[1.0, 2.0])
    goc = track.covariance.copy()

    feature_1_receiver_cov_trace(track)

    np.testing.assert_array_equal(track.covariance, goc)


# ---------------------------------------------------------------------------
# WI-3.2, WI-3.3 — position_std / velocity_std
# ---------------------------------------------------------------------------


def test_feature_2_va_3_dung_cong_thuc_gop_da_chon() -> None:
    """`sqrt((P_xx + P_yy)/2)` — LỰA CHỌN KỸ THUẬT, không phải bản thảo."""
    P = np.diag([9.0, 25.0, 1.0, 4.0])
    track = khoi_tao_track(1, position=[0.0, 0.0], covariance=P)

    assert feature_2_position_std(track) == pytest.approx(np.sqrt(17.0))
    assert feature_3_velocity_std(track) == pytest.approx(np.sqrt(2.5))


def test_feature_2_KHONG_phai_cach_gop_khac() -> None:
    """Chốt rõ đã chọn cách nào, để không ai đổi ngầm sang cách khác."""
    P = np.diag([9.0, 25.0, 1.0, 1.0])
    track = khoi_tao_track(1, position=[0.0, 0.0], covariance=P)
    gia_tri = feature_2_position_std(track)

    assert gia_tri != pytest.approx(np.sqrt(34.0))  # KHÔNG phải sqrt(Pxx+Pyy)
    assert gia_tri != pytest.approx(5.0)  # KHÔNG phải max(sigma_x, sigma_y)


def test_feature_2_va_3_khong_co_track_bang_dung_hang_so_P0() -> None:
    """Ca 19,2%: dùng `P0` nên ra đúng INITIAL_POSITION_STD / INITIAL_VELOCITY_STD."""
    assert feature_2_position_std(None) == pytest.approx(INITIAL_POSITION_STD)
    assert feature_3_velocity_std(None) == pytest.approx(INITIAL_VELOCITY_STD)


def test_feature_2_cung_thang_do_voi_feature_9() -> None:
    """Điều kiện để feature 8 cộng được hai phương sai vào cùng mẫu số.

    Nếu feature 2 dùng `sqrt(Pxx+Pyy)` thì nó lớn hơn hệ số sqrt(2) so với
    một độ lệch chuẩn theo trục, và phép cộng ở mẫu số của NIS mất ý nghĩa.
    """
    P = np.diag([4.0, 4.0, 1.0, 1.0])
    track = khoi_tao_track(1, position=[0.0, 0.0], covariance=P)

    # P_xx = P_yy = 4 nghĩa là sigma theo mỗi trục = 2,0.
    assert feature_2_position_std(track) == pytest.approx(2.0)


def test_feature_2_va_3_khong_am_voi_P_suy_bien() -> None:
    """Sai số làm tròn cho phương sai âm cực nhỏ không được sinh NaN."""
    P = np.diag([-1e-18, -1e-18, -1e-18, -1e-18])
    track = khoi_tao_track(1, position=[0.0, 0.0], covariance=P)

    assert feature_2_position_std(track) == 0.0
    assert feature_3_velocity_std(track) == 0.0


# ---------------------------------------------------------------------------
# WI-3.4, WI-3.5 — track_age / time_since_external_update
# ---------------------------------------------------------------------------


def test_feature_4_doc_dung_tuoi_track_theo_frame() -> None:
    """Đơn vị là frame, không quy đổi sang giây."""
    track = khoi_tao_track(1, position=[0.0, 0.0])
    for _ in range(7):
        track = du_doan(track)

    assert feature_4_track_age(track) == pytest.approx(7.0)
    assert feature_4_track_age(track) != pytest.approx(0.7)


def test_feature_4_khong_co_track_tra_ve_0() -> None:
    """Không có track thì tuổi = 0 — tương đương một track sắp được sinh ra."""
    assert feature_4_track_age(None) == 0.0


def test_feature_5_track_chua_tung_hop_tac_van_rat_lon() -> None:
    """ĐIỂM MẤU CHỐT: xe bám liên tục KHÔNG được làm feature 5 nhỏ đi.

    Đây chính là tình huống một tin nhắn UAV đáng giá nhất. Nếu feature 5
    bị đặt lại bởi cập nhật từ xe thì tín hiệu này biến mất hoàn toàn.
    """
    track = khoi_tao_track(1, position=[0.0, 0.0])
    for _ in range(50):
        track = danh_dau_da_cap_nhat(du_doan(track), tu_external=False)

    assert feature_5_time_since_external_update(track) == pytest.approx(
        NEVER_RECEIVED_EXTERNAL_UPDATE + 50
    )
    assert feature_4_track_age(track) == pytest.approx(50.0)


def test_feature_5_sau_khi_nhan_tin_UAV_thi_ve_vung_nho() -> None:
    """Nhận tin UAV rồi thì giá trị phải rơi hẳn xuống vùng bình thường."""
    track = khoi_tao_track(1, position=[0.0, 0.0])
    for _ in range(50):
        track = du_doan(track)
    track = danh_dau_da_cap_nhat(track, tu_external=True)
    for _ in range(3):
        track = du_doan(track)

    assert feature_5_time_since_external_update(track) == pytest.approx(3.0)


def test_feature_5_hai_nhom_tach_han_nhau() -> None:
    """Mốc canh phải tách hai quần thể thành hai vùng RỜI NHAU.

    Đây là lý do chọn mốc canh thay vì gán bằng `track_age`: một track đã
    hợp tác không bao giờ được lẫn vào vùng của track chưa từng hợp tác.
    """
    da_hop_tac = khoi_tao_track(1, position=[0.0, 0.0])
    da_hop_tac = danh_dau_da_cap_nhat(da_hop_tac, tu_external=True)
    for _ in range(500):
        da_hop_tac = du_doan(da_hop_tac)

    chua_hop_tac = khoi_tao_track(2, position=[0.0, 0.0])

    assert feature_5_time_since_external_update(
        da_hop_tac
    ) < feature_5_time_since_external_update(chua_hop_tac)


def test_feature_5_khong_co_track_dung_moc_canh_khong_cong_tuoi() -> None:
    """Không có track thì không có tuổi nào để cộng — dùng đúng mốc canh."""
    assert feature_5_time_since_external_update(None) == pytest.approx(
        NEVER_RECEIVED_EXTERNAL_UPDATE
    )


# ---------------------------------------------------------------------------
# WI-3.6 — receiver_speed
# ---------------------------------------------------------------------------


def test_feature_6_quy_doi_kmh_sang_ms() -> None:
    """`ego_speed` trong YAML là km/h (đã kiểm chứng qua lidar_pose)."""
    assert feature_6_receiver_speed(36.0) == pytest.approx(10.0)
    assert feature_6_receiver_speed(0.0) == 0.0


def test_feature_6_khop_so_do_that_tu_du_lieu() -> None:
    """Đối chiếu số thật: ego_speed 19,02 km/h ứng với 5,28 m/s từ pose."""
    assert feature_6_receiver_speed(19.02) == pytest.approx(5.28, abs=0.01)


def test_feature_6_bao_loi_voi_toc_do_am() -> None:
    """Tốc độ âm là dữ liệu hỏng, phải chặn ngay tại biên."""
    with pytest.raises(ValueError, match="ego_speed"):
        feature_6_receiver_speed(-1.0)
