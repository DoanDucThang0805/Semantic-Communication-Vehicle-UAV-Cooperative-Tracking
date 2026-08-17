"""test_kalman_update.py — Kiểm tra WI-2.6 (phép cập nhật Kalman).

Thuộc: Nhóm 2, WI-2.6 (work_breakdown.md).

Vai trò:
    Đây là hàm quan trọng nhất Nhóm 2 vì được dùng ở CẢ BA nơi: cập nhật
    thật bằng xe, cập nhật thật khi tin UAV được giao, và cập nhật **giả
    định** để sinh nhãn huấn luyện. Sai ở đây thì nhãn sai, và không phép
    kiểm nào ở tầng trên phát hiện được.

    Kiểm ba nhóm tính chất: (1) đúng công thức trên ví dụ tính tay được,
    (2) các tính chất toán học bắt buộc của bộ lọc Kalman, (3) độ ổn định
    số học qua hàng nghìn bước — chỗ mà dạng rút gọn `(I-K)P` sẽ hỏng.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from main_code.core.constants import NEVER_RECEIVED_EXTERNAL_UPDATE
from main_code.tracking.kalman_update import (
    cap_nhat_kalman,
    do_moi_quan_sat,
    nis_day_du,
)
from main_code.tracking.measurement import Measurement, tao_do_luong
from main_code.tracking.receiver_tracker import du_doan, khoi_tao_track


def _do_luong(x, y, vx=0.0, vy=0.0, sigma_p=1.0, sigma_v=1.0) -> Measurement:
    """Dựng Measurement với sigma chỉ định, để tính tay kết quả mong đợi."""
    return Measurement(
        z=np.array([x, y, vx, vy], dtype=np.float64),
        R=np.diag([sigma_p**2, sigma_p**2, sigma_v**2, sigma_v**2]),
        velocity_known=True,
        confidence=0.9,
    )


def test_innovation_dung_cong_thuc() -> None:
    """nu = z - x_du_doan (bản thảo eq. 5)."""
    track = khoi_tao_track(1, position=[1.0, 2.0], velocity=[3.0, 4.0])
    do = _do_luong(1.5, 2.5, 3.5, 4.5)

    np.testing.assert_allclose(do_moi_quan_sat(track, do), [0.5, 0.5, 0.5, 0.5])


def test_gia_tri_cap_nhat_tinh_tay_duoc() -> None:
    """Trường hợp P = R: hậu nghiệm phải nằm ĐÚNG GIỮA dự đoán và quan sát.

    Khi độ bất định của dự đoán bằng độ bất định của quan sát, Kalman gain
    K = P/(P+R) = 1/2, nên trạng thái mới = trung bình cộng của hai bên.
    Hiệp phương sai mới = P/2.
    """
    P = np.diag([4.0, 4.0, 4.0, 4.0])
    track = khoi_tao_track(1, position=[0.0, 0.0], velocity=[0.0, 0.0], covariance=P)
    do = _do_luong(10.0, 20.0, 2.0, 4.0, sigma_p=2.0, sigma_v=2.0)  # R = 4I

    sau = cap_nhat_kalman(track, do)

    np.testing.assert_allclose(sau.mean, [5.0, 10.0, 1.0, 2.0])
    np.testing.assert_allclose(np.diag(sau.covariance), [2.0, 2.0, 2.0, 2.0])


def test_quan_sat_rat_chinh_xac_thi_tin_gan_nhu_hoan_toan() -> None:
    """R rất nhỏ so với P: trạng thái mới phải bám sát quan sát."""
    P = np.diag([100.0] * 4)
    track = khoi_tao_track(1, position=[0.0, 0.0], covariance=P)
    do = _do_luong(7.0, -3.0, sigma_p=0.01, sigma_v=0.01)

    sau = cap_nhat_kalman(track, do)

    np.testing.assert_allclose(sau.mean[:2], [7.0, -3.0], atol=1e-3)


def test_quan_sat_rat_nhieu_thi_gan_nhu_bo_qua() -> None:
    """R rất lớn so với P: trạng thái gần như không đổi."""
    P = np.diag([0.01] * 4)
    track = khoi_tao_track(1, position=[1.0, 2.0], covariance=P)
    do = _do_luong(500.0, -500.0, sigma_p=1000.0, sigma_v=1000.0)

    sau = cap_nhat_kalman(track, do)

    np.testing.assert_allclose(sau.mean[:2], [1.0, 2.0], atol=1e-3)


def test_cap_nhat_luon_lam_GIAM_do_bat_dinh() -> None:
    """Tính chất bắt buộc: thông tin mới không bao giờ làm ta kém chắc chắn hơn."""
    rng = np.random.default_rng(20260728)
    for _ in range(100):
        track = khoi_tao_track(1, position=rng.uniform(-50, 50, 2))
        do = _do_luong(
            *rng.uniform(-50, 50, 2),
            sigma_p=float(rng.uniform(0.1, 5)),
            sigma_v=float(rng.uniform(0.1, 5)),
        )

        sau = cap_nhat_kalman(track, do)

        assert np.trace(sau.covariance) < np.trace(track.covariance)


def test_hiep_phuong_sai_luon_doi_xung_va_nua_xac_dinh_duong() -> None:
    """Tính chất bắt buộc của mọi ma trận hiệp phương sai."""
    rng = np.random.default_rng(1)
    for _ in range(100):
        track = khoi_tao_track(1, position=rng.uniform(-50, 50, 2))
        do = _do_luong(
            *rng.uniform(-50, 50, 2),
            sigma_p=float(rng.uniform(0.01, 10)),
            sigma_v=float(rng.uniform(0.01, 10)),
        )

        P = cap_nhat_kalman(track, do).covariance

        np.testing.assert_allclose(P, P.T, atol=1e-12)
        assert np.all(np.linalg.eigvalsh(P) >= -1e-9)


def test_on_dinh_so_hoc_qua_2000_buoc() -> None:
    """Chạy dài phải giữ P đối xứng và xác định dương.

    Đây chính là lý do dùng dạng Joseph thay cho `(I-K)P`: dạng rút gọn
    tích luỹ sai số làm tròn và có thể khiến P mất đối xứng hoặc có trị
    riêng âm — khi đó `tr(P)` và `position_std` (feature 1, 2) ra giá trị
    vô nghĩa mà không có gì báo lỗi.
    """
    rng = np.random.default_rng(7)
    track = khoi_tao_track(1, position=[0.0, 0.0], velocity=[10.0, 0.0])

    for buoc in range(2000):
        track = du_doan(track)
        do = _do_luong(
            float(buoc) * 1.0 + rng.normal(0, 0.3),
            rng.normal(0, 0.3),
            sigma_p=0.5,
            sigma_v=1.0,
        )
        track = cap_nhat_kalman(track, do)

    P = track.covariance
    np.testing.assert_allclose(P, P.T, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(P) > 0), "P phải xác định dương sau 2000 bước"
    assert np.all(np.isfinite(P))


def test_bo_loc_hoi_tu_ve_gia_tri_that() -> None:
    """Cho quan sát ổn định thì trạng thái phải hội tụ về sự thật.

    Cũng gián tiếp kiểm chứng P0: nếu P0 vận tốc quá nhỏ (quá tự tin), bộ
    lọc sẽ hội tụ rất chậm về vận tốc thật.
    """
    that_x, that_vx = 100.0, 12.0
    track = khoi_tao_track(1, position=[0.0, 0.0])

    for buoc in range(60):
        track = du_doan(track)
        do = _do_luong(that_x + that_vx * buoc * 0.1, 0.0, that_vx, 0.0, 0.3, 0.5)
        track = cap_nhat_kalman(track, do)

    assert abs(track.mean[0] - (that_x + that_vx * 59 * 0.1)) < 1.0
    assert abs(track.mean[2] - that_vx) < 1.0


def test_la_ham_thuan_KHONG_sua_track_dau_vao() -> None:
    """BẮT BUỘC: đây là điều kiện để cập nhật giả định (WI-4.3) an toàn.

    Nếu hàm này sửa track tại chỗ, việc tính nhãn utility sẽ làm hỏng luôn
    tracker thật đang dùng để sinh các mẫu tiếp theo — hỏng toàn bộ dữ liệu
    huấn luyện mà không có dấu hiệu gì.
    """
    track = khoi_tao_track(1, position=[1.0, 2.0], velocity=[3.0, 4.0])
    mean_goc = track.mean.copy()
    cov_goc = track.covariance.copy()
    missed_goc = track.missed_frames

    cap_nhat_kalman(track, _do_luong(99.0, 99.0))

    np.testing.assert_array_equal(track.mean, mean_goc)
    np.testing.assert_array_equal(track.covariance, cov_goc)
    assert track.missed_frames == missed_goc


def test_cap_nhat_tu_XE_giu_nguyen_bo_dem_hop_tac() -> None:
    """Cập nhật bằng quan sát của xe KHÔNG được đặt lại bộ đếm hợp tác."""
    track = khoi_tao_track(1, position=[0.0, 0.0])
    for _ in range(5):
        track = du_doan(track)
    truoc = track.frames_since_external_update

    sau = cap_nhat_kalman(track, _do_luong(0.1, 0.0), tu_external=False)

    assert sau.missed_frames == 0
    assert sau.frames_since_external_update == truoc
    assert sau.frames_since_external_update > NEVER_RECEIVED_EXTERNAL_UPDATE


def test_cap_nhat_tu_UAV_dat_lai_bo_dem_hop_tac() -> None:
    """Cập nhật bằng tin UAV phải đưa bộ đếm hợp tác về 0."""
    track = khoi_tao_track(1, position=[0.0, 0.0])
    for _ in range(5):
        track = du_doan(track)

    sau = cap_nhat_kalman(track, _do_luong(0.1, 0.0), tu_external=True)

    assert sau.frames_since_external_update == 0


def test_cap_nhat_giu_nguyen_track_id_va_age() -> None:
    """Định danh và tuổi không được đổi khi cập nhật."""
    track = khoi_tao_track(42, position=[0.0, 0.0])
    for _ in range(3):
        track = du_doan(track)

    sau = cap_nhat_kalman(track, _do_luong(0.1, 0.0))

    assert sau.track_id == 42
    assert sau.age == 3


def test_nis_day_du_khac_feature_8() -> None:
    """NIS đầy đủ dùng cả 4 chiều — KHÔNG phải feature 8 (dạng xấp xỉ 2 chiều).

    Chốt bằng test để không ai nhầm lẫn hai đại lượng: bản thảo mục 4.1
    định nghĩa feature 8 là "squared center innovation divided by receiver
    and candidate position variance", chỉ dùng thành phần vị trí.
    """
    track = khoi_tao_track(1, position=[0.0, 0.0], covariance=np.eye(4))
    do = _do_luong(1.0, 0.0, 5.0, 0.0, sigma_p=1.0, sigma_v=1.0)

    nis = nis_day_du(track, do)

    # nu = [1, 0, 5, 0], S = 2I -> NIS = (1 + 25)/2 = 13
    assert nis == pytest.approx(13.0)
    # Dạng xấp xỉ chỉ dùng vị trí sẽ ra 1/2 = 0.5, khác hẳn.
    assert nis != pytest.approx(0.5)


def test_nis_khong_am() -> None:
    """NIS là dạng toàn phương với S xác định dương nên luôn >= 0."""
    rng = np.random.default_rng(3)
    for _ in range(100):
        track = khoi_tao_track(1, position=rng.uniform(-30, 30, 2))
        do = _do_luong(*rng.uniform(-30, 30, 2), sigma_p=0.5, sigma_v=0.5)
        assert nis_day_du(track, do) >= 0.0


def test_bao_loi_voi_do_luong_sai_kich_thuoc() -> None:
    """Đầu vào sai shape phải raise ngay, không lan xuống phép nhân ma trận."""
    track = khoi_tao_track(1, position=[0.0, 0.0])

    sai_z = Measurement(z=np.zeros(3), R=np.eye(4), velocity_known=True, confidence=0.5)
    with pytest.raises(ValueError, match="measurement.z"):
        cap_nhat_kalman(track, sai_z)

    sai_R = Measurement(z=np.zeros(4), R=np.eye(3), velocity_known=True, confidence=0.5)
    with pytest.raises(ValueError, match="measurement.R"):
        cap_nhat_kalman(track, sai_R)


def test_hoat_dong_voi_do_luong_that_tu_WI_2_2() -> None:
    """Phải ghép trơn tru với `tao_do_luong` của WI-2.2, kể cả nhánh chưa biết vận tốc."""
    track = khoi_tao_track(1, position=[0.0, 0.0])

    chua_biet_vt = tao_do_luong(x=1.0, y=1.0, confidence=0.8, velocity=None)
    sau = cap_nhat_kalman(track, chua_biet_vt)

    assert np.all(np.isfinite(sau.mean))
    # Vận tốc bất định lớn (15 m/s) nên quan sát vận tốc 0 gần như không
    # kéo được ước lượng — hậu nghiệm vẫn rất bất định về vận tốc.
    assert np.sqrt(sau.covariance[2, 2]) > 5.0


def test_cap_nhat_hai_lan_bang_mot_lan_voi_R_gop() -> None:
    """Tính nhất quán: hai quan sát độc lập cùng giá trị tương đương một quan sát chính xác gấp đôi.

    Cập nhật hai lần với R, hoặc một lần với R/2, phải cho cùng kết quả —
    tính chất cơ bản của bộ lọc Bayes tuyến tính. Sai công thức gain hoặc
    hiệp phương sai sẽ phá vỡ tính chất này.
    """
    P = np.diag([10.0] * 4)
    track = khoi_tao_track(1, position=[0.0, 0.0], covariance=P)

    hai_lan = cap_nhat_kalman(
        cap_nhat_kalman(track, _do_luong(4.0, 6.0, sigma_p=2.0, sigma_v=2.0)),
        _do_luong(4.0, 6.0, sigma_p=2.0, sigma_v=2.0),
    )
    mot_lan = cap_nhat_kalman(
        track, _do_luong(4.0, 6.0, sigma_p=2.0 / np.sqrt(2), sigma_v=2.0 / np.sqrt(2))
    )

    np.testing.assert_allclose(hai_lan.mean, mot_lan.mean, atol=1e-9)
    np.testing.assert_allclose(hai_lan.covariance, mot_lan.covariance, atol=1e-9)
