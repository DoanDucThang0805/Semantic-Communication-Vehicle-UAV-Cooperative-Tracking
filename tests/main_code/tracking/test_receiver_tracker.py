"""test_receiver_tracker.py — Kiểm tra WI-2.1 (trạng thái track + dự đoán CV).

Thuộc: Nhóm 2, WI-2.1 (work_breakdown.md).

Vai trò:
    Kiểm tra bằng các ví dụ tính tay được: ma trận F/Q đúng công thức, dự
    đoán dịch chuyển đúng quãng đường, độ bất định tăng theo thời gian, và
    quan trọng nhất — hàm dự đoán là **hàm thuần**, không sửa track đầu vào
    (điều kiện bắt buộc để cập nhật giả định ở WI-4.3 an toàn).
"""

from __future__ import annotations

import sys
from dataclasses import FrozenInstanceError
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from main_code.core.constants import (
    FRAME_DT_SECONDS,
    INITIAL_POSITION_STD,
    INITIAL_VELOCITY_STD,
    NEVER_RECEIVED_EXTERNAL_UPDATE,
    PROCESS_NOISE_ACCEL_STD,
)
from main_code.tracking.receiver_tracker import (
    Track,
    du_doan,
    du_doan_tat_ca,
    hiep_phuong_sai_khoi_tao,
    khoi_tao_track,
    ma_tran_chuyen_trang_thai,
    ma_tran_nhieu_qua_trinh,
)


def test_ma_tran_F_dung_cong_thuc_ban_thao() -> None:
    """F phải khớp eq. 3: đơn vị + dt ở vị trí nối vị trí với vận tốc."""
    F = ma_tran_chuyen_trang_thai(dt=0.1)
    mong_doi = np.array(
        [
            [1.0, 0.0, 0.1, 0.0],
            [0.0, 1.0, 0.0, 0.1],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    np.testing.assert_allclose(F, mong_doi)


def test_ma_tran_Q_dung_mo_hinh_white_acceleration() -> None:
    """Q phải theo đúng dạng [[dt^4/4, dt^3/2], [dt^3/2, dt^2]] * sigma_a^2."""
    dt, sa = 0.1, 2.0
    Q = ma_tran_nhieu_qua_trinh(dt=dt, accel_std=sa)
    q = sa**2

    assert Q[0, 0] == pytest.approx(q * dt**4 / 4)
    assert Q[2, 2] == pytest.approx(q * dt**2)
    assert Q[0, 2] == pytest.approx(q * dt**3 / 2)
    # Trục y phải giống hệt trục x.
    assert Q[1, 1] == pytest.approx(Q[0, 0])
    assert Q[3, 3] == pytest.approx(Q[2, 2])
    assert Q[1, 3] == pytest.approx(Q[0, 2])


def test_Q_doi_xung_va_nua_xac_dinh_duong() -> None:
    """Q phải đối xứng và có mọi trị riêng >= 0 (điều kiện của hiệp phương sai)."""
    Q = ma_tran_nhieu_qua_trinh()
    np.testing.assert_allclose(Q, Q.T)
    assert np.all(np.linalg.eigvalsh(Q) >= -1e-12)


def test_Q_giu_tuong_quan_vi_tri_van_toc() -> None:
    """Số hạng chéo phải KHÁC 0 — bỏ nó đi là đánh giá sai độ bất định."""
    Q = ma_tran_nhieu_qua_trinh()
    assert Q[0, 2] > 0
    assert Q[1, 3] > 0


def test_P0_van_toc_bat_dinh_hon_han_vi_tri() -> None:
    """Lúc sinh track ta chưa biết vận tốc, nên P0 vận tốc phải lớn hơn nhiều."""
    P0 = hiep_phuong_sai_khoi_tao()

    assert P0[0, 0] == pytest.approx(INITIAL_POSITION_STD**2)
    assert P0[2, 2] == pytest.approx(INITIAL_VELOCITY_STD**2)
    assert P0[2, 2] > 10 * P0[0, 0]


def test_du_doan_dich_chuyen_dung_quang_duong() -> None:
    """Xe chạy 10 m/s trong 0,1 s phải dịch đúng 1 m."""
    track = khoi_tao_track(1, position=[0.0, 0.0], velocity=[10.0, 0.0])

    sau = du_doan(track, dt=0.1)

    assert sau.mean[0] == pytest.approx(1.0)
    assert sau.mean[1] == pytest.approx(0.0)
    # Vận tốc không đổi trong mô hình CV.
    np.testing.assert_allclose(sau.velocity, track.velocity)


def test_du_doan_lam_tang_do_bat_dinh() -> None:
    """Không có quan sát mới thì độ bất định chỉ được phép tăng."""
    track = khoi_tao_track(1, position=[0.0, 0.0], velocity=[5.0, 5.0])

    sau = du_doan(track)

    assert np.trace(sau.covariance) > np.trace(track.covariance)


def test_du_doan_tang_cac_bo_dem_thoi_gian() -> None:
    """Mỗi lần dự đoán phải tăng age, frames_since_external_update, missed."""
    track = khoi_tao_track(1, position=[0.0, 0.0])

    sau = du_doan(du_doan(track))

    assert sau.age == 2
    assert sau.missed_frames == 2
    # Track sinh từ quan sát của xe nên bộ đếm external bắt đầu từ mốc
    # "chưa bao giờ", rồi vẫn tăng đều theo thời gian.
    assert sau.frames_since_external_update == NEVER_RECEIVED_EXTERNAL_UPDATE + 2


def test_bo_dem_external_phan_biet_chua_tung_nhan_va_vua_nhan() -> None:
    """Hai tình huống khác hẳn nhau phải cho hai giá trị khác hẳn nhau.

    Đây là điểm học được từ bản tham chiếu src/rba_v2u: nếu khởi tạo bằng 0
    thì track 200 frame CHƯA TỪNG hợp tác sẽ trùng giá trị với track nhận
    tin cách đây 200 frame — feature 5 mất sạch ý nghĩa.
    """
    tu_xe = khoi_tao_track(1, position=[0.0, 0.0], tu_external=False)
    tu_uav = khoi_tao_track(2, position=[0.0, 0.0], tu_external=True)

    assert tu_xe.frames_since_external_update == NEVER_RECEIVED_EXTERNAL_UPDATE
    assert tu_uav.frames_since_external_update == 0

    # Sau 200 frame, hai bên vẫn phải phân biệt được.
    for _ in range(200):
        tu_xe, tu_uav = du_doan(tu_xe), du_doan(tu_uav)
    assert tu_xe.frames_since_external_update > 1000
    assert tu_uav.frames_since_external_update == 200


def test_P0_khong_bao_gio_tu_tin_hon_phep_do() -> None:
    """P0 phải lấy max với R của phép đo sinh ra track (học từ src/rba_v2u).

    Detection điểm tin cậy thấp có sigma_p = 2,5 m, lớn hơn P0 mặc định 2,0 m
    — khi đó phải theo detection, không được tự tin hơn chính nguồn dữ liệu.
    """
    R_lon = np.diag([2.5**2, 2.5**2, 0.5**2, 0.5**2])
    track = khoi_tao_track(1, position=[0.0, 0.0], measurement_covariance=R_lon)

    assert np.sqrt(track.covariance[0, 0]) == pytest.approx(2.5)
    # Chiều vận tốc thì P0 (15) lớn hơn R (0.5) nên giữ P0.
    assert np.sqrt(track.covariance[2, 2]) == pytest.approx(INITIAL_VELOCITY_STD)


def test_du_doan_la_ham_thuan_khong_sua_dau_vao() -> None:
    """BẮT BUỘC: dự đoán không được sửa track đầu vào.

    Đây là điều kiện để cập nhật giả định ở WI-4.3 (deep-copy tracker) không
    vô tình làm hỏng tracker thật đang dùng sinh các mẫu tiếp theo.
    """
    track = khoi_tao_track(1, position=[1.0, 2.0], velocity=[3.0, 4.0])
    mean_goc = track.mean.copy()
    cov_goc = track.covariance.copy()

    du_doan(track)

    np.testing.assert_array_equal(track.mean, mean_goc)
    np.testing.assert_array_equal(track.covariance, cov_goc)
    assert track.age == 0


def test_track_bat_bien() -> None:
    """Track phải frozen — không gán đè được thuộc tính."""
    track = khoi_tao_track(1, position=[0.0, 0.0])
    with pytest.raises(FrozenInstanceError):
        track.age = 99  # type: ignore[misc]


def test_khoi_tao_khong_co_van_toc_thi_bang_0() -> None:
    """Không truyền vận tốc thì đặt 0 — bù lại P0 vận tốc rất lớn."""
    track = khoi_tao_track(7, position=[3.0, -4.0])

    np.testing.assert_allclose(track.velocity, [0.0, 0.0])
    assert track.track_id == 7
    assert track.speed == pytest.approx(0.0)


def test_thuoc_tinh_tien_ich() -> None:
    """position/velocity/speed phải trả đúng phần tương ứng của trạng thái."""
    track = khoi_tao_track(1, position=[1.0, 2.0], velocity=[3.0, 4.0])

    np.testing.assert_allclose(track.position, [1.0, 2.0])
    np.testing.assert_allclose(track.velocity, [3.0, 4.0])
    assert track.speed == pytest.approx(5.0)


def test_khoi_tao_bao_loi_voi_kich_thuoc_sai() -> None:
    """Đầu vào sai kích thước phải raise ngay, không để lỗi lan xuống dưới."""
    with pytest.raises(ValueError, match="position"):
        khoi_tao_track(1, position=[1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="velocity"):
        khoi_tao_track(1, position=[1.0, 2.0], velocity=[1.0])
    with pytest.raises(ValueError, match="covariance"):
        khoi_tao_track(1, position=[1.0, 2.0], covariance=np.eye(3))


def test_du_doan_tat_ca_giu_thu_tu_va_khong_sua_dau_vao() -> None:
    """Dự đoán hàng loạt phải giữ nguyên thứ tự và không đụng danh sách gốc."""
    tracks = [
        khoi_tao_track(i, position=[float(i), 0.0], velocity=[1.0, 0.0])
        for i in range(3)
    ]

    sau = du_doan_tat_ca(tracks)

    assert [t.track_id for t in sau] == [0, 1, 2]
    assert all(t.age == 0 for t in tracks), "Danh sách gốc không được đổi"
    assert all(t.age == 1 for t in sau)


def test_do_bat_dinh_tang_dan_theo_thoi_gian_du_doan() -> None:
    """Dự đoán liên tiếp nhiều frame thì độ bất định phải tăng đơn điệu.

    Đây chính là cơ chế khiến feature `tr(P)` mang thông tin: track lâu
    không được cập nhật sẽ có độ bất định lớn dần.
    """
    track = khoi_tao_track(1, position=[0.0, 0.0], velocity=[10.0, 0.0])

    vet = []
    for _ in range(10):
        track = du_doan(track)
        vet.append(float(np.trace(track.covariance)))

    assert vet == sorted(vet), "tr(P) phải tăng đơn điệu khi chỉ dự đoán"


def test_tham_so_mac_dinh_dung_hang_so_da_khoa() -> None:
    """Giá trị mặc định phải lấy từ constants.py, không hard-code trong module."""
    F = ma_tran_chuyen_trang_thai()
    assert F[0, 2] == pytest.approx(FRAME_DT_SECONDS)

    Q = ma_tran_nhieu_qua_trinh()
    assert Q[2, 2] == pytest.approx(PROCESS_NOISE_ACCEL_STD**2 * FRAME_DT_SECONDS**2)


def test_track_dataclass_co_du_truong_can_cho_feature() -> None:
    """Track phải mang đủ thông tin cho 6 feature nhóm Receiver belief."""
    track = Track(
        track_id=1,
        mean=np.zeros(4),
        covariance=np.eye(4),
        age=5,
        frames_since_external_update=3,
        missed_frames=1,
    )
    # feature 1 tr(P), 2 position_std, 3 velocity_std lấy từ covariance;
    # feature 4 track_age, 5 time_since_external_update lấy từ 2 bộ đếm này.
    assert track.age == 5
    assert track.frames_since_external_update == 3
    assert np.trace(track.covariance) == pytest.approx(4.0)
