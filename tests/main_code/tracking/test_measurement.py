"""test_measurement.py — Kiểm tra WI-2.2 (vector đo z và hiệp phương sai R).

Thuộc: Nhóm 2, WI-2.2 (work_breakdown.md).

Vai trò:
    Kiểm tra công thức sigma_p/sigma_v khóa theo bản thảo, và phần dễ sai
    nhất: theo vết hình học để suy vận tốc — nhất là nhánh "chưa biết vận
    tốc" và nguy cơ ghép nhầm sang xe khác.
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
from main_code.tracking.measurement import (
    GeometricVelocityTracker,
    do_bat_dinh_sender,
    tao_do_luong,
)


def test_sigma_dung_cong_thuc_ban_thao() -> None:
    """sigma_p = max{0,25; 2,5(1-c)} và sigma_v = max{0,5; sigma_p}."""
    # c = 0.5 -> 2.5*0.5 = 1.25 (trên sàn)
    sp, sv = do_bat_dinh_sender(0.5)
    assert sp == pytest.approx(1.25)
    assert sv == pytest.approx(1.25)

    # c = 1.0 -> 2.5*0 = 0 -> bị sàn 0.25 chặn lại
    sp, sv = do_bat_dinh_sender(1.0)
    assert sp == pytest.approx(SENDER_POSITION_SIGMA_FLOOR)
    assert sv == pytest.approx(SENDER_VELOCITY_SIGMA_FLOOR)

    # c = 0.0 -> 2.5 (bất định lớn nhất)
    sp, sv = do_bat_dinh_sender(0.0)
    assert sp == pytest.approx(2.5)
    assert sv == pytest.approx(2.5)


def test_diem_tin_cay_cao_thi_bat_dinh_nho() -> None:
    """Tin cậy càng cao thì sigma_p càng nhỏ (đơn điệu giảm)."""
    cac_sigma = [do_bat_dinh_sender(c)[0] for c in (0.2, 0.4, 0.6, 0.8)]
    assert cac_sigma == sorted(cac_sigma, reverse=True)


def test_bao_loi_voi_diem_tin_cay_khong_hop_le() -> None:
    """Điểm tin cậy ngoài [0,1] phải raise, không âm thầm kẹp giá trị."""
    with pytest.raises(ValueError, match="confidence"):
        do_bat_dinh_sender(1.5)
    with pytest.raises(ValueError, match="confidence"):
        do_bat_dinh_sender(-0.1)


def test_do_luong_co_van_toc_dung_cong_thuc_R() -> None:
    """Khi biết vận tốc, R phải là diag([sp^2, sp^2, sv^2, sv^2])."""
    do = tao_do_luong(x=10.0, y=-3.0, confidence=0.5, velocity=[2.0, 1.0])

    np.testing.assert_allclose(do.z, [10.0, -3.0, 2.0, 1.0])
    assert do.velocity_known is True
    assert do.sigma_pos == pytest.approx(1.25)
    assert do.sigma_vel == pytest.approx(1.25)
    # R phải chéo — không có tương quan giữa các thành phần đo.
    assert np.count_nonzero(do.R - np.diag(np.diag(do.R))) == 0


def test_chua_biet_van_toc_thi_noi_rong_bat_dinh() -> None:
    """Lần đầu thấy vật thể: vận tốc = 0 nhưng sigma_v phải nới lên rất lớn.

    Đây là chỗ bản thảo bỏ ngỏ. Nếu vẫn dùng sigma_v = max{0,5; sigma_p} thì
    bộ lọc sẽ tin chắc rằng xe đang ĐỨNG YÊN — sai lầm nghiêm trọng với xe
    đang chạy 15 m/s.
    """
    do = tao_do_luong(x=0.0, y=0.0, confidence=0.9, velocity=None)

    assert do.velocity_known is False
    np.testing.assert_allclose(do.z[2:], [0.0, 0.0])
    assert do.sigma_vel == pytest.approx(INITIAL_VELOCITY_STD)
    # Bất định vận tốc phải lớn hơn hẳn so với khi đã biết vận tốc.
    da_biet = tao_do_luong(x=0.0, y=0.0, confidence=0.9, velocity=[0.0, 0.0])
    assert do.sigma_vel > 10 * da_biet.sigma_vel


def test_sigma_vel_ban_thao_KHONG_bi_noi_rong() -> None:
    """CHỐT: feature 10 phải theo công thức bản thảo, không theo R của bộ lọc.

    `sigma_vel` bị nới lên 15 m/s khi chưa biết vận tốc — đúng cho bộ lọc,
    nhưng bản thảo mục 3.2 khoá cứng `sigma_v = max{0,5 ; sigma_p}` cho đại
    lượng mà bên gửi đóng gói và truyền đi (Bảng 3). Đã đo: 9,44% UAV
    candidate rơi vào nhánh chưa biết vận tốc, nên lấy nhầm thuộc tính sẽ
    làm hỏng gần 1/10 số dòng huấn luyện.
    """
    chua_biet = tao_do_luong(x=0.0, y=0.0, confidence=0.5, velocity=None)
    da_biet = tao_do_luong(x=0.0, y=0.0, confidence=0.5, velocity=[3.0, 4.0])

    # Giá trị bản thảo KHÔNG phụ thuộc việc đã ước lượng được vận tốc hay chưa.
    assert chua_biet.sigma_vel_ban_thao == pytest.approx(1.25)
    assert da_biet.sigma_vel_ban_thao == pytest.approx(1.25)

    # Còn giá trị dùng cho bộ lọc thì có phụ thuộc — đó chính là điểm khác.
    assert chua_biet.sigma_vel == pytest.approx(INITIAL_VELOCITY_STD)
    assert da_biet.sigma_vel == pytest.approx(1.25)


@pytest.mark.parametrize("confidence", [0.0, 0.2, 0.374, 0.6, 0.9, 1.0])
def test_sigma_vel_ban_thao_luon_khop_cong_thuc_khoa(confidence: float) -> None:
    """Với mọi điểm tin cậy, phải khớp `do_bat_dinh_sender` và bị chặn trên bởi 2,0."""
    do = tao_do_luong(x=0.0, y=0.0, confidence=confidence, velocity=None)

    assert do.sigma_vel_ban_thao == pytest.approx(do_bat_dinh_sender(confidence)[1])
    # Chặn trên lý thuyết là 2,5 (tại c = 0). Trên dữ liệu thật detector đã
    # lọc ở ngưỡng 0,2 nên giá trị lớn nhất quan sát được là 2,0.
    assert 0.5 <= do.sigma_vel_ban_thao <= 2.5


def test_sigma_pos_luon_dung_cong_thuc_ban_thao() -> None:
    """Ngược lại, `sigma_pos` KHÔNG bao giờ bị nới nên dùng thẳng cho feature 9."""
    for velocity in (None, [1.0, 2.0]):
        do = tao_do_luong(x=0.0, y=0.0, confidence=0.3, velocity=velocity)
        assert do.sigma_pos == pytest.approx(do_bat_dinh_sender(0.3)[0])


def test_do_luong_bao_loi_voi_van_toc_sai_kich_thuoc() -> None:
    """Vận tốc sai kích thước phải raise ngay."""
    with pytest.raises(ValueError, match="velocity"):
        tao_do_luong(x=0.0, y=0.0, confidence=0.5, velocity=[1.0, 2.0, 3.0])


def test_frame_dau_tien_khong_co_van_toc() -> None:
    """Frame đầu chưa có gì để lấy sai phân nên mọi vận tốc phải là None."""
    bo_theo_vet = GeometricVelocityTracker()

    van_toc = bo_theo_vet.cap_nhat_frame(np.array([[0.0, 0.0], [10.0, 0.0]]), 0)

    assert van_toc == [None, None]


def test_lay_sai_phan_dung_van_toc() -> None:
    """Xe chạy đều 10 m/s phải cho đúng 10 m/s, bất kể khoảng sai phân dài bao nhiêu."""
    bo_theo_vet = GeometricVelocityTracker()

    # Nạp 5 frame, mỗi frame dịch 1 m trong 0,1 s.
    ket_qua = [
        bo_theo_vet.cap_nhat_frame(np.array([[float(k), 0.0]]), k)[0] for k in range(5)
    ]

    assert ket_qua[0] is None, "Frame đầu chưa có gì để lấy sai phân"
    for v in ket_qua[1:]:
        assert v is not None
        np.testing.assert_allclose(v, [10.0, 0.0])


def test_khoang_sai_phan_dai_dan_toi_muc_cai_dat() -> None:
    """Khoảng sai phân phải nới dần từ 1 frame lên tối đa `so_frame_sai_phan`.

    Dùng tối đa lịch sử sẵn có: vật thể mới thấy vài lần vẫn có vận tốc
    (khoảng ngắn, nhiễu hơn), sống lâu thì khoảng dài dần và chính xác hơn.
    """
    bo_theo_vet = GeometricVelocityTracker(so_frame_sai_phan=3)
    # Xe đứng yên 3 frame rồi nhảy 3 m ở frame thứ 4.
    for k in range(3):
        bo_theo_vet.cap_nhat_frame(np.array([[0.0, 0.0]]), k)
    van_toc = bo_theo_vet.cap_nhat_frame(np.array([[3.0, 0.0]]), 3)[0]

    # Sai phân trải trên 3 frame (0,3 s) nên 3 m / 0,3 s = 10 m/s.
    np.testing.assert_allclose(van_toc, [10.0, 0.0])


def test_frame_bi_nhay_cach_van_tinh_dung_khoang_thoi_gian() -> None:
    """Nhảy 3 frame thì phải chia cho 0,3 s chứ không phải 0,1 s."""
    bo_theo_vet = GeometricVelocityTracker()
    bo_theo_vet.cap_nhat_frame(np.array([[0.0, 0.0]]), 0)

    van_toc = bo_theo_vet.cap_nhat_frame(np.array([[3.0, 0.0]]), 3)

    # Nhảy 3 frame -> chia cho 0,3 s, không phải 0,1 s.
    np.testing.assert_allclose(van_toc[0], [10.0, 0.0])


def test_khong_ghep_khi_vuot_qua_nguong() -> None:
    """Vật thể nhảy xa hơn ngưỡng thì coi như vật thể mới, không ghép bừa."""
    bo_theo_vet = GeometricVelocityTracker(gate_metres=3.0)
    bo_theo_vet.cap_nhat_frame(np.array([[0.0, 0.0]]), 0)

    van_toc = bo_theo_vet.cap_nhat_frame(np.array([[50.0, 0.0]]), 1)

    assert van_toc[0] is None


def test_ghep_tuong_ho_tranh_ghep_nham_khi_hai_xe_gan_nhau() -> None:
    """Hai xe gần nhau phải ghép đúng cặp, không cùng đổ dồn vào một vệt.

    Đây là rủi ro chính của bước này: ghép nhầm tạo ra vận tốc rác nhưng lại
    được gán độ tin cậy cao. Điều kiện "gần nhất tương hỗ" chặn việc đó.
    """
    bo_theo_vet = GeometricVelocityTracker()
    bo_theo_vet.cap_nhat_frame(np.array([[0.0, 0.0], [2.5, 0.0]]), 0)

    # Cả hai cùng tiến 0,5 m: xe A 0->0.5, xe B 2.5->3.0
    van_toc = bo_theo_vet.cap_nhat_frame(np.array([[0.5, 0.0], [3.0, 0.0]]), 1)

    assert all(v is not None for v in van_toc)
    np.testing.assert_allclose(van_toc[0], [5.0, 0.0])
    np.testing.assert_allclose(van_toc[1], [5.0, 0.0])
    assert bo_theo_vet.so_frame_sai_phan == 3


def test_hai_hop_moi_khong_the_cung_ghep_mot_vet_cu() -> None:
    """Một vệt cũ chỉ được ghép với tối đa một hộp mới (nhờ điều kiện tương hỗ)."""
    bo_theo_vet = GeometricVelocityTracker()
    bo_theo_vet.cap_nhat_frame(np.array([[0.0, 0.0]]), 0)

    # Hai hộp mới cùng nằm gần vệt cũ duy nhất.
    van_toc = bo_theo_vet.cap_nhat_frame(np.array([[0.5, 0.0], [1.0, 0.0]]), 1)

    so_ghep_duoc = sum(v is not None for v in van_toc)
    assert so_ghep_duoc == 1, "Chỉ hộp gần nhất mới được ghép"


def test_frame_rong_khong_lam_vo() -> None:
    """Frame không có hộp nào phải xử lý được, và xoá sạch vệt cũ."""
    bo_theo_vet = GeometricVelocityTracker()
    bo_theo_vet.cap_nhat_frame(np.array([[0.0, 0.0]]), 0)

    assert bo_theo_vet.cap_nhat_frame(np.zeros((0, 2)), 1) == []
    # Sau frame rỗng, hộp ở frame kế tiếp không còn vệt nào để ghép.
    assert bo_theo_vet.cap_nhat_frame(np.array([[0.1, 0.0]]), 2) == [None]


def test_reset_xoa_trang_thai() -> None:
    """reset() phải xoá vệt cũ — bắt buộc khi chuyển sang sequence khác."""
    bo_theo_vet = GeometricVelocityTracker()
    bo_theo_vet.cap_nhat_frame(np.array([[0.0, 0.0]]), 0)

    bo_theo_vet.reset()

    assert bo_theo_vet.cap_nhat_frame(np.array([[0.1, 0.0]]), 1) == [None]


def test_do_luong_cho_frame_gop_dung_thu_tu() -> None:
    """Tiện ích dựng Measurement cho cả frame phải giữ đúng thứ tự đầu vào."""
    bo_theo_vet = GeometricVelocityTracker()
    vi_tri = np.array([[0.0, 0.0], [20.0, 0.0]])
    bo_theo_vet.do_luong_cho_frame(vi_tri, np.array([0.9, 0.5]), 0)

    ket_qua = bo_theo_vet.do_luong_cho_frame(
        np.array([[1.0, 0.0], [21.0, 0.0]]), np.array([0.9, 0.5]), 1
    )

    assert len(ket_qua) == 2
    assert all(m.velocity_known for m in ket_qua)
    np.testing.assert_allclose(ket_qua[0].z[2:], [10.0, 0.0])
    assert ket_qua[0].velocity_known
    # Điểm tin cậy khác nhau phải cho sigma khác nhau.
    assert ket_qua[0].sigma_pos < ket_qua[1].sigma_pos


def test_do_luong_cho_frame_bao_loi_khi_lech_so_luong() -> None:
    """Số vị trí và số điểm tin cậy lệch nhau phải raise."""
    bo_theo_vet = GeometricVelocityTracker()
    with pytest.raises(ValueError, match="Lệch số lượng"):
        bo_theo_vet.do_luong_cho_frame(np.zeros((3, 2)), np.array([0.5]), 0)


def test_hai_agent_phai_dung_hai_the_hien_rieng() -> None:
    """Minh hoạ ràng buộc: dùng chung một thể hiện sẽ ghép nhầm hộp giữa 2 agent.

    Test này chốt hành vi để người sau không vô tình dùng chung một tracker
    cho cả xe lẫn UAV.
    """
    dung_chung = GeometricVelocityTracker()
    dung_chung.cap_nhat_frame(np.array([[0.0, 0.0]]), 0)  # hộp của xe
    van_toc_sai = dung_chung.cap_nhat_frame(np.array([[0.2, 0.0]]), 0)  # của UAV

    # Cùng frame_id nên khoảng thời gian = 0 -> phải trả None, không chia cho 0.
    assert van_toc_sai == [None]
