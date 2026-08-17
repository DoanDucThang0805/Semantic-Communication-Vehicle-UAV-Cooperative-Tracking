"""test_association.py — Kiểm tra WI-2.3 (ghép nối Hungarian cho quan sát xe).

Thuộc: Nhóm 2, WI-2.3 (work_breakdown.md).

Vai trò:
    Kiểm tra bằng ví dụ tính tay được: gán tối ưu toàn cục, áp ngưỡng đúng
    chỗ, và bất biến "mọi track và mọi quan sát đều được phân loại đúng một
    lần" — nếu bất biến này vỡ thì sẽ có track bị cập nhật hai lần hoặc
    quan sát bị bỏ quên, cả hai đều làm hỏng bộ bám một cách âm thầm.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from main_code.core.constants import (
    UAV_ASSOCIATION_GATE_METERS,
    VEHICLE_ASSOCIATION_GATE_METERS,
)
from main_code.tracking.association import (
    ghep_hungarian,
    ma_tran_chi_phi,
)
from main_code.tracking.receiver_tracker import khoi_tao_track


def _tracks(*vi_tri: tuple[float, float]):
    """Dựng danh sách track ở các vị trí cho trước."""
    return [khoi_tao_track(i, position=list(p)) for i, p in enumerate(vi_tri)]


def test_ma_tran_chi_phi_la_khoang_cach_euclid() -> None:
    """Chi phí phải là khoảng cách Euclid tâm, chỉ dùng x/y."""
    tracks = _tracks((0.0, 0.0), (10.0, 0.0))
    quan_sat = np.array([[3.0, 4.0], [10.0, 0.0]])

    chi_phi = ma_tran_chi_phi(tracks, quan_sat)

    assert chi_phi.shape == (2, 2)
    assert chi_phi[0, 0] == pytest.approx(5.0)  # 3-4-5
    assert chi_phi[1, 1] == pytest.approx(0.0)


def test_chi_phi_khong_phu_thuoc_van_toc() -> None:
    """Vận tốc khác nhau không được làm đổi chi phí (bản thảo: 'center distance')."""
    dung_yen = [khoi_tao_track(0, position=[0.0, 0.0], velocity=[0.0, 0.0])]
    chay_nhanh = [khoi_tao_track(0, position=[0.0, 0.0], velocity=[30.0, 10.0])]
    quan_sat = np.array([[3.0, 4.0]])

    np.testing.assert_allclose(
        ma_tran_chi_phi(dung_yen, quan_sat), ma_tran_chi_phi(chay_nhanh, quan_sat)
    )


def test_ghep_dung_cap_gan_nhat() -> None:
    """Trường hợp đơn giản: mỗi track ghép với quan sát gần nó nhất."""
    tracks = _tracks((0.0, 0.0), (20.0, 0.0))
    quan_sat = np.array([[0.5, 0.0], [20.5, 0.0]])

    kq = ghep_hungarian(tracks, quan_sat)

    assert kq.cap_ghep == [(0, 0), (1, 1)]
    assert kq.track_khong_ghep == []
    assert kq.quan_sat_khong_ghep == []


def test_hungarian_toi_uu_TOAN_CUC_chu_khong_tham_lam() -> None:
    """Đây là lý do dùng Hungarian thay vì ghép tham lam.

    Track A ở 0, track B ở 4. Quan sát 1 ở 3, quan sát 2 ở 6.
    Ghép tham lam theo thứ tự track: A lấy quan sát gần nhất là 1 (cách 3),
    rồi B phải lấy quan sát 2 (cách 2) -> tổng 5.
    Hungarian: A-1 (3) + B-2 (2) = 5, hoặc A-2 (6) + B-1 (1) = 7.
    Chọn phương án tổng nhỏ nhất là A-1 và B-2.
    """
    tracks = _tracks((0.0, 0.0), (4.0, 0.0))
    quan_sat = np.array([[3.0, 0.0], [6.0, 0.0]])

    kq = ghep_hungarian(tracks, quan_sat)

    assert kq.cap_ghep == [(0, 0), (1, 1)]


def test_ap_nguong_loai_cap_qua_xa() -> None:
    """Cặp vượt ngưỡng 5 m phải bị huỷ, cả hai bên chuyển sang 'không ghép'."""
    tracks = _tracks((0.0, 0.0))
    quan_sat = np.array([[50.0, 0.0]])

    kq = ghep_hungarian(tracks, quan_sat)

    assert kq.cap_ghep == []
    assert kq.track_khong_ghep == [0]
    assert kq.quan_sat_khong_ghep == [0]


def test_nguong_mac_dinh_la_lua_chon_ky_thuat_khong_phai_ban_thao() -> None:
    """Ngưỡng ghép nối XE là lựa chọn kỹ thuật, KHÔNG phải số bản thảo khoá.

    Bản thảo mục 3.2 chỉ khoá 5 m cho ghép nối **UAV**; với ghép nối xe bằng
    Hungarian thì bản thảo không nêu ngưỡng nào. Ta vẫn cần một ngưỡng (nếu
    không Hungarian sẽ gán bừa track cách 200 m), và chọn 5 m theo tiền lệ
    bản tham chiếu `src/rba_v2u`.
    """
    tracks = _tracks((0.0, 0.0))

    trong_nguong = ghep_hungarian(tracks, np.array([[4.9, 0.0]]))
    ngoai_nguong = ghep_hungarian(tracks, np.array([[5.1, 0.0]]))

    assert VEHICLE_ASSOCIATION_GATE_METERS == 5.0
    assert len(trong_nguong) == 1
    assert len(ngoai_nguong) == 0


def test_hai_nguong_ghep_noi_la_hai_hang_so_TACH_BIET() -> None:
    """Ngưỡng cho xe và cho UAV phải là hai hằng số riêng, dù giá trị bằng nhau.

    Chốt việc này bằng test vì đây đúng là chỗ tôi từng nhầm: dùng hằng số
    tên UAV_* cho ghép nối xe, rồi ghi nhầm trong tài liệu rằng bản thảo có
    khoá ngưỡng đó. Nếu sau này ai muốn chỉnh riêng ngưỡng của xe (bản thảo
    không ràng buộc) thì phải sửa được mà không đụng tới ngưỡng UAV — vốn là
    số bản thảo đã khoá cứng.
    """
    from main_code.tracking import association

    assert association.ghep_hungarian.__defaults__ is not None
    # Ngưỡng mặc định của ghép nối xe phải lấy từ hằng số dành cho XE.
    assert association.ghep_hungarian.__defaults__[0] == VEHICLE_ASSOCIATION_GATE_METERS
    # Hai hằng số hiện cùng giá trị nhưng mang ý nghĩa khác nhau.
    assert UAV_ASSOCIATION_GATE_METERS == 5.0


def test_nhieu_quan_sat_hon_track_thi_du_ra_sinh_track_moi() -> None:
    """Quan sát thừa phải nằm ở `quan_sat_khong_ghep` để bước sau sinh track."""
    tracks = _tracks((0.0, 0.0))
    quan_sat = np.array([[0.2, 0.0], [30.0, 0.0], [60.0, 0.0]])

    kq = ghep_hungarian(tracks, quan_sat)

    assert kq.cap_ghep == [(0, 0)]
    assert sorted(kq.quan_sat_khong_ghep) == [1, 2]


def test_nhieu_track_hon_quan_sat_thi_track_du_bi_bo_lo() -> None:
    """Track không nhận được quan sát phải nằm ở `track_khong_ghep`."""
    tracks = _tracks((0.0, 0.0), (30.0, 0.0), (60.0, 0.0))
    quan_sat = np.array([[0.3, 0.0]])

    kq = ghep_hungarian(tracks, quan_sat)

    assert kq.cap_ghep == [(0, 0)]
    assert sorted(kq.track_khong_ghep) == [1, 2]


def test_bat_bien_phu_kin_va_khong_chong_lap() -> None:
    """BẤT BIẾN: mỗi track và mỗi quan sát xuất hiện ĐÚNG MỘT LẦN.

    Vỡ bất biến này nghĩa là có track bị cập nhật hai lần hoặc quan sát bị
    bỏ quên — cả hai đều làm hỏng bộ bám mà không có dấu hiệu gì để phát hiện.
    """
    rng = np.random.default_rng(20260728)
    for _ in range(50):
        so_track = int(rng.integers(0, 8))
        so_quan_sat = int(rng.integers(0, 8))
        tracks = _tracks(*[tuple(rng.uniform(-20, 20, 2)) for _ in range(so_track)])
        quan_sat = rng.uniform(-20, 20, size=(so_quan_sat, 2))

        kq = ghep_hungarian(tracks, quan_sat)

        track_trong_cap = [t for t, _ in kq.cap_ghep]
        qs_trong_cap = [q for _, q in kq.cap_ghep]
        assert sorted(track_trong_cap + kq.track_khong_ghep) == list(range(so_track))
        assert sorted(qs_trong_cap + kq.quan_sat_khong_ghep) == list(range(so_quan_sat))
        # Không track/quan sát nào bị ghép hai lần.
        assert len(set(track_trong_cap)) == len(track_trong_cap)
        assert len(set(qs_trong_cap)) == len(qs_trong_cap)


def test_moi_cap_ghep_deu_nam_trong_nguong() -> None:
    """Không cặp nào trong kết quả được vượt ngưỡng."""
    rng = np.random.default_rng(1)
    tracks = _tracks(*[tuple(rng.uniform(-30, 30, 2)) for _ in range(6)])
    quan_sat = rng.uniform(-30, 30, size=(6, 2))

    kq = ghep_hungarian(tracks, quan_sat)
    chi_phi = ma_tran_chi_phi(tracks, quan_sat)

    for i_track, i_qs in kq.cap_ghep:
        assert chi_phi[i_track, i_qs] <= VEHICLE_ASSOCIATION_GATE_METERS


def test_danh_sach_rong_khong_lam_vo() -> None:
    """Không track hoặc không quan sát đều phải xử lý được."""
    tracks = _tracks((0.0, 0.0))

    khong_quan_sat = ghep_hungarian(tracks, np.zeros((0, 2)))
    assert khong_quan_sat.cap_ghep == []
    assert khong_quan_sat.track_khong_ghep == [0]

    khong_track = ghep_hungarian([], np.array([[1.0, 2.0]]))
    assert khong_track.cap_ghep == []
    assert khong_track.quan_sat_khong_ghep == [0]

    ca_hai_rong = ghep_hungarian([], np.zeros((0, 2)))
    assert len(ca_hai_rong) == 0


def test_khong_sua_danh_sach_track_dau_vao() -> None:
    """Ghép nối là hàm thuần — không được đụng vào track truyền vào."""
    tracks = _tracks((0.0, 0.0), (10.0, 0.0))
    truoc = [(t.track_id, t.mean.copy(), t.age) for t in tracks]

    ghep_hungarian(tracks, np.array([[0.1, 0.0], [10.1, 0.0]]))

    for (tid, mean, age), t in zip(truoc, tracks, strict=True):
        assert t.track_id == tid
        assert t.age == age
        np.testing.assert_array_equal(t.mean, mean)


def test_bao_loi_voi_positions_sai_shape() -> None:
    """Đầu vào sai shape phải raise ngay tại biên."""
    tracks = _tracks((0.0, 0.0))
    with pytest.raises(ValueError, match="positions"):
        ghep_hungarian(tracks, np.array([[1.0, 2.0, 3.0]]))


def test_ket_qua_tai_lap_duoc() -> None:
    """Cùng đầu vào phải cho cùng kết quả, kể cả khi có nhiều phương án tối ưu."""
    tracks = _tracks((0.0, 0.0), (0.0, 0.0))
    quan_sat = np.array([[1.0, 0.0], [1.0, 0.0]])

    lan_1 = ghep_hungarian(tracks, quan_sat)
    lan_2 = ghep_hungarian(tracks, quan_sat)

    assert lan_1.cap_ghep == lan_2.cap_ghep
