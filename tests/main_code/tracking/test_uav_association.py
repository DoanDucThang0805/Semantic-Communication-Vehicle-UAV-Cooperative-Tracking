"""test_uav_association.py — Kiểm tra WI-2.4 (ghép UAV candidate tuần tự).

Thuộc: Nhóm 2, WI-2.4 (work_breakdown.md).

Vai trò:
    Kiểm tra ba điều dễ hiểu sai nhất:
    1. Hai candidate ĐƯỢC PHÉP cùng trỏ về một track (khác hẳn ghép nối xe);
    2. Luôn trả về khoảng cách kể cả khi ngoài gate, để WI-3.7 chặn được;
    3. Không có track nào thì trả None chứ KHÔNG phải `inf` — `inf` sẽ lan
       thành NaN trong vector đặc trưng.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from main_code.core.constants import UAV_ASSOCIATION_GATE_METERS
from main_code.tracking.receiver_tracker import khoi_tao_track
from main_code.tracking.uav_association import (
    ghep_nhieu_uav_candidate,
    ghep_uav_candidate,
)


def _tracks(*vi_tri: tuple[float, float]):
    """Dựng danh sách track ở các vị trí cho trước."""
    return [khoi_tao_track(i, position=list(p)) for i, p in enumerate(vi_tri)]


def test_ghep_duoc_track_gan_nhat_trong_gate() -> None:
    """Candidate phải trỏ về track gần nhất khi nằm trong bán kính 5 m."""
    tracks = _tracks((0.0, 0.0), (20.0, 0.0))

    kq = ghep_uav_candidate(tracks, np.array([1.0, 0.0]))

    assert kq.chi_so_track == 0
    assert kq.khoang_cach == pytest.approx(1.0)
    assert kq.co_track_hop_le is True


def test_ngoai_gate_thi_khong_ghep_NHUNG_van_bao_khoang_cach() -> None:
    """Đây là điểm mấu chốt: ngoài gate vẫn phải cho biết cách bao xa.

    Bản thảo mục 4.1 yêu cầu khi không có track hợp lệ thì gán "a bounded
    large innovation" — muốn tính giá trị đó, WI-3.7 cần biết khoảng cách
    thật rồi mới chặn. Trả về None ở đây sẽ làm mất thông tin đó.
    """
    tracks = _tracks((0.0, 0.0))

    kq = ghep_uav_candidate(tracks, np.array([30.0, 0.0]))

    assert kq.chi_so_track is None
    assert kq.co_track_hop_le is False
    assert kq.khoang_cach == pytest.approx(30.0)
    assert kq.chi_so_track_gan_nhat == 0


def test_khong_co_track_nao_thi_khoang_cach_la_None_khong_phai_inf() -> None:
    """Danh sách track rỗng phải cho `khoang_cach = None`, KHÔNG phải inf.

    Dùng `inf` sẽ lan vào phép tính NIS thành `inf`/`NaN` trong vector đặc
    trưng — Random Forest không xử lý được và rất khó truy vết ngược. Bản
    tham chiếu `src/rba_v2u` trả `float("inf")` rồi phải chặn lại ở tầng
    feature; ở đây chặn ngay từ gốc bằng kiểu dữ liệu.
    """
    kq = ghep_uav_candidate([], np.array([1.0, 2.0]))

    assert kq.chi_so_track is None
    assert kq.khoang_cach is None
    assert kq.chi_so_track_gan_nhat is None
    assert not np.isinf(kq.khoang_cach or 0.0)


def test_hai_candidate_DUOC_PHEP_cung_tro_ve_mot_track() -> None:
    """Khác hẳn ghép nối xe: UAV candidate KHÔNG loại trừ lẫn nhau.

    Mỗi candidate là một quyết định truyền tin độc lập — tại lúc tính đặc
    trưng ta chưa biết cái nào sẽ được gửi, nên không thể gán loại trừ.
    """
    tracks = _tracks((0.0, 0.0))

    ket_qua = ghep_nhieu_uav_candidate(
        tracks, np.array([[0.5, 0.0], [1.0, 0.0], [1.5, 0.0]])
    )

    assert [k.chi_so_track for k in ket_qua] == [0, 0, 0]


def test_bien_gate_dung_5m_theo_ban_thao() -> None:
    """Ngưỡng 5 m cho UAV là số bản thảo mục 3.2 KHOÁ (khác ghép nối xe)."""
    tracks = _tracks((0.0, 0.0))

    assert UAV_ASSOCIATION_GATE_METERS == 5.0
    assert ghep_uav_candidate(tracks, np.array([5.0, 0.0])).chi_so_track == 0
    assert ghep_uav_candidate(tracks, np.array([5.001, 0.0])).chi_so_track is None


def test_chon_dung_track_gan_nhat_khi_co_nhieu_track_trong_gate() -> None:
    """Nhiều track cùng trong gate thì phải chọn cái GẦN NHẤT."""
    tracks = _tracks((0.0, 0.0), (2.0, 0.0), (4.0, 0.0))

    kq = ghep_uav_candidate(tracks, np.array([2.4, 0.0]))

    assert kq.chi_so_track == 1
    assert kq.khoang_cach == pytest.approx(0.4)


def test_ba_truong_luon_nhat_quan_voi_nhau() -> None:
    """BẤT BIẾN: chi_so_track khác None ⟺ khoang_cach <= gate."""
    rng = np.random.default_rng(20260728)
    for _ in range(200):
        so_track = int(rng.integers(0, 6))
        tracks = _tracks(*[tuple(rng.uniform(-15, 15, 2)) for _ in range(so_track)])
        kq = ghep_uav_candidate(tracks, rng.uniform(-15, 15, 2))

        if kq.chi_so_track is not None:
            assert kq.khoang_cach is not None
            assert kq.khoang_cach <= UAV_ASSOCIATION_GATE_METERS
            assert kq.chi_so_track == kq.chi_so_track_gan_nhat
        elif kq.khoang_cach is not None:
            assert kq.khoang_cach > UAV_ASSOCIATION_GATE_METERS
            assert kq.chi_so_track_gan_nhat is not None
        else:
            assert so_track == 0


def test_khong_bao_gio_tra_ve_gia_tri_khong_huu_han() -> None:
    """Không kịch bản nào được sinh ra inf/NaN trong khoảng cách."""
    rng = np.random.default_rng(7)
    for _ in range(100):
        tracks = _tracks(*[tuple(rng.uniform(-1e3, 1e3, 2)) for _ in range(3)])
        kq = ghep_uav_candidate(tracks, rng.uniform(-1e3, 1e3, 2))
        assert kq.khoang_cach is not None
        assert np.isfinite(kq.khoang_cach)


def test_khong_sua_danh_sach_track_dau_vao() -> None:
    """Hàm thuần — không được đụng vào track truyền vào."""
    tracks = _tracks((0.0, 0.0), (10.0, 0.0))
    truoc = [(t.mean.copy(), t.age) for t in tracks]

    ghep_uav_candidate(tracks, np.array([0.5, 0.0]))

    for (mean, age), t in zip(truoc, tracks, strict=True):
        np.testing.assert_array_equal(t.mean, mean)
        assert t.age == age


def test_danh_sach_candidate_rong() -> None:
    """Frame không có candidate nào phải trả danh sách rỗng, không lỗi."""
    tracks = _tracks((0.0, 0.0))

    assert ghep_nhieu_uav_candidate(tracks, np.zeros((0, 2))) == []


def test_bao_loi_voi_dau_vao_sai_shape() -> None:
    """Đầu vào sai shape phải raise ngay tại biên."""
    tracks = _tracks((0.0, 0.0))

    with pytest.raises(ValueError, match="position"):
        ghep_uav_candidate(tracks, np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError, match="positions"):
        ghep_nhieu_uav_candidate(tracks, np.array([[1.0, 2.0, 3.0]]))


def test_giu_dung_thu_tu_candidate() -> None:
    """Kết quả phải cùng thứ tự với đầu vào để bước sau ghép đúng candidate."""
    tracks = _tracks((0.0, 0.0), (50.0, 0.0))
    vi_tri = np.array([[50.2, 0.0], [0.3, 0.0], [999.0, 0.0]])

    ket_qua = ghep_nhieu_uav_candidate(tracks, vi_tri)

    assert [k.chi_so_track for k in ket_qua] == [1, 0, None]
