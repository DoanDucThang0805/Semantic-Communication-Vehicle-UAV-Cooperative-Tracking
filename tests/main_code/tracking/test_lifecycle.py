"""test_lifecycle.py — Kiểm tra WI-2.5 (vòng đời track).

Thuộc: Nhóm 2, WI-2.5 (work_breakdown.md).

Vai trò:
    Trọng tâm là điểm mấu chốt của cả bài: cập nhật bằng quan sát của **xe**
    KHÔNG được đặt lại `frames_since_external_update`. Cài nhầm chỗ này sẽ
    xoá sạch tín hiệu mà feature 5 mang, và không có phép kiểm nào ở bước
    sau phát hiện ra được.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from main_code.core.constants import (
    NEVER_RECEIVED_EXTERNAL_UPDATE,
    TRACK_MAX_MISSED_FRAMES,
)
from main_code.tracking.lifecycle import (
    BoCapPhatIdTrack,
    danh_dau_da_cap_nhat,
    loai_track_qua_han,
    track_qua_han,
)
from main_code.tracking.receiver_tracker import du_doan, khoi_tao_track


def test_cap_nhat_tu_XE_KHONG_dat_lai_bo_dem_external() -> None:
    """ĐIỂM MẤU CHỐT: xe nhìn thấy track không có nghĩa là đã hợp tác với UAV.

    Nếu cài nhầm thành "cập nhật nào cũng đặt lại cả hai bộ đếm" thì
    feature 5 sẽ luôn xấp xỉ 0 với mọi track mà xe đang nhìn thấy — xoá sạch
    tín hiệu "thông tin hợp tác đã cũ" mà RBA-Update cần học.
    """
    track = khoi_tao_track(1, position=[0.0, 0.0])
    for _ in range(10):
        track = du_doan(track)
    external_truoc = track.frames_since_external_update

    sau = danh_dau_da_cap_nhat(track, tu_external=False)

    assert sau.missed_frames == 0, "Cập nhật bằng xe vẫn phải xoá missed_frames"
    assert (
        sau.frames_since_external_update == external_truoc
    ), "Cập nhật bằng xe KHÔNG được đụng tới bộ đếm hợp tác"


def test_cap_nhat_tu_UAV_dat_lai_ca_hai_bo_dem() -> None:
    """Tin từ UAV mới là 'thông tin hợp tác' nên đặt lại cả hai bộ đếm."""
    track = khoi_tao_track(1, position=[0.0, 0.0])
    for _ in range(10):
        track = du_doan(track)

    sau = danh_dau_da_cap_nhat(track, tu_external=True)

    assert sau.missed_frames == 0
    assert sau.frames_since_external_update == 0


def test_bo_dem_external_tang_lai_sau_khi_nhan_tin_UAV() -> None:
    """Sau khi nhận tin UAV, bộ đếm phải bắt đầu đếm lại từ 0 chứ không về mốc 'chưa bao giờ'."""
    track = khoi_tao_track(1, position=[0.0, 0.0])
    track = danh_dau_da_cap_nhat(track, tu_external=True)

    for _ in range(5):
        track = du_doan(track)

    assert track.frames_since_external_update == 5
    assert track.frames_since_external_update < NEVER_RECEIVED_EXTERNAL_UPDATE


def test_cap_nhat_khong_dung_toi_age() -> None:
    """Tuổi track chỉ phụ thuộc thời gian, không phụ thuộc có được cập nhật hay không."""
    track = khoi_tao_track(1, position=[0.0, 0.0])
    for _ in range(7):
        track = du_doan(track)

    sau = danh_dau_da_cap_nhat(track, tu_external=True)

    assert sau.age == 7


def test_cap_nhat_la_ham_thuan() -> None:
    """Không được sửa track truyền vào."""
    track = khoi_tao_track(1, position=[0.0, 0.0])
    track = du_doan(track)
    missed_truoc = track.missed_frames

    danh_dau_da_cap_nhat(track, tu_external=True)

    assert track.missed_frames == missed_truoc


def test_nguong_xoa_track_dung_8_frame() -> None:
    """Giữ khi missed <= 8, xoá ở lần trượt thứ 9 (theo bản tham chiếu).

    Bản thảo viết "removed after eight missed frames" — mơ hồ ở đúng một
    frame. Chọn cách đọc "sống sót qua 8 lần trượt", trùng bản tham chiếu
    `src/rba_v2u` để hai bản cho cùng số track ở mọi frame.
    """
    assert TRACK_MAX_MISSED_FRAMES == 8

    track = khoi_tao_track(1, position=[0.0, 0.0])
    for so_lan_truot in range(1, 11):
        track = du_doan(track)
        assert track.missed_frames == so_lan_truot
        assert track_qua_han(track) == (so_lan_truot > 8)


def test_track_duoc_cap_nhat_thi_khong_bao_gio_qua_han() -> None:
    """Track được cập nhật đều đặn phải sống mãi, dù đã rất già."""
    track = khoi_tao_track(1, position=[0.0, 0.0])

    for _ in range(500):
        track = danh_dau_da_cap_nhat(du_doan(track), tu_external=False)

    assert track.age == 500
    assert not track_qua_han(track)


def test_loai_track_tach_dung_hai_nhom() -> None:
    """Phải trả về cả nhóm giữ lại lẫn nhóm bị xoá, không mất track nào."""
    song = khoi_tao_track(0, position=[0.0, 0.0])
    chet = khoi_tao_track(1, position=[1.0, 0.0])
    for _ in range(9):
        chet = du_doan(chet)

    giu, xoa = loai_track_qua_han([song, chet])

    assert [t.track_id for t in giu] == [0]
    assert [t.track_id for t in xoa] == [1]
    assert len(giu) + len(xoa) == 2


def test_loai_track_giu_nguyen_thu_tu() -> None:
    """Thứ tự tương đối phải giữ nguyên để chỉ số track không nhảy loạn."""
    tracks = [khoi_tao_track(i, position=[float(i), 0.0]) for i in range(5)]

    giu, xoa = loai_track_qua_han(tracks)

    assert [t.track_id for t in giu] == [0, 1, 2, 3, 4]
    assert xoa == []


def test_loai_track_la_ham_thuan() -> None:
    """Không được sửa danh sách hay track đầu vào."""
    tracks = [khoi_tao_track(0, position=[0.0, 0.0])]
    truoc = list(tracks)

    loai_track_qua_han(tracks)

    assert tracks == truoc
    assert len(tracks) == 1


def test_danh_sach_rong() -> None:
    """Danh sách rỗng phải xử lý được."""
    giu, xoa = loai_track_qua_han([])
    assert giu == []
    assert xoa == []


def test_cap_phat_id_khong_bao_gio_trung() -> None:
    """ID cấp ra phải duy nhất và tăng dần."""
    bo_cap = BoCapPhatIdTrack()

    cac_id = [bo_cap.cap_phat() for _ in range(100)]

    assert cac_id == list(range(100))
    assert len(set(cac_id)) == 100


def test_reset_id_ve_0_cho_sequence_moi() -> None:
    """Sang sequence mới thì ID bắt đầu lại từ 0 để dễ đối chiếu."""
    bo_cap = BoCapPhatIdTrack()
    bo_cap.cap_phat()
    bo_cap.cap_phat()

    bo_cap.reset()

    assert bo_cap.cap_phat() == 0


def test_vong_doi_day_du_mot_track() -> None:
    """Kịch bản trọn vẹn: sinh -> xe cập nhật -> UAV cập nhật -> mất dấu -> chết."""
    bo_cap = BoCapPhatIdTrack()
    track = khoi_tao_track(bo_cap.cap_phat(), position=[0.0, 0.0])

    # Chưa bao giờ hợp tác.
    assert track.frames_since_external_update == NEVER_RECEIVED_EXTERNAL_UPDATE

    # Xe nhìn thấy 5 frame liên tiếp — vẫn chưa hợp tác lần nào.
    for _ in range(5):
        track = danh_dau_da_cap_nhat(du_doan(track), tu_external=False)
    assert track.frames_since_external_update > NEVER_RECEIVED_EXTERNAL_UPDATE
    assert track.missed_frames == 0

    # Nhận tin UAV — bộ đếm hợp tác về 0.
    track = danh_dau_da_cap_nhat(du_doan(track), tu_external=True)
    assert track.frames_since_external_update == 0

    # Mất dấu hoàn toàn 9 frame -> chết.
    for _ in range(9):
        track = du_doan(track)
    assert track_qua_han(track)
    assert track.age == 15


def test_hai_track_mat_dau_khac_nhau_thi_chet_khac_thoi_diem() -> None:
    """Track được cập nhật gần đây phải sống lâu hơn track bỏ lâu."""
    moi_mat = khoi_tao_track(0, position=[0.0, 0.0])
    lau_mat = khoi_tao_track(1, position=[0.0, 0.0])

    for _ in range(5):
        lau_mat = du_doan(lau_mat)
    for _ in range(5):
        moi_mat, lau_mat = du_doan(moi_mat), du_doan(lau_mat)

    giu, xoa = loai_track_qua_han([moi_mat, lau_mat])

    assert [t.track_id for t in giu] == [0]
    assert [t.track_id for t in xoa] == [1]


def test_nguong_tuy_chinh_duoc() -> None:
    """Cho phép truyền ngưỡng khác để thử nghiệm, không hard-code."""
    track = khoi_tao_track(0, position=[0.0, 0.0])
    for _ in range(4):
        track = du_doan(track)

    assert not track_qua_han(track, max_missed_frames=8)
    assert track_qua_han(track, max_missed_frames=3)


def test_bo_dem_external_cua_track_chua_tung_hop_tac_van_lon_sau_khi_cap_nhat() -> None:
    """Track được xe nuôi sống hàng trăm frame mà chưa từng nhận tin UAV.

    Đây chính là tình huống mà một tin nhắn UAV có giá trị cao nhất, nên
    feature 5 phải phản ánh được — giá trị vẫn phải rất lớn.
    """
    track = khoi_tao_track(0, position=[0.0, 0.0])

    for _ in range(300):
        track = danh_dau_da_cap_nhat(du_doan(track), tu_external=False)

    assert track.missed_frames == 0, "Xe vẫn đang nhìn thấy nó"
    assert track.frames_since_external_update > NEVER_RECEIVED_EXTERNAL_UPDATE
    assert track.age == 300


def test_hai_hang_so_lay_tu_constants() -> None:
    """Không hard-code số trong module — phải lấy từ constants.py."""
    assert TRACK_MAX_MISSED_FRAMES == 8
    assert NEVER_RECEIVED_EXTERNAL_UPDATE == 10_000


def test_khong_lam_tron_hay_kep_gia_tri_bo_dem() -> None:
    """Bộ đếm phải là số nguyên tăng đều, không bị kẹp trần."""
    track = khoi_tao_track(0, position=[0.0, 0.0])
    for k in range(1, 51):
        track = du_doan(track)
        assert isinstance(track.age, int)
        assert track.age == k


@pytest.mark.parametrize("tu_external", [True, False])
def test_cap_nhat_luon_xoa_missed_frames(tu_external: bool) -> None:
    """Dù nguồn nào, `missed_frames` cũng phải về 0 — track vừa được thấy."""
    track = khoi_tao_track(0, position=[0.0, 0.0])
    for _ in range(6):
        track = du_doan(track)

    assert danh_dau_da_cap_nhat(track, tu_external=tu_external).missed_frames == 0
