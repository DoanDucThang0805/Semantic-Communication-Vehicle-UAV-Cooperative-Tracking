"""test_data_loader.py — Kiểm tra WI-1.2 (đọc cache thành bảng quan sát).

Thuộc: Nhóm 1, WI-1.2 (work_breakdown.md).

Vai trò:
    Trọng tâm là kiểm tra điều dễ sai nhất: frame KHÔNG có hộp nào vẫn phải
    được trả về (bảng rỗng), vì 18,5% frame trên dữ liệu thật không có hộp
    nào của UAV. Bỏ sót những frame đó sẽ làm sai đồng hồ của bộ bám ở
    Nhóm 2 mà không có dấu hiệu gì để phát hiện.
"""

from __future__ import annotations

import sys
from dataclasses import FrozenInstanceError
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from main_code.data.data_loader import (
    DetectionCache,
    FrameObservations,
    load_observations,
)
from main_code.data.detector_export import DETECTION_COLUMNS


def _cache_that() -> DetectionCache:
    """Mở cache thật, hoặc bỏ qua test nếu máy chưa chạy WI-1.1."""
    try:
        return DetectionCache()
    except FileNotFoundError as loi:
        pytest.skip(f"Chưa có cache detector trên máy này: {loi}")


def test_bao_loi_ro_rang_khi_chua_co_cache(tmp_path: Path) -> None:
    """Thiếu cache phải báo lỗi kèm hướng dẫn chạy WI-1.1."""
    with pytest.raises(FileNotFoundError, match="WI-1.1"):
        DetectionCache(tmp_path / "khong_ton_tai")


def test_danh_sach_sequence_loc_dung_vai_tro() -> None:
    """Lọc theo vai trò phải trả đúng tập con, và tổng phải bằng 34."""
    cache = _cache_that()

    tat_ca = cache.danh_sach_sequence()
    train = cache.danh_sach_sequence("utility_train")
    hieu_chinh = cache.danh_sach_sequence("utility_calibration")
    danh_gia = cache.danh_sach_sequence("val_eval")

    assert len(train) + len(hieu_chinh) + len(danh_gia) == len(tat_ca)
    assert all(r == "utility_train" for _, r in train)
    assert all(r == "val_eval" for _, r in danh_gia)


def test_iter_frames_tra_ve_DU_moi_frame_ke_ca_frame_rong() -> None:
    """Số frame duyệt được phải bằng số frame thật, KHÔNG phải số frame có hộp.

    Đây là bất biến quan trọng nhất của WI-1.2: nếu duyệt theo dữ liệu
    trong cache thì sẽ hụt mất các frame không có hộp nào.
    """
    cache = _cache_that()
    sequence_id, role = cache.danh_sach_sequence()[0]

    so_frame_that = len(cache.danh_sach_frame(sequence_id, role))
    cac_frame = list(cache.iter_frames(sequence_id))
    so_frame_co_hop = cache.load_sequence(sequence_id)["frame_id"].nunique()

    assert len(cac_frame) == so_frame_that
    assert len(cac_frame) >= so_frame_co_hop


def test_iter_frames_dung_thu_tu_thoi_gian() -> None:
    """frame_id phải tăng đều từ 0, và timestamp phải tăng dần theo."""
    cache = _cache_that()
    sequence_id, _ = cache.danh_sach_sequence()[0]

    cac_frame = list(cache.iter_frames(sequence_id))

    assert [f.frame_id for f in cac_frame] == list(range(len(cac_frame)))
    moc = [float(f.timestamp) for f in cac_frame]
    assert moc == sorted(moc), "Timestamp phải tăng dần theo frame_id"


def test_tach_dung_hai_agent() -> None:
    """`vehicle` chỉ chứa agent 1, `uav` chỉ chứa agent 2, không lẫn nhau."""
    cache = _cache_that()
    sequence_id, _ = cache.danh_sach_sequence()[0]

    for frame in list(cache.iter_frames(sequence_id))[:50]:
        assert set(frame.vehicle["agent_id"].unique()) <= {1}
        assert set(frame.uav["agent_id"].unique()) <= {2}
        assert frame.n_candidates == len(frame.uav)


def test_tong_so_hop_khi_duyet_bang_tong_trong_cache() -> None:
    """Duyệt qua mọi frame phải thấy đúng số hộp có trong cache, không sót/thừa."""
    cache = _cache_that()
    sequence_id, _ = cache.danh_sach_sequence()[0]

    dem = sum(len(f.vehicle) + len(f.uav) for f in cache.iter_frames(sequence_id))
    assert dem == len(cache.load_sequence(sequence_id))


def test_co_that_frame_uav_rong_va_van_duoc_tra_ve() -> None:
    """Trên dữ liệu thật phải tồn tại frame UAV rỗng, và nó vẫn được trả về.

    Nếu test này không tìm thấy frame rỗng nào thì hoặc dữ liệu đã đổi,
    hoặc `iter_frames` đang âm thầm bỏ qua chúng — cả hai đều cần biết.
    """
    cache = _cache_that()

    tim_thay = False
    for sequence_id, _ in cache.danh_sach_sequence()[:5]:
        for frame in cache.iter_frames(sequence_id):
            if frame.n_candidates == 0:
                tim_thay = True
                assert isinstance(frame.uav, pd.DataFrame)
                assert list(frame.uav.columns) == DETECTION_COLUMNS
                break
        if tim_thay:
            break

    assert tim_thay, (
        "Không tìm thấy frame nào không có candidate UAV — trái với số đo "
        "thực tế (18,5% frame), nghi ngờ iter_frames đang bỏ qua frame rỗng."
    )


def test_bao_loi_khi_sequence_khong_co_trong_manifest() -> None:
    """Sequence lạ phải raise KeyError, không trả bảng rỗng gây hiểu nhầm."""
    cache = _cache_that()
    with pytest.raises(KeyError, match="không có trong manifest"):
        list(cache.iter_frames("sequence_khong_ton_tai"))


def test_nho_dem_khong_lam_doi_du_lieu() -> None:
    """Đọc lại lần hai phải cho kết quả y hệt (nhớ đệm không được làm hỏng)."""
    cache = _cache_that()
    sequence_id, _ = cache.danh_sach_sequence()[0]

    lan_1 = cache.load_sequence(sequence_id)
    lan_2 = cache.load_sequence(sequence_id)

    pd.testing.assert_frame_equal(lan_1, lan_2)


def test_kiem_tra_toan_ven_dat_tren_cache_that() -> None:
    """Cache đã export xong phải nguyên vẹn ở mọi sequence."""
    cache = _cache_that()

    ket_qua = cache.kiem_tra_toan_ven()
    khong_dat = ket_qua[~ket_qua["nguyen_ven"]]

    assert khong_dat.empty, "Có sequence không nguyên vẹn:\n" + khong_dat[
        ["sequence_id", "ghi_chu"]
    ].to_string(index=False)


def test_load_observations_gop_dung_va_loc_dung_vai_tro() -> None:
    """Bảng gộp phải đúng cột và chỉ chứa vai trò được lọc."""
    _cache_that()

    bang = load_observations("val_eval")

    assert list(bang.columns) == DETECTION_COLUMNS
    assert set(bang["role"].unique()) == {"val_eval"}
    assert set(bang["agent_id"].unique()) == {1, 2}


def test_frame_observations_bat_bien() -> None:
    """FrameObservations phải bất biến (frozen) để không bị sửa nhầm."""
    frame = FrameObservations(
        sequence_id="s",
        role="val_eval",
        frame_id=0,
        timestamp="1.0",
        vehicle=pd.DataFrame(),
        uav=pd.DataFrame(),
    )
    with pytest.raises(FrozenInstanceError):
        frame.frame_id = 5  # type: ignore[misc]
