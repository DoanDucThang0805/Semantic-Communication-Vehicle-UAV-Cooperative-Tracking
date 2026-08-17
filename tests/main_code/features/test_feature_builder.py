"""test_feature_builder.py — Kiểm tra WI-3.17 (gộp 16 feature).

Thuộc: Nhóm 3 (work_breakdown.md).

Vai trò:
    Đây là cửa duy nhất để lấy vector đặc trưng, nên hai bất biến phải được
    chốt cứng: (1) thứ tự 16 cột khớp `core.schema.FEATURE_COLUMNS`, vì lệch
    thứ tự sẽ khiến mô hình học sai hoàn toàn mà mọi test đơn lẻ vẫn xanh;
    (2) không có giá trị nào là NaN/inf ở mọi tổ hợp đầu vào hợp lệ, kể cả
    ca 19,2% không có track.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from main_code.channel.channel_scenario import ChannelScenario, kich_ban_mac_dinh
from main_code.core.constants import (
    INNOVATION_NORM_BOUND,
    NEVER_RECEIVED_EXTERNAL_UPDATE,
)
from main_code.core.schema import FEATURE_COLUMNS, FORBIDDEN_FEATURE_COLUMNS
from main_code.features.feature_builder import build_features
from main_code.tracking.measurement import tao_do_luong
from main_code.tracking.receiver_tracker import du_doan, khoi_tao_track

POSE_XE = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
POSE_UAV = np.array([10.0, 0.0, 40.0, 0.0, 0.0, 0.0])


def _dung(track=None, khoang_cach=None, **kwargs):
    """Dựng vector đặc trưng với tham số mặc định gọn cho test."""
    mac_dinh = {
        "measurement": tao_do_luong(x=1.0, y=2.0, confidence=0.5, velocity=[3.0, 4.0]),
        "scenario": kich_ban_mac_dinh(),
        "ego_speed_kmh": 36.0,
        "receiver_pose": POSE_XE,
        "sender_pose": POSE_UAV,
    }
    mac_dinh.update(kwargs)
    return build_features(
        track=track, khoang_cach_track_gan_nhat=khoang_cach, **mac_dinh
    )


def test_tra_ve_dung_16_cot_dung_thu_tu() -> None:
    """BẤT BIẾN SỐ MỘT: lệch thứ tự cột thì mô hình học sai hoàn toàn."""
    phi = _dung()
    mang = phi.to_array()

    assert mang.shape == (16,)
    assert phi.column_names() == FEATURE_COLUMNS
    # Đối chiếu từng phần tử với thuộc tính cùng tên.
    for i, ten in enumerate(FEATURE_COLUMNS):
        assert mang[i] == pytest.approx(getattr(phi, ten))


def test_khong_co_cot_bi_cam_nao_lot_vao() -> None:
    """Ràng buộc G0: chữ ký hàm không có tham số ground truth nào."""
    phi = _dung()

    for cot in FORBIDDEN_FEATURE_COLUMNS:
        assert not hasattr(phi, cot)


def test_moi_gia_tri_deu_huu_han_o_ca_hai_nhanh() -> None:
    """Không NaN, không inf — cả khi có track lẫn khi không."""
    track = khoi_tao_track(1, position=[0.0, 0.0])

    for phi in (_dung(track=track, khoang_cach=1.2), _dung(khoang_cach=42.0)):
        mang = phi.to_array()
        assert np.all(np.isfinite(mang)), f"Có giá trị không hữu hạn: {mang}"


def test_nhanh_khong_co_track_dung_dung_gia_tri_P0() -> None:
    """Ca 19,2%: cả 5 feature nhóm A+B phải chuyển sang giá trị thay thế."""
    phi = _dung(khoang_cach=80.0)

    assert phi.receiver_cov_trace == pytest.approx(458.0)
    assert phi.position_std == pytest.approx(2.0)
    assert phi.velocity_std == pytest.approx(15.0)
    assert phi.track_age == 0.0
    assert phi.time_since_external_update == pytest.approx(
        NEVER_RECEIVED_EXTERNAL_UPDATE
    )
    assert phi.innovation_norm == pytest.approx(INNOVATION_NORM_BOUND)


def test_feature_8_dung_dung_ket_qua_cua_feature_2_va_7_va_9() -> None:
    """Không được tính lại — phải dùng chính con số đã sinh ra ở cùng lượt gọi.

    Nếu feature 8 tự tính lại innovation hay position_std, hai đường có thể
    trôi lệch nhau và không có gì báo lỗi.
    """
    track = khoi_tao_track(1, position=[0.0, 0.0])
    phi = _dung(track=track, khoang_cach=2.0)

    mong_doi = phi.innovation_norm**2 / (
        phi.position_std**2 + phi.candidate_sigma_pos**2
    )

    assert phi.nis == pytest.approx(mong_doi)


def test_la_ham_thuan_khong_sua_track_hay_measurement() -> None:
    """Điều kiện để cập nhật giả định (WI-4.3) gọi lại được an toàn."""
    track = khoi_tao_track(1, position=[1.0, 2.0])
    do = tao_do_luong(x=5.0, y=5.0, confidence=0.7, velocity=[1.0, 1.0])
    mean_goc, cov_goc = track.mean.copy(), track.covariance.copy()
    z_goc, R_goc = do.z.copy(), do.R.copy()

    _dung(track=track, khoang_cach=1.0, measurement=do)

    np.testing.assert_array_equal(track.mean, mean_goc)
    np.testing.assert_array_equal(track.covariance, cov_goc)
    np.testing.assert_array_equal(do.z, z_goc)
    np.testing.assert_array_equal(do.R, R_goc)


def test_goi_hai_lan_cho_ket_qua_giong_het() -> None:
    """Tất định — điều kiện để bảng đặc trưng tái lập được."""
    track = khoi_tao_track(1, position=[0.0, 0.0])
    a = _dung(track=track, khoang_cach=3.0).to_array()
    b = _dung(track=track, khoang_cach=3.0).to_array()

    np.testing.assert_array_equal(a, b)


def test_feature_6_giong_nhau_cho_moi_candidate_cung_frame() -> None:
    """`receiver_speed` là ngữ cảnh của frame, không phụ thuộc candidate."""
    a = _dung(khoang_cach=1.0, ego_speed_kmh=72.0)
    b = _dung(
        khoang_cach=30.0,
        ego_speed_kmh=72.0,
        measurement=tao_do_luong(x=99.0, y=99.0, confidence=0.2, velocity=None),
    )

    assert a.receiver_speed == pytest.approx(20.0)
    assert b.receiver_speed == pytest.approx(20.0)


def test_kich_ban_kenh_lan_dung_vao_4_cot_cuoi() -> None:
    """Đổi kịch bản thì đúng 4 cột nhóm D đổi, 12 cột còn lại giữ nguyên."""
    track = khoi_tao_track(1, position=[0.0, 0.0])
    a = _dung(track=track, khoang_cach=1.0)
    b = _dung(
        track=track,
        khoang_cach=1.0,
        scenario=ChannelScenario(snr_db=3.0, p_loss=0.3, delay_ms=500.0),
    )

    np.testing.assert_array_equal(a.to_array()[:12], b.to_array()[:12])
    assert b.snr_db == pytest.approx(3.0)
    assert b.p_loss == pytest.approx(0.3)
    assert b.delay_ratio == pytest.approx(500.0 / 120.0)


def test_track_cang_cu_thi_bat_dinh_cang_lon() -> None:
    """Kiểm tra tính nhất quán xuyên nhóm A: 3 cột phải cùng tăng."""
    tre = khoi_tao_track(1, position=[0.0, 0.0])
    gia = tre
    for _ in range(8):
        gia = du_doan(gia)

    a = _dung(track=tre, khoang_cach=1.0)
    b = _dung(track=gia, khoang_cach=1.0)

    assert b.receiver_cov_trace > a.receiver_cov_trace
    assert b.position_std > a.position_std
    assert b.track_age > a.track_age


def test_moi_feature_deu_la_float_thuan_python() -> None:
    """Kiểu đồng nhất để ghi Parquet không sinh cột object."""
    phi = _dung(khoang_cach=1.0)

    for ten in FEATURE_COLUMNS:
        assert type(getattr(phi, ten)) is float, ten
