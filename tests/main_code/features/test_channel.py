"""test_channel.py — Kiểm tra WI-5.1 (kịch bản kênh) và WI-3.13..3.16 (nhóm D).

Thuộc: Nhóm 5 và Nhóm 3 (work_breakdown.md).

Vai trò:
    Nhóm này gần như không có phương sai trong bảng huấn luyện, nên test
    phải chốt **đúng những hằng số bản thảo khoá** và chốt rằng tính chất
    "hằng số" là chủ ý chứ không phải cài thiếu.
"""

from __future__ import annotations

import sys
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from main_code.channel.channel_scenario import (
    ChannelScenario,
    kich_ban_mac_dinh,
    luoi_quet_kich_ban,
)
from main_code.core.constants import (
    CHANNEL_DEADLINE_MS,
    CHANNEL_DELAY_SWEEP_MS,
    CHANNEL_LOSS_SWEEP,
    PACKET_TOTAL_BITS,
)
from main_code.features.channel import (
    feature_13_snr_db,
    feature_14_p_loss,
    feature_15_delay_ratio,
    feature_16_message_bits_ratio,
)

# ---------------------------------------------------------------------------
# WI-5.1 — ChannelScenario
# ---------------------------------------------------------------------------


def test_kich_ban_mac_dinh_dung_ban_thao_muc_5_4() -> None:
    """'20-ms delay, zero packet loss, and 10-dB SNR metadata'."""
    kb = kich_ban_mac_dinh()

    assert kb.snr_db == 10.0
    assert kb.p_loss == 0.0
    assert kb.delay_ms == 20.0
    assert kb.deadline_ms == CHANNEL_DEADLINE_MS == 120.0


def test_luoi_quet_dung_5x3_diem() -> None:
    """'delay {0, 100, 300, 500, 1000} ms and packet-loss {0, 0.1, 0.3}'."""
    luoi = luoi_quet_kich_ban()

    assert len(luoi) == 15
    assert sorted({kb.delay_ms for kb in luoi}) == sorted(CHANNEL_DELAY_SWEEP_MS)
    assert sorted({kb.p_loss for kb in luoi}) == sorted(CHANNEL_LOSS_SWEEP)


def test_luoi_quet_KHONG_quet_SNR() -> None:
    """Bản thảo chỉ cho một giá trị SNR — sweep không đụng tới nó."""
    assert {kb.snr_db for kb in luoi_quet_kich_ban()} == {10.0}


def test_luoi_quet_co_thu_tu_on_dinh() -> None:
    """Thứ tự cố định để kết quả sweep tái lập được."""
    assert [kb.delay_ms for kb in luoi_quet_kich_ban()] == [
        d for d in CHANNEL_DELAY_SWEEP_MS for _ in CHANNEL_LOSS_SWEEP
    ]


def test_qua_han_dung_o_ba_muc_sweep_cuoi() -> None:
    """300/500/1000 ms đều vượt d_max = 120 ms nên MỌI gói đều trượt hạn.

    Hệ quả cần nhớ khi đọc kết quả: ở ba mức đó không policy nào giao được
    gói nào, nên mọi policy phải cho cùng kết quả bám. Khác đi là có lỗi.
    """
    qua_han = sorted({kb.delay_ms for kb in luoi_quet_kich_ban() if kb.qua_han})

    assert qua_han == [300.0, 500.0, 1000.0]
    assert not kich_ban_mac_dinh().qua_han


def test_kich_ban_la_bat_bien() -> None:
    """Kịch bản không được đổi giữa chừng một lần chạy."""
    kb = kich_ban_mac_dinh()
    with pytest.raises(FrozenInstanceError):
        kb.p_loss = 0.5  # type: ignore[misc]


@pytest.mark.parametrize("p_loss", [-0.1, 1.5])
def test_kich_ban_chan_p_loss_ngoai_mien(p_loss: float) -> None:
    """Xác suất ngoài [0, 1] là cấu hình hỏng, chặn ngay lúc dựng."""
    with pytest.raises(ValueError, match="p_loss"):
        ChannelScenario(p_loss=p_loss)


def test_kich_ban_chan_delay_am_va_deadline_khong_duong() -> None:
    """Hai giá trị vô nghĩa khác cũng phải bị chặn."""
    with pytest.raises(ValueError, match="delay_ms"):
        ChannelScenario(delay_ms=-1.0)
    with pytest.raises(ValueError, match="deadline_ms"):
        ChannelScenario(deadline_ms=0.0)


# ---------------------------------------------------------------------------
# WI-3.13 .. WI-3.16
# ---------------------------------------------------------------------------


def test_feature_13_va_14_doc_thang_tu_kich_ban() -> None:
    """Không biến đổi gì, chỉ chuyển tiếp."""
    kb = ChannelScenario(snr_db=7.5, p_loss=0.3, delay_ms=100.0)

    assert feature_13_snr_db(kb) == pytest.approx(7.5)
    assert feature_14_p_loss(kb) == pytest.approx(0.3)


def test_feature_15_dung_cong_thuc_da_chon() -> None:
    """`delay_ms / d_max` — LỰA CHỌN KỸ THUẬT, bản thảo chỉ ghi 'normalized delay'."""
    assert feature_15_delay_ratio(kich_ban_mac_dinh()) == pytest.approx(20.0 / 120.0)
    assert feature_15_delay_ratio(ChannelScenario(delay_ms=120.0)) == pytest.approx(1.0)


def test_feature_15_KHONG_bi_kep_o_1() -> None:
    """Phần vượt ngưỡng mới là thông tin có ích — cố ý không kẹp."""
    assert feature_15_delay_ratio(ChannelScenario(delay_ms=1000.0)) == pytest.approx(
        1000.0 / 120.0
    )
    assert feature_15_delay_ratio(ChannelScenario(delay_ms=1000.0)) > 8.0


def test_feature_15_moc_1_trung_dung_ranh_gioi_truot_han() -> None:
    """Giá trị 1,0 phải trùng đúng ranh giới của eq. 4 — đó là lý do chọn d_max."""
    for kb in luoi_quet_kich_ban():
        assert kb.qua_han == (feature_15_delay_ratio(kb) > 1.0)


def test_feature_16_codec_chuan_bang_dung_1() -> None:
    """Chuẩn hoá theo chính codec 208 bit của bản thảo (Bảng 3)."""
    assert feature_16_message_bits_ratio() == pytest.approx(1.0)
    assert feature_16_message_bits_ratio(PACKET_TOTAL_BITS) == pytest.approx(1.0)


def test_feature_16_co_nghia_trong_ablation_codec() -> None:
    """Chỗ duy nhất bản thảo cho phép kích thước gói đổi (mục 5.4)."""
    # Bản dấu phẩy động lớn hơn hẳn -> tỉ số > 1.
    assert feature_16_message_bits_ratio(416) == pytest.approx(2.0)
    assert feature_16_message_bits_ratio(104) == pytest.approx(0.5)


def test_feature_16_bao_loi_voi_so_bit_khong_duong() -> None:
    """Gói 0 bit là vô nghĩa."""
    with pytest.raises(ValueError, match="payload_bits"):
        feature_16_message_bits_ratio(0)


def test_ca_4_feature_kenh_deu_HANG_SO_o_cau_hinh_mac_dinh() -> None:
    """CHỐT tính chất 'phương sai 0' là CHỦ Ý, không phải cài thiếu.

    Bản thảo mục 5.4 khoá cấu hình huấn luyện là một điểm duy nhất, nên
    Random Forest sẽ không bao giờ chia trên 4 cột này. Ghi lại bằng test
    để sau này thấy `feature_importance ~ 0` thì biết là đúng như thiết kế.
    """
    kb = kich_ban_mac_dinh()
    gia_tri = (
        feature_13_snr_db(kb),
        feature_14_p_loss(kb),
        feature_15_delay_ratio(kb),
        feature_16_message_bits_ratio(),
    )

    assert gia_tri == pytest.approx((10.0, 0.0, 20.0 / 120.0, 1.0))
