"""test_policy_replay.py — Kiểm tra Nhóm 8 (WI-8.1 .. WI-8.3).

Thuộc: Nhóm 8 (work_breakdown.md).

Vai trò:
    Ba tính chất mà nếu vỡ thì mọi con số ở Bảng 6 đều vô nghĩa:

    1. `U_{q,t,j}` **giống hệt** giữa mọi chính sách (bản thảo mục 3.3) —
       vỡ cái này thì paired bootstrap ở mục 5.5 mất cơ sở.
    2. Mỗi chính sách có tracker **riêng** — dùng chung thì quỹ đạo lẫn nhau.
    3. Replay **không chạm ground truth** (ràng buộc G0).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from main_code.channel.channel_scenario import ChannelScenario, kich_ban_mac_dinh
from main_code.core.constants import EXPERIMENT_SEED, PACKET_TOTAL_BITS
from main_code.core.schema import PolicyFeatures
from main_code.policy.packet_channel import bien_ngau_nhien_dong_bo, goi_tin_toi_noi
from main_code.policy.policies import (
    INNOVATION_THRESHOLD_M,
    POLICY_NAMES,
    RANDOM_SEND_PROBABILITY,
    UNCERTAINTY_THRESHOLD_M,
    BoiCanhQuyetDinh,
    get_policy,
)
from main_code.policy.replay import giai_ma_goi_tin
from main_code.tracking.measurement import do_bat_dinh_sender, tao_do_luong


def _boi_canh(frame_id: int = 0, **dac_trung) -> BoiCanhQuyetDinh:
    """Bối cảnh quyết định với đặc trưng mặc định trung tính."""
    gia_tri = dict.fromkeys(PolicyFeatures.column_names(), 0.0)
    gia_tri.update(dac_trung)
    return BoiCanhQuyetDinh(
        sequence_id="seq",
        frame_id=frame_id,
        candidate_id=f"{frame_id}_0",
        features=PolicyFeatures(**gia_tri),
    )


# ---------------------------------------------------------------------------
# WI-8.1 — bảy chính sách
# ---------------------------------------------------------------------------


def test_du_bay_chinh_sach_dung_ten() -> None:
    """Bản thảo mục 5.3 liệt kê 6 baseline + `learned`."""
    assert POLICY_NAMES == (
        "no_coop",
        "all",
        "periodic_3",
        "random_30",
        "uncertainty",
        "innovation",
        "learned",
    )


def test_no_coop_va_all_la_hai_moc_bien() -> None:
    """Mốc dưới và mốc trên của mọi so sánh."""
    assert get_policy("no_coop")(_boi_canh()) is False
    assert get_policy("all")(_boi_canh()) is True


def test_periodic_3_dung_moi_frame_thu_ba() -> None:
    """'all candidates are sent every third frame' — điều kiện trên FRAME."""
    fn = get_policy("periodic_3")

    gui = [fn(_boi_canh(frame_id=t)) for t in range(9)]

    assert gui == [True, False, False, True, False, False, True, False, False]


def test_uncertainty_dung_nguong_2m_KHOA_theo_ban_thao() -> None:
    """Bản thảo mục 5.3: 'at least 2 m' — dấu >= chứ không phải >."""
    fn = get_policy("uncertainty")

    assert UNCERTAINTY_THRESHOLD_M == 2.0
    assert fn(_boi_canh(position_std=1.99)) is False
    assert fn(_boi_canh(position_std=2.0)) is True


def test_innovation_dung_nguong_2m_LUA_CHON_KY_THUAT() -> None:
    """Bản thảo bị cắt trang đúng chỗ nêu số — đây KHÔNG phải số bản thảo khoá."""
    fn = get_policy("innovation")

    assert INNOVATION_THRESHOLD_M == 2.0
    assert fn(_boi_canh(innovation_norm=1.99)) is False
    assert fn(_boi_canh(innovation_norm=2.0)) is True


def test_random_30_TAT_DINH_va_dung_ty_le() -> None:
    """'deterministic paired random numbers' — không dùng RNG toàn cục."""
    fn = get_policy("random_30")

    lan_1 = [fn(_boi_canh(frame_id=t)) for t in range(2000)]
    lan_2 = [fn(_boi_canh(frame_id=t)) for t in range(2000)]

    assert lan_1 == lan_2, "Gọi lại phải cho đúng cùng chuỗi quyết định"
    assert np.mean(lan_1) == pytest.approx(RANDOM_SEND_PROBABILITY, abs=0.03)


def test_random_30_dung_KHOA_KHAC_voi_kenh_truyen() -> None:
    """Hai biến ngẫu nhiên phải ĐỘC LẬP.

    Dùng chung khoá sẽ tạo tương quan giả: candidate được `random_30` chọn
    (U nhỏ) lại đúng là candidate dễ mất gói (U nhỏ) — liên hệ không hề có
    trong mô hình của bản thảo.
    """
    a = bien_ngau_nhien_dong_bo("seq", 0, "0_0", khoa="policy")
    b = bien_ngau_nhien_dong_bo("seq", 0, "0_0", khoa="channel")

    assert a != b


def test_learned_dung_eq_9_va_bat_buoc_co_model() -> None:
    """eq. 9 và ràng buộc không được âm thầm nạp artefact cũ."""
    with pytest.raises(ValueError, match="cần `model`"):
        get_policy("learned")


def test_ten_chinh_sach_sai_bao_loi() -> None:
    """Gõ nhầm tên phải nổ ngay, không im lặng trả về baseline nào đó."""
    with pytest.raises(ValueError, match="không hợp lệ"):
        get_policy("khong_ton_tai")


# ---------------------------------------------------------------------------
# WI-8.2 — biến ngẫu nhiên đồng bộ và eq. 4
# ---------------------------------------------------------------------------


def test_U_tat_dinh_theo_NOI_DUNG_khoa_khong_theo_thu_tu_goi() -> None:
    """Mạnh hơn 'gieo cùng hạt giống': không phụ thuộc thứ tự duyệt.

    Nhờ vậy vẫn đúng kể cả khi một chính sách bỏ qua candidate mà chính sách
    khác xét tới.
    """
    xuoi = [bien_ngau_nhien_dong_bo("s", t, "0") for t in range(5)]
    nguoc = [bien_ngau_nhien_dong_bo("s", t, "0") for t in reversed(range(5))]

    assert xuoi == list(reversed(nguoc))


def test_U_thuoc_nua_khoang_0_1() -> None:
    """Phải nằm trong [0, 1) để so với `p_loss` cho đúng nghĩa xác suất."""
    gia_tri = [
        bien_ngau_nhien_dong_bo("s", t, f"{t}_{j}")
        for t in range(200)
        for j in range(3)
    ]

    assert all(0.0 <= u < 1.0 for u in gia_tri)
    assert np.mean(gia_tri) == pytest.approx(0.5, abs=0.03)


def test_U_doi_khi_doi_seed() -> None:
    """Seed khác phải cho hiện thực kênh khác — nếu không thì seed vô nghĩa."""
    a = bien_ngau_nhien_dong_bo("s", 0, "0", seed=EXPERIMENT_SEED)
    b = bien_ngau_nhien_dong_bo("s", 0, "0", seed=EXPERIMENT_SEED + 1)

    assert a != b


def test_U_khac_nhau_giua_cac_candidate() -> None:
    """Cùng frame nhưng khác candidate phải cho số khác nhau."""
    a = bien_ngau_nhien_dong_bo("s", 0, "0_0")
    b = bien_ngau_nhien_dong_bo("s", 0, "0_1")

    assert a != b


def test_eq_4_khong_gui_thi_khong_bao_gio_toi_noi() -> None:
    """`D = A · ...` — thừa số đầu bằng 0 thì tích bằng 0."""
    assert goi_tin_toi_noi(False, kich_ban_mac_dinh(), u=0.99) is False


def test_eq_4_mat_goi_theo_dung_dau_lon_hon() -> None:
    """Gói sống sót khi `U > p_loss`, không phải `>=`."""
    kb = ChannelScenario(p_loss=0.3)

    assert goi_tin_toi_noi(True, kb, u=0.30) is False
    assert goi_tin_toi_noi(True, kb, u=0.31) is True


def test_eq_4_p_loss_0_thi_moi_goi_deu_qua() -> None:
    """Cấu hình mặc định của bản thảo: không mất gói."""
    kb = kich_ban_mac_dinh()

    assert all(goi_tin_toi_noi(True, kb, u=u) for u in (0.001, 0.5, 0.999))


def test_eq_4_qua_han_thi_khong_goi_nao_toi_noi() -> None:
    """Ba mức sweep 300/500/1000 ms đều vượt d_max = 120 ms."""
    for delay in (300.0, 500.0, 1000.0):
        kb = ChannelScenario(delay_ms=delay)
        assert goi_tin_toi_noi(True, kb, u=0.99) is False


def test_eq_4_dung_han_120ms_van_kip() -> None:
    """`delay <= d_max` — dấu bằng vẫn kịp."""
    assert goi_tin_toi_noi(True, ChannelScenario(delay_ms=120.0), u=0.9) is True


# ---------------------------------------------------------------------------
# WI-8.3 — giải mã gói tin
# ---------------------------------------------------------------------------


def test_giai_ma_giu_nguyen_z_chi_dung_lai_R() -> None:
    """Gói tin chở đúng vị trí/vận tốc bên gửi có; chỉ `R` được dựng lại."""
    goc = tao_do_luong(1.0, 2.0, confidence=0.5, velocity=[3.0, 4.0])

    giai_ma = giai_ma_goi_tin(goc)

    np.testing.assert_array_equal(giai_ma.z, goc.z)


def test_giai_ma_mac_dinh_theo_CONG_THUC_BAN_THAO() -> None:
    """Mặc định `nguon_sigma_vel="ban_thao"`: `sigma_v = max{0,5; sigma_p}`."""
    goc = tao_do_luong(0.0, 0.0, confidence=0.5, velocity=None)

    giai_ma = giai_ma_goi_tin(goc)

    sigma_p, sigma_v = do_bat_dinh_sender(0.5)
    assert giai_ma.R[0, 0] == pytest.approx(sigma_p**2)
    assert giai_ma.R[2, 2] == pytest.approx(sigma_v**2)


def test_giai_ma_KHONG_dung_gia_tri_noi_bo_cua_ben_gui() -> None:
    """CHỐT: bên nhận chỉ biết những gì nằm trong gói tin (Bảng 3).

    Giá trị 15 m/s là trạng thái nội bộ của bên gửi, chưa bao giờ được
    truyền đi, nên không được xuất hiện trong `R` của cập nhật thật.
    """
    chua_biet_van_toc = tao_do_luong(0.0, 0.0, confidence=0.5, velocity=None)

    giai_ma = giai_ma_goi_tin(chua_biet_van_toc)

    assert chua_biet_van_toc.sigma_vel == pytest.approx(15.0)
    assert np.sqrt(giai_ma.R[2, 2]) == pytest.approx(1.25)


def test_giai_ma_tuy_chon_bo_loc_van_dung_duoc_cho_ablation() -> None:
    """Giữ được nhánh (b) để chạy lại ablation, dù mặc định là (a)."""
    chua_biet = tao_do_luong(0.0, 0.0, confidence=0.5, velocity=None)

    giai_ma = giai_ma_goi_tin(chua_biet, nguon_sigma_vel="bo_loc")

    assert np.sqrt(giai_ma.R[2, 2]) == pytest.approx(15.0)


def test_giai_ma_bao_loi_voi_tuy_chon_la() -> None:
    """Giá trị lạ phải nổ ngay, không im lặng rơi về mặc định."""
    with pytest.raises(ValueError, match="nguon_sigma_vel"):
        giai_ma_goi_tin(tao_do_luong(0.0, 0.0, 0.5, None), nguon_sigma_vel="bay")


def test_hai_tuy_chon_chi_khac_nhau_khi_CHUA_biet_van_toc() -> None:
    """Với 90,56% candidate còn lại, hai lựa chọn cho kết quả giống hệt."""
    da_biet = tao_do_luong(0.0, 0.0, confidence=0.5, velocity=[1.0, 2.0])

    a = giai_ma_goi_tin(da_biet, "ban_thao")
    b = giai_ma_goi_tin(da_biet, "bo_loc")

    np.testing.assert_array_equal(a.R, b.R)


# ---------------------------------------------------------------------------
# Ràng buộc G0 ở tầng chính sách
# ---------------------------------------------------------------------------


def test_boi_canh_quyet_dinh_khong_co_truong_ground_truth() -> None:
    """Không tồn tại đường để nhãn lọt vào quyết định gửi."""
    truong = set(BoiCanhQuyetDinh.__dataclass_fields__)

    assert truong == {"sequence_id", "frame_id", "candidate_id", "features"}
    assert not truong & {"utility", "loss_before", "loss_after", "beneficial"}


def test_policy_khong_import_labels() -> None:
    """Ranh giới G0 kiểm bằng cách soi từng dòng import."""
    goc = Path(__file__).resolve().parents[3] / "src" / "main_code" / "policy"

    for f in goc.glob("*.py"):
        for dong in f.read_text(encoding="utf-8").splitlines():
            dong = dong.strip()
            if dong.startswith(("import ", "from ")):
                assert "labels" not in dong, f"{f.name}: {dong}"


def test_moi_goi_tin_dung_208_bit() -> None:
    """Codec fixed-length của bản thảo Bảng 3."""
    assert PACKET_TOTAL_BITS == 208
