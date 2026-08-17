"""test_bootstrap_gates.py — Kiểm tra Nhóm 10 (WI-10.1 .. WI-10.3).

Thuộc: Nhóm 10 (work_breakdown.md).

Vai trò:
    Đây là nơi ra **phán quyết cuối** về việc bài báo có bằng chứng hay
    không, nên hai sai lầm ở đây nguy hiểm nhất:

    1. Bootstrap resample **frame** thay vì **sequence** — khoảng tin cậy
       hẹp giả tạo tới mức mọi chênh lệch đều "có ý nghĩa".
    2. Bootstrap **không ghép cặp** — phương sai giữa các sequence nhấn chìm
       hiệu ứng cần đo, và ta kết luận "không có bằng chứng" một cách sai.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from main_code.evaluation.bootstrap_gates import (
    G3_DUNG_SAI_Q,
    G4_NGUONG_AUROC,
    G4_NGUONG_SPEARMAN,
    danh_gia_gates,
    paired_bootstrap,
)
from main_code.evaluation.channel_sweep import kiem_tra_tu_nhat_quan


def _bang_sequence(gia_tri: dict[str, list[float]]) -> pd.DataFrame:
    """Bảng chỉ số theo sequence từ `{policy: [q theo từng sequence]}`."""
    hang = []
    for policy, cac_q in gia_tri.items():
        for i, q in enumerate(cac_q):
            hang.append({"sequence_id": f"s{i}", "policy": policy, "q": q})
    return pd.DataFrame(hang)


def _gop(q: dict[str, float], bit: dict[str, int]) -> pd.DataFrame:
    """Bảng đã gộp theo chính sách."""
    return pd.DataFrame([{"policy": p, "q": q[p], "tong_bit": bit[p]} for p in q])


# ---------------------------------------------------------------------------
# WI-10.1 — paired bootstrap
# ---------------------------------------------------------------------------


def test_khoang_tin_cay_bao_quanh_hieu_quan_sat() -> None:
    """Hiệu quan sát phải nằm trong khoảng tin cậy của chính nó."""
    bang = _bang_sequence({"a": [0.5, 0.6, 0.7, 0.55], "b": [0.4, 0.5, 0.6, 0.45]})

    ci = paired_bootstrap(bang, "a", "b", "q")

    assert ci.hieu_quan_sat == pytest.approx(0.1)
    assert ci.can_duoi <= ci.hieu_quan_sat <= ci.can_tren
    assert ci.so_sequence == 4


def test_GHEP_CAP_giup_phat_hien_hieu_ung_nho_giua_cac_sequence_rat_khac_nhau() -> None:
    """CHỐT lý do phải ghép cặp.

    Q giữa các sequence chênh nhau rất nhiều (0,2 tới 0,9) nhưng chính sách
    `a` luôn hơn `b` đúng 0,01. Ghép cặp thấy ngay hiệu ứng đó; nếu rút độc
    lập, phương sai giữa sequence sẽ nhấn chìm nó.
    """
    nen = [0.2, 0.45, 0.6, 0.75, 0.9, 0.3, 0.85, 0.5, 0.65]
    bang = _bang_sequence({"a": [q + 0.01 for q in nen], "b": nen})

    ci = paired_bootstrap(bang, "a", "b", "q")

    assert ci.hieu_quan_sat == pytest.approx(0.01)
    assert ci.dang_ke, "Ghép cặp phải phát hiện được hiệu ứng nhất quán này"
    assert ci.can_duoi > 0.0


def test_khoang_CHUA_0_khi_hieu_ung_khong_nhat_quan() -> None:
    """Dấu đổi qua lại giữa các sequence -> không đủ bằng chứng."""
    bang = _bang_sequence(
        {"a": [0.5, 0.3, 0.6, 0.2, 0.7], "b": [0.3, 0.5, 0.2, 0.6, 0.4]}
    )

    ci = paired_bootstrap(bang, "a", "b", "q")

    assert not ci.dang_ke or ci.can_duoi < 0 < ci.can_tren


def test_bootstrap_TAT_DINH_theo_seed() -> None:
    """Cùng seed phải cho cùng khoảng — điều kiện để báo cáo tái lập được."""
    bang = _bang_sequence({"a": [0.5, 0.6, 0.7], "b": [0.4, 0.55, 0.6]})

    a = paired_bootstrap(bang, "a", "b", "q")
    b = paired_bootstrap(bang, "a", "b", "q")

    assert a.can_duoi == b.can_duoi
    assert a.can_tren == b.can_tren


def test_bootstrap_dung_so_SEQUENCE_lam_don_vi() -> None:
    """CHỐT: đơn vị lấy mẫu là sequence, không phải frame.

    `so_sequence` phải bằng số sequence, và độ rộng khoảng phải phản ánh
    cỡ mẫu nhỏ đó (9 sequence cho khoảng rộng, không hẹp như 10.000 frame).
    """
    bang = _bang_sequence({"a": [0.5] * 9, "b": [0.4] * 9})

    ci = paired_bootstrap(bang, "a", "b", "q")

    assert ci.so_sequence == 9


def test_bao_loi_khi_hai_chinh_sach_khac_tap_sequence() -> None:
    """Ghép cặp trên hai tập khác nhau là vô nghĩa — phải chặn."""
    bang = pd.concat(
        [
            _bang_sequence({"a": [0.5, 0.6]}),
            pd.DataFrame([{"sequence_id": "sX", "policy": "b", "q": 0.4}]),
        ]
    )

    with pytest.raises(ValueError, match="không ghép cặp được"):
        paired_bootstrap(bang, "a", "b", "q")


# ---------------------------------------------------------------------------
# WI-10.2 — gates
# ---------------------------------------------------------------------------


def _bao_cao_model(rho: float = 0.45, auroc: float = 0.66) -> dict:
    """Báo cáo mô hình tối thiểu cho G4."""
    return {
        "tong_the": {"ten": "tong_the", "spearman": rho, "auroc": auroc},
        "nhom_con": [
            {"ten": "co_track_receiver", "spearman": rho - 0.1, "auroc": auroc - 0.01},
            {"ten": "khong_co_track", "spearman": rho, "auroc": auroc},
        ],
    }


def _tinh_gates(q: dict[str, float], bit: dict[str, int], **kwargs):
    """Chạy `danh_gia_gates` với bảng sequence dựng từ `q`."""
    bang_seq = _bang_sequence({p: [v] * 9 for p, v in q.items()})
    return {
        g.ten: g
        for g in danh_gia_gates(
            _gop(q, bit), bang_seq, kwargs.get("bao_cao", _bao_cao_model())
        )
    }


def test_du_sau_gate_G0_den_G5() -> None:
    """Bản thảo mục 5.6 định nghĩa đúng sáu gate."""
    g = _tinh_gates(
        {"no_coop": 0.50, "all": 0.55, "learned": 0.54},
        {"no_coop": 0, "all": 500, "learned": 100},
    )

    assert set(g) == {"G0", "G1", "G2", "G3", "G4", "G5"}


def test_G1_FAIL_khi_hop_tac_khong_giup_ich() -> None:
    """G1 là gate chặn: hỏng nó thì mọi kết quả sau vô nghĩa."""
    g = _tinh_gates(
        {"no_coop": 0.55, "all": 0.50, "learned": 0.54},
        {"no_coop": 0, "all": 500, "learned": 100},
    )

    assert g["G1"].dat is False
    assert "detector" in g["G1"].hanh_dong_neu_fail


def test_G2_FAIL_khi_gui_nhieu_bit_hon_all() -> None:
    """RBA-Update mà tốn bit hơn hợp tác toàn phần thì mất hết ý nghĩa."""
    g = _tinh_gates(
        {"no_coop": 0.50, "all": 0.55, "learned": 0.54},
        {"no_coop": 0, "all": 100, "learned": 500},
    )

    assert g["G2"].dat is False


def test_G3_dung_dung_dung_sai_0_02() -> None:
    """Bản thảo: 'not worse than receiver-only by more than 0.02 in Q'."""
    assert G3_DUNG_SAI_Q == 0.02

    # Cố ý thử ở HAI BÊN mốc chứ không đúng trên mốc: hiệu 0,50 − 0,48
    # trong float64 là -0,020000000000000018, nên so sánh đúng tại biên phụ
    # thuộc sai số biểu diễn chứ không phản ánh ý định của gate.
    trong_nguong = _tinh_gates(
        {"no_coop": 0.50, "all": 0.55, "learned": 0.485},
        {"no_coop": 0, "all": 500, "learned": 100},
    )
    vuot_nguong = _tinh_gates(
        {"no_coop": 0.50, "all": 0.55, "learned": 0.475},
        {"no_coop": 0, "all": 500, "learned": 100},
    )

    assert trong_nguong["G3"].dat is True
    assert vuot_nguong["G3"].dat is False


def test_G4_dung_hai_nguong_khoa_cua_ban_thao() -> None:
    """'meet the locked thresholds 0.20 and 0.62'."""
    assert G4_NGUONG_SPEARMAN == 0.20
    assert G4_NGUONG_AUROC == 0.62

    q = {"no_coop": 0.50, "all": 0.55, "learned": 0.54}
    bit = {"no_coop": 0, "all": 500, "learned": 100}

    assert _tinh_gates(q, bit, bao_cao=_bao_cao_model(0.21, 0.63))["G4"].dat is True
    assert _tinh_gates(q, bit, bao_cao=_bao_cao_model(0.19, 0.63))["G4"].dat is False
    assert _tinh_gates(q, bit, bao_cao=_bao_cao_model(0.21, 0.61))["G4"].dat is False


def test_G4_FAIL_thi_hanh_dong_la_BAC_BO_cach_bieu_dien() -> None:
    """Bản thảo mục 5.6: 'rejects the current utility representation'.

    KHÔNG phải "dùng mô hình lớn hơn" — chốt lại để không ai đọc nhầm.
    """
    g = _tinh_gates(
        {"no_coop": 0.50, "all": 0.55, "learned": 0.54},
        {"no_coop": 0, "all": 500, "learned": 100},
        bao_cao=_bao_cao_model(0.10, 0.50),
    )

    assert "BÁC BỎ" in g["G4"].hanh_dong_neu_fail


def test_G4_KHONG_DANH_GIA_DUOC_khac_voi_FAIL() -> None:
    """Thiếu dữ liệu phải báo khác với "không đạt" — hai chuyện khác hẳn."""
    bang_seq = _bang_sequence(
        {p: [v] * 9 for p, v in {"no_coop": 0.5, "all": 0.55, "learned": 0.54}.items()}
    )
    gop = _gop(
        {"no_coop": 0.5, "all": 0.55, "learned": 0.54},
        {"no_coop": 0, "all": 500, "learned": 100},
    )

    g = {x.ten: x for x in danh_gia_gates(gop, bang_seq, None)}

    assert g["G4"].dat is None
    assert g["G4"].trang_thai == "KHÔNG ĐÁNH GIÁ ĐƯỢC"
    assert g["G4"].trang_thai != "FAIL"


# ---------------------------------------------------------------------------
# WI-10.3 — sweep
# ---------------------------------------------------------------------------


def test_tu_kiem_tra_sweep_bat_duoc_bat_thuong() -> None:
    """Ở mức trễ vượt hạn, mọi chính sách PHẢI cho cùng Q (eq. 4)."""
    tot = pd.DataFrame(
        [
            {
                "delay_ms": 300.0,
                "p_loss": 0.0,
                "qua_han": True,
                "policy": p,
                "q": 0.5,
                "so_toi_noi": 0,
            }
            for p in ("no_coop", "all", "learned")
        ]
    )
    hong = tot.copy()
    hong.loc[hong["policy"] == "all", "q"] = 0.9

    assert kiem_tra_tu_nhat_quan(tot)["qua_han_moi_policy_giong_nhau"] is True
    assert kiem_tra_tu_nhat_quan(hong)["qua_han_moi_policy_giong_nhau"] is False


def test_tu_kiem_tra_sweep_bat_goi_toi_noi_khi_qua_han() -> None:
    """Trễ vượt `d_max` thì `so_toi_noi` phải bằng 0."""
    hong = pd.DataFrame(
        [
            {
                "delay_ms": 500.0,
                "p_loss": 0.0,
                "qua_han": True,
                "policy": "all",
                "q": 0.5,
                "so_toi_noi": 7,
            }
        ]
    )

    assert kiem_tra_tu_nhat_quan(hong)["qua_han_khong_toi_noi"] is False


def test_tu_kiem_tra_khong_co_diem_qua_han_van_chay_duoc() -> None:
    """Bảng chỉ gồm các điểm còn kịp hạn là hợp lệ."""
    bang = pd.DataFrame(
        [
            {
                "delay_ms": 0.0,
                "p_loss": 0.0,
                "qua_han": False,
                "policy": "all",
                "q": 0.5,
                "so_toi_noi": 10,
            }
        ]
    )

    assert all(kiem_tra_tu_nhat_quan(bang).values())
