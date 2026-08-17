"""test_tracking_metrics.py — Kiểm tra Nhóm 9 (WI-9.1 .. WI-9.4).

Thuộc: Nhóm 9 (work_breakdown.md).

Vai trò:
    Đây là nơi ba gate G1-G3 của bản thảo được phán quyết, nên sai ở đây sẽ
    dẫn tới kết luận sai về chính đóng góp của bài báo. Trọng tâm:
    (1) ghép track-GT phải là **một-một** (nhiều track cùng nhận một GT sẽ
        thổi phồng recall);
    (2) gộp nhiều sequence phải **cộng dồn đếm**, không trung bình tỉ lệ
        (nghịch lý Simpson);
    (3) `Q` và `MOTA` đúng công thức, kể cả khi `MOTA` ra âm.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from main_code.evaluation.mot_metrics import (
    do_mot_sequence_mot,
    gop_mot_theo_policy,
)
from main_code.evaluation.tracking_metrics import (
    EVALUATION_SOURCE,
    GT_MATCH_GATE_METERS,
    Q_RMSE_WEIGHT,
    do_mot_sequence,
    ghep_track_voi_gt,
    gop_theo_policy,
)


def _quy_dao(rows: list[tuple[int, int, float, float]]) -> pd.DataFrame:
    """Dựng bảng quỹ đạo từ `(frame_id, track_id, x, y)`."""
    return pd.DataFrame(rows, columns=["frame_id", "track_id", "x", "y"])


def _gt(rows: list[tuple[int, str, float, float]]) -> pd.DataFrame:
    """Dựng bảng ground truth từ `(frame_id, object_id, x, y)`."""
    return pd.DataFrame(rows, columns=["frame_id", "object_id", "x", "y"])


# ---------------------------------------------------------------------------
# Ghép track với ground truth
# ---------------------------------------------------------------------------


def test_gate_5m_khoa_theo_ban_thao() -> None:
    """Bản thảo mục 5.5: 'within 5 m'."""
    assert GT_MATCH_GATE_METERS == 5.0


def test_ghep_loai_cap_vuot_gate() -> None:
    """Cặp xa hơn 5 m phải bị huỷ, không được tính là bắt được."""
    track = np.array([[0.0, 0.0]])

    assert len(ghep_track_voi_gt(track, np.array([[4.9, 0.0]]))) == 1
    assert len(ghep_track_voi_gt(track, np.array([[5.1, 0.0]]))) == 0


def test_ghep_la_MOT_MOT_khong_cho_hai_track_nhan_cung_mot_GT() -> None:
    """CHỐT: nhiều track cùng nhận một GT sẽ thổi phồng recall giả tạo."""
    track = np.array([[0.0, 0.0], [0.5, 0.0], [1.0, 0.0]])
    gt = np.array([[0.2, 0.0]])

    cap = ghep_track_voi_gt(track, gt)

    assert len(cap) == 1


def test_ghep_toi_uu_TOAN_CUC_khong_tham_lam() -> None:
    """Hungarian phải chọn phép gán tổng chi phí nhỏ nhất.

    Ghép tham lam sẽ cho track 0 lấy GT 0 (gần nhất), buộc track 1 phải ghép
    xa hơn. Gán tối ưu đổi lại để tổng nhỏ hơn.
    """
    track = np.array([[0.0, 0.0], [1.0, 0.0]])
    gt = np.array([[0.4, 0.0], [1.2, 0.0]])

    cap = sorted(ghep_track_voi_gt(track, gt))

    assert [(i, j) for i, j, _ in cap] == [(0, 0), (1, 1)]


def test_ghep_ben_rong_tra_ve_rong() -> None:
    """Frame không có track hoặc không có GT là hợp lệ."""
    assert ghep_track_voi_gt(np.zeros((0, 2)), np.array([[0.0, 0.0]])) == []
    assert ghep_track_voi_gt(np.array([[0.0, 0.0]]), np.zeros((0, 2))) == []


# ---------------------------------------------------------------------------
# WI-9.2 — recall / precision / RMSE / Q
# ---------------------------------------------------------------------------


def test_chi_so_tinh_tay_duoc() -> None:
    """Ví dụ nhỏ tính tay: 2 GT, 2 track, 1 cặp khớp cách 3 m."""
    qd = _quy_dao([(0, 1, 0.0, 0.0), (0, 2, 100.0, 0.0)])
    gt = _gt([(0, "a", 3.0, 0.0), (0, "b", 200.0, 0.0)])

    c = do_mot_sequence(qd, gt, "s", "p")

    assert c.so_gt == 2
    assert c.so_track == 2
    assert c.so_ghep == 1
    assert c.recall == pytest.approx(0.5)
    assert c.precision == pytest.approx(0.5)
    assert c.rmse_p == pytest.approx(3.0)


def test_Q_dung_eq_10_ban_thao() -> None:
    """`Q = Recall − 0,05 · RMSE_p`."""
    qd = _quy_dao([(0, 1, 0.0, 0.0)])
    gt = _gt([(0, "a", 2.0, 0.0)])

    c = do_mot_sequence(qd, gt, "s", "p")

    assert Q_RMSE_WEIGHT == 0.05
    assert c.q == pytest.approx(1.0 - 0.05 * 2.0)


def test_frame_chi_co_GT_van_tinh_vao_mau_so_recall() -> None:
    """CHỐT: bỏ qua frame không có track sẽ GIẤU đúng chỗ bộ bám thất bại."""
    qd = _quy_dao([(0, 1, 0.0, 0.0)])
    gt = _gt([(0, "a", 0.1, 0.0), (1, "a", 0.2, 0.0), (2, "a", 0.3, 0.0)])

    c = do_mot_sequence(qd, gt, "s", "p")

    assert c.so_gt == 3
    assert c.recall == pytest.approx(1 / 3)


def test_gop_CONG_DON_dem_khong_trung_binh_ty_le() -> None:
    """CHỐT nghịch lý Simpson.

    Sequence A: 1/1 GT bắt được. Sequence B: 1/99. Trung bình tỉ lệ cho
    (1,0 + 0,0101)/2 = 0,505 — sai lệch nghiêm trọng. Cộng dồn cho
    2/100 = 0,02.
    """
    bang = pd.DataFrame(
        [
            {
                "policy": "p",
                "sequence_id": "A",
                "so_gt": 1,
                "so_track": 1,
                "so_ghep": 1,
                "rmse_p": 1.0,
                "recall": 1.0,
                "precision": 1.0,
                "q": 0.0,
            },
            {
                "policy": "p",
                "sequence_id": "B",
                "so_gt": 99,
                "so_track": 1,
                "so_ghep": 1,
                "rmse_p": 1.0,
                "recall": 1 / 99,
                "precision": 1.0,
                "q": 0.0,
            },
        ]
    )

    gop = gop_theo_policy(bang)

    assert gop.loc[0, "recall"] == pytest.approx(2 / 100)
    assert gop.loc[0, "recall"] != pytest.approx(0.505, abs=0.01)


def test_gop_RMSE_theo_tong_binh_phuong() -> None:
    """RMSE gộp phải theo tổng bình phương, không phải trung bình các RMSE."""
    bang = pd.DataFrame(
        [
            {
                "policy": "p",
                "sequence_id": s,
                "so_gt": 1,
                "so_track": 1,
                "so_ghep": n,
                "rmse_p": r,
                "recall": 1.0,
                "precision": 1.0,
                "q": 0.0,
            }
            for s, n, r in (("A", 1, 3.0), ("B", 3, 1.0))
        ]
    )

    gop = gop_theo_policy(bang)

    # sqrt((1*9 + 3*1)/4) = sqrt(3)
    assert gop.loc[0, "rmse_p"] == pytest.approx(np.sqrt(3.0))


def test_nhan_nguon_danh_gia_KHONG_phai_official_test() -> None:
    """Không được tự nhận là 'official-test' — ta đánh giá trên `val` cục bộ."""
    assert EVALUATION_SOURCE == "val_local_eval"
    assert "official" not in EVALUATION_SOURCE


# ---------------------------------------------------------------------------
# WI-9.3 — CLEAR-MOT
# ---------------------------------------------------------------------------


def test_MOTA_hoan_hao_bang_1() -> None:
    """Bám đúng hoàn toàn, không FP/FN/IDS."""
    qd = _quy_dao([(0, 1, 0.0, 0.0), (1, 1, 0.1, 0.0)])
    gt = _gt([(0, "a", 0.0, 0.0), (1, "a", 0.1, 0.0)])

    c = do_mot_sequence_mot(qd, gt, "s", "p")

    assert c.mota == pytest.approx(1.0)
    assert c.motp == pytest.approx(0.0)
    assert c.ids == 0


def test_MOTA_duoc_phep_AM() -> None:
    """FP nhiều hơn số GT thì MOTA âm — đúng công thức, KHÔNG kẹp về 0."""
    qd = _quy_dao([(0, i, 100.0 + i, 0.0) for i in range(5)])
    gt = _gt([(0, "a", 0.0, 0.0)])

    c = do_mot_sequence_mot(qd, gt, "s", "p")

    assert c.fp == 5
    assert c.fn == 1
    assert c.mota == pytest.approx(1.0 - 6.0)


def test_ID_switch_dem_khi_doi_track() -> None:
    """Cùng object GT được ghép bởi track khác so với lần gần nhất -> 1 IDS."""
    qd = _quy_dao([(0, 1, 0.0, 0.0), (1, 2, 0.0, 0.0)])
    gt = _gt([(0, "a", 0.0, 0.0), (1, "a", 0.0, 0.0)])

    c = do_mot_sequence_mot(qd, gt, "s", "p")

    assert c.ids == 1


def test_bat_lai_bang_track_CU_khong_tinh_la_switch() -> None:
    """So với lần ghép GẦN NHẤT, không so với lần đầu.

    Object mất dấu một frame rồi được chính track cũ bắt lại là hành vi
    tốt, không được phạt.
    """
    qd = _quy_dao([(0, 1, 0.0, 0.0), (2, 1, 0.0, 0.0)])
    gt = _gt([(0, "a", 0.0, 0.0), (1, "a", 0.0, 0.0), (2, "a", 0.0, 0.0)])

    c = do_mot_sequence_mot(qd, gt, "s", "p")

    assert c.ids == 0
    assert c.fn == 1


def test_MT_va_ML_dung_nguong_80_20() -> None:
    """MT: bám >= 80% số frame. ML: bám <= 20%."""
    qd = _quy_dao([(t, 1, 0.0, 0.0) for t in range(5)] + [(0, 2, 50.0, 0.0)])
    gt = _gt(
        [(t, "duoc_bam", 0.0, 0.0) for t in range(5)]
        + [(t, "bi_mat", 900.0, 0.0) for t in range(5)]
    )

    c = do_mot_sequence_mot(qd, gt, "s", "p")

    assert c.so_quy_dao_gt == 2
    assert c.mostly_tracked == 1
    assert c.mostly_lost == 1
    assert c.mt == pytest.approx(0.5)
    assert c.ml == pytest.approx(0.5)


def test_gop_MOT_cong_don_dem() -> None:
    """Gộp MOTA phải cộng FN/FP/IDS/N_gt rồi mới chia."""
    bang = pd.DataFrame(
        [
            {
                "policy": "p",
                "sequence_id": "A",
                "n_gt": 10,
                "fn": 1,
                "fp": 1,
                "ids": 0,
                "so_ghep": 9,
                "tong_khoang_cach": 9.0,
                "mostly_tracked": 1,
                "mostly_lost": 0,
                "so_quy_dao_gt": 2,
            },
            {
                "policy": "p",
                "sequence_id": "B",
                "n_gt": 90,
                "fn": 45,
                "fp": 45,
                "ids": 0,
                "so_ghep": 45,
                "tong_khoang_cach": 45.0,
                "mostly_tracked": 0,
                "mostly_lost": 2,
                "so_quy_dao_gt": 2,
            },
        ]
    )

    gop = gop_mot_theo_policy(bang)

    assert gop.loc[0, "mota"] == pytest.approx(1.0 - 92 / 100)
    assert gop.loc[0, "motp"] == pytest.approx(54.0 / 54)


def test_khong_co_AMOTA_trong_ket_qua() -> None:
    """CHỐT phạm vi: AMOTA cần điểm xếp hạng từng track mà quỹ đạo không có.

    Tự bịa một điểm rồi gọi kết quả là AMOTA sẽ là quy ước tự chế đội lốt
    chuẩn benchmark. Giữ trạng thái PENDING đúng như bản thảo Bảng 6.
    """
    bang = pd.DataFrame(
        [
            {
                "policy": "p",
                "sequence_id": "A",
                "n_gt": 1,
                "fn": 0,
                "fp": 0,
                "ids": 0,
                "so_ghep": 1,
                "tong_khoang_cach": 0.0,
                "mostly_tracked": 1,
                "mostly_lost": 0,
                "so_quy_dao_gt": 1,
            }
        ]
    )

    cot = set(gop_mot_theo_policy(bang).columns)

    assert not cot & {"amota", "amotp", "samota"}


def test_gop_bitrate_CONG_DON_khong_trung_binh_ti_so() -> None:
    """CHỐT một lỗi đã xảy ra: `bit_per_s` từng lấy trung bình các tỉ số.

    Cùng nghịch lý Simpson với `recall`, nhưng lần này tôi tự vi phạm nguyên
    tắc mà chính module này ghi trong docstring. Đã đo trên dữ liệu thật:
    hai cách lệch nhau 7,9% tới 28,2% tuỳ chính sách.
    """
    bang = pd.DataFrame(
        [
            {
                "policy": "p",
                "sequence_id": s,
                "so_gt": 1,
                "so_track": 1,
                "so_ghep": 1,
                "rmse_p": 0.0,
                "recall": 1.0,
                "precision": 1.0,
                "q": 1.0,
                "so_frame": n_frame,
                "tong_bit": bit,
                "bit_per_s": bit / (n_frame * 0.1),
            }
            for s, n_frame, bit in (("A", 10, 1000), ("B", 990, 1000))
        ]
    )

    gop = gop_theo_policy(bang)

    # Cộng dồn: 2000 bit / (1000 frame * 0,1 s) = 20 bit/s.
    assert gop.loc[0, "bit_per_s"] == pytest.approx(20.0)
    # Trung bình các tỉ số sẽ cho (1000 + 10,1)/2 ~ 505 — sai lệch 25 lần.
    assert gop.loc[0, "bit_per_s"] != pytest.approx(505.0, abs=1.0)


# ---------------------------------------------------------------------------
# WI-9.3 (phần bổ sung) — AMOTA / sAMOTA / AMOTP qua quét ngưỡng recall
# ---------------------------------------------------------------------------


def _quy_dao_conf(rows: list[tuple[int, int, float, float, float]]) -> pd.DataFrame:
    """Quỹ đạo có điểm tin cậy: `(frame_id, track_id, x, y, confidence)`."""
    return pd.DataFrame(rows, columns=["frame_id", "track_id", "x", "y", "confidence"])


def test_40_diem_recall_theo_quy_uoc_AB3DMOT() -> None:
    """Bản thảo không nêu số điểm; 40 là quy ước AB3DMOT (LỰA CHỌN KỸ THUẬT)."""
    from main_code.evaluation.mot_metrics import NGUONG_RECALL

    assert len(NGUONG_RECALL) == 40
    assert NGUONG_RECALL[0] == pytest.approx(0.025)
    assert NGUONG_RECALL[-1] == pytest.approx(1.0)


def test_quet_LOC_bo_track_diem_thap_lam_giam_FP() -> None:
    """Cốt lõi của phép quét: nâng ngưỡng thì bớt false positive.

    Đây cũng là lý do phép quét cần thiết — MOTA ở ngưỡng 0 (giữ mọi track)
    là điểm vận hành TỆ NHẤT về false positive, và của ta ra âm vì thế.
    """
    from main_code.evaluation.mot_metrics import _dem_theo_nguong_conf

    qd = _quy_dao_conf(
        [(0, 1, 0.0, 0.0, 0.9)] + [(0, i, 100.0 + i, 0.0, 0.1) for i in range(2, 7)]
    )
    gt = _gt([(0, "a", 0.0, 0.0)])

    _, _, fp_thap, _, _, _ = _dem_theo_nguong_conf(qd, gt, 0.0)
    _, _, fp_cao, _, _, _ = _dem_theo_nguong_conf(qd, gt, 0.5)

    assert fp_thap == 5
    assert fp_cao == 0


def test_AMOTA_bam_hoan_hao_bang_1() -> None:
    """Bám đúng hoàn toàn ở mọi ngưỡng recall thì AMOTA = sAMOTA = 1."""
    from main_code.evaluation.mot_metrics import quet_nguong_recall

    qd = _quy_dao_conf([(t, 1, 0.0, 0.0, 0.9) for t in range(10)])
    gt = _gt([(t, "a", 0.0, 0.0) for t in range(10)])

    r = quet_nguong_recall(qd, gt)

    assert r["amota"] == pytest.approx(1.0)
    assert r["samota"] == pytest.approx(1.0)
    assert r["amotp"] == pytest.approx(0.0)
    assert r["so_diem_dat_duoc"] == 40


def test_AMOTA_BO_QUA_diem_recall_khong_dat_duoc() -> None:
    """Không đạt được recall r thì bỏ điểm đó, KHÔNG tính là 0.

    Tính 0 sẽ phạt hai lần: hệ thống vừa không đạt recall, vừa bị kéo trung
    bình xuống bởi một điểm nó không vận hành được.
    """
    from main_code.evaluation.mot_metrics import quet_nguong_recall

    # Chỉ bám được 1 trong 4 object -> recall tối đa 0,25.
    qd = _quy_dao_conf([(0, 1, 0.0, 0.0, 0.9)])
    gt = _gt([(0, c, float(i) * 50.0, 0.0) for i, c in enumerate("abcd")])

    r = quet_nguong_recall(qd, gt)

    assert 0 < r["so_diem_dat_duoc"] < 40
    assert not np.isnan(r["amota"])


def test_AMOTA_tra_NaN_khi_khong_dat_duoc_diem_nao() -> None:
    """Không bám được gì thì không có điểm vận hành nào để trung bình."""
    from main_code.evaluation.mot_metrics import quet_nguong_recall

    qd = _quy_dao_conf([(0, 1, 900.0, 0.0, 0.9)])
    gt = _gt([(0, "a", 0.0, 0.0)])

    r = quet_nguong_recall(qd, gt)

    assert np.isnan(r["amota"])
    assert r["so_diem_dat_duoc"] == 0


def test_sAMOTA_khong_bao_gio_am() -> None:
    """`MOTAR` có `max(0, ...)` nên sAMOTA luôn >= 0, khác MOTA thô."""
    from main_code.evaluation.mot_metrics import quet_nguong_recall

    qd = _quy_dao_conf(
        [(0, 1, 0.0, 0.0, 0.5)] + [(0, i, 200.0 + i, 0.0, 0.5) for i in range(2, 20)]
    )
    gt = _gt([(0, "a", 0.0, 0.0)])

    r = quet_nguong_recall(qd, gt)

    assert r["samota"] >= 0.0
    assert r["amota"] < 0.0  # MOTA thô thì được phép âm


def test_gop_nhieu_sequence_CONG_DON_khong_trung_binh_AMOTA() -> None:
    """Gộp phải cộng đếm ở từng ngưỡng, không lấy trung bình AMOTA từng sequence.

    Sequence A nhỏ và hoàn hảo, sequence B lớn và tệ. Trung bình AMOTA sẽ
    cho hai sequence cùng trọng số; cộng dồn thì B chi phối đúng như nó phải
    chi phối.
    """
    from main_code.evaluation.mot_metrics import quet_nguong_recall_gop

    qd = pd.concat(
        [
            _quy_dao_conf([(0, 1, 0.0, 0.0, 0.9)]).assign(sequence_id="A"),
            _quy_dao_conf(
                [(t, 1, 0.0, 0.0, 0.9) for t in range(50)]
                + [(t, 2, 500.0, 0.0, 0.9) for t in range(50)]
            ).assign(sequence_id="B"),
        ],
        ignore_index=True,
    )
    gt = pd.concat(
        [
            _gt([(0, "a", 0.0, 0.0)]).assign(sequence_id="A"),
            _gt([(t, "b", 0.0, 0.0) for t in range(50)]).assign(sequence_id="B"),
        ],
        ignore_index=True,
    )

    r = quet_nguong_recall_gop(qd, gt)

    # B có 50 FP (track 2) trên 51 GT -> gộp lại MOTA phải xấu đi rõ rệt.
    assert r["amota"] < 0.5
    assert r["so_diem_dat_duoc"] > 0
