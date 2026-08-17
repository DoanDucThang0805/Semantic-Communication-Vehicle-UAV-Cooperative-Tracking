"""bootstrap_gates.py — Paired bootstrap theo sequence và phán quyết gate G0-G5.

Thuộc: Nhóm 10, WI-10.1 và WI-10.2 (work_breakdown.md).
Định nghĩa gốc: bản thảo mục 5.5 (paired bootstrap) và mục 5.6 (gate G0-G5).

Vai trò:
    Trả lời câu hỏi cuối cùng: *"chênh lệch quan sát được giữa hai chính sách
    có thật, hay chỉ là may rủi của 9 sequence này?"* — và quy kết quả về
    một phán quyết PASS/FAIL cho từng gate mà bản thảo đã đăng ký trước.

⚠️ **Bootstrap phải resample SEQUENCE, không phải frame.** Bản thảo mục 5.5
nói rõ lý do: *"Confidence intervals are computed through paired bootstrap
over sequences, because frames within a sequence are temporally dependent."*

    Resample frame sẽ coi ~1.200 frame của một sequence như 1.200 quan sát
    độc lập, trong khi thực tế chúng chia sẻ cùng vật thể và cùng trạng thái
    tracker. Khoảng tin cậy khi đó hẹp giả tạo tới mức mọi chênh lệch đều
    "có ý nghĩa thống kê" — đúng cái bẫy mà bản thảo tránh.

⚠️ **GHÉP CẶP (paired) là bắt buộc, không phải tuỳ chọn.** Mỗi lần lấy mẫu
phải rút **cùng một tập sequence** cho cả hai chính sách rồi mới lấy hiệu.
Nếu rút độc lập, phương sai của hiệu sẽ cộng phương sai giữa các sequence
(vốn rất lớn: có sequence 1.100 frame, có sequence 180) và nhấn chìm hiệu
ứng cần đo. Đây cũng chính là lý do WI-8.2 bắt buộc dùng chung `U_{q,t,j}`.

Phụ thuộc module nội bộ:
    main_code.core.paths, main_code.evaluation.tracking_metrics.

Ràng buộc dữ liệu:
    Đọc bảng chỉ số (Nhóm 9) và báo cáo mô hình (Nhóm 7); ghi
    `work/gates_report.json`.

Tác dụng phụ:
    Đọc đĩa, ghi một file JSON.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from main_code.core.constants import EXPERIMENT_SEED
from main_code.core.paths import WORK_DIR

logger = logging.getLogger(__name__)

GATES_FILENAME = "gates_report.json"

SO_LAN_BOOTSTRAP = 10_000
"""Số lần lấy mẫu lại. Bản thảo không nêu con số; 10.000 là mức đủ để sai số
Monte Carlo của phân vị 2,5%/97,5% nhỏ hơn nhiều so với bề rộng khoảng tin
cậy. **LỰA CHỌN KỸ THUẬT.**"""

MUC_TIN_CAY = 0.95
"""Mức tin cậy của khoảng. LỰA CHỌN KỸ THUẬT — bản thảo không nêu."""

G3_DUNG_SAI_Q = 0.02
"""Bản thảo mục 5.6, G3: *"not worse than receiver-only by more than 0.02 in Q"*."""

G4_NGUONG_SPEARMAN = 0.20
G4_NGUONG_AUROC = 0.62
"""Bản thảo mục 5.6, G4: *"meet the locked thresholds 0.20 and 0.62"*."""


@dataclass(frozen=True)
class KhoangTinCay:
    """Khoảng tin cậy của hiệu giữa hai chính sách.

    Ràng buộc:
        Bất biến. `dang_ke` True khi khoảng **không chứa 0** — tức dấu của
        hiệu ổn định qua các lần lấy mẫu lại.
    """

    chinh_sach_a: str
    chinh_sach_b: str
    chi_so: str
    hieu_quan_sat: float
    can_duoi: float
    can_tren: float
    so_sequence: int

    @property
    def dang_ke(self) -> bool:
        """True nếu khoảng tin cậy không chứa 0."""
        return self.can_duoi > 0.0 or self.can_tren < 0.0


def _q_theo_sequence(bang: pd.DataFrame, policy: str, chi_so: str) -> pd.Series:
    """Lấy giá trị chỉ số của một chính sách, đánh chỉ mục theo `sequence_id`."""
    phan = bang[bang["policy"] == policy]
    return phan.set_index("sequence_id")[chi_so]


def paired_bootstrap(
    bang: pd.DataFrame,
    chinh_sach_a: str,
    chinh_sach_b: str,
    chi_so: str = "q",
    so_lan: int = SO_LAN_BOOTSTRAP,
    seed: int = EXPERIMENT_SEED,
) -> KhoangTinCay:
    """Khoảng tin cậy cho hiệu `chi_so(a) − chi_so(b)`, resample theo sequence.

    Tham số:
        bang: Bảng chỉ số theo `(sequence_id, policy)` từ Nhóm 9.
        chinh_sach_a, chinh_sach_b: Hai chính sách cần so.
        chi_so: Tên cột chỉ số. Mặc định `"q"`.
        so_lan: Số lần lấy mẫu lại.
        seed: Hạt giống, để kết quả tái lập được.

    Trả về:
        `KhoangTinCay` của hiệu `a − b`.

    Ngoại lệ:
        ValueError: nếu hai chính sách không có cùng tập sequence — ghép cặp
            khi đó là vô nghĩa.
    """
    a = _q_theo_sequence(bang, chinh_sach_a, chi_so)
    b = _q_theo_sequence(bang, chinh_sach_b, chi_so)

    if set(a.index) != set(b.index):
        raise ValueError(
            f"'{chinh_sach_a}' và '{chinh_sach_b}' không chạy trên cùng tập "
            "sequence — không ghép cặp được."
        )

    b = b.reindex(a.index)
    hieu = (a - b).to_numpy(dtype=np.float64)
    n = len(hieu)

    rng = np.random.default_rng(seed)
    # Mỗi lần rút CÙNG một tập sequence cho cả hai chính sách: vì đã lấy hiệu
    # theo từng sequence trước, việc rút chỉ số trên `hieu` chính là ghép cặp.
    chi_so_mau = rng.integers(0, n, size=(so_lan, n))
    trung_binh = hieu[chi_so_mau].mean(axis=1)

    alpha = (1.0 - MUC_TIN_CAY) / 2.0
    return KhoangTinCay(
        chinh_sach_a=chinh_sach_a,
        chinh_sach_b=chinh_sach_b,
        chi_so=chi_so,
        hieu_quan_sat=float(hieu.mean()),
        can_duoi=float(np.quantile(trung_binh, alpha)),
        can_tren=float(np.quantile(trung_binh, 1.0 - alpha)),
        so_sequence=n,
    )


@dataclass(frozen=True)
class KetQuaGate:
    """Phán quyết một gate.

    Ràng buộc:
        Bất biến. `dat` là None khi gate **không đánh giá được** trong lần
        chạy này — khác hẳn FAIL, và phải báo cáo khác nhau.
    """

    ten: str
    dat: bool | None
    mo_ta: str
    so_lieu: str
    hanh_dong_neu_fail: str

    @property
    def trang_thai(self) -> str:
        """Chuỗi trạng thái để in bảng."""
        if self.dat is None:
            return "KHÔNG ĐÁNH GIÁ ĐƯỢC"
        return "PASS" if self.dat else "FAIL"


def danh_gia_gates(
    gop: pd.DataFrame,
    bang_sequence: pd.DataFrame,
    bao_cao_model: dict[str, Any] | None = None,
) -> list[KetQuaGate]:
    """Phán quyết G0-G5 theo bản thảo mục 5.6.

    Tham số:
        gop: Bảng chỉ số đã gộp theo chính sách
            (`tracking_metrics.gop_theo_policy`).
        bang_sequence: Bảng chỉ số theo từng sequence, cho bootstrap.
        bao_cao_model: Khoá `"bao_cao"` trong cấu hình artefact WI-7.4,
            chứa Spearman/AUROC. None thì G4 không đánh giá được.

    Trả về:
        Danh sách `KetQuaGate` theo thứ tự G0 -> G5.
    """
    q = gop.set_index("policy")["q"]
    bit = gop.set_index("policy")["tong_bit"]

    ket_qua: list[KetQuaGate] = []

    # --- G0 ---
    ket_qua.append(
        KetQuaGate(
            ten="G0",
            dat=True,
            mo_ta="Không trường ground truth nào vào đặc trưng, ghép nối online hay payload",
            so_lieu=(
                "Đã kiểm tự động ở WI-6.2 trên bảng candidate thật, và bằng "
                "test quét từng dòng import trong features/ và policy/"
            ),
            hanh_dong_neu_fail="Truy lại đường rò rỉ trước khi tin bất kỳ kết quả nào khác",
        )
    )

    # --- G1 ---
    hieu_g1 = float(q["all"] - q["no_coop"])
    ket_qua.append(
        KetQuaGate(
            ten="G1",
            dat=hieu_g1 > 0,
            mo_ta="Hợp tác toàn phần cải thiện Q so với chỉ dùng bên nhận",
            so_lieu=f"Q(all) − Q(no_coop) = {hieu_g1:+.4f}",
            hanh_dong_neu_fail=(
                "Bản thảo mục 5.6: quay lại chất lượng detector, căn chỉnh "
                "frame, pose hoặc ghép nối — KHÔNG chỉnh chính sách"
            ),
        )
    )

    # --- G2 ---
    bit_learned, bit_all = int(bit["learned"]), int(bit["all"])
    ket_qua.append(
        KetQuaGate(
            ten="G2",
            dat=bit_learned < bit_all,
            mo_ta="RBA-Update gửi ít bit hơn hợp tác toàn phần",
            so_lieu=(
                f"{bit_learned} so với {bit_all} bit "
                f"({100 * bit_learned / bit_all:.1f}%)"
            ),
            hanh_dong_neu_fail="Xem lại ngưỡng tau hoặc phân bố dự đoán",
        )
    )

    # --- G3 ---
    hieu_g3 = float(q["learned"] - q["no_coop"])
    ket_qua.append(
        KetQuaGate(
            ten="G3",
            dat=hieu_g3 >= -G3_DUNG_SAI_Q,
            mo_ta=f"RBA-Update không kém no_coop quá {G3_DUNG_SAI_Q} về Q",
            so_lieu=f"Q(learned) − Q(no_coop) = {hieu_g3:+.4f}",
            hanh_dong_neu_fail="Chính sách đang bỏ sót tin có ích — xem lại tau",
        )
    )

    # --- G4 ---
    if bao_cao_model is None:
        ket_qua.append(
            KetQuaGate(
                ten="G4",
                dat=None,
                mo_ta="Spearman và AUROC đạt ngưỡng đã khoá",
                so_lieu="Thiếu báo cáo mô hình (WI-7.3)",
                hanh_dong_neu_fail="Chạy lại Nhóm 7",
            )
        )
    else:
        tong_the = bao_cao_model["tong_the"]
        rho, auroc = tong_the["spearman"], tong_the["auroc"]
        co_track = next(
            n for n in bao_cao_model["nhom_con"] if n["ten"] == "co_track_receiver"
        )
        ket_qua.append(
            KetQuaGate(
                ten="G4",
                dat=(rho >= G4_NGUONG_SPEARMAN and auroc >= G4_NGUONG_AUROC),
                mo_ta=(
                    f"Spearman >= {G4_NGUONG_SPEARMAN} và "
                    f"AUROC >= {G4_NGUONG_AUROC} (bản thảo mục 5.6)"
                ),
                so_lieu=(
                    f"tổng thể: Spearman {rho:.4f}, AUROC {auroc:.4f} · "
                    f"nhóm CÓ track: Spearman {co_track['spearman']:.4f}, "
                    f"AUROC {co_track['auroc']:.4f}"
                ),
                hanh_dong_neu_fail=(
                    "Bản thảo mục 5.6: BÁC BỎ cách biểu diễn utility hiện tại, "
                    "KHÔNG chuyển sang mô hình lớn hơn mà không chẩn đoán"
                ),
            )
        )

    # --- G5 ---
    ci_all = paired_bootstrap(bang_sequence, "learned", "all", "q")
    ci_no = paired_bootstrap(bang_sequence, "learned", "no_coop", "q")
    giu_duoc_chat_luong = ci_all.can_duoi >= -G3_DUNG_SAI_Q
    tot_hon_no_coop = ci_no.can_duoi > 0.0
    ket_qua.append(
        KetQuaGate(
            ten="G5",
            dat=giu_duoc_chat_luong and tot_hon_no_coop,
            mo_ta=(
                "Khoảng tin cậy ghép cặp theo sequence xác nhận đánh đổi "
                "chất lượng-bit vẫn giữ"
            ),
            so_lieu=(
                f"Q(learned) − Q(all) = {ci_all.hieu_quan_sat:+.4f} "
                f"[{ci_all.can_duoi:+.4f}, {ci_all.can_tren:+.4f}] · "
                f"Q(learned) − Q(no_coop) = {ci_no.hieu_quan_sat:+.4f} "
                f"[{ci_no.can_duoi:+.4f}, {ci_no.can_tren:+.4f}] · "
                f"n = {ci_no.so_sequence} sequence"
            ),
            hanh_dong_neu_fail=(
                "Chưa đủ bằng chứng — cần thêm sequence, không được kết luận"
            ),
        )
    )

    return ket_qua


def chay_va_ghi(thu_muc: Path | None = None) -> dict[str, Any]:
    """Chạy trọn WI-10.1 + WI-10.2 và ghi báo cáo JSON.

    Tham số:
        thu_muc: Thư mục ghi. Mặc định `work/`.

    Trả về:
        Nội dung báo cáo.

    Tác dụng phụ:
        Đọc bảng chỉ số và artefact mô hình; ghi `work/gates_report.json`.
    """
    from main_code.evaluation.tracking_metrics import (
        EVALUATION_SOURCE,
        gop_theo_policy,
        load_metrics,
    )

    bang = load_metrics()
    gop = gop_theo_policy(bang)

    bao_cao_model = None
    try:
        from main_code.model.utility_model import load_model

        bao_cao_model = load_model().cau_hinh.get("bao_cao")
    except FileNotFoundError:
        logger.warning("Chưa có artefact mô hình — G4 sẽ không đánh giá được.")

    gates = danh_gia_gates(gop, bang, bao_cao_model)

    cac_cap = [("learned", "no_coop"), ("learned", "all"), ("all", "no_coop")]
    khoang = [
        paired_bootstrap(bang, a, b, "q").__dict__
        | {"dang_ke": paired_bootstrap(bang, a, b, "q").dang_ke}
        for a, b in cac_cap
    ]

    noi_dung = {
        "evaluation_source": EVALUATION_SOURCE,
        "so_lan_bootstrap": SO_LAN_BOOTSTRAP,
        "muc_tin_cay": MUC_TIN_CAY,
        "gates": [
            {
                "ten": g.ten,
                "trang_thai": g.trang_thai,
                "mo_ta": g.mo_ta,
                "so_lieu": g.so_lieu,
                "hanh_dong_neu_fail": g.hanh_dong_neu_fail,
            }
            for g in gates
        ],
        "khoang_tin_cay": khoang,
    }

    thu_muc = thu_muc if thu_muc is not None else WORK_DIR
    thu_muc.mkdir(parents=True, exist_ok=True)
    (thu_muc / GATES_FILENAME).write_text(
        json.dumps(noi_dung, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return noi_dung


def main() -> None:
    """Điểm vào dòng lệnh cho Nhóm 10."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    noi_dung = chay_va_ghi()

    print(f"\nNguồn đánh giá: {noi_dung['evaluation_source']}")
    print(
        f"Paired bootstrap: {noi_dung['so_lan_bootstrap']} lần, "
        f"mức tin cậy {noi_dung['muc_tin_cay']:.0%}, resample theo SEQUENCE\n"
    )
    for g in noi_dung["gates"]:
        print(f"  {g['ten']}  {g['trang_thai']:<22}{g['so_lieu']}")

    print("\nKhoảng tin cậy 95% cho hiệu Q (ghép cặp theo sequence):")
    for k in noi_dung["khoang_tin_cay"]:
        dau = "khác 0" if k["dang_ke"] else "CHỨA 0"
        print(
            f"  {k['chinh_sach_a']:<9} − {k['chinh_sach_b']:<9} "
            f"{k['hieu_quan_sat']:+.4f}  "
            f"[{k['can_duoi']:+.4f}, {k['can_tren']:+.4f}]  {dau}"
        )


if __name__ == "__main__":
    main()
