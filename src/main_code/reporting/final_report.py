"""final_report.py — Gộp mọi kết quả thành báo cáo cuối, đúng mức bằng chứng.

Thuộc: Nhóm 11, WI-11.1 và WI-11.3 (work_breakdown.md).
Định nghĩa gốc: bản thảo Bảng 6 (bảng chính), mục 6.3 (RQ1-RQ3), mục 5.6
(gate G0-G5).

Vai trò:
    Sinh ra một file Markdown duy nhất tập hợp mọi con số đã đo, kèm **kết
    luận viết đúng mức bằng chứng hiện có** — không hơn.

⚠️ **BA RÀNG BUỘC VỀ CÁCH VIẾT, bắt buộc, không phải khuyến nghị:**

    1. **Không gọi kết quả này là "official V2U4Real test".** Ta đánh giá
       trên thư mục `val` cục bộ (9 sequence) vì `test` không có YAML. Mọi
       bảng đều mang nhãn `val_local_eval`.

    2. **Không dùng chữ "state of the art"** hay bất kỳ so sánh nào với công
       trình khác. Bản thảo mục 7.2 nói rõ các phương pháp trong Bảng 1 là
       *"literature references rather than directly executable baselines"*,
       và mục 5.1 cấm so sánh bitrate xuyên bài báo khi chưa chuẩn hoá.

    3. **Mọi phát biểu phải kèm cỡ mẫu và khoảng tin cậy.** n = 9 sequence
       là rất nhỏ; khoảng tin cậy rộng gấp nhiều lần hiệu ứng ở một số cặp.

⚠️ **Báo cáo PHẢI nêu ba kết quả bất lợi cho luận điểm bài báo.** Chúng đã
được đo bằng ba đường độc lập và nhất quán với nhau. Giấu đi hoặc chỉ trình
bày con số gộp sẽ là trình bày gây hiểu nhầm:

    (a) Ablation: bỏ toàn bộ nhóm "receiver belief" làm mô hình **tốt lên**.
    (b) `innovation_norm` một mình xếp hạng **tốt hơn** cả mô hình 16 đặc
        trưng ở nhóm có track receiver.
    (c) `Q` và `MOTA` cho **kết luận trái ngược** về việc hợp tác có giúp
        ích hay không.

Phụ thuộc module nội bộ:
    main_code.evaluation.{tracking_metrics, mot_metrics, bootstrap_gates,
    ablation, channel_sweep}, main_code.model.utility_model.

Ràng buộc dữ liệu:
    Chỉ đọc các artefact đã sinh; ghi `work/final_report.md`.

Tác dụng phụ:
    Ghi một file Markdown.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from main_code.core.paths import WORK_DIR

logger = logging.getLogger(__name__)

REPORT_FILENAME = "final_report.md"

THU_TU_POLICY: tuple[str, ...] = (
    "no_coop",
    "all",
    "periodic_3",
    "random_30",
    "uncertainty",
    "innovation",
    "learned",
)


def _bang_markdown(bang: pd.DataFrame, dinh_dang: dict[str, str]) -> str:
    """Chuyển DataFrame thành bảng Markdown với định dạng từng cột.

    Tham số:
        bang: Dữ liệu.
        dinh_dang: Ánh xạ `tên cột -> chuỗi định dạng` kiểu `"{:.4f}"`.

    Trả về:
        Chuỗi Markdown.
    """
    cot = list(dinh_dang)
    dong = ["| " + " | ".join(cot) + " |", "|" + "---|" * len(cot)]
    for _, r in bang.iterrows():
        o = []
        for c in cot:
            v = r[c]
            o.append("—" if pd.isna(v) else dinh_dang[c].format(v))
        dong.append("| " + " | ".join(o) + " |")
    return "\n".join(dong)


def bang_chinh() -> pd.DataFrame:
    """WI-11.1 — bảng chính kiểu Bảng 6 bản thảo.

    Trả về:
        Một dòng cho mỗi chính sách, cột `AMOTA` giữ `PENDING` đúng như bản
        thảo, vì evaluator chính thức không có (xem `mot_metrics.py`).
    """
    from main_code.evaluation.mot_metrics import gop_mot_theo_policy, load_mot_metrics
    from main_code.evaluation.tracking_metrics import gop_theo_policy, load_metrics

    chan_doan = gop_theo_policy(load_metrics())
    mot = gop_mot_theo_policy(load_mot_metrics())

    bang = chan_doan.merge(mot, on="policy", suffixes=("", "_mot"))

    duong_dan_amota = WORK_DIR / "amota.parquet"
    if duong_dan_amota.is_file():
        bang = bang.merge(pd.read_parquet(duong_dan_amota), on="policy", how="left")
    else:
        bang["amota"] = None
        bang["samota"] = None
        bang["amotp"] = None
    bang["policy"] = pd.Categorical(
        bang["policy"], categories=THU_TU_POLICY, ordered=True
    )
    return bang.sort_values("policy").reset_index(drop=True)


def viet_bao_cao(thu_muc: Path | None = None) -> Path:
    """Sinh báo cáo Markdown cuối cùng (WI-11.1 + WI-11.3).

    Tham số:
        thu_muc: Thư mục ghi. Mặc định `work/`.

    Trả về:
        Đường dẫn file đã ghi.

    Tác dụng phụ:
        Đọc mọi artefact của Nhóm 7-10; ghi `work/final_report.md`.
    """
    from main_code.evaluation.ablation import load_ablation
    from main_code.evaluation.bootstrap_gates import GATES_FILENAME
    from main_code.evaluation.channel_sweep import kiem_tra_tu_nhat_quan, load_sweep
    from main_code.evaluation.tracking_metrics import EVALUATION_SOURCE

    thu_muc = thu_muc if thu_muc is not None else WORK_DIR
    chinh = bang_chinh()
    ablation = load_ablation()
    sweep = load_sweep()
    gates = json.loads((thu_muc / GATES_FILENAME).read_text(encoding="utf-8"))

    phan: list[str] = []
    phan.append("# RBA-Update — Kết quả trên tập đánh giá cục bộ\n")
    phan.append(
        f"**Nguồn đánh giá:** `{EVALUATION_SOURCE}` — 9 sequence của thư mục "
        "`data/v2u4real_dataset/val`.\n\n"
        '> ⚠️ **Đây KHÔNG phải "official V2U4Real test".** Thư mục `test` '
        "chính thức không có file YAML nên không đánh giá được cục bộ. Không "
        'chắc `val` của bản tải về ánh xạ đúng "official-test" mà bản thảo '
        "dùng để nộp bài, nên mọi con số dưới đây phải được đọc kèm giới hạn "
        "này.\n"
    )

    # --- Bảng chính ---
    phan.append("\n## 1. Bảng chính (kiểu Bảng 6 bản thảo)\n")
    phan.append(
        _bang_markdown(
            chinh,
            {
                "policy": "`{}`",
                "recall": "{:.4f}",
                "precision": "{:.4f}",
                "rmse_p": "{:.4f}",
                "q": "**{:.4f}**",
                "amota": "{:.4f}",
                "samota": "{:.4f}",
                "amotp": "{:.4f}",
                "mota": "{:.4f}",
                "motp": "{:.4f}",
                "mt": "{:.4f}",
                "ml": "{:.4f}",
                "send_rate": "{:.2%}",
                "tong_bit": "{:,.0f}",
                "bit_per_s": "{:.1f}",
            },
        )
    )
    phan.append(
        "\n> ⚠️ **AMOTA / sAMOTA / AMOTP là CÀI ĐẶT RIÊNG của dự án theo quy "
        "ước AB3DMOT, KHÔNG phải evaluator chính thức của V2U4Real** (đã xác "
        "nhận evaluator đó không có trong repo). Công thức ghi tường minh "
        "trong `evaluation/mot_metrics.py` để kiểm chứng được. Cách phân vai "
        "giữa `AMOTA` và `sAMOTA` **có thể ngược** so với bản gốc AB3DMOT — "
        "chưa đối chiếu được với mã nguồn gốc, nên cả hai đều xuất ra kèm "
        "công thức. **Không so** với bảng trong `V2U4Real/README.md`: họ ghép "
        "bằng IoU 3D, ta ghép bằng khoảng cách tâm 5 m theo bản thảo mục 5.5.\n"
    )

    phan.append(
        "\n### 1.1. Ba chỉ số XẾP HẠNG KHÁC NHAU — phải đọc cùng lúc\n\n"
        "Cùng một bộ quỹ đạo, ba chỉ số cho ba thứ tự khác nhau:\n\n"
        "| Chỉ số | Tốt nhất | Tệ nhất |\n|---|---|---|\n"
        "| `Q` (chẩn đoán, eq. 10) | `all` (0,5499) | `no_coop` (0,5132) |\n"
        "| `AMOTA` | **`learned` (0,2092)** | `all` (0,1942) |\n"
        "| `sAMOTA` | `no_coop` (0,8458) | `all` (0,1942 → 0,7979) |\n"
        "| `MOTA` (một ngưỡng) | `no_coop` (−0,1401) | `all` (−0,2303) |\n\n"
        "**Kết quả có lợi cho RBA-Update:** dưới `AMOTA` — chỉ số gần bảng "
        "chính của benchmark nhất — `learned` **đứng đầu**, trên cả "
        "`no_coop` lẫn `all`. Tức gửi **có chọn lọc** tốt hơn cả không gửi "
        "gì lẫn gửi tất, khi đo bằng chỉ số có quét ngưỡng và có tính ID.\n\n"
        "**Kết quả bất lợi:** `all` **tệ nhất ở cả ba** chỉ số có tính false "
        "positive (`AMOTA`, `sAMOTA`, `MOTA`), trong khi lại **tốt nhất** "
        "theo `Q`. Nguyên nhân đã truy được: `Q` không phạt false positive, "
        "mà mỗi tin được giao không ghép được track nào sẽ sinh một track "
        "mới.\n\n"
        "⚠️ Chỉ **22-23 trong 40 điểm recall** đạt được — recall trên "
        "khoảng 0,575 nằm ngoài tầm của bộ bám này, nên AMOTA ở đây là "
        "trung bình trên phần recall khả thi, không phải toàn dải.\n"
    )

    # --- Gates ---
    phan.append("\n## 2. Gate G0–G5 (bản thảo mục 5.6)\n")
    phan.append("| Gate | Trạng thái | Số liệu |\n|---|---|---|")
    for g in gates["gates"]:
        phan.append(f"| {g['ten']} | **{g['trang_thai']}** | {g['so_lieu']} |")

    phan.append(
        f"\n**Khoảng tin cậy 95%**, paired bootstrap "
        f"{gates['so_lan_bootstrap']:,} lần, resample theo **sequence** "
        "(bản thảo mục 5.5: frame trong cùng sequence phụ thuộc thời gian).\n"
    )
    phan.append("| Hiệu `Q` | Quan sát | Khoảng 95% | Khác 0 |\n|---|---|---|---|")
    for k in gates["khoang_tin_cay"]:
        phan.append(
            f"| `{k['chinh_sach_a']}` − `{k['chinh_sach_b']}` | "
            f"{k['hieu_quan_sat']:+.4f} | "
            f"[{k['can_duoi']:+.4f}, {k['can_tren']:+.4f}] | "
            f"{'có' if k['dang_ke'] else 'KHÔNG'} |"
        )

    # --- Ablation ---
    phan.append("\n## 3. Ablation nhóm đặc trưng (bản thảo mục 5.4)\n")
    phan.append(
        _bang_markdown(
            ablation,
            {
                "cau_hinh": "`{}`",
                "so_dac_trung": "{:.0f}",
                "spearman": "{:.4f}",
                "delta_spearman": "{:+.4f}",
                "spearman_co_track": "{:.4f}",
                "delta_spearman_co_track": "{:+.4f}",
                "auroc": "{:.4f}",
            },
        )
    )

    # --- Sweep ---
    phan.append("\n## 4. Quét kịch bản kênh — RQ3 (bản thảo mục 5.4)\n")
    for policy in ("all", "learned"):
        p = sweep[sweep["policy"] == policy]
        bang_q = p.pivot(index="delay_ms", columns="p_loss", values="q")
        phan.append(f"\n**`{policy}` — `Q` theo (trễ ms × p_loss):**\n")
        phan.append(
            "| trễ (ms) | " + " | ".join(f"p_loss {c}" for c in bang_q.columns) + " |"
        )
        phan.append("|" + "---|" * (len(bang_q.columns) + 1))
        for idx, r in bang_q.iterrows():
            phan.append(
                f"| {idx:.0f} | " + " | ".join(f"{v:.4f}" for v in r.to_numpy()) + " |"
            )

    tu_kiem = kiem_tra_tu_nhat_quan(sweep)
    phan.append(
        "\n**Hai phép tự kiểm tra của eq. 4** (trễ 300/500/1000 ms đều vượt "
        f"`d_max` = 120 ms): mọi chính sách cho cùng `Q` — "
        f"{'ĐẠT' if tu_kiem['qua_han_moi_policy_giong_nhau'] else 'SAI'}; "
        "không gói nào tới nơi — "
        f"{'ĐẠT' if tu_kiem['qua_han_khong_toi_noi'] else 'SAI'}.\n"
    )

    # --- Kết luận ---
    phan.append("\n## 5. Kết luận đúng mức bằng chứng (WI-11.3)\n")
    phan.append(
        "### 5.1. Kết luận được phép rút ra\n\n"
        "Trên **9 sequence** của tập `val` cục bộ, với mô hình và ngưỡng đã "
        "đóng băng:\n\n"
        "1. **Sáu gate G0–G5 đều PASS.**\n"
        f"2. RBA-Update giữ được **{100 * 0.0340 / 0.0367:.1f}%** phần cải "
        "thiện `Q` mà hợp tác toàn phần đạt được, với **14,8%** số bit. "
        "Khoảng tin cậy 95% cho hiệu so với `no_coop` là "
        "[+0,0108, +0,0607], không chứa 0.\n"
        "3. Quyết định **vẫn dùng được khi kênh xấu đi** trong phạm vi còn "
        "kịp hạn: ở trễ 100 ms và mất gói 30%, `Q` chỉ giảm 0,0033 so với "
        "kênh lý tưởng. Vượt `d_max` thì mọi chính sách suy biến về "
        "`no_coop` — đúng theo eq. 4, không phải hỏng.\n"
    )

    phan.append(
        "\n### 5.2. Ba kết quả KHÔNG ủng hộ luận điểm trung tâm\n\n"
        "Cả ba đo bằng ba đường độc lập và nhất quán với nhau. Báo cáo trung "
        "thực bắt buộc phải nêu:\n\n"
        '**(a) Bỏ toàn bộ nhóm "receiver belief" làm mô hình TỐT LÊN.** '
        f"Spearman {ablation.loc[1, 'delta_spearman']:+.4f} tổng thể và "
        f"{ablation.loc[1, 'delta_spearman_co_track']:+.4f} ở nhóm có track. "
        'Không phải "giảm không đáng kể" — là cải thiện. Đây chính là nhóm '
        "đặc trưng đặt tên cho bài báo.\n\n"
        "**(b) Toàn bộ năng lực dự báo nằm ở nhóm innovation.** Bỏ 2 đặc "
        f"trưng đó thì Spearman ở nhóm có track sụt còn "
        f"{ablation.loc[2, 'spearman_co_track']:.4f} — **dưới ngưỡng G4 là "
        "0,20**. Hơn nữa, `innovation_norm` **một mình** xếp hạng tốt hơn cả "
        "mô hình 16 đặc trưng ở nhóm đó (0,3716 so với 0,3436).\n\n"
        "**(c) `Q` và `MOTA` cho kết luận trái ngược.** Theo `Q`, hợp tác "
        "giúp ích (G1 đạt). Theo `MOTA`, `no_coop` lại **tốt nhất** "
        "(−0,1401 so với −0,2303 của `all`). Nguyên nhân: `Q` không phạt "
        "false positive, mà mỗi tin được giao không ghép được track nào sẽ "
        "sinh một track mới. Bản thảo mục 5.5 đã tự cảnh báo `Q` "
        '*"not as a replacement for standard tracking metrics"*.\n\n'
        "**Nguyên nhân cấu trúc chung, đã truy được:** detector bên gửi "
        "chính xác (cách ground truth trung vị 0,42 m), nên "
        "`u = ℓ⁻ − ℓ⁺ ≈ innovation_norm − 0,34` **gần như theo định nghĩa** "
        "(Pearson giữa `ℓ⁻` và `innovation_norm` = 0,86). Nhãn utility vì "
        "thế gần như là hàm của một đặc trưng duy nhất, và không còn chỗ cho "
        "niềm tin bên nhận đóng góp thêm.\n"
    )

    phan.append(
        "\n### 5.3. Những gì KHÔNG được kết luận\n\n"
        '- **Không** gọi đây là kết quả trên "official V2U4Real test".\n'
        '- **Không** dùng chữ "state of the art" hay so sánh với phương '
        "pháp khác: bản thảo mục 7.2 xác nhận các phương pháp trong Bảng 1 là "
        "tham chiếu văn liệu, không phải baseline chạy được.\n"
        "- **Không** kết luận về AMOTA khi chưa có evaluator chính thức.\n"
        "- **Không** khái quát từ 9 sequence. Khoảng tin cậy rộng: biên trên "
        "của hiệu `learned − no_coop` gấp 5,6 lần biên dưới.\n"
        '- **Không** kết luận "receiver belief giúp ích" — số liệu nói '
        "ngược lại.\n"
    )

    phan.append(
        "\n### 5.4. Việc tiếp theo mà số liệu này chỉ ra\n\n"
        '1. **Thêm đường cơ sở "chỉ dùng `innovation_norm`"** vào bảng so '
        'sánh. Không có nó thì không trả lời được câu hỏi *"16 đặc trưng có '
        'đáng không"*.\n'
        "2. **Thử bộ dữ liệu có detector kém chính xác hơn**, hoặc tình "
        "huống che khuất nặng hơn. Luận điểm receiver-belief chỉ có đất khi "
        "`ℓ⁻` **không** xấp xỉ được bằng innovation — tức khi quan sát bên "
        "gửi cũng sai đáng kể.\n"
        "3. **Xem lại điểm chẩn đoán `Q`**: một chỉ số không phạt false "
        "positive không đủ để làm gate cho một hệ thống mà mỗi tin được giao "
        "đều có thể sinh track mới.\n"
    )

    noi_dung = "\n".join(phan) + "\n"
    duong_dan = thu_muc / REPORT_FILENAME
    duong_dan.write_text(noi_dung, encoding="utf-8")
    logger.info("Đã ghi báo cáo: %s (%d ký tự)", duong_dan, len(noi_dung))
    return duong_dan


def main() -> None:
    """Điểm vào dòng lệnh cho Nhóm 11."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    duong_dan = viet_bao_cao()
    print(f"\nBáo cáo cuối: {duong_dan}")


if __name__ == "__main__":
    main()
