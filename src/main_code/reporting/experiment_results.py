"""experiment_results.py — Xuất bằng chứng cho reviewer: CSV + hình + báo cáo.

Thuộc: Nhóm 11 (bổ sung ngoài kế hoạch, theo yêu cầu đóng gói bằng chứng).
Định nghĩa gốc: `guide/huong_dan_toi_uu_tai_nguyen.pdf` — Bảng 2 (mốc CP0-CP7),
Bảng 3 (gate quyết định), mục 13 (cách viết kết luận khoa học).

Vai trò:
    Mọi kết quả hiện đang nằm trong `work/` dưới dạng Parquet — đúng cho máy
    đọc, **sai cho người phản biện**: không mở được bằng Excel, không nhìn
    thấy xu hướng. Module này xuất toàn bộ sang `experiment_results/` gồm:

        tables/   CSV mở thẳng bằng Excel
        figures/  PNG cho bốn câu hỏi chính
        BAO_CAO_KET_QUA.md, README.md

    Cũng ánh xạ artefact thực tế sang **tên mốc CP0-CP7** của hướng dẫn, vì
    dự án cố ý không chạy `tools/*.py` của hướng dẫn (quyết định đã ghi ở
    `feature_plan.md` mục 0) nhưng vẫn giữ đúng tinh thần các mốc đó.

Về màu của hình vẽ:
    Dùng **bảng màu tham chiếu của kỹ năng dataviz**, và chỉ dùng những tổ
    hợp mà tài liệu bảng màu đã ghi sẵn là ĐẠT:

    - Hình 1 dùng slot 1 (xanh) + slot 2 (cam): nằm trong "ba slot đầu đạt
      all-pairs ở cả hai chế độ".
    - Hình 2 dùng cặp phân kỳ xanh-đỏ với điểm giữa xám trung tính.
    - Hình 3 dùng ramp xanh **thứ tự** (ordinal), bắt đầu từ step 250 —
      đúng quy định "trên nền sáng không nhạt hơn step 250".
    - Hình 4 một màu duy nhất, danh tính do nhãn trực tiếp mang.

    ⚠️ **Chưa chạy được `validate_palette.js`** vì máy không có node. Vì vậy
    cố ý **không tự chế tổ hợp màu mới** — chỉ dùng các tổ hợp mà tài liệu
    bảng màu đã kèm sẵn kết quả kiểm định. Nếu sau này đổi màu, phải chạy
    validator trước.

    Hình xuất ra PNG cho tài liệu in nên chỉ có **một chế độ sáng**; danh
    tính luôn được mang bằng **nhãn trực tiếp** chứ không chỉ bằng màu.

Phụ thuộc module nội bộ:
    main_code.evaluation.*, main_code.model.utility_model,
    main_code.reporting.final_report.

Ràng buộc dữ liệu:
    Chỉ đọc artefact trong `work/`; ghi vào `experiment_results/`.

Tác dụng phụ:
    Tạo thư mục và ghi file CSV/PNG/Markdown.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from main_code.core.paths import PROJECT_ROOT, WORK_DIR

logger = logging.getLogger(__name__)

KET_QUA_DIR = PROJECT_ROOT / "experiment_results"

# --- Bảng màu (xem ghi chú ở docstring module) ---
XANH = "#2a78d6"  # slot 1
CAM = "#eb6834"  # slot 2
DO = "#e34948"  # slot 8, dùng làm cực đối của cặp phân kỳ
XAM_NHAT = "#f0efec"  # điểm giữa trung tính của cặp phân kỳ
RAMP_XANH = ("#86b6ef", "#2a78d6", "#104281")  # ordinal: step 250 / 450 / 650

MUC_CHINH = "#0b0b0b"
MUC_PHU = "#52514e"
NEN = "#fcfcfb"

THU_TU_POLICY: tuple[str, ...] = (
    "no_coop",
    "all",
    "periodic_3",
    "random_30",
    "uncertainty",
    "innovation",
    "learned",
)

ANH_XA_CHECKPOINT: tuple[tuple[str, str, str], ...] = (
    (
        "CP0",
        "Inventory, chọn sequence, materialize",
        "work/sequence_manifest.csv — 34 sequence, pair rate 1,0000",
    ),
    (
        "CP1",
        "Audit dữ liệu và chỉ mục frame",
        "work/sequence_manifest.csv + work/ground_truth/ — 11.197 frame, 40.033 hộp GT",
    ),
    (
        "CP2",
        "Detector cache",
        "work/detector_cache/ + work/detector_export.log — 40.176 hộp, 122 phút GPU",
    ),
    (
        "CP3",
        "Khoá protocol",
        "work/run_signature.json — chữ ký 26 hằng số + manifest, chặn rò rỉ split",
    ),
    (
        "CP4",
        "Candidate utility",
        "work/candidate_dataset.parquet — 16.712 hàng × 24 cột",
    ),
    (
        "CP5",
        "Utility model",
        "work/utility_model.joblib + utility_model_report.json — tau = 0,088277",
    ),
    (
        "CP6",
        "Replay policy/kênh",
        "work/policy_tracks.parquet, policy_comms.parquet, channel_sweep.parquet",
    ),
    (
        "CP7",
        "Quyết định",
        "work/tracking_metrics.parquet, mot_metrics.parquet, gates_report.json",
    ),
)
"""Ánh xạ mốc CP của hướng dẫn -> artefact thực tế của dự án.

Tên file **cố ý khác** hướng dẫn: dự án tự viết pipeline theo bản thảo thay
vì chạy `tools/*.py` (quyết định ở `feature_plan.md` mục 0). Bảng này để
người phản biện đối chiếu được từng mốc."""


def _dat_style() -> None:
    """Đặt style chung: nét mảnh, lưới lùi về sau, chữ dùng màu mực."""
    plt.rcParams.update(
        {
            "figure.facecolor": NEN,
            "axes.facecolor": NEN,
            "axes.edgecolor": "#d8d7d2",
            "axes.linewidth": 0.8,
            "axes.labelcolor": MUC_PHU,
            "axes.titlecolor": MUC_CHINH,
            "text.color": MUC_CHINH,
            "xtick.color": MUC_PHU,
            "ytick.color": MUC_PHU,
            "grid.color": "#eceae5",
            "grid.linewidth": 0.8,
            "font.size": 9,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "figure.dpi": 150,
        }
    )


def _so(gia_tri: float, dinh_dang: str = "{:+.4f}") -> str:
    """Định dạng số theo quy ước tiếng Việt: dấu phẩy thập phân, dấu trừ Unicode.

    Trục của matplotlib đã dùng dấu trừ Unicode, còn chú thích trong bài
    dùng dấu phẩy thập phân — nếu nhãn trên hình dùng dấu chấm và dấu gạch
    nối thì cùng một con số sẽ hiện ra hai kiểu trong cùng một trang.

    Tham số:
        gia_tri: Số cần định dạng.
        dinh_dang: Chuỗi định dạng Python.

    Trả về:
        Chuỗi đã đổi "." thành "," và "-" thành "−".
    """
    return dinh_dang.format(gia_tri).replace(".", ",").replace("-", "\u2212")


def _dau_phay_truc(ax: plt.Axes, truc: str = "both", kieu: str = "{:g}") -> None:
    """Đổi số trên trục sang dấu phẩy thập phân cho khớp phần chữ.

    Tham số:
        ax: Trục cần đổi.
        truc: "x", "y" hoặc "both".
        kieu: Chuỗi định dạng. Với trục Q dải hẹp nên dùng "{:.3f}" để giữ
            đủ chữ số; "{:g}" cắt số 0 cuối và làm mốc khó đọc.
    """
    from matplotlib.ticker import FuncFormatter

    dinh_dang = FuncFormatter(
        lambda v, _: kieu.format(v).replace(".", ",").replace("-", "\u2212")
    )
    if truc in ("x", "both"):
        ax.xaxis.set_major_formatter(dinh_dang)
    if truc in ("y", "both"):
        ax.yaxis.set_major_formatter(dinh_dang)


def _luu(fig: plt.Figure, ten: str) -> Path:
    """Lưu hình và đóng, trả về đường dẫn."""
    thu_muc = KET_QUA_DIR / "figures"
    thu_muc.mkdir(parents=True, exist_ok=True)
    duong_dan = thu_muc / ten
    fig.savefig(duong_dan, bbox_inches="tight", facecolor=NEN)
    plt.close(fig)
    return duong_dan


def hinh_danh_doi_chat_luong_bit(chinh: pd.DataFrame) -> Path:
    """Hình 1 — đánh đổi chất lượng và số bit.

    Đây là hình trả lời câu hỏi trung tâm của bài báo, nên để nó đứng đầu.

    Danh tính của 7 chính sách mang bằng **nhãn trực tiếp**, không bằng màu:
    bảng màu tham chiếu giới hạn 3 slot cho biểu đồ phân tán (all-pairs), mà
    ở đây có 7 điểm. Chỉ dùng hai màu — nền cho baseline, cam nhấn cho
    `learned` — nên vẫn nằm trong vùng đã kiểm định.

    Tham số:
        chinh: Bảng chính (một dòng mỗi chính sách).

    Trả về:
        Đường dẫn PNG.
    """
    # Nhãn của 7 điểm rất dễ chồng nhau: `uncertainty` và `innovation` chỉ
    # cách nhau 624 bit và 0,0001 Q. Vì vậy vị trí nhãn đặt TAY cho từng
    # điểm thay vì dùng một quy tắc chung.
    lech_nhan = {
        "no_coop": (0, 12),
        "all": (-6, -18),
        "periodic_3": (0, -18),
        "random_30": (0, -18),
        "uncertainty": (-10, 12),
        "innovation": (-6, -18),
        "learned": (2, 13),
    }

    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    ax.grid(True, axis="both", zorder=0)
    ax.set_axisbelow(True)

    for _, r in chinh.iterrows():
        la_learned = r["policy"] == "learned"
        # Trục TUYẾN TÍNH theo nghìn bit: thang log từng thử nhưng đẩy
        # no_coop (0 bit) ra tận x = 1, tạo khoảng trống chiếm 2/3 khung mà
        # không mang thông tin nào.
        bit_k = float(r["tong_bit"]) / 1000.0
        ax.scatter(
            bit_k,
            r["q"],
            s=130 if la_learned else 70,
            color=CAM if la_learned else XANH,
            edgecolor=NEN,
            linewidth=2,
            zorder=3,
        )
        dx, dy = lech_nhan[r["policy"]]
        ax.annotate(
            r["policy"],
            (bit_k, r["q"]),
            textcoords="offset points",
            xytext=(dx, dy),
            ha="center",
            fontsize=8.5,
            color=MUC_CHINH if la_learned else MUC_PHU,
            fontweight="bold" if la_learned else "normal",
            zorder=4,
        )

    ax.set_xlabel("Tổng số bit đã phát (nghìn bit)")
    ax.set_ylabel("Q = Recall − 0,05 · RMSE$_p$")
    ax.set_xlim(-30, 570)
    ax.set_ylim(0.5100, 0.5540)
    ax.set_title("Đánh đổi chất lượng và băng thông (val_local_eval, 9 sequence)")
    _dau_phay_truc(ax, "x")
    _dau_phay_truc(ax, "y", "{:.3f}")
    fig.text(
        0.5,
        -0.11,
        "Càng lên trên càng tốt, càng sang trái càng rẻ. `learned` giữ 92,6% "
        "phần cải thiện của `all` với 14,8% số bit.\n`uncertainty` và "
        "`innovation` gần trùng nhau ở góc trái (chênh 624 bit, 0,0001 Q).",
        ha="center",
        fontsize=8,
        color=MUC_PHU,
    )
    return _luu(fig, "01_danh_doi_chat_luong_bit.png")


def hinh_ablation(ablation: pd.DataFrame) -> Path:
    """Hình 2 — mức thay đổi khi bỏ từng nhóm đặc trưng.

    Dữ liệu có **dấu** (bỏ nhóm này tốt lên, bỏ nhóm kia tệ đi) nên dùng cặp
    phân kỳ xanh-đỏ với điểm giữa trung tính, đúng quy tắc "diverging = hai
    hue + xám ở giữa".

    Tham số:
        ablation: Bảng ablation.

    Trả về:
        Đường dẫn PNG.
    """
    d = ablation[ablation["cau_hinh"] != "day_du"].copy()
    ten_dep = {
        "bo_receiver_belief": "Bỏ nhóm\nReceiver belief",
        "bo_innovation": "Bỏ nhóm\nInnovation",
        "bo_channel": "Bỏ nhóm\nChannel",
    }
    d["nhan"] = d["cau_hinh"].map(ten_dep)

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.grid(True, axis="x", zorder=0)
    ax.set_axisbelow(True)

    y = np.arange(len(d))
    gia_tri = d["delta_spearman_co_track"].to_numpy()
    ax.barh(
        y,
        gia_tri,
        height=0.55,
        color=[XANH if v >= 0 else DO for v in gia_tri],
        edgecolor=NEN,
        linewidth=2,
        zorder=3,
    )
    ax.axvline(0, color="#b9b8b2", linewidth=1, zorder=2)

    # Hai giá trị dương nhỏ hơn giá trị âm khoảng 100 lần nên thanh của
    # chúng vô hình. Neo nhãn ngay cạnh trục 0 để đọc được là thuộc thanh
    # nào, và ghi thêm "≈ 0" để không ai tưởng thanh bị vẽ thiếu.
    for i, v in enumerate(gia_tri):
        nho = abs(v) < 0.01
        ax.annotate(
            _so(v) + ("  (≈ 0)" if nho else ""),
            (0.0 if nho else v, i),
            textcoords="offset points",
            xytext=(8 if v >= 0 else -8, 0),
            ha="left" if v >= 0 else "right",
            va="center",
            fontsize=8.5,
            color=MUC_CHINH,
            fontweight="bold",
        )

    ax.set_yticks(y, d["nhan"], fontsize=8.5)
    ax.set_xlabel(
        "Thay đổi Spearman trên nhóm CÓ track receiver (so với đủ 16 đặc trưng)"
    )
    ax.set_title("Ablation: nhóm đặc trưng nào thực sự đóng góp?")
    _dau_phay_truc(ax, "x")
    ax.set_xlim(min(gia_tri) * 1.35, max(max(gia_tri) * 6, 0.05))
    fig.text(
        0.5,
        -0.08,
        "Bỏ nhóm Receiver belief làm mô hình TỐT LÊN (+0,0024). "
        "Toàn bộ năng lực dự báo nằm ở nhóm Innovation.",
        ha="center",
        fontsize=8,
        color=MUC_PHU,
    )
    return _luu(fig, "02_ablation.png")


def hinh_quet_kenh(sweep: pd.DataFrame) -> Path:
    """Hình 3 — chất lượng theo độ trễ và mất gói (RQ3).

    Ba mức `p_loss` là một thang **thứ tự** (0 < 0,1 < 0,3) nên dùng ramp một
    hue, bắt đầu từ step 250 theo đúng quy định cho ramp ordinal trên nền
    sáng.

    Tham số:
        sweep: Bảng quét kênh.

    Trả về:
        Đường dẫn PNG.
    """
    d = sweep[sweep["policy"] == "learned"]
    nen_no_coop = float(sweep[sweep["policy"] == "no_coop"]["q"].iloc[0])

    fig, ax = plt.subplots(figsize=(6.6, 3.9))
    ax.grid(True, axis="y", zorder=0)
    ax.set_axisbelow(True)

    # Trục x RỜI RẠC: 5 mức trễ là một lưới đã đăng ký trước, không phải
    # biến liên tục. Vẽ theo thang tuyến tính thật thì toàn bộ khác biệt
    # đáng quan tâm (0 và 100 ms) bị dồn vào 12% bên trái khung.
    cac_muc_tre = sorted(d["delay_ms"].unique())
    x = np.arange(len(cac_muc_tre))

    ax.axvspan(1.5, len(cac_muc_tre) - 0.5, color="#f5f4f1", zorder=1)
    ax.axhline(nen_no_coop, color="#b9b8b2", linewidth=1.2, linestyle="--", zorder=2)

    for mau, (p_loss, nhom) in zip(RAMP_XANH, d.groupby("p_loss"), strict=True):
        nhom = nhom.set_index("delay_ms").loc[cac_muc_tre]
        ax.plot(
            x,
            nhom["q"].to_numpy(),
            color=mau,
            linewidth=2,
            marker="o",
            markersize=8,
            markeredgecolor=NEN,
            markeredgewidth=2,
            zorder=3,
            label="mất gói " + _so(p_loss, "{:g}"),
        )

    ax.annotate(
        "no_coop (không hợp tác)",
        (len(cac_muc_tre) - 1, nen_no_coop),
        textcoords="offset points",
        xytext=(-4, 7),
        ha="right",
        fontsize=8,
        color=MUC_PHU,
    )
    ax.annotate(
        "vượt hạn 120 ms →\nkhông gói nào tới nơi",
        (3.0, nen_no_coop + 0.010),
        ha="center",
        fontsize=8,
        color=MUC_PHU,
    )

    ax.set_xticks(x, [f"{int(t)}" for t in cac_muc_tre])
    ax.set_xlabel("Độ trễ một chiều (ms) — 5 mức của lưới quét đã đăng ký trước")
    ax.set_ylabel("Q")
    ax.set_title("RQ3: chính sách đã khoá có bền khi kênh xấu đi không?")
    _dau_phay_truc(ax, "y", "{:.3f}")
    # Ba chuỗi -> luôn có chú giải. Nhãn trực tiếp bất khả thi ở đây vì hai
    # trong ba đường trùng khít nhau.
    ax.legend(
        loc=(0.02, 0.30),
        frameon=False,
        fontsize=8,
        labelcolor=MUC_PHU,
        handlelength=1.6,
    )
    fig.text(
        0.5,
        -0.13,
        "Mất gói 30% chỉ làm Q giảm 0,0033; hai mức 0,1 và 0,3 gần trùng "
        "nhau (chênh 6·10⁻⁶).\nVượt d_max thì mọi chính sách suy biến đúng "
        "về no_coop — theo eq. 4, không phải hỏng.",
        ha="center",
        fontsize=8,
        color=MUC_PHU,
    )
    return _luu(fig, "03_quet_kenh.png")


def hinh_feature_importance(tam_quan_trong: dict[str, float]) -> Path:
    """Hình 4 — mức đóng góp của từng đặc trưng trong rừng ngẫu nhiên.

    Một chuỗi duy nhất nên chỉ một màu; danh tính do nhãn trục mang, không
    cần chú giải.

    Tham số:
        tam_quan_trong: Ánh xạ tên đặc trưng -> importance.

    Trả về:
        Đường dẫn PNG.
    """
    s = pd.Series(tam_quan_trong).sort_values()

    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    ax.grid(True, axis="x", zorder=0)
    ax.set_axisbelow(True)

    y = np.arange(len(s))
    ax.barh(
        y, s.to_numpy(), height=0.6, color=XANH, edgecolor=NEN, linewidth=2, zorder=3
    )
    ax.set_yticks(y, s.index, fontsize=8)

    for i, v in enumerate(s.to_numpy()):
        if v >= 0.01:
            ax.annotate(
                _so(v, "{:.4f}"),
                (v, i),
                textcoords="offset points",
                xytext=(6, 0),
                va="center",
                fontsize=8,
                color=MUC_CHINH,
            )

    ax.set_xlabel("feature_importance của Random Forest")
    ax.set_xlim(0, max(s) * 1.18)
    ax.set_title("Một đặc trưng chiếm gần 80% năng lực của mô hình")
    _dau_phay_truc(ax, "x")
    fig.text(
        0.5,
        -0.04,
        "innovation_norm = 0,7935. Cả 5 đặc trưng nhóm Receiver belief cộng lại = 0,0020.",
        ha="center",
        fontsize=8,
        color=MUC_PHU,
    )
    return _luu(fig, "04_feature_importance.png")


def xuat_bang_csv() -> dict[str, Path]:
    """Xuất mọi bảng kết quả sang CSV mở được bằng Excel.

    Trả về:
        Ánh xạ tên bảng -> đường dẫn file.

    Tác dụng phụ:
        Ghi vào `experiment_results/tables/`.
    """
    from main_code.evaluation.ablation import load_ablation
    from main_code.evaluation.channel_sweep import load_sweep
    from main_code.evaluation.mot_metrics import load_mot_metrics
    from main_code.evaluation.tracking_metrics import load_metrics
    from main_code.model.utility_model import load_model
    from main_code.reporting.final_report import bang_chinh

    thu_muc = KET_QUA_DIR / "tables"
    thu_muc.mkdir(parents=True, exist_ok=True)

    gates = json.loads((WORK_DIR / "gates_report.json").read_text(encoding="utf-8"))
    bao_cao_model = load_model().cau_hinh["bao_cao"]

    cac_bang: dict[str, pd.DataFrame] = {
        "01_bang_chinh": bang_chinh(),
        "02_gates": pd.DataFrame(gates["gates"]),
        "03_khoang_tin_cay_bootstrap": pd.DataFrame(gates["khoang_tin_cay"]),
        "04_ablation": load_ablation(),
        "05_quet_kenh": load_sweep(),
        "06_feature_importance": pd.DataFrame(
            sorted(
                bao_cao_model["feature_importance"].items(),
                key=lambda kv: -kv[1],
            ),
            columns=["dac_trung", "importance"],
        ),
        "07_chi_so_theo_sequence": load_metrics(),
        "08_clear_mot_theo_sequence": load_mot_metrics(),
        "09_du_bao_utility_theo_nhom": pd.DataFrame(
            [bao_cao_model["tong_the"], *bao_cao_model["nhom_con"]]
        ),
        "10_anh_xa_checkpoint_huong_dan": pd.DataFrame(
            ANH_XA_CHECKPOINT, columns=["moc", "noi_dung", "artefact_thuc_te"]
        ),
    }

    duong_dan = {}
    for ten, bang in cac_bang.items():
        p = thu_muc / f"{ten}.csv"
        # utf-8-sig để Excel trên Windows đọc đúng dấu tiếng Việt.
        bang.to_csv(p, index=False, encoding="utf-8-sig")
        duong_dan[ten] = p
    return duong_dan


def xuat_hinh() -> dict[str, Path]:
    """Vẽ và lưu bốn hình chính.

    Trả về:
        Ánh xạ tên hình -> đường dẫn.
    """
    from main_code.evaluation.ablation import load_ablation
    from main_code.evaluation.channel_sweep import load_sweep
    from main_code.model.utility_model import load_model
    from main_code.reporting.final_report import bang_chinh

    _dat_style()
    bao_cao_model = load_model().cau_hinh["bao_cao"]
    return {
        "01_danh_doi": hinh_danh_doi_chat_luong_bit(bang_chinh()),
        "02_ablation": hinh_ablation(load_ablation()),
        "03_quet_kenh": hinh_quet_kenh(load_sweep()),
        "04_importance": hinh_feature_importance(bao_cao_model["feature_importance"]),
    }


def viet_readme(bang: dict[str, Path], hinh: dict[str, Path]) -> Path:
    """Viết `README.md` chỉ đường cho người phản biện.

    Tham số:
        bang: Các bảng CSV đã xuất.
        hinh: Các hình đã vẽ.

    Trả về:
        Đường dẫn README.
    """
    dong = [
        "# `experiment_results/` — bằng chứng thực nghiệm\n",
        (
            "Toàn bộ kết quả của RBA-Update trên **tập đánh giá `val` cục bộ** "
            "(9 sequence). Mọi file mở được bằng Excel hoặc trình xem ảnh "
            "thông thường, không cần chạy code.\n"
        ),
        (
            '> ⚠️ **Không phải "official V2U4Real test".** Thư mục `test` '
            "chính thức không có file YAML nên không đánh giá được cục bộ. "
            "Mọi bảng mang nhãn `val_local_eval`.\n"
        ),
        "\n## Đọc theo thứ tự này\n",
        "1. **`BAO_CAO_KET_QUA.md`** — báo cáo đầy đủ, có kết luận.",
        (
            "2. **`figures/01_danh_doi_chat_luong_bit.png`** — hình trả lời "
            "câu hỏi trung tâm."
        ),
        "3. **`tables/01_bang_chinh.csv`** — bảng chính kiểu Bảng 6 bản thảo.",
        "4. **`tables/02_gates.csv`** — phán quyết G0–G5.\n",
        "\n## Hình\n",
        "| File | Trả lời câu hỏi |",
        "|---|---|",
        "| `01_danh_doi_chat_luong_bit.png` | Chất lượng đổi lấy băng thông ra sao? |",
        "| `02_ablation.png` | Nhóm đặc trưng nào thực sự đóng góp? |",
        "| `03_quet_kenh.png` | Chính sách còn dùng được khi kênh xấu? (RQ3) |",
        "| `04_feature_importance.png` | Mô hình dựa vào đặc trưng nào? |\n",
        "\n## Bảng CSV\n",
        "| File | Nội dung |",
        "|---|---|",
        "| `01_bang_chinh.csv` | Một dòng mỗi chính sách: Q, AMOTA, MOTA, bit, send% |",
        "| `02_gates.csv` | Sáu gate G0–G5 kèm số liệu và hành động khi FAIL |",
        "| `03_khoang_tin_cay_bootstrap.csv` | Khoảng tin cậy 95% ghép cặp theo sequence |",
        "| `04_ablation.csv` | Bỏ từng nhóm đặc trưng rồi huấn luyện lại |",
        "| `05_quet_kenh.csv` | 15 điểm quét trễ × mất gói |",
        "| `06_feature_importance.csv` | Đóng góp từng đặc trưng |",
        "| `07_chi_so_theo_sequence.csv` | Chi tiết theo từng (sequence, chính sách) |",
        "| `08_clear_mot_theo_sequence.csv` | MOTA/MOTP/IDS/MT/ML chi tiết |",
        "| `09_du_bao_utility_theo_nhom.csv` | Spearman/AUROC tách hai nhóm con |",
        "| `10_anh_xa_checkpoint_huong_dan.csv` | Mốc CP0–CP7 ↔ artefact thực tế |\n",
        "\n## Vì sao tên file khác hướng dẫn\n",
        (
            "`guide/huong_dan_toi_uu_tai_nguyen.pdf` Bảng 2 quy định tên file "
            "cho mốc CP0–CP7 do bộ `tools/*.py` sinh ra. Dự án này **cố ý tự "
            "viết pipeline theo bản thảo** thay vì chạy bộ script đó (quyết "
            "định ghi ở `src/main_code/feature_plan.md` mục 0), nên tên file "
            "khác. `tables/10_anh_xa_checkpoint_huong_dan.csv` cho phép đối "
            "chiếu từng mốc.\n"
        ),
        "\n## Tái lập\n",
        "```bash\nvenv/bin/python -m main_code.reporting.experiment_results\n```\n",
        (
            "\nSinh tự động từ `work/`. Số test của mã nguồn: xem "
            "`venv/bin/python -m pytest tests/main_code`.\n"
        ),
    ]
    p = KET_QUA_DIR / "README.md"
    p.write_text("\n".join(dong), encoding="utf-8")
    return p


def xuat_tat_ca() -> Path:
    """Chạy trọn: CSV + hình + README + sao chép báo cáo.

    Trả về:
        Thư mục `experiment_results/`.

    Tác dụng phụ:
        Tạo thư mục và ghi toàn bộ file.
    """
    from main_code.reporting.final_report import REPORT_FILENAME, viet_bao_cao

    KET_QUA_DIR.mkdir(parents=True, exist_ok=True)
    bang = xuat_bang_csv()
    hinh = xuat_hinh()
    viet_readme(bang, hinh)

    # Báo cáo cuối: sinh lại rồi chép sang cho gọn một chỗ.
    viet_bao_cao()
    noi_dung = (WORK_DIR / REPORT_FILENAME).read_text(encoding="utf-8")
    (KET_QUA_DIR / "BAO_CAO_KET_QUA.md").write_text(noi_dung, encoding="utf-8")

    logger.info(
        "Đã xuất %d bảng CSV và %d hình vào %s", len(bang), len(hinh), KET_QUA_DIR
    )
    return KET_QUA_DIR


def main() -> None:
    """Điểm vào dòng lệnh."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    thu_muc = xuat_tat_ca()
    print(f"\nBằng chứng thực nghiệm: {thu_muc}")
    for p in sorted(thu_muc.rglob("*")):
        if p.is_file():
            print(f"  {p.relative_to(thu_muc)}  ({p.stat().st_size:,} byte)")


if __name__ == "__main__":
    main()
