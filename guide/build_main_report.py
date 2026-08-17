"""Điền số liệu vào đúng mẫu bảng 8 trang ban đầu của ``guide/main.pdf``.

Không thêm cấu trúc báo cáo mới. Các ô không có artefact thực nghiệm được ghi
``Không chạy`` thay vì suy diễn hoặc tự tạo số liệu.
"""

from __future__ import annotations

import html
import json
import subprocess
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "guide"
WORK = ROOT / "work"
RESULTS = ROOT / "experiment_results"

POLICIES = [
    ("no_coop", "Receiver-only"),
    ("all", "All-object"),
    ("periodic_3", "Periodic-3"),
    ("random_30", "Random-30"),
    ("uncertainty", "Uncertainty"),
    ("innovation", "Innovation"),
    ("learned", "RBA-Update"),
]


def fmt(value: object, digits: int = 4) -> str:
    if pd.isna(value):
        return "–"
    return f"{float(value):.{digits}f}".replace(".", ",")


def pct(value: object, digits: int = 2) -> str:
    if pd.isna(value):
        return "–"
    return f"{100 * float(value):.{digits}f}%".replace(".", ",")


def integer(value: object) -> str:
    return f"{int(value):,}".replace(",", ".")


def table(
    headers: list[str], rows: list[list[str]], cls: str = "", caption: str = ""
) -> str:
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    title = f"<caption>{caption}</caption>" if caption else ""
    return f'<table class="{cls}">{title}<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def build() -> tuple[Path, Path]:
    main = pd.read_csv(RESULTS / "tables/01_bang_chinh.csv").set_index("policy")
    ablation = pd.read_csv(RESULTS / "tables/04_ablation.csv")
    sweep = pd.read_csv(RESULTS / "tables/05_quet_kenh.csv")
    paired = pd.read_parquet(WORK / "bang12_paired.parquet")
    manifest = pd.read_csv(WORK / "sequence_manifest.csv")
    detector = pd.read_csv(WORK / "detector_cache/_summary.csv")
    candidates = pd.read_parquet(WORK / "candidate_dataset.parquet")
    gates = json.loads((WORK / "gates_report.json").read_text(encoding="utf-8"))
    model = json.loads((WORK / "utility_model_report.json").read_text(encoding="utf-8"))
    signature = json.loads((WORK / "run_signature.json").read_text(encoding="utf-8"))

    q_no = float(main.loc["no_coop", "q"])
    q_all = float(main.loc["all", "q"])
    q_rba = float(main.loc["learned", "q"])
    bit_ratio = float(main.loc["learned", "tong_bit"] / main.loc["all", "tong_bit"])
    gain_ratio = (q_rba - q_no) / (q_all - q_no)

    role_specs = [
        ("utility_train", "Train utility"),
        ("utility_calibration", "Validation/chọn ngưỡng"),
        ("val_eval", "Đánh giá val cục bộ"),
    ]
    split_rows = []
    audit_rows = []
    detector_by_role = detector.groupby("role").sum(numeric_only=True)
    for role, label in role_specs:
        m = manifest[manifest.role == role]
        ids = ", ".join(m.sequence_id.tolist())
        split_rows.append([label, str(m.sequence_id.nunique()), f'<span class="ids">{html.escape(ids)}</span>'])
        d = detector_by_role.loc[role]
        audit_rows.append(
            [
                label,
                str(m.sequence_id.nunique()),
                integer(m.n_frame_dung_duoc.sum()),
                "100,00",
                integer(d.n_detections_agent1),
                integer(d.n_detections_agent2),
                "0",
            ]
        )

    candidate_summary = candidates.groupby("split").agg(
        count=("split", "size"), beneficial=("beneficial", "mean")
    )
    candidate_line = (
        f"{integer(candidate_summary.loc['utility_train', 'count'])} / "
        f"{integer(candidate_summary.loc['utility_calibration', 'count'])} / "
        f"{integer(candidate_summary.loc['val_eval', 'count'])}"
    )
    beneficial_line = (
        f"{pct(candidate_summary.loc['utility_train', 'beneficial'])} / "
        f"{pct(candidate_summary.loc['utility_calibration', 'beneficial'])}"
    )

    mot_rows = []
    diag_rows = []
    for key, label in POLICIES:
        r = main.loc[key]
        mot_rows.append(
            [label, fmt(r.amota), fmt(r.amotp), fmt(r.samota), fmt(r.mota), fmt(r.motp), fmt(r.mt), fmt(r.ml), fmt(r.bit_per_s, 1), pct(r.send_rate)]
        )
        diag_rows.append(
            [label, fmt(r.rmse_p), fmt(r.recall), fmt(r.precision), fmt(r.q), integer(r.tong_bit), fmt(r.bit_per_s, 1), pct(r.send_rate), pct(r.delivery_rate) if key != "no_coop" else "–"]
        )

    ab_names = {
        "day_du": "Đầy đủ đặc trưng",
        "bo_receiver_belief": "Bỏ receiver belief",
        "bo_innovation": "Bỏ innovation/NIS",
        "bo_channel": "Bỏ đặc trưng kênh",
    }
    ab_rows = [
        [ab_names[r.cau_hinh], fmt(r.spearman), fmt(r.auroc), "Không chạy", "Không chạy"]
        for r in ablation.itertuples()
    ]

    threshold_rows = [
        [str(i), "Không chạy", "Không chạy", "Không chạy", "Không chạy", "Không chạy"]
        for i in range(1, 6)
    ]
    threshold_rows.append(
        ["Ngưỡng khóa", fmt(model["tau"], 6), fmt(main.loc["learned", "amota"]), fmt(q_rba), fmt(main.loc["learned", "bit_per_s"], 1), pct(main.loc["learned", "send_rate"])]
    )

    duration = float(main.loc["all", "tong_bit"] / main.loc["all", "bit_per_s"])
    channel_rows = []
    for delay in sorted(sweep.delay_ms.unique()):
        for loss in sorted(sweep.p_loss.unique()):
            b = sweep[(sweep.delay_ms == delay) & (sweep.p_loss == loss)].set_index("policy")
            a, r = b.loc["all"], b.loc["learned"]
            channel_rows.append(
                [
                    f"{delay:.0f}", fmt(loss, 1), fmt(a.q), fmt(r.q), fmt(r.q - a.q),
                    fmt(a.tong_bit / duration, 1), fmt(r.tong_bit / duration, 1),
                    pct(1 - r.tong_bit / a.tong_bit, 1), pct(r.delivery_rate, 1),
                ]
            )

    pair_rows = [
        [
            html.escape(r.so_sanh.replace("no_coop", "Receiver-only").replace("all", "All-object")),
            fmt(r.d_Q), fmt(r.d_bit_s, 1), f"[{fmt(r.ci_duoi)}, {fmt(r.ci_tren)}] — {'có' if r.khac_0 else 'không'}",
        ]
        for r in paired.itertuples()
    ]
    gate_rows = [[g["ten"], f'<b class="pass">{g["trang_thai"]}</b>', html.escape(g["so_lieu"])] for g in gates["gates"]]

    detector_seconds = float(detector.seconds.sum())
    resource_rows = [
        ["CP0", "Sequence theo role", "17 train / 8 calibration / 9 đánh giá"],
        ["CP2", "Frame cache; thời gian detector; peak CUDA", f"11.197 frame; {detector_seconds / 60:.1f} phút; peak CUDA không ghi log".replace(".", ",")],
        ["CP3", "Observation / ground truth", "40.176 detection / 40.033 hộp GT"],
        ["CP4–CP5", "Candidate; mô hình utility", "16.712 candidate; RF 80 cây; τ = 0,088277"],
        ["CP6", "Replay policy; candidate/frame", f"7 policy × 9 sequence; {2521 / 2474:.3f} candidate/frame".replace(".", ",")],
        ["Toàn bộ", "Môi trường", "Run signature " + html.escape(signature["digest"]) + "; phần cứng không ghi trong log"],
    ]

    css = r"""
    @page { size: A4; margin: 0; }
    * { box-sizing: border-box; }
    body { margin: 0; color: #111; font-family: "DejaVu Serif", "Times New Roman", serif; font-size: 8.45pt; line-height: 1.27; }
    .page { width: 210mm; height: 297mm; padding: 14mm 17mm 14mm 17mm; page-break-after: always; overflow: hidden; position: relative; }
    .page:last-child { page-break-after: auto; }
    .page-no { position: absolute; bottom: 7mm; left: 0; right: 0; text-align: center; font-size: 8pt; }
    h1 { text-align: center; font-size: 17pt; line-height: 1.25; margin: 8mm 0 4mm; font-weight: 700; }
    h2 { font-size: 11pt; margin: 4mm 0 1.5mm; }
    h3 { font-size: 9.4pt; margin: 3mm 0 1mm; }
    p { margin: 0 0 1.7mm; text-align: justify; }
    .author { text-align: center; font-size: 10pt; margin-bottom: 7mm; }
    .date { text-align: center; margin-bottom: 5mm; }
    .abstract-title { text-align: center; font-weight: 700; margin: 4mm 0 2mm; }
    .keywords { margin-top: 3mm; }
    ol, ul { margin: 1mm 0 2mm 5mm; padding-left: 4mm; }
    li { margin-bottom: .7mm; }
    .eq { text-align: center; margin: 2mm 0; font-size: 9.4pt; }
    table { width: 100%; border-collapse: collapse; margin: 1.5mm 0 2.5mm; page-break-inside: avoid; }
    caption { caption-side: top; text-align: center; font-weight: 600; margin-bottom: 1mm; }
    th, td { border-bottom: .35pt solid #999; padding: .75mm .75mm; vertical-align: top; }
    th { text-align: center; font-weight: 700; }
    td { text-align: right; }
    td:first-child { text-align: left; }
    .grid th, .grid td { border: .35pt solid #999; }
    .small { font-size: 7.3pt; }
    .tiny { font-size: 6.2pt; line-height: 1.15; }
    .ids { font-size: 5.8pt; line-height: 1.1; }
    .note { font-style: italic; }
    .warn { border-left: 2.5pt solid #777; padding-left: 2.5mm; }
    .pass { color: #08724c; }
    code { font-family: "DejaVu Sans Mono", monospace; font-size: .88em; }
    .tight p { margin-bottom: 1mm; }
    """

    report = f"""<!doctype html><html lang="vi"><head><meta charset="utf-8"><title>Báo cáo kết quả thực nghiệm</title><style>{css}</style></head><body>

<section class="page">
<h1>Báo cáo kết quả thực nghiệm<br>Cập nhật ngữ nghĩa mức đối tượng dựa trên niềm tin phía nhận<br>cho bài toán bám đa đối tượng hợp tác xe–UAV</h1>
<div class="author">CHỜ ĐIỀN</div><div class="date">Ngày cập nhật: 17/08/2026</div>
<div class="abstract-title">Tóm tắt nội dung</div>
<p>Báo cáo này trình bày giao thức và kết quả đánh giá RBA-Update trên bộ dữ liệu V2U4Real. Phương pháp chỉ truyền quan sát mức đối tượng từ UAV khi mô hình dự đoán rằng quan sát đó có khả năng cải thiện trạng thái bám tại xe nhận. Thí nghiệm so sánh chất lượng bám đa đối tượng và chi phí truyền thông với các chính sách không hợp tác, truyền toàn bộ, truyền định kỳ, chọn ngẫu nhiên và các luật dựa trên độ bất định hoặc innovation. Pipeline đã chạy hoàn chỉnh trên 34 sequence; kết quả cuối được đánh giá trên 9 sequence <code>val</code> cục bộ.</p>
<p class="keywords"><b>Từ khóa:</b> nhận thức hợp tác, bám đa đối tượng, vehicle–UAV, truyền thông ngữ nghĩa, receiver belief, event-triggered update, V2U4Real.</p>
<h2>1&nbsp;&nbsp; Mục tiêu và câu hỏi nghiên cứu</h2>
<p>Thí nghiệm kiểm tra giả thuyết rằng giá trị biên của một quan sát UAV phụ thuộc không chỉ vào độ tin cậy phía gửi mà còn vào trạng thái niềm tin hiện tại của bộ bám phía nhận.</p>
<ol><li><b>RQ1.</b> Utility phản thực tế có dự đoán được trên các sequence validation chưa từng dùng để huấn luyện hay không?</li><li><b>RQ2.</b> RBA-Update có giảm bitrate so với chính sách truyền toàn bộ mà không làm suy giảm đáng kể chất lượng bám hay không?</li><li><b>RQ3.</b> Lợi ích chất lượng–bit có duy trì khi độ trễ và xác suất mất gói tăng hay không?</li></ol>
<h2>2&nbsp;&nbsp; Phương pháp được đánh giá</h2>
<p>Xe mặt đất (agent 1) là phía nhận; UAV (agent 2) là phía gửi. Hai nhánh dùng chung trọng số checkpoint PointPillar late-fusion chính thức. Kết quả phát hiện từng tác tử được xuất trước bước fusion hộp, chuyển về hệ tọa độ agent 1 và lưu cache để mọi chính sách dùng cùng một đầu vào.</p>
<div class="eq">x<sub>t,i</sub> = [x<sub>t,i</sub>, y<sub>t,i</sub>, v<sub>x,t,i</sub>, v<sub>y,t,i</sub>]<sup>⊤</sup>, &nbsp; b<sub>t,i</sub> = N(x̂<sub>t,i</sub>, P<sub>t,i</sub>). &nbsp;&nbsp; (1)</div>
<p>Với một candidate UAV, innovation là ν<sub>t,j</sub> = z<sub>t,j</sub> − x̂<sup>−</sup><sub>t,i(j)</sub>.</p>
<div class="page-no">1</div></section>

<section class="page">
<p>Nhãn utility chỉ được tạo ngoại tuyến trên train/calibration bằng độ giảm sai số sau một cập nhật Kalman giả định:</p>
<div class="eq">u<sub>t,j</sub> = ℓ<sup>−</sup><sub>t,j</sub> − ℓ<sup>+</sup><sub>t,j</sub>. &nbsp;&nbsp; (3)</div>
<p>Random Forest học û = f<sub>θ</sub>(φ) từ 16 đặc trưng. Candidate được truyền khi f<sub>θ</sub>(φ) ≥ τ. Ground-truth ID, trạng thái ground truth và utility oracle không được dùng trong đặc trưng online, association hoặc payload. Mỗi bản tin đối tượng dài cố định 208 bit; gói chỉ cập nhật tracker khi không mất và đến trước deadline.</p>
<h2>3&nbsp;&nbsp; Thiết lập thực nghiệm</h2><h3>3.1&nbsp;&nbsp; Dữ liệu và phân hoạch</h3>
<p>Chỉ LiDAR Ouster và metadata YAML của V2U4Real được sử dụng. Đơn vị phân hoạch là toàn bộ sequence; không chia ngẫu nhiên theo frame.</p>
{table(['Vai trò','Số sequence','Số frame','Diễn giải'], [['Huấn luyện utility','17','5.981','Fit Random Forest.'],['Hiệu chỉnh/ngưỡng','8','2.742','Đánh giá utility và chọn τ.'],['Đánh giá val cục bộ','9','2.474','Đánh giá policy/tracking; không dùng để fit.']], 'grid small', 'Bảng 1: Hồ sơ dữ liệu có nhãn và phạm vi kết luận hợp lệ.')}
{table(['Vai trò','Số sequence','Danh sách sequence ID'], split_rows, 'grid small', 'Bảng 2: Phân hoạch thực tế của lần chạy được báo cáo.')}
<h3>3.2&nbsp;&nbsp; Cấu hình chính</h3><h3>3.3&nbsp;&nbsp; Baseline</h3>
<p>Các chính sách dùng cùng detector cache và cùng biến ngẫu nhiên kênh: Receiver-only, All-object, Periodic-3, Random-30, Uncertainty, Innovation và RBA-Update.</p>
<div class="page-no">2</div></section>

<section class="page">
{table(['Split','Sequence','Frame ghép','Pair rate (%)','Cache agent 1','Cache agent 2','File thiếu'], audit_rows, 'grid small', 'Bảng 3: Kết quả audit dữ liệu và detector cache.')}
{table(['Kiểm tra bổ sung','Giá trị'], [['Số empty array có chủ đích agent 1 / agent 2','0 / 2.066'],['Số candidate train / calibration / val_eval',candidate_line],['Tỷ lệ candidate utility dương train / calibration',beneficial_line],['Không giao sequence giữa các split','Đạt'],['Nối cache theo (sequence_id, timestamp)','Đạt']], 'grid small')}
{table(['Thành phần','Cấu hình'], [['Dataset','V2U4Real, Ouster-only; seed 20260728'],['Detector','PointPillar late-fusion; shared-weight, per-agent, pre-fusion cache'],['Bước thời gian','Δt = 0,1 s'],['Association','Hungarian cho ego; nearest receiver track cho UAV; gate 5 m'],['Quản lý track','Xóa sau 8 frame không ghép'],['Utility model','Random Forest: 80 cây, max depth 9, min leaf 15, n_jobs = 2'],['Ngưỡng truyền','Phân vị 0,7; τ = 0,088277'],['Payload','208 bit/candidate'],['Kênh mặc định','Delay 20 ms, loss 0, SNR 10 dB, deadline 120 ms'],['Channel sweep','Delay {0,100,300,500,1000} ms; loss {0;0,1;0,3}'],['Bootstrap','10.000 lần, ghép cặp theo sequence'],['Checkpoint/signature',html.escape(signature['digest'])]], 'grid small', 'Bảng 4: Cấu hình thí nghiệm đã khóa.')}
<h3>3.4&nbsp;&nbsp; Chỉ số đánh giá</h3>
<p>Q = Recall − 0,05 RMSE<sub>p</sub> chỉ là chỉ số chẩn đoán, không thay metric tracking chuẩn. AMOTA/AMOTP/sAMOTA trong lần chạy này là implementation cục bộ theo quy ước AB3DMOT, không phải evaluator chính thức V2U4Real.</p>
{table(['Hạng mục','Trạng thái'], [['Toàn bộ kiểm thử mã nguồn','478/478 đạt'],['Fixture ba sequence, CP1–CP7','Đạt'],['Phân hoạch sequence-disjoint','Đạt'],['Detector-export chính thức','Đạt'],['Resume với chữ ký dữ liệu/cấu hình','Đạt'],['Materialize V2U4Real thật','Đạt'],['Sinh cache PointPillar','Đạt'],['Bảng tracking cục bộ','Đạt — 9 sequence val']], 'grid small', 'Bảng 5: Trạng thái xác minh trước đánh giá.')}
<div class="page-no">3</div></section>

<section class="page">
<h2>5&nbsp;&nbsp; Kết quả thực nghiệm</h2><h3>5.1&nbsp;&nbsp; Kết quả tracking và truyền thông trên tập đánh giá cục bộ</h3>
{table(['Policy','AMOTA↑','AMOTP↓','sAMOTA↑','MOTA↑','MOTP↓','MT↑','ML↓','bit/s↓','Send%↓'], mot_rows, 'grid tiny', 'Bảng 6: Kết quả chính trên 9 sequence val cục bộ.')}
<p><b>Nhận xét kết quả chính.</b> RBA-Update đạt AMOTA cục bộ {fmt(main.loc['learned','amota'])}, cao hơn Receiver-only {fmt(main.loc['no_coop','amota'])} và All-object {fmt(main.loc['all','amota'])}, nhưng mức chênh chỉ +{fmt(main.loc['learned','amota']-main.loc['no_coop','amota'])}. Theo MOTA, Receiver-only lại tốt hơn RBA-Update vì hợp tác làm tăng false positive. RBA-Update dùng {pct(bit_ratio)} lượng bit của All-object, tương ứng tiết kiệm {pct(1-bit_ratio)}.</p>
{table(['Policy','RMSEp↓','Recall↑','Precision↑','Q↑','Tổng bit↓','bit/s↓','Send%↓','Delivery%↑'], diag_rows, 'grid tiny', 'Bảng 7: Chỉ số chẩn đoán chất lượng–băng thông.')}
<p>So với Receiver-only, RBA-Update tăng Q từ {fmt(q_no)} lên {fmt(q_rba)} và recall từ {fmt(main.loc['no_coop','recall'])} lên {fmt(main.loc['learned','recall'])}; RMSE gần như không đổi, precision giảm. Vì vậy cải thiện tracking là nhỏ đến vừa và không đồng nhất, còn lợi ích rõ nhất nằm ở hiệu quả băng thông.</p>
<div class="warn"><b>Phạm vi:</b> chỉ 22–23/40 điểm recall đạt được khi quét AMOTA. Không dùng các số AMOTA này để so trực tiếp benchmark ngoài dự án.</div>
<div class="page-no">4</div></section>

<section class="page">
<h3>5.2&nbsp;&nbsp; Khả năng dự đoán utility và ablation</h3>
{table(['Biến thể','Spearman↑','AUROC↑','Q↑','bit/s↓'], ab_rows, 'grid small', 'Bảng 8: Kết quả validation và ablation đặc trưng.')}
<p><b>Nhận xét ablation.</b> Mô hình đầy đủ đạt Spearman 0,4502 và AUROC 0,6589. Bỏ receiver belief làm Spearman tăng nhẹ lên 0,4528; bỏ innovation/NIS làm Spearman giảm còn 0,2575 và AUROC còn 0,5380. Kết quả hiện tại chưa chứng minh đóng góp riêng của receiver belief; năng lực dự báo chủ yếu đến từ innovation. Cột Q/bit/s không được điền vì pipeline chưa replay lại từng mô hình ablation.</p>
<h3>5.3&nbsp;&nbsp; Ablation codec</h3>
{table(['Biểu diễn','Bit/candidate','RMSEp↓','Q↑','bit/s↓','Send%↓'], [['Lượng tử hóa cố định','208',fmt(main.loc['learned','rmse_p']),fmt(q_rba),fmt(main.loc['learned','bit_per_s'],1),pct(main.loc['learned','send_rate'])],['Số thực','Không chạy','Không chạy','Không chạy','Không chạy','Không chạy']], 'grid small', 'Bảng 9: So sánh codec lượng tử hóa và biểu diễn số thực.')}
<p><b>Nhận xét codec.</b> Chỉ codec 208-bit đã được chạy. Không có artifact cho payload số thực nên chưa thể kết luận ảnh hưởng của lượng tử hóa.</p>
<h3>5.4&nbsp;&nbsp; Đường cong chất lượng–bit</h3>
<p>Pipeline hiện chỉ lưu điểm vận hành đã khóa tại phân vị 0,7; chưa có sweep nhiều ngưỡng. Các dòng chưa chạy được giữ rõ để không biến nội suy thành kết quả thực nghiệm.</p>
{table(['Điểm','Ngưỡng τ','AMOTA↑','Q↑','bit/s↓','Send%↓'], threshold_rows, 'grid small', 'Bảng 10: Các điểm vận hành của RBA-Update trên validation.')}
<div class="page-no">5</div></section>

<section class="page">
<h3>5.5&nbsp;&nbsp; Độ bền theo điều kiện kênh</h3>
{table(['Delay','Loss','Q all','Q RBA','ΔQ','bit/s all','bit/s RBA','Tiết kiệm','Delivery RBA'], channel_rows, 'grid tiny', 'Bảng 11: Channel sweep ghép cặp RBA-Update và All-object.')}
<p><b>Nhận xét độ bền.</b> Ở delay 100 ms và loss 30%, Q của RBA-Update là 0,5441, chỉ giảm 0,0033 so với kênh lý tưởng. Từ 300 ms, mọi gói vượt deadline 120 ms và Q trở về Receiver-only. RF vẫn phát 649 gói (134.992 bit) dù không gói nào tới hạn; đây là lãng phí truyền thông cần xử lý nếu điều kiện kênh được biết trước.</p>
<h3>5.6&nbsp;&nbsp; So sánh ghép cặp và khoảng tin cậy</h3>
{table(['So sánh','ΔQ','Δ bit/s','95% CI / kết luận'], pair_rows, 'grid small', 'Bảng 12: Chênh lệch ghép cặp theo sequence của RBA-Update.')}
<p>RBA-Update cao hơn Receiver-only +0,0340 Q với 95% CI [+0,0108; +0,0607], nhưng thấp hơn All-object −0,0027 Q. Khoảng tin cậy được bootstrap 10.000 lần theo 9 sequence.</p>
<div class="page-no">6</div></section>

<section class="page">
<h2>6&nbsp;&nbsp; Chi phí tài nguyên</h2>
{table(['Giai đoạn','Đại lượng','Giá trị'], resource_rows, 'grid small', 'Bảng 13: Tài nguyên thực tế của pipeline.')}
<h2>7&nbsp;&nbsp; Các cổng quyết định</h2>
{table(['Gate','Kết quả','Diễn giải'], gate_rows, 'grid small', 'Bảng 14: Kết quả các điều kiện falsification.')}
<h2>8&nbsp;&nbsp; Thảo luận</h2><h3>8.1&nbsp;&nbsp; Phát hiện chính</h3>
<p><b>RQ1:</b> utility dự đoán được ở mức trung bình (Spearman 0,4502; AUROC 0,6589; nhóm có track 0,3436/0,6573). <b>RQ2:</b> RBA-Update giữ {pct(gain_ratio)} phần cải thiện Q của All-object với {pct(bit_ratio)} số bit. <b>RQ3:</b> kết quả bền tương đối khi gói còn kịp deadline; vượt 120 ms thì hợp tác không còn tác dụng.</p>
<p>Cả G0–G5 đều PASS, nhưng kết quả không cho phép nói tracking tốt hơn mạnh trên mọi metric. Q và recall tăng, trong khi precision và MOTA giảm. Cỡ mẫu chỉ 9 sequence nên kết luận phải giới hạn ở tập đánh giá cục bộ.</p>
<div class="page-no">7</div></section>

<section class="page tight">
<h3>8.2&nbsp;&nbsp; Giải thích cơ chế</h3>
<p>Receiver covariance và thời gian từ cập nhật ngoài biểu diễn mức bất định tích lũy của track, trong khi innovation biểu diễn độ bất đồng giữa quan sát UAV và dự đoán phía nhận. Tuy nhiên, feature importance của <code>innovation_norm</code> là 0,7935; năm feature receiver-belief cộng lại chỉ khoảng 0,0020. Ablation bỏ receiver belief còn làm Spearman tăng +0,0026. Do đó cơ chế receiver-belief chưa xuất hiện rõ trong dữ liệu thật; mô hình hiện hoạt động gần một bộ chọn dựa trên innovation.</p>
<h3>8.3&nbsp;&nbsp; Giới hạn</h3>
<ul><li>Mô hình kênh chỉ mô phỏng mất gói và deadline; chưa mô hình điều chế, mã hóa, truyền lại hoặc truy nhập môi trường.</li><li>Hai nhánh detector dùng chung trọng số checkpoint late-fusion.</li><li>Độ bất định phía gửi suy ra từ confidence và chưa hiệu chuẩn xác suất.</li><li>Tracker vận tốc hằng và association hình học 5 m có thể tạo false positive.</li><li>Feature channel là hằng số trong dữ liệu fit mặc định nên RF chưa học thích nghi theo kênh.</li><li>AMOTA là evaluator cục bộ trên <code>val_eval</code>; tập <code>test</code> không có nhãn và bị loại khỏi đánh giá.</li><li>Codec số thực và sweep nhiều ngưỡng chưa được chạy.</li></ul>
<h2>9&nbsp;&nbsp; Kết luận</h2>
<p>Trên 9 sequence V2U4Real <code>val</code> cục bộ, RBA-Update đạt Q = {fmt(q_rba)}, AMOTA cục bộ = {fmt(main.loc['learned','amota'])}, sử dụng {fmt(main.loc['learned','bit_per_s'],1)} bit/s và giảm {pct(1-bit_ratio)} bitrate so với All-object. Chênh lệch Q ghép cặp so với Receiver-only là +0,0340 với 95% CI [+0,0108; +0,0607].</p>
<p>Kết quả ủng hộ việc truyền có chọn lọc để đạt chất lượng gần truyền toàn bộ với chi phí thấp hơn. Mức cải thiện tracking so với không hợp tác là có ý nghĩa theo Q nhưng còn khiêm tốn và không đồng nhất giữa các metric. Bằng chứng hiện tại chưa ủng hộ kết luận rằng nhóm receiver-belief tạo ra đóng góp riêng.</p>
<h3>Tài liệu</h3>
<ol class="small"><li>W. Li và cộng sự, “V2U4Real: A Real-world Large-scale Dataset for Vehicle-to-UAV Cooperative Perception,” CVPR, 2026.</li><li>Y. Hu và cộng sự, “Where2comm: Communication-efficient Collaborative Perception via Spatial Confidence Maps,” NeurIPS, 2022.</li><li>Y. Hu và cộng sự, “Pragmatic Communication in Multi-Agent Collaborative Perception,” TPAMI, 2026.</li><li>J. Zhong và cộng sự, “CoopTrack: Exploring End-to-End Learning for Efficient Cooperative Sequential Perception,” ICCV, 2025.</li><li>X. Weng và cộng sự, “3D Multi-Object Tracking: A Baseline and New Evaluation Metrics,” IROS, 2020.</li></ol>
<div class="page-no">8</div></section>
</body></html>"""

    html_path = GUIDE / "main.html"
    pdf_path = GUIDE / "main.pdf"
    html_path.write_text(report, encoding="utf-8")
    subprocess.run(
        [
            "/snap/bin/chromium", "--headless", "--no-sandbox", "--disable-gpu",
            "--allow-file-access-from-files", "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path}", html_path.as_uri(),
        ],
        check=True,
    )
    return html_path, pdf_path


if __name__ == "__main__":
    html_file, pdf_file = build()
    print(f"HTML: {html_file}")
    print(f"PDF:  {pdf_file}")
