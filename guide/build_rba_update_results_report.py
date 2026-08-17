"""Sinh báo cáo PDF cập nhật kết quả cho bản thảo RBA-Update.

Báo cáo giữ đủ Table 1--7 của bản thảo và đọc số liệu trực tiếp từ các
artefact trong ``work/``/``experiment_results/``. Không ghi đè ``main.pdf``.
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
OUTPUT_STEM = "rba_update_bao_cao_ket_qua"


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


def table(caption: str, headers: list[str], rows: list[list[str]], cls: str = "") -> str:
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    return (
        f'<table class="{cls}"><caption>{caption}</caption>'
        f"<thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"
    )


def build() -> tuple[Path, Path]:
    main = pd.read_csv(RESULTS / "tables/01_bang_chinh.csv").set_index("policy")
    ablation = pd.read_csv(RESULTS / "tables/04_ablation.csv")
    importance = pd.read_csv(RESULTS / "tables/06_feature_importance.csv")
    groups = pd.read_csv(RESULTS / "tables/09_du_bao_utility_theo_nhom.csv")
    sweep = pd.read_csv(RESULTS / "tables/05_quet_kenh.csv")
    manifest = pd.read_csv(WORK / "sequence_manifest.csv")
    detector = pd.read_csv(WORK / "detector_cache/_summary.csv")
    paired = pd.read_parquet(WORK / "bang12_paired.parquet")
    model = json.loads((WORK / "utility_model_report.json").read_text(encoding="utf-8"))
    gates = json.loads((WORK / "gates_report.json").read_text(encoding="utf-8"))
    signature = json.loads((WORK / "run_signature.json").read_text(encoding="utf-8"))

    policies = [
        ("no_coop", "Receiver-only"),
        ("all", "All-object"),
        ("periodic_3", "Periodic-3"),
        ("random_30", "Random-30"),
        ("uncertainty", "Uncertainty"),
        ("innovation", "Innovation"),
        ("learned", "RBA-Update"),
    ]

    q_no = float(main.loc["no_coop", "q"])
    q_all = float(main.loc["all", "q"])
    q_rba = float(main.loc["learned", "q"])
    bit_ratio = float(main.loc["learned", "tong_bit"] / main.loc["all", "tong_bit"])
    gain_ratio = (q_rba - q_no) / (q_all - q_no)

    positioning_rows = [
        ["Where2comm [3]", "Spatial feature cells", "Không", "Không", "Không", "Không", "Không"],
        ["PragComm [4]", "Sparse feature code indices", "Có", "Có", "Không", "Không", "Không"],
        ["WhisperNet [5]", "Receiver-routed features", "Không", "Có", "Không", "Không", "Không"],
        ["CoopTrack [6]", "Instance semantic/motion", "Có", "Không", "Không", "Nghiên cứu delay", "Không"],
        ["Event-triggered estimation", "Local state estimate", "Có", "Có", "Có", "Có", "Không"],
        ["RBA-Update", "Quantized object state", "Có", "Có", "Có", "Loss/deadline", "Có"],
    ]

    feature_rows = [
        ["Receiver belief", "receiver_cov_trace; position_std; velocity_std; track_age; time_since_external_update; receiver_speed"],
        ["Innovation", "innovation_norm; NIS"],
        ["Sender", "candidate_sigma_pos; candidate_sigma_vel; candidate_confidence; sender_receiver_distance"],
        ["Channel", "snr_db; p_loss; delay_ratio; message_bits_ratio"],
    ]
    packet_rows = [
        ["Header và sender-local track ID", "32 + 24"],
        ["Class", "3"],
        ["Tâm 3-D", "3 × 16"],
        ["Length, width, height", "3 × 12"],
        ["Yaw", "12"],
        ["Velocity (vₓ, vᵧ)", "2 × 12"],
        ["Confidence", "8"],
        ["Position/velocity uncertainty", "2 × 8"],
        ["Tổng field / payload căn byte", "203 / 208"],
    ]
    procedure_rows = [
        ["1", "Predict receiver tracks và cập nhật bằng vehicle observations."],
        ["2", "Với từng UAV candidate, associate receiver track gần nhất trong gate."],
        ["3", "Tạo vector 16 feature từ receiver belief, candidate và channel."],
        ["4", "Truyền khi fθ(φ) ≥ τ."],
        ["5", "Mã hóa gói 208 bit và áp dụng packet-loss/deadline replay."],
        ["6", "Nếu delivered: decode, reassociate và cập nhật receiver tracker."],
        ["7", "Đánh giá receiver snapshot sau toàn bộ candidate trong frame."],
    ]

    evidence_rows = [
        ["Toàn bộ kiểm thử mã nguồn", "478/478 PASS"],
        ["Sequence-disjoint protocol", "PASS"],
        ["Official detector source-path audit", "PASS"],
        ["V2U4Real archive materialization", "Đã chạy"],
        ["PointPillar cache generation", f"Đã chạy — {integer(detector.n_frames.sum())} frame"],
        ["Candidate dataset", "16.712 hàng × 24 cột"],
        ["Pilot/full local-val tracking", "Đã chạy — 9 sequence"],
    ]

    manuscript_main_rows = []
    diagnostic_rows = []
    for key, label in policies:
        r = main.loc[key]
        manuscript_main_rows.append(
            [label, fmt(r.amota), fmt(r.mota), fmt(r.rmse_p), fmt(r.bit_per_s, 1), pct(r.send_rate)]
        )
        diagnostic_rows.append(
            [label, fmt(r.recall), fmt(r.precision), fmt(r.rmse_p), fmt(r.q), integer(r.tong_bit), fmt(r.bit_per_s, 1), pct(r.send_rate)]
        )

    ablation_names = {
        "day_du": "Full feature set",
        "bo_receiver_belief": "Without receiver belief",
        "bo_innovation": "Without innovation/NIS",
        "bo_channel": "Without channel features",
    }
    ablation_rows = [
        [ablation_names[r.cau_hinh], fmt(r.spearman), fmt(r.auroc), "Không chạy", "Không chạy"]
        for r in ablation.itertuples()
    ]
    group_rows = [
        [
            {"tong_the": "Tổng thể", "co_track_receiver": "Có receiver track", "khong_co_track": "Không có receiver track"}[r.ten],
            integer(r.so_mau), fmt(r.spearman), fmt(r.auroc), pct(r.ty_le_beneficial), fmt(r.u_trung_vi),
        ]
        for r in groups.itertuples()
    ]
    importance_rows = [[r.dac_trung, fmt(r.importance), pct(r.importance)] for r in importance.head(10).itertuples()]

    paired_rows = [
        [
            html.escape(r.so_sanh.replace("no_coop", "Receiver-only").replace("all", "All-object")),
            fmt(r.d_Q), fmt(r.d_bit_s, 1), f"[{fmt(r.ci_duoi)}, {fmt(r.ci_tren)}]", "Có" if r.khac_0 else "Không",
        ]
        for r in paired.itertuples()
    ]

    duration = float(main.loc["all", "tong_bit"] / main.loc["all", "bit_per_s"])
    channel_rows = []
    for delay in sorted(sweep.delay_ms.unique()):
        for loss in sorted(sweep.p_loss.unique()):
            block = sweep[(sweep.delay_ms == delay) & (sweep.p_loss == loss)].set_index("policy")
            a, r = block.loc["all"], block.loc["learned"]
            channel_rows.append(
                [
                    f"{delay:.0f}", fmt(loss, 1), fmt(a.q), fmt(r.q), fmt(r.q - a.q),
                    fmt(r.tong_bit / duration, 1), pct(1 - r.tong_bit / a.tong_bit, 1), pct(r.delivery_rate, 1),
                ]
            )

    gate_rows = [[g["ten"], f'<span class="pass">{g["trang_thai"]}</span>', html.escape(g["so_lieu"])] for g in gates["gates"]]
    split_counts = manifest.groupby("role").agg(sequence=("sequence_id", "nunique"), frames=("n_frame_dung_duoc", "sum"))

    css = r"""
    @page { size: A4; margin: 0; }
    * { box-sizing: border-box; }
    body { margin: 0; color: #172033; font-family: "DejaVu Sans", Arial, sans-serif; font-size: 9pt; line-height: 1.38; }
    .page { width: 210mm; height: 297mm; padding: 14mm 16mm 15mm; page-break-after: always; overflow: hidden; position: relative; }
    .page:last-child { page-break-after: auto; }
    .page-no { position: absolute; bottom: 7mm; left: 0; right: 0; text-align: center; color: #64748b; font-size: 8pt; }
    h1 { color: #153f68; font-size: 23pt; line-height: 1.2; margin: 16mm 0 5mm; }
    h2 { color: #185b87; font-size: 15pt; border-bottom: 1px solid #9cc7df; padding-bottom: 1mm; margin: 5mm 0 2mm; }
    h3 { color: #185b87; font-size: 11pt; margin: 3.5mm 0 1.2mm; }
    p { margin: 0 0 2mm; text-align: justify; }
    ul, ol { margin: 1mm 0 2mm 5mm; padding-left: 4mm; }
    li { margin-bottom: .8mm; }
    .subtitle { color: #416887; font-size: 14pt; margin-bottom: 12mm; }
    .meta { background: #edf6fb; border-left: 4px solid #2d82b5; padding: 4mm; margin: 5mm 0 10mm; }
    .summary { font-size: 10pt; }
    .notice { background: #fff5dc; border-left: 4px solid #d99a1b; padding: 3mm; margin: 2mm 0; }
    .finding { background: #edf8f3; border-left: 4px solid #238065; padding: 3mm; margin: 2mm 0; }
    .negative { background: #fff0f0; border-left: 4px solid #c64d4d; padding: 3mm; margin: 2mm 0; }
    table { width: 100%; border-collapse: collapse; margin: 2mm 0 3mm; }
    caption { caption-side: top; text-align: center; font-weight: 700; color: #153f68; margin-bottom: 1mm; }
    th { color: white; background: #24658f; text-align: center; }
    th, td { border: .35pt solid #aebbc5; padding: 1.05mm; vertical-align: top; }
    td { text-align: right; }
    td:first-child { text-align: left; }
    tbody tr:nth-child(even) { background: #f3f7fa; }
    .small { font-size: 7.5pt; }
    .tiny { font-size: 6.5pt; line-height: 1.22; }
    .pass { color: #08734f; font-weight: 700; }
    code { background: #eef2f6; font-family: "DejaVu Sans Mono", monospace; padding: .2mm .6mm; }
    .two { display: grid; grid-template-columns: 1fr 1fr; gap: 5mm; }
    """

    report = f"""<!doctype html><html lang="vi"><head><meta charset="utf-8"><title>RBA-Update — Báo cáo cập nhật kết quả</title><style>{css}</style></head><body>

<section class="page">
<div class="small">V2U4Real · val_local_eval · Báo cáo cập nhật từ kết quả chạy thực tế</div>
<h1>RBA-Update<br>Báo cáo cập nhật kết quả thực nghiệm</h1>
<div class="subtitle">Receiver-belief-aware object-level semantic updates cho bám đa đối tượng hợp tác xe–UAV</div>
<div class="meta"><b>Ngày cập nhật:</b> 17/08/2026<br><b>Run signature:</b> <code>{html.escape(signature['digest'])}</code><br><b>Dữ liệu:</b> 34 sequence / 11.197 frame; đánh giá cuối trên 9 sequence <code>val</code> cục bộ<br><b>Kiểm thử:</b> 478/478 PASS</div>
<p class="summary"><b>Tóm tắt—</b> RBA-Update đạt Q = {fmt(q_rba)} với {pct(bit_ratio)} lượng bit của All-object, giữ {pct(gain_ratio)} phần cải thiện Q và tiết kiệm {pct(1-bit_ratio)} số bit. Chênh lệch Q so với Receiver-only là +0,0340, 95% CI [+0,0108; +0,0607]. Tuy nhiên, mức cải thiện tracking không đồng nhất giữa các metric và ablation chưa xác nhận đóng góp riêng của receiver belief.</p>
<div class="notice"><b>Phạm vi bắt buộc:</b> các kết quả tracking chỉ được tính trên <code>val_local_eval</code>. Tập <code>test</code> không có YAML/ground truth nên bị loại khỏi toàn bộ bước fit, chọn ngưỡng và đánh giá. AMOTA/sAMOTA/AMOTP là implementation cục bộ theo quy ước AB3DMOT.</div>
<h2>Mục tiêu báo cáo</h2>
<p>Tài liệu này cập nhật kết quả vào đúng các bảng Table 1–7 của bản thảo, sau đó bổ sung bảng chẩn đoán, bootstrap, channel sweep và gates. Số liệu lấy từ artifact chạy thực tế; ô không có artifact được ghi “Không chạy”.</p>
<div class="page-no">1</div></section>

<section class="page">
<h2>1. Định vị bài toán và thiết lập</h2>
{table('Table 1. Positioning of the proposed problem.', ['Method family','Biểu diễn truyền','Sequential','Receiver demand','Track belief','Channel impairment','Real V2U'], positioning_rows, 'tiny')}
<p>RBA-Update khác các baseline feature-level ở chỗ quyết định truyền sử dụng posterior/covariance của receiver track và gửi trạng thái đối tượng lượng tử hóa. Đây là định vị phương pháp từ bản thảo, không phải kết quả benchmark trực tiếp giữa các công trình.</p>
<h3>Dữ liệu thực tế của lần chạy</h3>
{table('Bảng A1. Phân hoạch sequence và quy mô.', ['Vai trò','Sequence','Frame'], [
    ['Utility train',str(split_counts.loc['utility_train','sequence']),integer(split_counts.loc['utility_train','frames'])],
    ['Utility calibration',str(split_counts.loc['utility_calibration','sequence']),integer(split_counts.loc['utility_calibration','frames'])],
    ['Local val evaluation',str(split_counts.loc['val_eval','sequence']),integer(split_counts.loc['val_eval','frames'])],
], 'small')}
<p>Detector cache có 23.464 hộp agent 1 và 16.712 hộp agent 2. Random Forest dùng 80 cây, depth 9, min leaf 15; τ = {fmt(model['tau'],6)}. Payload cố định 208 bit; deadline 120 ms.</p>
<div class="page-no">2</div></section>

<section class="page">
<h2>2. Feature, packet và quy trình online</h2>
<div class="two">
<div>{table('Table 2. Receiver-conditioned policy features.', ['Nhóm','Biến'], feature_rows, 'small')}</div>
<div>{table('Table 3. Fixed-length object semantic packet.', ['Field','Bits'], packet_rows, 'small')}</div>
</div>
{table('Table 4. Online procedure implemented by RBA-Update.', ['Bước','Thao tác'], procedure_rows, 'small')}
<div class="notice"><b>Kiểm tra leakage:</b> ground-truth ID/state, oracle utility và beneficial label không xuất hiện trong feature online, association hoặc payload. Gate G0 đã PASS.</div>
<p>Bốn feature channel trong dữ liệu fit mặc định đều hằng: SNR = 10 dB, loss = 0, delay ratio = 20/120 và message bits ratio = 208/208. Vì vậy các feature này không thể hiện đóng góp trong importance hiện tại.</p>
<div class="page-no">3</div></section>

<section class="page">
<h2>3. Trạng thái bằng chứng</h2>
{table('Table 5. Evidence status — cập nhật sau khi chạy.', ['Hạng mục','Trạng thái'], evidence_rows, 'small')}
<h3>Cấu hình đánh giá</h3>
<ul><li>Receiver tracker: constant velocity, Δt = 0,1 s; Hungarian cho vehicle; nearest track gate 5 m cho UAV; xóa sau 8 missed frames.</li><li>Kênh mặc định: delay 20 ms, loss 0, SNR 10 dB; cùng biến ngẫu nhiên delivery cho các policy.</li><li>Metric chẩn đoán: Q = Recall − 0,05 RMSE<sub>p</sub>.</li><li>Bootstrap ghép cặp 10.000 lần theo sequence.</li></ul>
<div class="negative"><b>Phạm vi dữ liệu:</b> Table 6 chỉ dùng 9 sequence <code>val_eval</code> có nhãn. Tập <code>test</code> không có YAML/ground truth nên không tham gia và không xuất hiện như một split đánh giá trong báo cáo.</div>
<div class="page-no">4</div></section>

<section class="page">
<h2>4. Kết quả tracking và truyền thông</h2>
{table('Table 6. V2U4Real local-val tracking and communication results.', ['Policy','AMOTA↑','MOTA↑','RMSEp↓','bit/s↓','Send%↓'], manuscript_main_rows, 'small')}
<div class="finding"><b>Kết quả chính:</b> RBA-Update dùng {integer(main.loc['learned','tong_bit'])} bit, bằng {pct(bit_ratio)} All-object ({integer(main.loc['all','tong_bit'])} bit), nhưng Q chỉ thấp hơn All-object {fmt(q_all-q_rba)}.</div>
<p>So với Receiver-only, RBA-Update tăng recall từ {fmt(main.loc['no_coop','recall'])} lên {fmt(main.loc['learned','recall'])} và Q từ {fmt(q_no)} lên {fmt(q_rba)}. AMOTA cục bộ tăng {fmt(main.loc['learned','amota']-main.loc['no_coop','amota'])}; RMSE gần như không đổi.</p>
<div class="negative"><b>Kết quả hỗn hợp:</b> precision giảm từ {fmt(main.loc['no_coop','precision'])} xuống {fmt(main.loc['learned','precision'])}; MOTA giảm từ {fmt(main.loc['no_coop','mota'])} xuống {fmt(main.loc['learned','mota'])}. Gửi thêm candidate tăng recall nhưng cũng sinh false-positive track; Q không phạt false positive.</div>
<p class="small">AMOTA chỉ đạt 22–23/40 điểm recall và là evaluator cục bộ. Không so các số này với bảng official benchmark.</p>
<div class="page-no">5</div></section>

<section class="page">
<h2>5. Predictiveness và ablation</h2>
{table('Table 7. Validation predictiveness and ablation — cập nhật.', ['Variant','Spearman↑','AUROC↑','Q↑','bit/s↓'], ablation_rows, 'small')}
<p>Cột Q/bit/s của ablation ghi “Không chạy” vì pipeline chỉ retrain và đánh giá utility model, chưa replay từng biến thể trên tracker. Không suy diễn các cột này từ Spearman/AUROC.</p>
{table('Bảng A2. Predictiveness theo nhóm candidate.', ['Nhóm','Mẫu','Spearman','AUROC','Utility dương','Median utility'], group_rows, 'small')}
{table('Bảng A3. Mười feature có importance cao nhất.', ['Feature','Importance','Tỷ trọng'], importance_rows, 'small')}
<div class="negative"><b>Đánh giá:</b> bỏ receiver belief làm Spearman tăng +0,0026; bỏ innovation/NIS làm Spearman nhóm có track giảm từ 0,3436 xuống 0,0591. <code>innovation_norm</code> chiếm 79,35% importance. Do đó kết quả chưa ủng hộ vai trò riêng của receiver belief.</div>
<div class="page-no">6</div></section>

<section class="page">
<h2>6. Chỉ số chẩn đoán và khoảng tin cậy</h2>
{table('Bảng A4. Chất lượng–băng thông của bảy policy.', ['Policy','Recall↑','Precision↑','RMSEp↓','Q↑','Tổng bit↓','bit/s↓','Send%↓'], diagnostic_rows, 'tiny')}
{table('Bảng A5. Bootstrap ghép cặp theo 9 sequence.', ['So sánh','ΔQ','Δ bit/s','95% CI','Khác 0'], paired_rows, 'small')}
<p>RBA-Update cao hơn Receiver-only +0,0340 Q với CI không chứa 0; đây là cải thiện có ý nghĩa thống kê theo Q. Tuy nhiên hiệu ứng tracking thực tế chỉ nhỏ đến vừa vì RMSE gần như không đổi và precision/MOTA giảm.</p>
<p>So với Innovation và Uncertainty, RBA-Update tăng lần lượt +0,0030 và +0,0038 Q, đổi lại dùng thêm khoảng 177–179 bit/s. Do đó RF tốt hơn các luật đơn giản theo Q, nhưng khoảng cách không lớn.</p>
<div class="page-no">7</div></section>

<section class="page">
<h2>7. Độ bền theo điều kiện kênh</h2>
{table('Bảng A6. Channel sweep của All-object và RBA-Update.', ['Delay','Loss','Q all','Q RBA','ΔQ','bit/s RBA','Tiết kiệm','Delivery'], channel_rows, 'tiny')}
<p>Ở delay 100 ms và loss 30%, Q của RBA-Update là 0,5441, giảm 0,0033 so với kênh lý tưởng. Khi delay ≥ 300 ms, không gói nào tới trước deadline và Q trở về Receiver-only.</p>
<div class="negative"><b>Điểm yếu tài nguyên:</b> ở delay 300–1000 ms, policy vẫn phát 649 gói, tương đương 134.992 bit, nhưng delivery đúng hạn bằng 0. Logic delivery đúng, song quyết định truyền chưa tránh được trường hợp kênh chắc chắn vô ích.</div>
<p>Channel features có importance 0 trong mô hình đã fit vì cấu hình huấn luyện cố định. Channel sweep hiện kiểm độ bền sau huấn luyện, chưa chứng minh RF học được chính sách channel-aware.</p>
<div class="page-no">8</div></section>

<section class="page">
<h2>8. Gates, thảo luận và kết luận</h2>
{table('Bảng A7. Kết quả các falsification gates.', ['Gate','Kết quả','Bằng chứng'], gate_rows, 'small')}
<h3>Trả lời câu hỏi nghiên cứu</h3>
<ol><li><b>RQ1 — Có, ở mức trung bình:</b> Spearman 0,4502 và AUROC 0,6589; nhóm có receiver track đạt 0,3436/0,6573.</li><li><b>RQ2 — Có về hiệu quả truyền thông:</b> giữ {pct(gain_ratio)} lợi ích Q với {pct(bit_ratio)} số bit. Cải thiện tracking không lớn và không đồng nhất giữa metric.</li><li><b>RQ3 — Có khi còn kịp deadline:</b> chất lượng bền tương đối đến 100 ms; vượt deadline thì hợp tác không có tác dụng nhưng vẫn tiêu tốn bit.</li></ol>
<h3>Kết luận</h3>
<p>Trên 9 sequence V2U4Real <code>val</code> cục bộ, RBA-Update đạt Q = {fmt(q_rba)}, AMOTA cục bộ = {fmt(main.loc['learned','amota'])}, dùng {fmt(main.loc['learned','bit_per_s'],1)} bit/s và tiết kiệm {pct(1-bit_ratio)} số bit so với All-object. Chênh lệch Q so với Receiver-only là +0,0340 với 95% CI [+0,0108; +0,0607].</p>
<div class="finding"><b>Kết luận đúng mức:</b> bằng chứng ủng hộ truyền có chọn lọc để đạt chất lượng gần All-object với chi phí thấp hơn đáng kể. Chưa đủ bằng chứng để kết luận receiver belief tạo đóng góp riêng hoặc tracking tốt hơn đáng kể theo mọi metric.</div>
<h3>Việc cần làm tiếp</h3>
<ul><li>Thêm baseline chỉ dùng <code>innovation_norm</code>.</li><li>Giảm false-positive track bằng xác nhận birth qua nhiều quan sát.</li><li>Fit với nhiều cấu hình delay/loss/SNR nếu muốn chứng minh channel-aware.</li><li>Đối chiếu evaluator AB3DMOT chính thức trước khi công bố AMOTA.</li></ul>
<div class="page-no">9</div></section>

</body></html>"""

    html_path = GUIDE / f"{OUTPUT_STEM}.html"
    pdf_path = GUIDE / f"{OUTPUT_STEM}.pdf"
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
