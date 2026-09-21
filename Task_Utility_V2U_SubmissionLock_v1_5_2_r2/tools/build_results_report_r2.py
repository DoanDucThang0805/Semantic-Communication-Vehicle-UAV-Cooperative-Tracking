#!/usr/bin/env python3
"""Build a self-contained Vietnamese results report from completed artifacts."""
from pathlib import Path
import hashlib
import html
import json
from datetime import datetime
from zoneinfo import ZoneInfo
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / 'work_real/SUBMISSION_LOCK_v1_5_2_r2'
EXT = ROOT / 'work_real/EXTERNAL_TEST_v152_r2_official_val'
GUIDE = ROOT / 'guide'
SOURCES = {}


def record(path):
    SOURCES[str(path.relative_to(ROOT.parent))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return path


def csv(relative, root=DEV):
    return pd.read_csv(record(root / relative))


def js(relative, root=DEV):
    return json.loads(record(root / relative).read_text())


def esc(value):
    return html.escape(str(value))


def num(value, digits=4):
    if pd.isna(value):
        return '—'
    return f'{float(value):.{digits}f}'.replace('.', ',')


def integer(value):
    return f'{int(value):,}'.replace(',', '.')


def pct(value):
    return num(float(value) * 100, 1) + '%'


def table(headers, rows, compact=False):
    return '<table' + (' class="compact"' if compact else '') + '><thead><tr>' + ''.join(
        f'<th>{esc(x)}</th>' for x in headers) + '</tr></thead><tbody>' + ''.join(
        '<tr>' + ''.join(f'<td>{esc(v)}</td>' for v in row) + '</tr>' for row in rows) + '</tbody></table>'


def paragraph(value, small=False):
    return f'<p class="{"small" if small else ""}">{value}</p>'


def box(value, warning=False):
    return f'<div class="{"note" if warning else "box"}">{value}</div>'


def ci_table(df, metric, caption='Baseline'):
    rows = []
    for _, row in df[df.metric == metric].iterrows():
        rows.append([row.baseline, int(row.n_sequences), num(row.mean_difference),
                     f'[{num(row.ci_low)}; {num(row.ci_high)}]', 'PASS' if row.ci_low > 0 else 'FAIL'])
    assert len(rows) == 4
    return table([caption, 'n seq.', 'Δ trung bình', 'CI 95%', 'Gate'], rows)


pages = []


def page(kicker, title, body, source=''):
    pages.append((kicker, title, body, source))


def main():
    record(ROOT.parent / 'Task_Utility_V2U_SubmissionLock_v1_5/guide/huong_dan_SubmissionLock_v1_5.pdf')
    record(Path(__file__).resolve())
    audit = js('T0_input_audit.json')
    sig = js('T0_run_signature.json')
    decision = js('T7_paper_lock/T7_lock_decision.json')
    complete = js('TEMPORAL_LOCK_COMPLETE.json')
    external = js('EXTERNAL_TEST_COMPLETE.json', EXT)
    assert complete['complete'] and external['complete']
    assert external['model_unchanged'] and external['n_sequences'] == 9
    labels = csv('T1_temporal_labels/T1_label_summary_by_split.csv')
    val = csv('T2_submission_predictor/T2_validation_metrics.csv').iloc[0]
    val_seq = csv('T2_submission_predictor/T2_validation_sequence_validity.csv')
    vprimary = csv('T4_validation_analysis/T4_primary_paired_CI.csv')
    vfront = csv('T4_validation_analysis/T4_frontier_paired_CI.csv')
    oracle = csv('T4_validation_analysis/T4_oracle_headroom_recovery.csv').iloc[0]
    vsummary = csv('T3_validation_replay/T3_summary_all_rates.csv')
    oof = js('T5_crossfit/T5_OOF_predictor_validity.json')
    folds = csv('T5_crossfit/T5_fold_model_reports.csv')
    oof_seq = csv('T5_crossfit/T5_OOF_sequence_predictor_validity.csv')
    fold_map = csv('T5_crossfit/T5_fold_manifest.csv')
    manifest = csv('T0_sequence_manifest.csv')
    primary = csv('T5_crossfit/T5_OOF_primary_paired_CI.csv')
    frontier = csv('T5_crossfit/T5_OOF_frontier_paired_CI.csv')
    tracking = csv('T5_crossfit/T5_OOF_tracking_metrics.csv')
    stress = csv('T6_channel_stress/T6_channel_robustness.csv')
    gates = csv('T7_paper_lock/T7_gate_summary.csv')
    eprimary = csv('external_primary_paired_CI.csv', EXT)
    efront = csv('external_frontier_paired_CI.csv', EXT)
    eseq = csv('external_predictor_by_sequence.csv', EXT)
    etracking = csv('external_summary_all_rates.csv', EXT)
    eseqtrack = csv('external_sequence_metrics_all_rates.csv', EXT)
    etable = js('test_table_audit.json', EXT)
    final_audit = js('T7_paper_lock/T7_final_shrinkage_audit.json')
    fold_betas = [js(f'T5_crossfit/fold_{fold}/shrinkage_audit.json')['local_weight'] for fold in range(5)]
    old_root = ROOT.parent / 'Task_Utility_V2U_SubmissionLock_v1_5/work_real/SUBMISSION_LOCK_v1_5'
    old_oof = js('T5_crossfit/T5_OOF_predictor_validity.json', old_root)
    t2audit = js('T2_submission_predictor/T2_shrinkage_audit.json')
    calibration = csv('T5_crossfit/T5_OOF_calibration.csv')
    valcal = csv('T2_submission_predictor/T2_validation_calibration.csv')
    branches = csv('T5_crossfit/T5_OOF_branch_metrics.csv')
    state = js('v152_r2_run_status.json', ROOT / 'work_real')
    estate = js('external_test_run_status.json', ROOT / 'work_real')
    bounds = []
    for name, path, root in [('Val', 'T4_validation_analysis/T4_frontier_support_by_sequence.csv', DEV),
                             ('OOF', 'T5_crossfit/T5_OOF_frontier_support_by_sequence.csv', DEV),
                             ('Test', 'external_frontier_support.csv', EXT)]:
        support = csv(path, root)
        excluded = sorted(support.loc[~support.included.astype(bool), 'sequence_id'].unique())
        bounds.append([name, ', '.join(excluded), 'Không có khoảng bitrate chung dương'])
    date = datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).strftime('%d/%m/%Y %H:%M')

    page('Báo cáo kết quả · ' + date + ' (UTC+7)', 'SubmissionLock v1.5.2-r2<br>Kết quả và mức độ đáp ứng protocol',
         paragraph('Đối chiếu Hướng dẫn Submission Lock v1.5, phiên bản ngày 06/09/2026. Báo cáo tổng hợp đầy đủ lượt development T0–T7 và lượt test bổ sung đã hoàn tất.') +
         box('<strong>Kết luận chính:</strong> r2 đạt <strong>cả ba điều kiện số học OOF</strong> tại Mục VII của hướng dẫn trên 25 sequence development. Tuy nhiên, code vẫn ghi <strong>METHOD_NOT_LOCKED</strong> vì giữ thêm gate predictor validation; trên 9 sequence test bổ sung, predictor và cả hai gate tracking đều không đạt.') +
         table(['Phạm vi đánh giá', 'Predictor', 'Primary AMOTA', 'Frontier AMOTA'], [
             ['10 sequence val cố định', 'FAIL: AUROC 0,6037', '0/4 baseline PASS', '4/4 PASS; 9 seq.'],
             ['OOF: 25 development', 'PASS: AUROC 0,6233', '4/4 PASS; 25 seq.', '4/4 PASS; 24 seq.'],
             ['9 sequence test bổ sung', 'FAIL: AUROC 0,5819', '0/4 PASS; 9 seq.', '0/4 PASS; 8 seq.']]) +
         paragraph('PASS ở đây chỉ nói về tiêu chí tương ứng. OOF tốt không có nghĩa mọi sequence đều tốt, model đã được xác nhận trên test, hoặc mọi yêu cầu khoa học đều được đáp ứng.') +
         '<h3>Những điểm phải đọc cùng kết quả</h3>' +
         paragraph('r2 được phát triển sau khi đã xem kết quả các phiên bản trước. Bộ tiền xử lý vận tốc kế thừa còn có thể dùng detection ở frame kế tiếp. Vì vậy không nâng kết quả số học thành tuyên bố xác nhận độc lập hoặc xử lý online hoàn toàn nhân quả.') +
         '<h3>Cách đọc báo cáo</h3>' +
         table(['Trang', 'Nội dung'], [['2–3', 'Dữ liệu, thiết lập, phương pháp và ý nghĩa các chỉ số'],
             ['4–5', 'T0–T4: audit, nhãn, predictor val, tracking val và oracle'],
             ['6–9', 'T5–T6: OOF, bitrate và stress kênh truyền'],
             ['10–12', 'T7: kết luận theo protocol; kết quả test bổ sung'],
             ['13–16', 'Chi tiết theo sequence, calibration, tracking và truy nguyên kết quả']]) +
         paragraph('Bảng số được dựng trực tiếp từ các artifact đã hoàn tất; dùng dấu phẩy cho số thập phân. Báo cáo không thay đổi code, dữ liệu hoặc kết quả thí nghiệm.', True),
         'PDF v1.5 Mục V–VII; T2/T4/T5/T7; EXTERNAL_TEST_COMPLETE.json.')

    page('Thiết lập thí nghiệm', 'Dữ liệu nào để học,<br>dữ liệu nào để đánh giá?',
         table(['Nguồn vật lý', 'Vai trò', 'Sequence', 'Frame'], [
             ['data/V2U4Real/train', 'Development: 15 train + 10 val', '25', '8.723'],
             ['data/V2U4Real/val', 'Test bổ sung, previously_seen', '9', '2.474'],
             ['data/V2U4Real/test', 'Không dùng: thiếu nhãn cần thiết', '—', '—']]) +
         paragraph('25 sequence development có 33.148 quan sát detector và 131.938 trạng thái ground truth trong bảng canonical. Đây là số dòng trước khi lọc theo lớp và vùng đánh giá. Test bổ sung có ' + integer(etable['n_observations']) + ' quan sát detector và ' + integer(etable['n_ground_truth']) + ' trạng thái ground truth.') +
         table(['Bước', 'Tập huấn luyện model', 'Tập được chấm'], [
             ['T2–T4', '15 sequence role train', '10 sequence role val cố định'],
             ['T5: mỗi fold', '20 sequence development', '5 sequence còn lại; tổng 5 fold'],
             ['T6', 'Giữ model T2 học trên 15 sequence', '10 sequence val, đổi điều kiện kênh'],
             ['T7', 'Fit model cuối trên toàn bộ 25 sequence', 'Đóng gói sau OOF'],
             ['Test bổ sung', 'Nạp model T7, không fit lại', '9 official-val sequence ngoài development']]) +
         box('Chia theo <strong>nguyên sequence</strong>. Trong T5, role train/val ban đầu được gom thành 25 sequence development: một sequence được dùng học ở các fold khác, nhưng model dùng chấm chính sequence đó phải loại nó khỏi tập train.') +
         '<h3>Thiết lập cố định theo hướng dẫn</h3>' +
         paragraph('Detector PointPillar checkpoint epoch 40, xuất riêng từng agent trước fusion; tọa độ agent1_ego. Dùng cache R4 đã có cho development. Cache mới của test dùng trực tiếp exporter v1.3, không huấn luyện lại detector.') +
         paragraph('Gói 208 bit; receiver cập nhật batch Hungarian; H=5, γ=0,9; λFN=λFP=λloc=1, λID=0. Frame 0,1 giây; primary 140 bit/s; grid: 80, 100, 120, 140, 160, 200, 250, 300, 400, 600, 900, 1300, 1800, 2200 bit/s.') +
         paragraph('Bốn baseline bắt buộc: uncertainty, innovation, KLD, ECD. GT đánh giá: car/truck trong vùng x∈[−15;100], y∈[−80;80] m; ghép box IoU tối thiểu 0,25. Bootstrap ghép cặp theo sequence 2.000 lần, CI 95%.', True),
         'T0_sequence_manifest; config r2; audit đầu vào R4 và test; PDF Mục I, V–VI.')

    page('Phương pháp và cách đọc số liệu', 'Model làm gì?<br>Một chỉ số PASS nghĩa là gì?',
         paragraph('Model ước lượng utility của từng cập nhật UAV: gửi có giúp giảm lỗi tracking trong cửa sổ 5 frame hay không, và mức giảm bao nhiêu. Ground truth dùng để tạo nhãn offline và chấm kết quả; không đưa trực tiếp vào vector đầu vào predictor.') +
         '<div class="equation">u(t,j) = Σ<sub>h=0…4</sub> 0,9<sup>h</sup>[ℒ<sub>t+h</sub>(không gửi j) − ℒ<sub>t+h</sub>(gửi j)]</div>' +
         paragraph('r2 có hai nhánh cùng học trên tập train hiện tại. Nhánh A dùng 23 đặc trưng và ước lượng độ lớn theo log; nhánh B dùng 34 đặc trưng, thêm quan hệ box và dùng trung bình utility gốc tại lá. Cả hai tách xác suất âm/0/dương.') +
         '<div class="equation">û<sub>k</sub> = p<sub>k,+</sub>m<sub>k,+</sub> − p<sub>k,−</sub>m<sub>k,−</sub>; &nbsp; L = (û<sub>A</sub> + û<sub>B</sub>)/2<br>G = p̄<sub>+</sub>μ<sub>+</sub> − p̄<sub>−</sub>μ<sub>−</sub>; &nbsp; û<sub>r2</sub> = G + β(L−G)</div>' +
         paragraph('μ là độ lớn lợi/hại trung bình từ train. β∈[0;1] được học bằng 3 fold nội bộ của train, tối thiểu hóa sai số utility bình phương có trọng số cộng phạt hướng β về 1; không học bằng AMOTA hoặc test. Model cuối có β=1. Scheduler chỉ chọn điểm utility dương cao nhất trong ngân sách 208 bit/gói.') +
         table(['Chỉ số', 'Ý nghĩa và cách đọc'], [
             ['Spearman ↑', 'Mức tương đồng thứ hạng giữa utility thật và dự đoán. Gate ≥0,20.'],
             ['AUROC utility ↑', 'Dùng điểm utility để phân biệt nhãn u>0 với u≤0. Gate ≥0,62; khác AUROC của xác suất phân loại.'],
             ['MAE / RMSE ↓', 'Sai số utility; RMSE nhạy hơn với sai số lớn. Không có ngưỡng khóa riêng trong PDF.'],
             ['AMOTA / MOTA ↑', 'Chất lượng tracking theo evaluator đã khóa. AMOTA tổng hợp trên các mức recall; MOTA phản ánh FN, FP và ID switch.'],
             ['ΔAMOTA, CI 95%', 'Temporal-TU trừ baseline theo từng sequence; gate cần cận dưới CI >0 với cả bốn baseline.'],
             ['Frontier', 'Diện tích chuẩn hóa dưới đường chất lượng theo bitrate thực, trên miền chung của hai policy từng sequence.'],
             ['Bitrate thực', 'Số gói gửi ×208 / thời lượng; có thể thấp hơn target vì chỉ gửi điểm dương.']]) +
         paragraph('AMOTA/MOTA được nhân 100 trong evaluator; Δ là chênh lệch điểm trên cùng thang đó, không phải phần trăm cải thiện tương đối. Metric gộp toàn tập không đồng nhất trung bình metric từng sequence dùng bootstrap.', True),
         'Triển khai r2; tracking_evaluation; primary_bootstrap và achieved_frontier_auc_pairs.')

    page('T0–T2 · Audit, nhãn, validation predictor', 'Val có tín hiệu,<br>nhưng predictor chưa qua ngưỡng',
         paragraph('T0 báo PASS: đủ 25 sequence, đúng 15/10, gói 208 bit, H=5, γ=0,9; bỏ ba tọa độ tuyệt đối khỏi predictor. T1 tạo đủ 14.194 mẫu utility:') +
         table(['Role', 'Mẫu', 'Utility TB', 'Dương', 'Âm', 'Bằng 0'], [[r['split'], integer(r.n_candidates), num(r.mean_utility), pct(r.beneficial_fraction), pct(r.harmful_fraction), pct(r.zero_fraction)] for _,r in labels.iterrows()]) +
         table(['T2 trên 10 val', 'Kết quả', 'Tiêu chí'], [['Spearman',num(val.spearman),'≥0,20: PASS'],['AUROC utility',num(val.auroc_beneficial),'≥0,62: FAIL'],['MAE / RMSE',num(val.mae)+' / '+num(val.rmse),'Sai số, không có gate riêng'],['AUROC classifier / Brier',num(val.classifier_auroc)+' / '+num(val.brier_beneficial),'Chẩn đoán xác suất, không thay AUROC utility']]) +
         '<h3>Không che các sequence yếu</h3>' +
         table(['Sequence', 'Mẫu', 'Spearman', 'AUROC utility'], [[r.sequence_id,integer(r.n_candidates),num(r.spearman),num(r.auroc_beneficial)] for _,r in val_seq.iterrows()], True) +
         box('Hai sequence yếu rõ là 2025-07-17-17-07_6 và 2025-07-18-12-10_3. Kết quả tổng T2 <strong>FAIL AUROC</strong>; không gọi validation predictor đã tốt toàn diện. Theo PDF Mục VI-A, giữ nguyên cấu hình và quyết định khóa dựa T5 OOF.') +
         paragraph('Audit PASS là kết quả các kiểm tra đã triển khai, không phải chứng minh tuyệt đối không có leakage: đặc trưng vận tốc kế thừa còn có thể dùng frame kế tiếp. Model điền thiếu theo median train; không dùng StandardScaler cho X.', True),
         'T0_input_audit; T1_label_summary_by_split; T2_validation_metrics/sequence_validity.')

    page('T3–T4 · Tracking validation và oracle', 'Primary chưa chắc chắn;<br>frontier validation đạt 4/4',
         paragraph('Model T2, học trên 15 train, được giữ cố định khi replay 10 val. Các baseline dùng cùng tracker, codec, bitrate grid và evaluator.') +
         '<h3>Primary 140 bit/s — ΔAMOTA theo sequence</h3>' + ci_table(vprimary,'AMOTA') +
         paragraph('Cả bốn chênh lệch trung bình đều dương nhưng CI đều cắt 0: <strong>0/4 PASS</strong>. Chưa đủ bằng chứng Temporal-TU tốt hơn cả bốn baseline tại primary; không đổi primary sang bitrate khác để cứu gate.', True) +
         '<h3>Achieved-bitrate frontier — ΔAUC AMOTA chuẩn hóa</h3>' + ci_table(vfront,'normalized_achieved_frontier_AMOTA') +
         paragraph('Frontier đạt 4/4 trên <strong>9/10 sequence</strong>. Sequence 2025-07-17-17-42_5 không có khoảng bitrate chung dương; không ngoại suy để đưa vào CI.', True) +
         '<h3>Khoảng cách tới oracle ở 140 bit/s</h3>' +
         table(['Phương án', 'AMOTA gộp'], [['Receiver-only',num(oracle.receiver_AMOTA)],['Temporal-TU',num(oracle.learned_AMOTA)],['D4 temporal oracle',num(oracle.oracle_AMOTA)]]) +
         paragraph('Tỷ lệ thu hồi headroom = (learned − receiver)/(oracle − receiver) = <strong>'+pct(oracle.oracle_headroom_recovery_fraction)+'</strong>. Nghĩa là phần tăng AMOTA so với receiver đạt khoảng 92,1% mức tăng của oracle trong thí nghiệm này. Không có nghĩa “độ chính xác đạt 92,1%”. Oracle dùng thông tin biết trước, chỉ là mốc tham chiếu, không phải policy triển khai và không phải cận trên toán học đã chứng minh.'),
         'T3_summary_all_rates; T4_primary/frontier_CI; T4_oracle_headroom_recovery.')

    page('T5 · Predictor OOF', 'Đạt gate tổng OOF,<br>nhưng một fold vẫn yếu',
         paragraph('5 lượt huấn luyện độc lập theo sequence: mỗi lượt học 20, chấm 5. Ghép các dự đoán ngoài mẫu được 14.194 ứng viên. Chỉ số tổng được tính trên các mẫu ghép này, không lấy trung bình đơn giản của năm AUROC.') +
         table(['Chỉ số', 'OOF r2', 'Đánh giá'], [['Spearman',num(oof['spearman']),'PASS ≥0,20'],['AUROC utility',num(oof['auroc_beneficial']),'PASS ≥0,62'],['MAE / RMSE',num(oof['mae'])+' / '+num(oof['rmse']),'Mức sai số utility'],['AUROC classifier',num(oof['classifier_auroc']),'Chẩn đoán, không dùng thay gate'],['Brier xác suất có lợi',num(oof['brier_beneficial']),'Càng thấp càng tốt']]) +
         table(['Fold', 'Học/chấm', 'Mẫu chấm', 'Spearman', 'AUROC', 'Đủ cả 2 ngưỡng?'], [[int(r.fold),'20 / 5',integer(r.n_candidates),num(r.spearman),num(r.auroc_beneficial),'Có' if r.spearman>=.2 and r.auroc_beneficial>=.62 else 'Không'] for _,r in folds.iterrows()]) +
         box('<strong>Fold 2 chưa tốt:</strong> Spearman 0,1369 và AUROC 0,5283. Gate PDF dùng OOF tổng, không yêu cầu từng fold đều PASS, nhưng fold yếu cho thấy độ ổn định giữa các nhóm sequence còn hạn chế. Mức vượt AUROC 0,62 của tổng chỉ khoảng 0,0033.') +
         '<h3>So với v1.5 trên cùng development</h3>' +
         table(['OOF', 'v1.5', 'r2'], [['Spearman',num(old_oof['spearman']),num(oof['spearman'])],['AUROC utility',num(old_oof['auroc_beneficial']),num(oof['auroc_beneficial'])],['MAE',num(old_oof['mae']),num(oof['mae'])],['RMSE',num(old_oof['rmse']),num(oof['rmse'])],['Primary / frontier PASS','3/4 · 4/4','4/4 · 4/4']]) +
         paragraph('r2 cải thiện thứ hạng và gate primary, song MAE tăng. Không kết luận mọi mặt đều tốt hơn. So sánh qua nhiều phiên bản trên dữ liệu đã xem là bằng chứng development, chưa xác định tác động riêng của từng sửa đổi.', True),
         'T5_OOF_predictor_validity; T5_fold_model_reports; T5 v1.5 và r2.')

    page('T5 · Hai gate tracking quyết định', 'OOF primary và frontier<br>đều đạt bốn baseline',
         '<h3>Gate 2 của PDF: primary tại 140 bit/s</h3>' + ci_table(primary,'AMOTA') +
         paragraph('Mỗi cặp dùng 25 sequence. Cả bốn cận dưới CI >0, nên primary OOF <strong>PASS</strong>. Primary uncertainty đạt sát hơn các đối thủ khác; đây là bằng chứng trên bộ development hiện tại.', True) +
         '<h3>Gate 3 của PDF: frontier theo bitrate thực</h3>' + ci_table(frontier,'normalized_achieved_frontier_AMOTA') +
         paragraph('Frontier OOF <strong>PASS 4/4</strong>, mỗi cặp dùng 24/25 sequence. 2025-07-18-12-10_1 bị loại do không có khoảng chung dương. Miền tích phân được lấy riêng cho mỗi sequence và mỗi cặp policy.', True) +
         '<h3>MOTA bổ sung — không thay tiêu chí AMOTA</h3>' +
         table(['Baseline', 'Primary ΔMOTA [CI 95%]', 'Frontier ΔMOTA [CI 95%]'], [[b,
             f"{num(primary[(primary.baseline==b)&(primary.metric=='MOTA')].iloc[0].mean_difference)} [{num(primary[(primary.baseline==b)&(primary.metric=='MOTA')].iloc[0].ci_low)}; {num(primary[(primary.baseline==b)&(primary.metric=='MOTA')].iloc[0].ci_high)}]",
             f"{num(frontier[(frontier.baseline==b)&(frontier.metric=='normalized_achieved_frontier_MOTA')].iloc[0].mean_difference)} [{num(frontier[(frontier.baseline==b)&(frontier.metric=='normalized_achieved_frontier_MOTA')].iloc[0].ci_low)}; {num(frontier[(frontier.baseline==b)&(frontier.metric=='normalized_achieved_frontier_MOTA')].iloc[0].ci_high)}]"] for b in ['uncertainty','innovation','kld','ecd']], True) +
         box('Đọc theo ba điều kiện số học Mục VII: <strong>predictor OOF PASS + primary OOF PASS + frontier OOF PASS</strong>. Đây chưa phải kết luận model được xác nhận trên tập test độc lập hoặc đã giải quyết các hạn chế về protocol.'),
         'T5_OOF_primary_paired_CI; T5_OOF_frontier_paired_CI; T5_frontier_support.')

    page('T5 · Tracking và ngân sách truyền', 'Kết quả trên đủ 14 mức bitrate',
         paragraph('Các dòng dưới là Temporal-TU OOF gộp trên 25 sequence. Target là giới hạn nạp token; bitrate thực là lượng gửi đo được. Không chọn lại operating point sau khi xem bảng.') +
         table(['Target bps', 'Thực bps', 'Dùng ngân sách', 'AMOTA', 'MOTA', 'Recall %', 'IDS'], [[int(r.rate_bps_target),num(r.bitrate_bps,2),pct(r.budget_utilization),num(r.AMOTA,3),num(r.MOTA,3),num(r.Recall,2),int(r.IDS)] for _,r in tracking.iterrows()], True) +
         box('Tại primary 140 bit/s, bitrate thực là <strong>117,56 bit/s</strong> (83,97% ngân sách), AMOTA gộp <strong>10,2307</strong>. Chất lượng nhìn chung tăng khi cho phép gửi nhiều hơn, nhưng mức dùng ngân sách giảm vì policy chỉ gửi các cập nhật có điểm dương.') +
         paragraph('Mức 2200 bit/s đạt 821,22 bit/s thực, không phải gửi đủ 2200. Vì vậy, frontier trong protocol so sánh theo bitrate <strong>đạt được</strong>, không chỉ so cùng nhãn target. Việc dùng ít bit không tự động chứng minh hiệu quả hơn; phải xem chất lượng và CI đi kèm.') +
         '<h3>Phạm vi thuật ngữ tracking</h3>' +
         paragraph('IDS: số đổi ID; FRAG: số lần track bị phân mảnh; FP/FN/TP: báo nhầm/bỏ sót/ghép đúng. MT/ML/PT là tỷ lệ quỹ đạo được bám phần lớn/phần ít/trung gian. AMOTP/MOTP ở evaluator này dựa trên độ chồng lấp IoU, không phải khoảng cách mét. Bảng chi tiết tại primary nằm trang 15.') +
         paragraph('Metric gộp AMOTA không bằng trung bình AMOTA từng sequence. Kết luận thống kê ở trang 7 dựa trên chênh lệch ghép cặp theo sequence; không lấy riêng số AMOTA gộp để suy ra CI.', True),
         'T5_OOF_tracking_metrics; T5_OOF_budget_utilization; tracking_evaluation.')

    stress_rows = []
    for delay in sorted(stress.delay_ms.unique()):
        row = [int(delay)]
        for loss in [0., .1, .3]:
            r = stress[(stress.delay_ms==delay)&(stress.p_loss==loss)].iloc[0]
            row.append(num(r.AMOTA))
        row.append('Không gói nào đến hợp lệ' if delay>120 else 'Còn nhận gói')
        stress_rows.append(row)
    page('T6 · Stress mất gói và deadline', 'Có suy giảm khi mất gói;<br>gói quá trễ bị loại hoàn toàn',
         paragraph('T6 dùng <strong>model T2 học trên 15 train và chấm 10 val</strong>, không dùng model cuối T7. Giữ policy cố định tại 140 bit/s; thử 5 độ trễ × 3 xác suất mất gói = 15 kịch bản.') +
         table(['Delay (ms)', 'AMOTA: loss 0%', 'AMOTA: loss 10%', 'AMOTA: loss 30%', 'Nhận xét'], stress_rows) +
         '<h3>Gửi và nhận thực tế</h3>' +
         table(['Kịch bản đại diện', 'Gói gửi', 'Gói nhận', 'Bitrate gửi bps'], [[f'delay={int(r.delay_ms)}; loss={pct(r.p_loss)}',int(r.n_sent),int(r.n_delivered),num(r.bitrate_bps,2)] for _,r in stress[((stress.delay_ms==0))|((stress.delay_ms==300)&(stress.p_loss==0))].iterrows()]) +
         box('Deadline là <strong>120 ms</strong>. Delay 300/500/1000 ms đều vượt deadline nên toàn bộ cập nhật bị loại; AMOTA trở về <strong>10,0247</strong>, đúng mức receiver-only. Policy vẫn có thể tiêu tốn bit để gửi các gói không được dùng.') +
         paragraph('Delay 0 và 100 ms cho kết quả giống nhau trong mô hình replay hiện tại vì cùng nằm trong deadline. Đây là kiểm tra mất gói/deadline; không chứng minh hai độ trễ vật lý có tác động như nhau trong mọi hệ thống thực.') +
         paragraph('Khi delay=0, AMOTA giảm từ 10,8599 xuống 10,5144 với loss 30%, giảm khoảng 0,3455 điểm. Bảng không có bootstrap robustness riêng hoặc ngưỡng PASS định lượng cho T6 trong hướng dẫn; chỉ kết luận đã chạy đủ và quan sát được phản ứng theo mô hình kênh.') +
         paragraph('<strong>Không gọi T6 “channel-adaptive”:</strong> scheduler không học chính sách mới theo từng kịch bản kênh. Tên gate T6 trong bảng cuối lại chỉ OOF primary, khác bước chạy T6 này.', True),
         'T6_channel_robustness; config channel.message_deadline_ms=120; PDF VI-C.')

    gate_names = {'T0':'Kiểm tra protocol đầu vào','T1':'Nhãn H=5, γ=0,9','T2':'Predictor validation','T3':'Primary AMOTA validation','T4':'Frontier AMOTA validation','T5':'Predictor OOF','T6':'Primary AMOTA OOF','T7':'Frontier AMOTA OOF','T8':'Fresh external confirmation'}
    page('T7 · Khóa model và kết luận theo hướng dẫn', 'Ba loại kết luận<br>cần được phân biệt',
         paragraph('T7 đã fit model cuối trên 25 sequence development sau OOF, lưu model và các bảng báo cáo. β cuối = '+num(final_audit['local_weight'],1)+': điểm cuối tương đương điểm hai nhánh trước điều chỉnh, không có mức co biên độ bổ sung ở model này.') +
         '<h3>Bảng gate nguyên trạng do code xuất</h3>' +
         table(['Mã gate', 'Tên tiêu chí (không phải tên bước chạy)', 'Kết quả'], [[r.gate,gate_names[r.gate],'Không áp dụng' if r.gate=='T8' else ('PASS' if bool(r['pass']) else 'FAIL')] for _,r in gates.iterrows()]) +
         box('<strong>1. Theo các ngưỡng số học Mục VII:</strong> ba gate OOF đều đạt. Nếu chỉ xét ba điều kiện này, dữ liệu đáp ứng mức crossfit-supported về mặt số học. Không dùng riêng kết quả đó để khẳng định toàn bộ quy trình đã tuân thủ nguyên trạng protocol v1.5.') +
         box('<strong>2. Theo logic code hiện tại:</strong> trạng thái là <strong>'+esc(decision['status'])+'</strong>. Code giữ thêm điều kiện predictor T2; AUROC val 0,6037 thấp hơn 0,62 nên chưa khóa. Báo cáo giữ nguyên trạng thái này, không sửa CSV/JSON để đổi thành PASS.', True) +
         box('<strong>3. Về bằng chứng khoa học:</strong> chưa có xác nhận độc lập. r2 đã được phát triển sau khi xem dữ liệu các phiên bản trước; preprocessing vận tốc chưa nhân quả hoàn toàn; test bổ sung còn FAIL. Không kết luận PAPER_LOCKED_CONFIRMATORY.', True) +
         paragraph('Theo PDF, T2 chưa đẹp thì giữ cấu hình và xét T5 OOF; Mục X cấm chỉnh predictor sau khi xem OOF v1.5. r2 là thí nghiệm phát triển tiếp có đăng ký thiết kế trước lượt r2, không phải chạy nguyên trạng predictor v1.5 cuối đã khóa.', True),
         'T7_gate_summary; T7_lock_decision; T7_final_shrinkage_audit; PDF VI-A, VII, X.')

    page('Đánh giá bổ sung · Ngoài T0–T7 của hướng dẫn', 'Trên 9 sequence role test:<br>cả ba nhóm tiêu chí chưa đạt',
         paragraph('Lượt test nạp model cuối T7, không fit lại. Dữ liệu là 9 official-val sequence, gán role test theo yêu cầu bổ sung. Đây không phải phần bắt buộc của protocol T0–T7 và không phải tập fresh: đã từng được xem trong các thí nghiệm trước.') +
         table(['Predictor test', 'Kết quả'], [['Spearman / AUROC utility',num(external['predictor']['spearman'])+' / '+num(external['predictor']['auroc_beneficial'])],['MAE / RMSE',num(external['predictor']['mae'])+' / '+num(external['predictor']['rmse'])],['AUROC classifier / Brier',num(external['predictor']['classifier_auroc'])+' / '+num(external['predictor']['brier_beneficial'])],['Mẫu / gate predictor','2.521 / FAIL AUROC utility']]) +
         '<h3>Primary 140 bit/s — ΔAMOTA</h3>' + ci_table(eprimary,'AMOTA') +
         paragraph('Với uncertainty và KLD, CI hoàn toàn âm: có bằng chứng Temporal-TU thấp hơn hai baseline này trên tập test theo phép kiểm tra đã dùng. Với innovation/ECD, CI cắt 0: chưa chứng minh hơn hoặc kém theo CI 95%.', True) +
         '<h3>Frontier — ΔAUC AMOTA chuẩn hóa</h3>' + ci_table(efront,'normalized_achieved_frontier_AMOTA') +
         paragraph('Frontier dùng 8/9 sequence; loại 2025-07-17-17-42_7 do không có khoảng bitrate chung dương. Cả bốn mean đều âm nhưng CI cắt 0: không đạt ưu thế theo protocol; không nói model thua có ý nghĩa ở mọi cặp frontier.', True) +
         box('<strong>Hoàn tất thực thi ≠ PASS khoa học.</strong> Cache 2.474 frame, predictor 9 sequence và 71 lượt replay đều xong, exit code 0; kết quả test vẫn FAIL. Model lưu trên đĩa được xác nhận không đổi sau lượt đánh giá.'),
         'EXTERNAL_TEST_COMPLETE; external_predictor_metrics; external_primary/frontier_paired_CI.')

    e140=eseqtrack[eseqtrack.rate_bps_target==140]
    tu=e140[e140.policy=='temporal_tu'][['sequence_id','AMOTA','bitrate_bps']]
    unc=e140[e140.policy=='uncertainty'][['sequence_id','AMOTA']]
    ed=eseq.merge(tu,on='sequence_id').merge(unc,on='sequence_id',suffixes=('_tu','_unc'))
    page('Test bổ sung · Vì sao kết quả giảm?', 'Sai lệch dự đoán<br>khác nhau giữa các sequence',
         table(['Sequence', 'Mẫu', 'ρ', 'AUROC', 'u thật TB', 'û TB'], [[r.sequence_id,integer(r.n_candidates),num(r.spearman,3),num(r.auroc_beneficial,3),num(r.mean_temporal_utility,3),num(r.mean_prediction,3)] for _,r in eseq.iterrows()], True) +
         '<h3>So với uncertainty tại 140 bit/s</h3>' +
         table(['Sequence', 'ΔAMOTA', 'Bitrate Temporal-TU'], [[r.sequence_id,num(r.AMOTA_tu-r.AMOTA_unc,4),num(r.bitrate_bps,2)] for _,r in ed.iterrows()], True) +
         paragraph('Temporal-TU thua 7, hòa 2, không thắng sequence nào so với uncertainty. Sequence 2025-07-17-16-50_6 đóng góp mức giảm lớn nhất. Sequence 2025-07-17-17-42_7 không gửi gói nào và không có miền frontier chung dương.') +
         box('Ở 2025-07-18-12-37_5, utility thật TB −0,3717 nhưng dự đoán −0,0360: đánh giá nhẹ tác hại. Ở 2025-07-18-12-53_4, utility thật TB +0,0680 nhưng dự đoán −0,0980: thiên về điểm âm. Đây là dấu hiệu sai lệch độ lớn/hiệu chuẩn giữa sequence, chưa phải chứng minh nguyên nhân của từng quyết định gửi.') +
         paragraph('Kết quả gợi ý tổng quát hóa chưa tốt, nhưng không thể quy hoàn toàn cho ít sequence test. Không chỉnh theo test rồi gọi lượt chạy lại trên chính tập đó là xác nhận độc lập.', True),
         'external_predictor_by_sequence; external_sequence_metrics_all_rates (140 bps).')

    seq_all=oof_seq.merge(fold_map,on='sequence_id').merge(manifest[['sequence_id','role']],on='sequence_id')
    page('Phụ lục A · Không loại các sequence khó', 'Đầy đủ 25 sequence OOF',
         paragraph('Role dưới đây là phép chia 15/10 ban đầu. Fold là fold ngoài dùng chấm sequence, không phải fold nội bộ học β. ρ = Spearman; p+ thật = tỷ lệ mẫu có utility dương.') +
         table(['Sequence', 'Role', 'Fold', 'Mẫu', 'ρ', 'AUROC', 'p+ thật'], [[r.sequence_id,r.role,int(r.fold),integer(r.n_candidates),num(r.spearman,3),num(r.auroc_beneficial,3),pct(r.beneficial_fraction)] for _,r in seq_all.sort_values('sequence_id').iterrows()], True) +
         paragraph('Các chỉ số riêng sequence là chẩn đoán. Gate predictor trong PDF được tính trên toàn bộ dự đoán OOF ghép lại; không đếm số sequence PASS để thay thế tiêu chí tổng. Những sequence yếu vẫn được giữ trong đánh giá.', True),
         'T5_OOF_sequence_predictor_validity; T5_fold_manifest; T0_sequence_manifest.')

    page('Phụ lục B · Calibration và nhánh dự đoán', 'Điểm dự đoán có cùng mức<br>với utility thật hay không?',
         paragraph('Chia mẫu theo 10 nhóm điểm dự đoán từ thấp đến cao. û TB và u TB càng gần nhau càng tốt về độ lớn; p+ dự đoán và tỷ lệ dương thật càng gần càng tốt về xác suất. Các bảng này là chẩn đoán, không tự hiệu chỉnh lại model.') +
         '<h3>Calibration OOF</h3>' +
         table(['Nhóm', 'Mẫu', 'û TB', 'u TB', 'p+ dự đoán', 'p+ thật'], [[int(r.bin),integer(r.n_candidates),num(r.mean_prediction,4),num(r.mean_temporal_utility,4),num(r.mean_beneficial_probability,3),num(r.beneficial_fraction,3)] for _,r in calibration.iterrows()], True) +
         paragraph('Nhóm điểm thấp nhất dự đoán −0,6840 so với utility thật −0,5845: magnitude âm vẫn có thể quá mạnh. Nhóm cao nhất dự đoán 0,1940 so với thực 0,2173. PASS AUROC không đồng nghĩa utility đã được hiệu chuẩn hoàn hảo.', True) +
         '<h3>OOF từng nhánh — chỉ chẩn đoán</h3>' +
         table(['Nhánh', 'Spearman', 'AUROC', 'MAE', 'Dùng gate'], [[r.branch,num(r.spearman),num(r.auroc_beneficial),num(r.mae),'Có' if r.used_for_gate else 'Không'] for _,r in branches.iterrows()], True) +
         paragraph('Chỉ shrunk_blend (điểm r2 cuối) dùng cho gate. Bảng này không phải ablation tracking đầy đủ và không cho phép đổi sang nhánh tốt nhất tùy tập/rate.') +
         paragraph('β T2 = '+num(t2audit['local_weight'])+'; các fold 0→4: '+' / '.join(num(v) for v in fold_betas)+'; model cuối T7 = 1. Khi β=1, r2 giữ điểm trộn ban đầu. Không quy toàn bộ cải thiện của r2 so với v1.5 cho riêng cơ chế điều chỉnh β.') +
         paragraph('Calibration validation: nhóm điểm thấp nhất có û TB '+num(valcal.iloc[0].mean_prediction)+' và u TB '+num(valcal.iloc[0].mean_temporal_utility)+'; nhóm cao nhất tương ứng '+num(valcal.iloc[-1].mean_prediction)+' và '+num(valcal.iloc[-1].mean_temporal_utility)+'. Đây là chẩn đoán trên 10 val của model T2, không trộn vào calibration OOF ở bảng trên.', True),
         'T5_OOF_calibration; T5_OOF_branch_metrics; shrinkage_audit T2/folds/T7.')

    tr=tracking[tracking.rate_bps_target==140].iloc[0]
    vr=vsummary[(vsummary.policy=='temporal_tu')&(vsummary.rate_bps_target==140)].iloc[0]
    er=etracking[(etracking.policy=='temporal_tu')&(etracking.rate_bps_target==140)].iloc[0]
    metric_names=['AMOTA','AMOTP','sAMOTA','MOTA','MOTP','MT','ML','PT','IDS','FRAG','FP','FN','TP','Recall','Precision']
    count_names={'IDS','FRAG','FP','FN','TP'}
    rows=[[m,*[(integer(r[m]) if m in count_names else num(r[m],3)) for r in [vr,tr,er]]] for m in metric_names]
    page('Phụ lục C · Bộ chỉ số tracking tại primary', 'Đủ các metric báo cáo<br>cho Temporal-TU tại 140 bit/s',
         table(['Chỉ số', 'Val: 10 seq.', 'OOF: 25 seq.', 'Test: 9 seq.'], rows, True) +
         paragraph('MT/ML/PT, Recall/Precision và nhóm MOTA/MOTP được báo trên thang nhân 100 của evaluator; IDS/FRAG/FP/FN/TP là số đếm. Không so sánh trực tiếp AMOTA test cao/thấp hơn OOF để kết luận model tốt/xấu hơn, vì tập dữ liệu khác nhau. Cần so với baseline trên cùng tập.') +
         '<h3>MOTA validation và test: CI ghép cặp bổ sung</h3>' +
         table(['Baseline', 'Val: primary ΔMOTA [CI]', 'Test: primary ΔMOTA [CI]'], [[b,*[f'{num((r:=d[(d.baseline==b)&(d.metric=="MOTA")].iloc[0]).mean_difference,3)} [{num(r.ci_low,3)}; {num(r.ci_high,3)}]' for d in [vprimary,eprimary]]] for b in ['uncertainty','innovation','kld','ecd']], True) +
         paragraph('AMOTP/MOTP trong triển khai này là độ chồng lấp IoU được tổng hợp và nhân 100. sAMOTA là biến thể chuẩn hóa theo recall. Các chỉ số phụ giúp hiểu lỗi nhưng không thay các gate AMOTA đã định trước. Không diễn giải AMOTA=10 là “chỉ đúng 10% đối tượng”.', True),
         'T3_summary_all_rates; T5_OOF_tracking_metrics; external_summary_all_rates; paired CI.')

    page('Kết luận và truy nguyên', 'Có thể báo cáo điều gì<br>với giảng viên?',
         box('<strong>Câu kết luận đề xuất:</strong> “Phiên bản v1.5.2-r2 đạt ba điều kiện số học OOF của hướng dẫn v1.5 trên 25 sequence development: predictor, primary AMOTA và achieved-bitrate frontier. Tuy nhiên, validation predictor chưa đạt AUROC, trạng thái code vẫn METHOD_NOT_LOCKED, và đánh giá bổ sung trên 9 official-val sequence không xác nhận ưu thế. Kết quả hiện là bằng chứng phát triển phương pháp, chưa đủ để khẳng định tổng quát hóa độc lập hoặc triển khai online hoàn toàn nhân quả.”') +
         '<h3>Những việc còn thiếu trước một kết luận mạnh hơn</h3>' +
         paragraph('<strong>Tiền xử lý:</strong> bộ chuyển đổi dùng np.gradient theo track, có thể lấy detection ở frame kế tiếp. Đây là hạn chế cụ thể trái yêu cầu “đặc trưng có tại thời điểm quyết định”. Cần tạo phiên bản dữ liệu vận tốc chỉ dùng quá khứ và huấn luyện/đánh giá lại, không sửa âm thầm cache cũ.') +
         paragraph('<strong>Độc lập của thí nghiệm:</strong> đã dùng các kết quả v1.5/v1.5.1 để định hướng r2. Thiết kế được cố định trước lượt r2 không biến development đã xem thành fresh test. Official-val bổ sung cũng phải ghi previously_seen.') +
         paragraph('<strong>Kiểm chứng nguyên nhân:</strong> sai số độ lớn, các sequence khó, quyết định chỉ gửi điểm dương và ảnh hưởng từng nhánh cần ablation riêng. Không có bằng chứng đủ để quy tất cả cải thiện/suy giảm cho một thành phần.') +
         '<h3>Thời gian và trạng thái thực thi</h3>' +
         paragraph('Development: 08/09/2026 10:18 → 09/09/2026 11:53, khoảng 25 giờ 35 phút. Test bổ sung: 10/09/2026 14:28 → 18:42, khoảng 4 giờ 14 phút. Cả hai exit code 0. Các giờ theo UTC+7. Hoàn tất thực thi không thay thế đánh giá khoa học.') +
         '<h3>Nguồn và dấu vết dữ liệu</h3>' +
         paragraph('Hướng dẫn gốc: <strong>huong_dan_SubmissionLock_v1_5.pdf</strong>, Mục I–III, V–VII, X. Development: thư mục <strong>SUBMISSION_LOCK_v1_5_2_r2</strong>. Test: <strong>EXTERNAL_TEST_v152_r2_official_val</strong>. Bảng và diễn giải chính đều có trong báo cáo này; không cần mở file nguồn để hiểu kết luận.', True) +
         paragraph('Chữ ký development:<br><span class="hash">'+esc(sig['run_signature'])+'</span><br>Chữ ký đánh giá test:<br><span class="hash">'+esc(external['eval_signature'])+'</span>', True) +
         paragraph('Kèm bản HTML để chỉnh trình bày và JSON chứa SHA-256 của từng artifact dùng dựng báo cáo. Các bảng gốc được đọc, không ghi đè. Số hiển thị đã làm tròn; kiểm định PASS/FAIL dùng số gốc.', True),
         'T7_lock_decision; trạng thái supervisor; guide; source manifest kèm báo cáo.')

    assert len(pages) == 16
    css = '''@page{size:A4;margin:0}*{box-sizing:border-box}body{margin:0;background:#e7edf1;color:#24374b;font:10pt/1.46 "Noto Sans",sans-serif}.page{width:210mm;height:297mm;padding:15mm 17mm 18mm;background:white;position:relative;break-after:page;overflow:hidden}.page:last-child{break-after:auto}.eyebrow{font-size:8pt;letter-spacing:1px;text-transform:uppercase;color:#147c83;font-weight:700;margin-bottom:5mm}h1{font-size:23pt;line-height:1.2;margin:0 0 5mm;color:#16384f}h3{font-size:11pt;color:#147c83;margin:4mm 0 2mm}p{margin:0 0 3mm}.small{font-size:8.7pt;line-height:1.43}.box,.note{padding:3mm 3.5mm;background:#edf6f5;border-left:3px solid #16838a;margin:3mm 0;font-size:9.2pt}.note{background:#fff5e5;border-color:#c9973c}table{border-collapse:collapse;width:100%;font-size:8.7pt;line-height:1.4;margin:3mm 0}th{background:#21485f;color:white;text-align:left;padding:2.1mm;font-weight:600}td{padding:1.9mm 2.1mm;border-bottom:1px solid #dae4e9;vertical-align:top}tr:nth-child(even) td{background:#f3f7f9}.compact{font-size:8pt;line-height:1.3}.compact td{padding:1.45mm 1.8mm}.compact th{padding:1.8mm}.equation{text-align:center;background:#f1f5f8;padding:3mm;font-family:"Noto Serif",serif;font-size:10pt;margin:3mm 0}.footer{position:absolute;bottom:8mm;left:17mm;right:17mm;border-top:1px solid #d5e1e7;padding-top:2mm;font-size:7pt;color:#647c8d;display:flex;gap:4mm;justify-content:space-between}.footer span:first-child{max-width:155mm}.hash{font:7.5pt "Noto Sans Mono",monospace;overflow-wrap:anywhere}@media screen{.page{margin:8mm auto}}'''
    parts = ['<!doctype html><html lang="vi"><head><meta charset="utf-8"><title>Báo cáo kết quả SubmissionLock v1.5.2-r2 theo hướng dẫn v1.5</title><style>'+css+'</style></head><body>']
    for i,(kicker,title,body,source) in enumerate(pages,1):
        parts.append(f'<section class="page"><div class="eyebrow">{esc(kicker)}</div><h1>{title}</h1>{body}<div class="footer"><span>{esc(source)}</span><span>{i} / {len(pages)}</span></div></section>')
    parts.append('</body></html>')
    GUIDE.mkdir(exist_ok=True)
    dest=GUIDE/'bao_cao_ket_qua_v1_5_2_r2_theo_huong_dan.html'
    dest.write_text('\n'.join(parts),encoding='utf-8')
    (GUIDE/'bao_cao_ket_qua_v1_5_2_r2_sources.json').write_text(json.dumps({'generated_at':date,'sources_sha256':SOURCES},indent=2,ensure_ascii=False),encoding='utf-8')
    print(dest)


if __name__ == '__main__':
    main()
