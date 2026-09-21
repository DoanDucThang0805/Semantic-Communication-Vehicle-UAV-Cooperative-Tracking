#!/usr/bin/env python3
"""Read saved results without modifying a run; distinguish pending from failed gates."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd

BASELINES = ('uncertainty', 'innovation', 'kld', 'ecd')


def predictor_gate(metrics):
    if metrics is None:
        return 'PENDING'
    values = [metrics.get('spearman'), metrics.get('auroc_beneficial')]
    if any(v is None or not np.isfinite(float(v)) for v in values):
        return 'INVALID'
    return 'PASS' if float(values[0]) >= .20 and float(values[1]) >= .62 else 'FAIL'


def ci_gates(table, metric):
    if table is None:
        return {b: 'PENDING' for b in BASELINES}
    required = {'baseline', 'method', 'metric', 'ci_low', 'ci_high', 'n_sequences',
                'bootstrap_samples', 'confidence', 'mean_difference'}
    if metric == 'AMOTA':
        required.add('rate_bps_target')
    if not required.issubset(table.columns):
        return {b: 'INVALID' for b in BASELINES}
    result = {}
    for baseline in BASELINES:
        rows = table[(table.baseline == baseline) & (table.metric == metric)]
        if len(rows) != 1:
            result[baseline] = 'INVALID'
            continue
        row = rows.iloc[0]
        valid = (row.method == 'temporal_tu'
                 and np.isfinite([row.ci_low, row.ci_high, row.mean_difference]).all()
                 and row.ci_high >= row.ci_low and row.n_sequences > 0
                 and row.bootstrap_samples == 2000 and row.confidence == .95
                 and (metric != 'AMOTA' or row.rate_bps_target == 140.))
        result[baseline] = ('PASS' if row.ci_low > 0 else 'FAIL') if valid else 'INVALID'
    return result


def read_csv(root, relative):
    path = root / relative
    return pd.read_csv(path) if path.exists() else None


def review(root):
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f'Run directory does not exist: {root}')
    validation = read_csv(root, 'T2_submission_predictor/T2_validation_metrics.csv')
    val_metrics = None if validation is None or validation.empty else validation.iloc[0].to_dict()
    oof_path = root / 'T5_crossfit/T5_OOF_predictor_validity.json'
    oof = json.loads(oof_path.read_text()) if oof_path.exists() else None
    gates = {'validation_predictor': predictor_gate(val_metrics), 'OOF_predictor': predictor_gate(oof)}
    tables = {}
    for split, folder, prefix in [('validation', 'T4_validation_analysis', 'T4'),
                                   ('OOF', 'T5_crossfit', 'T5_OOF')]:
        for kind, metric in [('primary', 'AMOTA'), ('frontier', 'normalized_achieved_frontier_AMOTA')]:
            table = read_csv(root, f'{folder}/{prefix}_{kind}_paired_CI.csv')
            gates[f'{split}_{kind}'] = ci_gates(table, metric)
            tables[f'{split}_{kind}'] = (
                table[table.metric == metric].to_dict('records')
                if table is not None and 'metric' in table else [])
    official = [gates['OOF_predictor'], *gates['OOF_primary'].values(), *gates['OOF_frontier'].values()]
    # Do not infer a final protocol decision from partial folds or validation.
    pdf_status = ('PENDING' if 'PENDING' in official else 'INVALID' if 'INVALID' in official
                  else 'PASS' if all(g == 'PASS' for g in official) else 'FAIL')
    all_required = [*official, gates['validation_predictor'], *gates['validation_primary'].values(),
                    *gates['validation_frontier'].values()]
    combined_status = ('INVALID' if 'INVALID' in all_required else 'FAIL' if 'FAIL' in all_required
                       else 'PENDING' if 'PENDING' in all_required else 'PASS')
    complete_path = root / 'TEMPORAL_LOCK_COMPLETE.json'
    complete = json.loads(complete_path.read_text()) if complete_path.exists() else None
    folds = {d.name: len(list((d / 'replay/checkpoints').glob('temporal_tu__*.json')))
             for d in sorted((root / 'T5_crossfit').glob('fold_*')) if d.is_dir()}
    diagnostics = {}
    predictions = read_csv(root, 'T2_submission_predictor/T2_validation_predictions.csv.gz')
    if predictions is not None:
        for name, group in [('all_candidates', predictions),
                            ('positive_score_candidates', predictions[predictions.prediction > 0])]:
            diagnostics[name] = {'n': len(group), 'mean_prediction': group.prediction.mean(),
                                 'mean_target': group.temporal_utility.mean(),
                                 'harmful_fraction': (group.temporal_utility < 0).mean(),
                                 'zero_fraction': (group.temporal_utility == 0).mean()}
    return {'checked_at': datetime.now(timezone.utc).isoformat(), 'run_root': str(root),
            'validation_metrics': val_metrics, 'OOF_metrics': oof, 'gates': gates,
            'pdf_OOF_gate_status': pdf_status, 'pipeline_complete': complete is not None,
            'fixed_validation_and_oof_status': combined_status,
            'recorded_completion': complete, 'fold_saved_replay_counts': folds,
            'CI_tables': tables, 'diagnostics': diagnostics}


def markdown(report):
    lines = ['# Đánh giá Submission Lock', '', f"Thời điểm UTC: {report['checked_at']}",
             f"Run: `{report['run_root']}`", '',
             f"**Ba gate OOF theo PDF: {report['pdf_OOF_gate_status']}.** "
             f"Đã có marker hoàn tất pipeline: {report['pipeline_complete']}.", '',
             f"**Mục tiêu r3: cả validation cố định và OOF: {report['fixed_validation_and_oof_status']}.**", '',
             'PENDING = chưa có kết quả tổng hợp; INVALID = artifact không đủ/hợp lệ. '
             'FAIL chỉ áp dụng cho kết quả đã có. Không suy luận OOF từ validation hoặc fold riêng.', '',
             '| Kiểm tra | Kết quả |', '|---|---|']
    for name, value in report['gates'].items():
        if isinstance(value, dict):
            lines.extend(f'| {name} / {b} | {v} |' for b, v in value.items())
        else:
            lines.append(f'| {name} | {value} |')
    for name in ('validation_metrics', 'OOF_metrics'):
        if report[name] is not None:
            lines.extend(['', f"{name}: `" + json.dumps(report[name], default=str) + '`'])
    lines.extend(['', 'CI của ΔAMOTA và frontier (Temporal-TU − baseline):', '',
                  '| Tập / phép đo | Baseline | Mean Δ | 95% CI | N sequence |', '|---|---|---:|---|---:|'])
    for name, rows in report['CI_tables'].items():
        for r in rows:
            if {'baseline', 'mean_difference', 'ci_low', 'ci_high', 'n_sequences'}.issubset(r):
                lines.append(f"| {name} | {r['baseline']} | {r['mean_difference']:.6f} | "
                             f"[{r['ci_low']:.6f}, {r['ci_high']:.6f}] | {r['n_sequences']} |")
    lines.extend(['', f"Số checkpoint replay đã lưu theo fold: `{report['fold_saved_replay_counts']}`.",
                  'Đây là số file hiện có, không phải xác minh checksum hoặc phần trăm thời gian còn lại.', '',
                  'PDF mục VII quyết định bằng ba gate OOF. Mục tiêu phát triển r3 yêu cầu thêm cả '
                  'ba gate validation T2–T4; ngưỡng mỗi gate được giữ nguyên.', '',
                  'Dữ liệu development đã được xem ở các phiên bản trước; PASS OOF không phải fresh confirmation.'])
    if report['diagnostics']:
        lines.extend(['', 'Chẩn đoán candidate (score dương chưa có nghĩa đã được truyền qua token bucket):', '',
                      '```json', json.dumps(report['diagnostics'], indent=2, default=str), '```'])
    if report['recorded_completion'] is not None:
        lines.extend(['', 'Trạng thái pipeline đã ghi:', '```json',
                      json.dumps(report['recorded_completion'], indent=2), '```'])
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--report', type=Path, help='Write report outside the protected run directory.')
    args = parser.parse_args()
    if args.report and args.report.resolve().is_relative_to(args.run_root.resolve()):
        parser.error('--report must be outside --run-root to preserve the run artifacts')
    result = markdown(review(args.run_root))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.report.with_suffix(args.report.suffix + '.tmp')
        tmp.write_text(result, encoding='utf-8')
        tmp.replace(args.report)
    else:
        print(result)


if __name__ == '__main__':
    main()
