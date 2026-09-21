#!/usr/bin/env python3
"""Evaluate the saved r3 model on official val, assigned role test; never fit."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(name, '1')

import joblib
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT.parent
sys.path.insert(0, str(ROOT / 'src'))
from run_submission_lock_pipeline import (
    atomic_json, write_csv, sha256_file, code_signature, stage_ok, save_stage,
    run_policy_checkpoint, tracking_cfg, primary_bootstrap, frontier_bootstrap,
)
from rba_v2u.codec import CodecConfig, ObjectSemanticCodec
from rba_v2u.causal_observations import audit_causal_velocities
from rba_v2u.schema import validate_tables, assert_no_policy_leakage
from rba_v2u.table_io import read_table, write_table
from rba_v2u.v2u4real import convert_annotations, complete_sensor_map
from rba_v2u.task_utility import TaskUtilityWeights
from rba_v2u.temporal_learning import TemporalLabelConfig, build_temporal_labels_for_sequence
from rba_v2u.submission_predictor import evaluate_submission_predictions, per_sequence_validity

LIMITATIONS = [
    'Official val was previously examined in earlier experiments: previously_seen, not fresh confirmation.',
    'r3 detector velocities use backward differences, audited before evaluation. '
    'No ego-motion compensation between frames is added by this preprocessing change.',
    'No utility-model fitting, threshold tuning, rate selection, or model selection on external data.',
]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def verify_roles(obs, gt, test_ids, training_ids):
    expected = set(map(str, test_ids))
    if expected & set(map(str, training_ids)):
        raise ValueError('External sequences overlap frozen model training sequences.')
    for name, table in [('observations', obs), ('ground_truth', gt)]:
        if set(table.sequence_id.astype(str)) != expected:
            raise ValueError(f'{name}: incomplete or unexpected external sequences.')
        if set(table.split.astype(str)) != {'test'}:
            raise ValueError(f'{name}: external roles must all be test.')
    validate_tables(obs, gt)


def audit_source(dataset):
    sequences = sorted(p for p in (dataset / 'val').iterdir() if p.is_dir())
    if len(sequences) != 9:
        raise ValueError(f'Expected 9 official-val sequences, got {len(sequences)}.')
    manifest, raw = [], []
    for sequence in sequences:
        maps = [complete_sensor_map(sequence, agent, 'ouster') for agent in (1, 2)]
        if not maps[0] or set(maps[0]) != set(maps[1]):
            raise ValueError(f'Incomplete paired sensor frames: {sequence.name}')
        manifest.append(dict(sequence_id=sequence.name, official_split='val', role='test',
                             n_frames=len(maps[0]), evidence_status='previously_seen'))
        for agent, mapping in enumerate(maps, 1):
            for timestamp, paths in mapping.items():
                for path in paths:
                    stat = path.stat()
                    raw.append(dict(path=str(path.relative_to(dataset)), size=stat.st_size,
                                    mtime_ns=stat.st_mtime_ns))
    return manifest, raw


def ci_pass(table, metric, baselines, expected_count=None):
    result = {}
    for baseline in baselines:
        rows = table[(table.metric == metric) & (table.baseline == baseline)]
        valid = len(rows) == 1
        if valid:
            row = rows.iloc[0]
            valid = (np.isfinite(row.ci_low) and np.isfinite(row.ci_high)
                     and row.n_sequences > 0)
            if expected_count is not None:
                valid = valid and row.n_sequences == expected_count
        result[baseline] = 'INVALID' if not valid else ('PASS' if row.ci_low > 0 else 'FAIL')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'work_real/EXTERNAL_TEST_v152_r3_official_val')
    parser.add_argument('--audit-only', action='store_true')
    args = parser.parse_args()
    out = args.output.resolve()
    dataset = WORKSPACE / 'data/V2U4Real'
    frozen = ROOT / 'work_real/SUBMISSION_LOCK_v1_5_2_r3'
    model_path = frozen / 'T7_paper_lock/T7_final_temporal_model.joblib'
    config = ROOT / 'configs/task_utility_submission_lock_v1_5_2_r3.yaml'
    detector = WORKSPACE / 'models/point_pillar_late_fusion'
    repo = WORKSPACE / 'V2U4Real'
    exporter = WORKSPACE / 'Task_Utility_V2U_RealHF_v1_3/official_export/export_late_fusion_agents.py'
    converter = ROOT / 'tools/convert_opencood_npy.py'
    manifest, raw = audit_source(dataset)
    cfg = yaml.safe_load(config.read_text())
    original_sig = json.loads((frozen / 'T0_run_signature.json').read_text())
    if original_sig['config_sha256'] != sha256_file(config) or original_sig['code_sha256'] != code_signature():
        raise ValueError('Frozen development code/config changed; external reproduction aborted.')
    # The completed development artifact collector records the final-model hash.
    bundle = joblib.load(model_path)
    test_ids = [r['sequence_id'] for r in manifest]
    if set(test_ids) & set(bundle['training_sequences']):
        raise ValueError('Official val overlaps model training sequences.')
    if len(bundle['training_sequences']) != 25 or bundle['horizon_frames'] != 5 or bundle['gamma'] != .9:
        raise ValueError('Unexpected final model training scope or temporal protocol.')
    assert_no_policy_leakage(bundle['features'])
    source_hashes = {str(p.relative_to(WORKSPACE)): sha256_file(p) for p in
                     [Path(__file__), exporter, converter, detector / 'config.yaml',
                      detector / 'net_epoch40.pth', *sorted((repo / 'opencood').rglob('*.py'))]}
    registration = dict(
        model_path=str(model_path), model_sha256=sha256_file(model_path),
        config_sha256=sha256_file(config), code_sha256=code_signature(),
        source_hashes=source_hashes, raw_file_stat_digest=digest(raw),
        raw_identity_method='path_size_mtime_ns (not full raw-content hashes)',
        training_sequences=bundle['training_sequences'], test_manifest=manifest,
        development_run_signature=original_sig['run_signature'], limitations=LIMITATIONS,
        role='test', official_split='val', external_status='previously_seen',
        refit=False, strict_causal_claim=False,
        rates=cfg['temporal_lock']['semantic_rate_sweep_bps'],
        primary_rate_bps=cfg['temporal_lock']['primary_rate_bps'],
    )
    signature = digest(registration)
    registration['signature'] = signature
    regpath = out / 'registration.json'
    if regpath.exists() and json.loads(regpath.read_text()) != registration:
        raise ValueError('External inputs/code/model changed; use a new output directory.')
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(regpath, registration)
    write_csv(pd.DataFrame(manifest), out / 'test_manifest.csv')
    atomic_json(out / 'raw_file_manifest.json', {'files': raw})
    print(f'Audit OK: {len(test_ids)} test sequences, {sum(r["n_frames"] for r in manifest)} frames, frozen model {registration["model_sha256"]}', flush=True)
    if args.audit_only:
        return

    def phase(name):
        atomic_json(out / 'phase.json', {'phase': name, 'updated_at': datetime.now(timezone.utc).isoformat()})
        print(f'PHASE {name}', flush=True)

    phase('detector_export')
    cache = out / 'detector_cache'
    subprocess.run([sys.executable, '-u', str(exporter), '--v2u4real-repo', str(repo),
                    '--model-dir', str(detector), '--dataset-dir', str(dataset / 'val'),
                    '--output', str(cache), '--device', 'cuda', '--num-workers', '2'], check=True)
    export_index = read_table(cache / 'export_index.csv', string_columns=('sequence_id', 'timestamp'))
    expected = {(p.name, ts) for p in sorted((dataset / 'val').iterdir()) if p.is_dir()
                for ts in complete_sensor_map(p, 1, 'ouster')}
    if export_index.duplicated(['sequence_id', 'timestamp']).any() or set(zip(export_index.sequence_id, export_index.timestamp)) != expected:
        raise ValueError('Detector export does not cover every expected test frame exactly once.')
    for row in export_index.itertuples():
        for agent in ('agent1', 'agent2'):
            for suffix in ('pred', 'score'):
                if not (cache / agent / f'{row.global_index:06d}_{suffix}.npy').is_file():
                    raise ValueError('Incomplete detector cache file set.')

    phase('canonical_test_tables')
    tables = out / 'tables'
    obs_path, gt_path = tables / 'observations.parquet', tables / 'ground_truth.parquet'
    table_outputs = [obs_path, gt_path, tables / 'frame_index.csv']
    cp = tables / 'complete.json'
    if not stage_ok(cp, signature, table_outputs, True):
        # Annotation conversion supplies GT and frame metadata only. Discard proxy observations.
        _, gt, frames = convert_annotations(dataset, 'val', 'ouster', .1, int(cfg['seed']), 10., 0., 20.)
        gt['split'] = 'test'
        frames['split'] = 'test'
        tables.mkdir(exist_ok=True)
        write_table(gt, gt_path)
        write_csv(frames, tables / 'frame_index.csv')
        subprocess.run([sys.executable, '-u', str(converter), '--frame-index', str(tables / 'frame_index.csv'),
                        '--export-index', str(cache / 'export_index.csv'), '--vehicle-npy', str(cache / 'agent1'),
                        '--uav-npy', str(cache / 'agent2'), '--ground-truth', str(gt_path),
                        '--output', str(tables), '--format', 'parquet', '--seed', str(cfg['seed'])], check=True)
        save_stage(cp, signature, table_outputs)
    obs = read_table(obs_path, string_columns=('sequence_id', 'timestamp', 'source_object_id'))
    audit_causal_velocities(obs, float(cfg['dataset']['frame_dt']))
    gt = read_table(gt_path, string_columns=('sequence_id', 'timestamp', 'object_id'))
    verify_roles(obs, gt, test_ids, bundle['training_sequences'])
    eval_signature = digest([signature, sha256_file(obs_path), sha256_file(gt_path)])
    atomic_json(out / 'test_table_audit.json', dict(n_sequences=len(test_ids), n_observations=len(obs),
                n_ground_truth=len(gt), split='test', overlap=[], eval_signature=eval_signature,
                observations_sha256=sha256_file(obs_path), ground_truth_sha256=sha256_file(gt_path)))
    codec = ObjectSemanticCodec(CodecConfig(**cfg['codec']))
    ecfg = tracking_cfg(cfg)
    model, features = bundle['model'], bundle['features']
    phase('frozen_predictor_test')
    weights = TaskUtilityWeights(fn=cfg['temporal_utility']['lambda_fn'], fp=cfg['temporal_utility']['lambda_fp'],
                                ids=cfg['temporal_utility']['lambda_id'], localization=cfg['temporal_utility']['lambda_localization'])
    label_cfg = TemporalLabelConfig(horizon_frames=5, gamma=.9)
    prediction_parts = []
    for seq in test_ids:
        path = out / 'predictor' / f'{seq}.csv.gz'
        cp = out / 'predictor' / f'{seq}.json'
        if not stage_ok(cp, eval_signature, [path], True):
            print(f'External predictor sequence {seq}', flush=True)
            labels = build_temporal_labels_for_sequence(obs, gt, cfg, codec, weights, seq, label_cfg)
            components = model.predict_components(labels[features])
            prediction = labels[['sequence_id', 'frame_id', 'frame_candidate_index', 'temporal_utility']].copy()
            for col in components:
                prediction[col] = components[col].to_numpy()
            write_csv(prediction, path)
            save_stage(cp, eval_signature, [path])
        prediction_parts.append(pd.read_csv(path))
    predictions = pd.concat(prediction_parts, ignore_index=True)
    validity = evaluate_submission_predictions(predictions.temporal_utility.to_numpy(),
                  predictions.prediction.to_numpy(), predictions.beneficial_probability.to_numpy())
    write_csv(pd.DataFrame([validity]), out / 'external_predictor_metrics.csv')
    write_csv(per_sequence_validity(predictions), out / 'external_predictor_by_sequence.csv')
    write_csv(predictions, out / 'external_predictor_predictions.csv.gz')

    phase('tracking_grid')
    baselines = cfg['temporal_lock']['primary_competitors']
    primary = float(cfg['temporal_lock']['primary_rate_bps'])
    summaries, per_seq = [], []
    # Receiver-only is a diagnostic reference; primary/frontier use the four registered baselines.
    run_policy_checkpoint('receiver_only', None, obs, gt, cfg, codec, ecfg, out / 'replay', eval_signature, True)
    for rate in cfg['temporal_lock']['semantic_rate_sweep_bps']:
        for policy in ['temporal_tu', *baselines]:
            summary, sequence, _ = run_policy_checkpoint(
                policy, float(rate), obs, gt, cfg, codec, ecfg, out / 'replay', eval_signature, True,
                model=model if policy == 'temporal_tu' else None,
                features=features if policy == 'temporal_tu' else None)
            summaries.append(summary)
            per_seq.append(sequence)
    seq_table = pd.concat(per_seq, ignore_index=True)
    primary_ci = primary_bootstrap(seq_table, 'temporal_tu', baselines, primary, cfg)
    frontier_ci, support = frontier_bootstrap(seq_table, 'temporal_tu', baselines, cfg)
    exports = {'external_summary_all_rates.csv': pd.DataFrame(summaries),
               'external_sequence_metrics_all_rates.csv': seq_table,
               'external_primary_paired_CI.csv': primary_ci,
               'external_frontier_paired_CI.csv': frontier_ci,
               'external_frontier_support.csv': support}
    for name, table in exports.items():
        write_csv(table, out / name)
    predictor_pass = (validity['spearman'] >= cfg['submission_lock']['minimum_spearman']
                      and validity['auroc_beneficial'] >= cfg['submission_lock']['minimum_auroc'])
    result = dict(complete=True, external_status='previously_seen', role='test', official_split='val',
                  n_sequences=9, model_refit=False, model_unchanged=sha256_file(model_path) == registration['model_sha256'],
                  predictor=validity, predictor_gate='PASS' if predictor_pass else 'FAIL',
                  primary_gates=ci_pass(primary_ci, 'AMOTA', baselines, 9),
                  frontier_gates=ci_pass(frontier_ci, 'normalized_achieved_frontier_AMOTA', baselines),
                  limitations=LIMITATIONS, fresh_confirmatory=False, strict_causal_claim=False,
                  eval_signature=eval_signature)
    if not result['model_unchanged']:
        raise ValueError('Frozen model bytes changed during evaluation.')
    result['all_external_numerical_gates_pass'] = (predictor_pass and all(
        v == 'PASS' for key in ('primary_gates', 'frontier_gates') for v in result[key].values()))
    atomic_json(out / 'EXTERNAL_TEST_COMPLETE.json', result)
    lines = ['# Kết quả test model v1.5.2-r3', '',
             'Dữ liệu: 9 sequence official val, role test; model cuối huấn luyện trên 25 sequence development.',
             f"Predictor: {result['predictor_gate']}; Spearman={validity['spearman']:.6f}; AUROC={validity['auroc_beneficial']:.6f}.", '',
             '| Baseline | Primary AMOTA 140 bps | Frontier AMOTA |', '|---|---|---|']
    lines += [f"| {b} | {result['primary_gates'][b]} | {result['frontier_gates'][b]} |" for b in baselines]
    lines += ['', 'Frontier chỉ tính trên miền bitrate đạt được chung; xem external_frontier_support.csv để biết sequence bị loại.', '',
              'Hạn chế: tập test đã từng được xem ở thí nghiệm trước (previously_seen). Vận tốc r3 dùng sai phân lùi '
              'nhưng chưa bổ sung bù chuyển động ego giữa các frame; không kết luận fresh confirmation. '
              'Các gate development T0–T7 giữ nguyên.']
    (out / 'RESULTS.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    phase('complete')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
