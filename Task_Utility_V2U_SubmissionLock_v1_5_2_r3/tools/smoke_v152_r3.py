#!/usr/bin/env python3
"""Small synthetic T0-T7, resume and artifact checks; not scientific evidence."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import pandas as pd
import yaml

from run_task_utility_fixture import build_tables

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from rba_v2u.causal_observations import causal_detector_velocities


def main():
    work = Path(tempfile.mkdtemp(prefix='submission_v152_r3_smoke_'))
    op, gp = build_tables(work)
    obs, gt = pd.read_csv(op), pd.read_csv(gp)
    first = obs.sequence_id.iloc[0]
    obs = obs[(obs.sequence_id == first) & (obs.frame_id < 3)]
    obs = causal_detector_velocities(obs)
    gt = gt[(gt.sequence_id == first) & (gt.frame_id < 3)]
    pd.concat([obs.assign(sequence_id=f'smoke_{i:02d}', split='train' if i < 15 else 'val')
               for i in range(25)], ignore_index=True).to_csv(work / 'observations.csv', index=False)
    pd.concat([gt.assign(sequence_id=f'smoke_{i:02d}', split='train' if i < 15 else 'val')
               for i in range(25)], ignore_index=True).to_csv(work / 'ground_truth.csv', index=False)
    cfg = yaml.safe_load((ROOT / 'configs/task_utility_submission_lock_v1_5_2_r3.yaml').read_text())
    cfg['submission_predictor']['n_estimators'] = 8
    cfg['submission_predictor']['n_jobs'] = 1
    cfg['submission_predictor']['direct_max_iter'] = 8
    cfg['temporal_lock']['semantic_rate_sweep_bps'] = [100, 140, 300, 900]
    cfg['channel']['delay_sweep_ms'] = [0, 300]
    cfg['channel']['packet_loss_sweep'] = [0., .3]
    (work / 'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    command = [sys.executable, '-u', str(ROOT / 'tools/run_submission_lock_pipeline.py'),
               '--config', str(work / 'config.yaml'), '--observations', str(work / 'observations.csv'),
               '--ground-truth', str(work / 'ground_truth.csv'), '--output', str(work / 'output')]
    env = dict(os.environ)
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[name] = '1'
    print(f'Synthetic output: {work}', flush=True)
    with (work / 'run.log').open('w') as log:
        subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        fitted = [work / 'output/T2_submission_predictor/submission_temporal_model.joblib',
                  *sorted((work / 'output/T5_crossfit').glob('fold_*/submission_model.joblib'))]
        before = {str(p): (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest()) for p in fitted}
        subprocess.run(command + ['--resume'], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        after = {str(p): (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest()) for p in fitted}
        if len(fitted) != 6 or before != after:
            raise AssertionError('Resume unexpectedly rewrote fitted models')
        for relative in ['T2_submission_predictor/T2_branch_metrics.csv', 'T5_crossfit/T5_OOF_branch_metrics.csv']:
            table = pd.read_csv(work / 'output' / relative)
            if len(table) != 6 or table.loc[table.used_for_gate, 'branch'].tolist() != ['risk_ensemble']:
                raise AssertionError(f'Invalid branch diagnostics: {relative}')
        outer = pd.read_csv(work / 'output/T5_crossfit/T5_fold_manifest.csv')
        for fold in range(5):
            audit = json.loads((work / f'output/T5_crossfit/fold_{fold}/shrinkage_audit.json').read_text())
            forbidden = set(outer[outer.fold == fold].sequence_id)
            if forbidden & set(audit['training_sequences']):
                raise AssertionError('Outer test sequence entered ensemble fitting')
            for inner in audit['folds']:
                if (set(inner['train_sequences']) & set(inner['held_out_sequences'])
                        or forbidden & (set(inner['train_sequences']) | set(inner['held_out_sequences']))):
                    raise AssertionError('Nested sequence separation violated')
        decision = json.loads((work / 'output/TEMPORAL_LOCK_COMPLETE.json').read_text())
        if decision['version'] != '1.5.2-r3' or decision['submission_patch_version'] != '1.5.2-r3':
            raise AssertionError('Wrong release metadata')
        subprocess.run([sys.executable, str(ROOT / 'tools/collect_submission_artifacts.py'),
                        '--run-root', str(work / 'output'), '--output', str(work / 'send')],
                       cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    result = {'synthetic_only': True, 'full_T0_T7': 'PASS', 'resume_models_unchanged': True,
              'branch_diagnostics': 'PASS', 'collector': 'PASS', 'directory': str(work)}
    (ROOT / 'work_real').mkdir(exist_ok=True)
    (ROOT / 'work_real/v152_r3_smoke_verification.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
