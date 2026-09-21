#!/usr/bin/env python3
"""Run the registered v1.5.2-r2 protocol with existing R4 detector exports."""
import argparse
import os
from pathlib import Path
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    data = root.parent / 'Task_Utility_V2U_RealHF_v1_3/work_real/R4_protocol_v2'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--observations', type=Path, default=data / 'observations.parquet')
    parser.add_argument('--ground-truth', type=Path, default=data / 'ground_truth.parquet')
    parser.add_argument('--output', type=Path, default=root / 'work_real/SUBMISSION_LOCK_v1_5_2_r2')
    parser.add_argument('--stop-after', choices=[f'T{i}' for i in range(8)], default='T7')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    cmd = [sys.executable, '-u', str(root / 'tools/run_submission_lock_pipeline.py'),
           '--config', str(root / 'configs/task_utility_submission_lock_v1_5_2_r2.yaml'),
           '--observations', str(args.observations.resolve()),
           '--ground-truth', str(args.ground_truth.resolve()),
           '--output', str(args.output.resolve()), '--stop-after', args.stop_after]
    if args.resume:
        cmd.append('--resume')
    os.execv(sys.executable, cmd)


if __name__ == '__main__':
    main()
