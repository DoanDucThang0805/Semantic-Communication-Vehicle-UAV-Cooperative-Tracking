#!/usr/bin/env python3
"""Resume the frozen real-data run and write hourly progress until process exit."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone

from review_submission_results import markdown, review

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'work_real'
RUN = WORK / 'SUBMISSION_LOCK_v1_5_2_r3'


def atomic_write(path, text):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(text, encoding='utf-8')
    temporary.replace(path)


def main():
    WORK.mkdir(exist_ok=True)
    with (WORK / 'v152_r3_supervisor.lock').open('w') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('A v1.5.2-r3 supervisor is already running.')
        env = dict(os.environ)
        for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
            env[name] = '1'
        started = datetime.now(timezone.utc).isoformat()
        with (WORK / 'v152_r3_run.log').open('a', buffering=1) as log:
            log.write(f'\nStarted frozen v1.5.2-r3 T0-T7: {started}\n')
            log.flush()
            child = subprocess.Popen([sys.executable, '-u', str(ROOT / 'tools/run_v152_r3.py'),
                                      '--resume', '--stop-after', 'T7'], cwd=ROOT, env=env,
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
            next_report = 0.
            while True:
                code = child.poll()
                if time.monotonic() >= next_report or code is not None:
                    state = {'supervisor_pid': os.getpid(), 'pipeline_pid': child.pid,
                             'started_at': started, 'checked_at': datetime.now(timezone.utc).isoformat(),
                             'process_state': 'running' if code is None else 'exited', 'exit_code': code,
                             'run_root': str(RUN), 'log': str(WORK / 'v152_r3_run.log')}
                    try:
                        report = review(RUN)
                        state['pdf_OOF_gate_status'] = report['pdf_OOF_gate_status']
                        state['fixed_validation_and_oof_status'] = report['fixed_validation_and_oof_status']
                        state['pipeline_complete'] = report['pipeline_complete']
                        atomic_write(WORK / 'v152_r3_progress_latest.md', markdown(report))
                    except Exception as error:
                        state['report_error'] = str(error)
                    atomic_write(WORK / 'v152_r3_run_status.json', json.dumps(state, indent=2))
                    with (WORK / 'v152_r3_hourly_progress.jsonl').open('a') as history:
                        history.write(json.dumps(state) + '\n')
                    next_report = time.monotonic() + 3600
                if code is not None:
                    return code
                try:
                    child.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    pass


if __name__ == '__main__':
    sys.exit(main())
