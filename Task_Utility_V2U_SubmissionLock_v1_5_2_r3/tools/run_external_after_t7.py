#!/usr/bin/env python3
"""Wait for a successful r3 T0-T7 run, then launch frozen role-test evaluation."""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'work_real'
RUN = WORK / 'SUBMISSION_LOCK_v1_5_2_r3'
COMPLETE = RUN / 'TEMPORAL_LOCK_COMPLETE.json'
MODEL = RUN / 'T7_paper_lock/T7_final_temporal_model.joblib'
STATE = WORK / 'r3_postrun_external_status.json'


def atomic_json(path, payload):
    temporary = path.with_name('.' + path.name + '.tmp')
    temporary.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    temporary.replace(path)


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def record(state, **extra):
    atomic_json(STATE, {
        'watcher_pid': os.getpid(), 'checked_at': datetime.now(timezone.utc).isoformat(),
        'state': state, 'development_run': str(RUN),
        'external_run': str(WORK / 'EXTERNAL_TEST_v152_r3_official_val'), **extra,
    })


def main():
    WORK.mkdir(exist_ok=True)
    with (WORK / 'r3_postrun_external.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('The r3 post-run external watcher is already running.')
        while True:
            development = read_json(WORK / 'v152_r3_run_status.json')
            done = read_json(COMPLETE)
            if (development.get('process_state') == 'exited'
                    and development.get('exit_code') not in (None, 0)):
                record('development_failed', development_exit_code=development.get('exit_code'))
                return int(development['exit_code'])
            if (development.get('process_state') == 'exited' and development.get('exit_code') == 0
                    and done.get('complete') is True and done.get('submission_patch_version') == '1.5.2-r3'
                    and MODEL.is_file()):
                break
            record('waiting_for_successful_T0_T7', development_process_state=development.get('process_state'),
                   pipeline_complete=bool(done.get('complete')))
            time.sleep(60)
        record('launching_external_role_test', development_status=done.get('status'))
        code = subprocess.call([sys.executable, '-u', str(ROOT / 'tools/supervise_external_test.py')],
                               cwd=ROOT, stdin=subprocess.DEVNULL)
        external = read_json(WORK / 'external_test_run_status.json')
        record('external_complete' if code == 0 and external.get('complete') else 'external_failed',
               external_exit_code=code, external_complete=bool(external.get('complete')))
        return code


if __name__ == '__main__':
    sys.exit(main())
