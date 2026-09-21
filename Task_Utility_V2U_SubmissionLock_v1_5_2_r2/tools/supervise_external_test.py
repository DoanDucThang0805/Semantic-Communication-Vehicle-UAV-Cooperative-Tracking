#!/usr/bin/env python3
"""Run frozen external evaluation to completion and record hourly progress."""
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
RUN = WORK / 'EXTERNAL_TEST_v152_r2_official_val'


def atomic(path, text):
    temporary = path.with_name('.' + path.name + '.tmp')
    temporary.write_text(text, encoding='utf-8')
    temporary.replace(path)


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def main():
    WORK.mkdir(exist_ok=True)
    with (WORK / 'external_test_supervisor.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit('External test supervisor already running.')
        env = dict(os.environ)
        for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
            env[name] = '1'
        started = datetime.now(timezone.utc).isoformat()
        with (WORK / 'external_test_run.log').open('a', buffering=1) as log:
            log.write(f'\nStarted frozen official-val test: {started}\n')
            log.flush()
            child = subprocess.Popen([sys.executable, '-u', str(ROOT / 'tools/run_frozen_external_test.py')],
                                     cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT)
            next_history = 0.
            while True:
                code = child.poll()
                cache = read_json(RUN / 'detector_cache/CP2_cache_report.json')
                phase = read_json(RUN / 'phase.json').get('phase', 'initial_audit')
                result = read_json(RUN / 'EXTERNAL_TEST_COMPLETE.json')
                state = dict(supervisor_pid=os.getpid(), pipeline_pid=child.pid,
                             started_at=started, checked_at=datetime.now(timezone.utc).isoformat(),
                             process_state='running' if code is None else 'exited', exit_code=code,
                             phase=phase, cached_frames=cache.get('n_cached_frames', 0), total_frames=2474,
                             predictor_sequences_done=len(list((RUN / 'predictor').glob('*.json'))),
                             replay_jobs_done=len(list((RUN / 'replay/checkpoints').glob('*.json'))),
                             replay_jobs_total=71, complete=bool(result.get('complete')),
                             output=str(RUN), log=str(WORK / 'external_test_run.log'))
                atomic(WORK / 'external_test_run_status.json', json.dumps(state, indent=2))
                lines = ['# Tiến độ test v1.5.2-r2', '',
                         f"Cập nhật UTC: {state['checked_at']}",
                         f"Tiến trình: {state['process_state']}; exit code: {code}; giai đoạn: {phase}.",
                         f"Detector: {state['cached_frames']}/2474 frame; predictor: {state['predictor_sequences_done']}/9 sequence; replay: {state['replay_jobs_done']}/71 lượt.",
                         'Dữ liệu: official val → role test, 9 sequence, previously_seen. Model đã khóa, không refit.',
                         'Bộ chuyển đổi kế thừa có dùng frame kế tiếp để tính vận tốc; kết quả không xác nhận tính nhân quả online.',
                         'Trạng thái cập nhật mỗi phút; lịch sử ghi mỗi giờ và khi kết thúc.',
                         'Nếu tiến trình lỗi, supervisor ghi exit code rồi dừng; không tự thử lại vô hạn.']
                atomic(WORK / 'external_test_progress_latest.md', '\n\n'.join(lines) + '\n')
                if time.monotonic() >= next_history or code is not None:
                    with (WORK / 'external_test_hourly_progress.jsonl').open('a') as history:
                        history.write(json.dumps(state) + '\n')
                    next_history = time.monotonic() + 3600
                if code is not None:
                    return code
                try:
                    child.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    pass


if __name__ == '__main__':
    sys.exit(main())
