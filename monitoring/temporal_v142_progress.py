"""Read-only hourly progress monitor; never changes the experiment artifacts."""
import argparse
from datetime import datetime, timedelta
import fcntl
import json
import os
from pathlib import Path
import time


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else None


def pipeline_alive(record):
    if not record:
        return False
    proc = Path('/proc') / str(record['pid'])
    try:
        state = (proc / 'stat').read_text().rsplit(')', 1)[1].split()[0]
        return state != 'Z' and 'run_temporal_lock_pipeline.py' in (proc / 'cmdline').read_text()
    except (FileNotFoundError, ProcessLookupError):
        return False


def snapshot(work):
    run = work / 'TEMPORAL_LOCK_v1_4_2'
    complete = read_json(run / 'TEMPORAL_LOCK_COMPLETE.json')
    record = read_json(work / 'v142_run_process.json')
    alive = pipeline_alive(record)
    completed = bool(complete and complete.get('complete'))
    status = complete.get('status', 'UNKNOWN') if completed else ('RUNNING' if alive else 'STOPPED_BEFORE_COMPLETION')
    count = lambda pattern: len(list(run.glob(pattern)))
    data = {
        'checked_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'status': status, 'pipeline_alive': alive,
        'T1_sequences': count('T1_temporal_labels/checkpoints/*.json'),
        'T2_complete': (run / 'T2_temporal_predictor/T2_checkpoint.json').exists(),
        'T3_replays': count('T3_validation_replay/checkpoints/*.json'),
        'T4_complete': (run / 'T4_validation_analysis/T4_oracle_headroom_recovery.csv').exists(),
        'T5_completed_folds': count('T5_crossfit/fold_*/fold_checkpoint.json'),
        'T5_learned_replays': count('T5_crossfit/fold_*/replay/checkpoints/*.json'),
        'T5_baseline_replays': count('T5_crossfit/baselines_all_sequences/checkpoints/*.json'),
        'T5_complete': (run / 'T5_crossfit/T5_OOF_tracking_metrics.csv').exists(),
        'T6_replays': count('T6_channel_stress/*/checkpoints/*.json'),
        'T7_complete': completed,
        'OOF_predictor': read_json(run / 'T5_crossfit/T5_OOF_predictor_validity.json'),
    }
    with (work / 'v142_run.log').open('rb') as stream:
        stream.seek(0, 2)
        stream.seek(max(0, stream.tell() - 5000))
        data['recent_log'] = stream.read().decode(errors='replace').splitlines()[-12:]
    return data


def report(data):
    text = [
        '# Tiến độ TemporalLock v1.4.2', '',
        f"Kiểm tra lúc: {data['checked_at']}",
        f"Trạng thái: **{data['status']}**", '',
        '| Bước | Tiến độ |', '|---|---|',
        f"| T1 | {data['T1_sequences']}/25 sequences |",
        f"| T2 | {'Xong' if data['T2_complete'] else 'Chưa xong'} |",
        f"| T3 | {data['T3_replays']}/72 replays |",
        f"| T4 | {'Xong' if data['T4_complete'] else 'Chưa xong'} |",
        f"| T5 | {data['T5_completed_folds']}/5 folds; {data['T5_learned_replays']}/70 learned replays; {data['T5_baseline_replays']}/56 baseline replays |",
        f"| T6 | {data['T6_replays']}/15 scenarios |",
        f"| T7 | {'Xong' if data['T7_complete'] else 'Chưa xong'} |", '',
        'Tiến độ chạy không đồng nghĩa với PASS khoa học.', '',
    ]
    if data.get('next_check_at'):
        text.append(f"Lần kiểm tra tiếp theo: {data['next_check_at']}")
    if data['OOF_predictor']:
        text.extend(['', 'OOF predictor:', '```json', json.dumps(data['OOF_predictor'], indent=2), '```'])
    text.extend(['', 'Log gần nhất:', '```', *data['recent_log'], '```', ''])
    return '\n'.join(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--interval', type=int, default=3600)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    if args.interval < 1:
        parser.error('interval must be positive')
    with (args.work / 'v142_hourly_monitor.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock.write(str(os.getpid()))
        lock.flush()
        while True:
            started = time.monotonic()
            data = snapshot(args.work)
            running = data['status'] == 'RUNNING'
            data['next_check_at'] = (datetime.now().astimezone() + timedelta(seconds=args.interval)).isoformat(timespec='seconds') if running and not args.once else None
            with (args.work / 'v142_hourly_progress.jsonl').open('a') as stream:
                stream.write(json.dumps(data, ensure_ascii=False) + '\n')
            path = args.work / 'v142_progress_latest.md'
            temporary = path.with_suffix('.tmp')
            temporary.write_text(report(data))
            temporary.replace(path)
            print(f"{data['checked_at']} {data['status']} next={data['next_check_at']}", flush=True)
            if args.once or not running:
                break
            time.sleep(max(0, args.interval - (time.monotonic() - started)))


if __name__ == '__main__':
    main()
