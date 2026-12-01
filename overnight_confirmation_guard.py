"""Runtime-only supervision for the immutable directness confirmation.

Retries transport exit 75; does not change scientific code, cohort or thresholds.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import argparse
import ctypes
import hashlib
import json
import os
import signal
import sqlite3
import subprocess
import sys
import time

from filelock import FileLock, Timeout

ROOT = Path(__file__).resolve().parent
STUDY = ROOT/'results/real_research/directness_confirmation'
MAINTENANCE = ROOT/'results/project_maintenance'
STATE = MAINTENANCE/'overnight_confirmation_status.json'
MODULE = 'crystal_system.confirmation'


def write_status(**values):
    MAINTENANCE.mkdir(parents=True, exist_ok=True)
    values['updated_utc'] = datetime.now(timezone.utc).isoformat()
    values['helper_sha256'] = digest(__file__)
    if (STUDY/'protocol.json').exists(): values['protocol_sha256'] = digest(STUDY/'protocol.json')
    temporary = STATE.with_suffix('.tmp')
    temporary.write_text(json.dumps(values, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(STATE)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4*1024*1024), b''): h.update(block)
    return h.hexdigest()


def verify_complete():
    path = STUDY/'score_commit.json'
    if not path.exists(): return False
    receipt = json.loads(path.read_text(encoding='utf-8'))
    for section in ('artifacts', 'target_checkpoints'):
        for filename, expected in receipt[section].items():
            if digest(filename) != expected: raise ValueError('Completed result integrity check failed: '+filename)
    return True


def execution_state(flags):
    if os.name != 'nt': raise RuntimeError('This overnight launcher is for Windows.')
    api = ctypes.WinDLL('kernel32', use_last_error=True).SetThreadExecutionState
    api.argtypes = [ctypes.c_uint]; api.restype = ctypes.c_uint
    if api(flags) == 0: raise OSError(ctypes.get_last_error(), 'Could not request temporary sleep prevention.')


@contextmanager
def keep_awake():
    # System required; display may turn off and the desktop may be locked.
    execution_state(0x80000001)
    try: yield
    finally: execution_state(0x80000000)


def progress_fingerprint():
    paths = [STUDY/'input_checkpoints.sqlite3', STUDY/'cohorts_blind.json', STUDY/'prediction_lock.json',
             STUDY/'inference/baseline_refresh/final/is_gap_direct.jsonl', STUDY/'evaluation.json', STUDY/'score_commit.json']
    paths += list((STUDY/'inference/graph').glob('*.json'))
    paths += list((STUDY/'sealed_targets').glob('*.json'))
    result = []
    for path in paths:
        try:
            stat = path.stat(); result.append((str(path), stat.st_mtime_ns, stat.st_size))
        except FileNotFoundError: pass
    return tuple(sorted(result))


def progress_summary():
    result = {'target_checkpoints': len(list((STUDY/'sealed_targets').glob('*.json')))}
    db = STUDY/'input_checkpoints.sqlite3'
    if db.exists():
        try:
            with sqlite3.connect(db.resolve().as_uri()+'?mode=ro', uri=True, timeout=.2) as connection:
                n, accepted = connection.execute("select count(*),sum(case when json_extract(data,'$.accepted')=1 then 1 else 0 end) from decisions").fetchone()
            result.update(checked=n, accepted=accepted or 0)
        except sqlite3.Error: result['screening_database_busy'] = True
    return result


def stop_owned_child(process):
    if process.poll() is not None: return
    try:
        process.send_signal(signal.CTRL_BREAK_EVENT)
        process.wait(timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        # Only this launcher's own Popen child tree; never kill by executable name.
        taskkill = Path(os.environ.get('SystemRoot', r'C:\Windows'))/'System32/taskkill.exe'
        subprocess.run([str(taskkill), '/PID', str(process.pid), '/T', '/F'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        process.wait(timeout=20)


def classify_exit(code):
    return 'complete' if code == 0 else 'transport' if code == 75 else 'fatal'


def monitor(process, log_path, deadline, stall_seconds, *, clock=time.monotonic, sleep=time.sleep,
            fingerprint=progress_fingerprint, stop=stop_owned_child, status=write_status):
    previous = fingerprint(); changed = clock(); heartbeat = 0.
    while process.poll() is None:
        now = clock(); current = fingerprint()
        if current != previous: previous = current; changed = now
        if now >= deadline:
            stop(process); return 'deadline'
        if now-changed >= stall_seconds:
            stop(process); return 'stalled'
        if now-heartbeat >= 60:
            summary = progress_summary()
            status(status='running', worker_pid=process.pid, log=str(log_path), **summary)
            print('[running]', summary, flush=True); heartbeat = now
        sleep(5)
    return classify_exit(process.returncode)


def supervise(hours=24., stall_minutes=30., maximum_stall_restarts=3):
    MAINTENANCE.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic()+hours*3600; retries = 0; stalls = 0; process = None
    with FileLock(str(MAINTENANCE/'overnight_confirmation_guard.lock'), timeout=0), keep_awake():
        write_status(status='starting', max_hours=hours, stall_minutes=stall_minutes,
                     helper_sha256=digest(__file__), protocol_sha256=digest(STUDY/'protocol.json'))
        try:
            while time.monotonic() < deadline:
                if verify_complete():
                    write_status(status='complete', report=str(STUDY/'report.md'))
                    print('[complete]', STUDY/'report.md', flush=True); return 0
                # The old PowerShell run must be stopped before starting this launcher.
                try:
                    with FileLock(str(STUDY/'run.lock'), timeout=0): pass
                except Timeout:
                    write_status(status='waiting_for_existing_run', **progress_summary())
                    print('[waiting] Existing study process holds the lock. No duplicate worker started.', flush=True)
                    time.sleep(30); continue
                stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
                log_path = MAINTENANCE/f'overnight_confirmation_worker_{stamp}.log'
                env = {**os.environ, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONUTF8': '1'}
                with log_path.open('ab', buffering=0) as output:
                    process = subprocess.Popen([sys.executable, '-X', 'utf8', '-u', '-B', '-m', MODULE, 'all'],
                        cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT,
                        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
                    outcome = monitor(process, log_path, deadline, stall_minutes*60)
                if outcome == 'complete':
                    if not verify_complete(): raise ValueError('Worker returned success without a committed result.')
                    write_status(status='complete', report=str(STUDY/'report.md'), log=str(log_path))
                    print('[complete]', STUDY/'report.md', flush=True); return 0
                if outcome == 'deadline': break
                if outcome == 'fatal':
                    write_status(status='stopped_error', exit_code=process.returncode, log=str(log_path))
                    print('[stopped] Non-transport error. Checkpoints retained. Log:', log_path, flush=True)
                    return 1
                if outcome == 'stalled':
                    stalls += 1
                    if stalls > maximum_stall_restarts:
                        write_status(status='stopped_repeated_stall', log=str(log_path)); return 1
                retries += 1; delay = min(60*retries, 300, max(0., deadline-time.monotonic()))
                write_status(status='retrying', reason=outcome, retry=retries, delay_seconds=delay, log=str(log_path), **progress_summary())
                print('[retry]', outcome, '; resume same checkpoints in', int(delay), 'seconds.', flush=True)
                time.sleep(delay)
        except KeyboardInterrupt:
            if process is not None: stop_owned_child(process)
            write_status(status='stopped_by_user'); return 130
        except Exception as exc:
            if process is not None: stop_owned_child(process)
            write_status(status='stopped_error', error=str(exc)); raise
        write_status(status='time_limit_reached', **progress_summary())
        print('[time limit] Checkpoints retained for the next run.', flush=True); return 124


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hours', type=float, default=24.)
    p.add_argument('--stall-minutes', type=float, default=30.)
    args = p.parse_args()
    if not 0 < args.hours <= 72 or not 5 <= args.stall_minutes <= 180:
        p.error('Use 0 < hours <= 72 and 5 <= stall-minutes <= 180.')
    return supervise(args.hours, args.stall_minutes)


if __name__ == '__main__': raise SystemExit(main())
