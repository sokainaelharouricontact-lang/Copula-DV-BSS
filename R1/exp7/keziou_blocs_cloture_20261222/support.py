import json
import math
from pathlib import Path
import subprocess
import time


class IntegrityError(RuntimeError):
    pass


class EnvironmentFailure(RuntimeError):
    pass


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)


def read_trace(path):
    path = Path(path)
    if not path.exists():
        return []
    data = path.read_bytes()
    lines = data.splitlines(keepends=True)
    records = []
    for index, line in enumerate(lines):
        try:
            row = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            if index == len(lines)-1 and not data.endswith(b'\n'):
                break
            raise IntegrityError(f'Invalid trace record: {path}:{index+1}')
        if not isinstance(row.get('step'), int) or row['step'] < 0:
            raise IntegrityError(f'Invalid step in {path}')
        if not math.isfinite(row['seconds']) or row['seconds'] < 0:
            raise IntegrityError(f'Invalid elapsed time in {path}')
        if records and (row['step'] <= records[-1]['step'] or row['seconds'] < records[-1]['seconds']):
            raise IntegrityError(f'Non-monotone trace in {path}')
        if not row['W'] or any(len(r) != len(row['W']) for r in row['W']):
            raise IntegrityError(f'Invalid separator shape in {path}')
        if not all(math.isfinite(v) for r in row['W'] for v in r):
            raise IntegrityError(f'Non-finite persisted separator in {path}')
        records.append(row)
    return records


def append_trace(stream, row):
    stream.write(json.dumps(row, allow_nan=False, separators=(',', ':'))+'\n')
    stream.flush()


def at_step(records, step):
    return next((row for row in records if row['step'] == step), None)


def at_time(records, budget, horizon=None):
    if budget is None or (horizon is not None and budget > horizon + 1e-10):
        return None
    return next((row for row in reversed(records) if row['seconds'] <= budget + 1e-12), None)


def first_hit(records, threshold, horizon):
    if horizon is None:
        return None
    return next((row['seconds'] for row in records
                 if row['seconds'] <= horizon and row['metrics']['SNR(dB)'] >= threshold), None)


def failure_kind(exc):
    if isinstance(exc, (IntegrityError, EnvironmentFailure, ImportError, NameError,
                        TypeError, KeyError, AttributeError, AssertionError, OSError, SyntaxError)):
        return 'fatal_error'
    return 'case_error'


def launch(command, cwd, log_path, timeout_seconds, env):
    begin = time.perf_counter()
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    with Path(log_path).open('x', encoding='utf-8') as log:
        try:
            child = subprocess.run(command, cwd=cwd, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, timeout=timeout_seconds)
            status = 'completed' if child.returncode == 0 else 'crashed'
            code = child.returncode
        except subprocess.TimeoutExpired as exc:
            log.write(f'\nSUPERVISOR TIMEOUT: {exc}\n')
            status, code = 'timeout', None
    return {'supervisor_status': status, 'returncode': code,
            'process_wall_seconds': time.perf_counter()-begin,
            'timeout_seconds': timeout_seconds}


def supervise_jobs(jobs, existing, execute, stop_requested=lambda: False):
    outcomes = []
    for job in jobs:
        if stop_requested():
            return outcomes, 'stopped'
        record = existing(job)
        reused = record is not None
        if record is None:
            record = execute(job)
        if record['status'] not in ('ok', 'case_error', 'timeout', 'crashed', 'fatal_error'):
            raise IntegrityError(f'Unrecognized case status: {record["status"]}')
        outcomes.append({'job': job, 'status': record['status'], 'reused': reused})
        if record['status'] == 'fatal_error':
            return outcomes, 'fatal_error'
    return outcomes, 'complete_with_failures' if any(o['status'] != 'ok' for o in outcomes) else 'complete'
