from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback
import uuid
import xml.etree.ElementTree as ET

sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
CODE = ROOT / 'article5_2/article5_2'
OUT = BASE / 'outputs'
STOP = BASE / 'STOP_AFTER_RUN'
LEASE = BASE / 'RUNNING.lock'
PROTOCOL = BASE / 'protocol.json'
FREEZE = BASE / 'freeze.json'


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def config():
    return read_json(PROTOCOL)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def utc():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def token():
    return time.strftime('%Y%m%dT%H%M%S', time.gmtime()) + '_' + uuid.uuid4().hex[:8]


def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (tuple, list)):
        return [jsonable(v) for v in obj]
    if hasattr(obj, 'tolist'):
        return jsonable(obj.tolist())
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def write_new(path, obj):
    path = Path(path)
    if not path.resolve().is_relative_to(BASE):
        raise RuntimeError('Output outside the new campaign folder')
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(str(path))
    tmp = path.with_name(path.name + '.partial_' + uuid.uuid4().hex)
    with tmp.open('x', encoding='utf-8') as f:
        json.dump(jsonable(obj), f, indent=2, ensure_ascii=False, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.rename(path)


def fingerprint():
    return {'protocol_sha256': sha(PROTOCOL), 'freeze_sha256': sha(FREEZE)}


def verify_hashes():
    manifest = read_json(FREEZE)
    errors = []
    for section in ('protected', 'campaign'):
        for relative, expected in manifest[section].items():
            p = ROOT / relative
            if not p.is_file() or sha(p) != expected:
                errors.append(relative)
    if errors:
        raise RuntimeError('Frozen files changed or missing:\n' + '\n'.join(errors))
    return fingerprint()


def runtime_environment():
    c = config()['execution']
    if os.name != 'nt' or sys.version_info[:2] != (3, 10):
        raise RuntimeError('This protocol requires Windows and Python 3.10')
    if Path(sys.executable).resolve() != Path(c['python']).resolve():
        raise RuntimeError('Use the same Python interpreter as the other R1 campaigns')
    for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[var] = str(c['cpu_threads'])
    sys.path.insert(0, str(CODE))
    import numpy as np
    import torch
    import scipy
    import sklearn
    torch.set_num_threads(c['cpu_threads'])
    torch.set_num_interop_threads(c['torch_interop_threads'])
    torch.set_float32_matmul_precision(c['torch_float32_matmul_precision'])
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable: no silent CPU substitution is permitted')
    gpu = torch.cuda.get_device_name(0)
    if c['gpu_contains'] not in gpu:
        raise RuntimeError('Unexpected GPU: ' + gpu)
    info = {'python': sys.version, 'executable': sys.executable, 'numpy': np.__version__,
            'torch': torch.__version__, 'scipy': scipy.__version__, 'sklearn': sklearn.__version__,
            'gpu': gpu, 'cuda': torch.version.cuda, 'threads': torch.get_num_threads(),
            'matmul_precision': torch.get_float32_matmul_precision()}
    return np, torch, info


def no_competing_campaign():
    smi = subprocess.run(['nvidia-smi', '-q', '-x'], capture_output=True, text=True, check=True)
    own = os.getpid()
    ps = ("$ErrorActionPreference='Stop'; Get-CimInstance Win32_Process | "
          'Select-Object ProcessId,Name,CommandLine | ConvertTo-Json -Compress')
    check = subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', ps],
                           capture_output=True, text=True, check=True)
    rows = json.loads(check.stdout) if check.stdout.strip() else []
    if isinstance(rows, dict):
        rows = [rows]
    by_pid = {int(r['ProcessId']): r for r in rows}
    desktop = {'shellhost.exe','explorer.exe','crossdeviceresume.exe','searchhost.exe',
               'startmenuexperiencehost.exe','shellexperiencehost.exe','lockapp.exe',
               'msedgewebview2.exe','textinputhost.exe','whatsapp.root.exe',
               'widgetboard.exe','code.exe','phoneexperiencehost.exe',
               'applicationframehost.exe','systemsettings.exe','msedge.exe','chrome.exe',
               'firefox.exe','dwm.exe','runtimebroker.exe','tabtip.exe'}
    for proc in ET.fromstring(smi.stdout).findall('.//process_info'):
        pid = int(proc.findtext('pid'))
        if pid == own or pid not in by_pid:
            continue
        name = by_pid[pid]['Name'].lower()
        kind = (proc.findtext('type') or '').strip()
        if kind == 'G' or (kind == 'C+G' and name in desktop):
            continue
        raise RuntimeError('GPU already used by another process: pid=%d name=%s type=%s' % (pid,name,kind))
    other = [r for r in rows if int(r['ProcessId']) != own and
             re.match(r'^(python|pythonw|octave|matlab)', r['Name'], re.I) and
             ('article5_2' in (r.get('CommandLine') or '') or
              re.search(r'[\\/]R1[\\/]', r.get('CommandLine') or '', re.I)) and not
             ('run_table4.py' in (r.get('CommandLine') or '') and
              re.search(r'\s(?:status|plan)(?:\s|$)', r.get('CommandLine') or ''))]
    if other:
        raise RuntimeError('Another project calculation is active:\n' + json.dumps(other, indent=2))


def load_data(seed, np):
    p = ROOT / config()['datasets'].format(seed=seed)
    with np.load(p, allow_pickle=False) as z:
        X, S, A = (z[k].copy() for k in ('X_np', 'S_np', 'A_eff_np'))
        if 'theta' in z.files and abs(float(z['theta']) - .9) > 1e-14:
            raise RuntimeError('Dataset theta differs from 0.9')
    if X.shape != (4000, 2) or S.shape != X.shape or A.shape != (2, 2):
        raise RuntimeError('Unexpected dimensions in ' + str(p))
    if not all(np.isfinite(v).all() for v in (X, S, A)):
        raise RuntimeError('Non-finite cached data')
    if not np.allclose(X - X.mean(0), (S - S.mean(0)) @ A.T, atol=1e-10, rtol=1e-10):
        raise RuntimeError('Cached mixture/source/effective-matrix relation is inconsistent')
    return X, S, A, sha(p)


def existing_rows():
    p = config()
    with (ROOT / p['existing_results']).open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    expected = {(m, s) for m in p['existing_methods'] for s in p['seeds']}
    keys = [(r['method'], int(r['seed'])) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise RuntimeError('Existing Table4 does not contain exactly 6 x 20 unique cases')
    if not all(math.isfinite(float(r[k])) for r in rows for k in ('SNR', 'Amari')):
        raise RuntimeError('Invalid existing recovery metric')
    return rows


def check_existing_provenance(seed, digest):
    folders = [ROOT / f'R1/outputs/runs/D2_seed{seed}_Keziou_full_b1024_h128_lr1.0_p0.8']
    folders += [ROOT / f'R1/remaining/outputs/core/theta_D2_seed{seed}_DV_theta{theta}_h128_norm1'
                for theta in ('0.9', '0.0')]
    for folder in folders:
        r = read_json(folder / 'result.json')
        if r['status'] != 'ok' or r['dataset_sha256'] != digest:
            raise RuntimeError('Existing separator has incompatible dataset: ' + str(folder))


def validate():
    frozen = verify_hashes()
    no_competing_campaign()
    np, torch, env = runtime_environment()
    existing_rows()
    for seed in config()['seeds']:
        *_, digest = load_data(seed, np)
        check_existing_provenance(seed, digest)
    for m in config()['methods'].values():
        getattr(importlib.import_module(m['module']), m['function'])
    lock = OUT / 'validation_lock.json'
    if lock.exists():
        if read_json(lock)['fingerprint'] != frozen:
            raise RuntimeError('Validation lock mismatch; relocking is not supported')
    else:
        write_new(lock, {'fingerprint': frozen, 'environment': env, 'utc': utc(), 'fits_run': 0})
    print('Validation OK: 20 archived datasets, 120 existing rows; no fit executed.', flush=True)


def result_path(method, seed):
    return OUT / 'runs' / method / ('seed%02d.json' % seed)


def state(method, seed, frozen):
    p = result_path(method, seed)
    if not p.exists():
        return 'pending'
    r = read_json(p)
    if r['fingerprint'] != frozen or r['method_key'] != method or r['seed'] != seed:
        raise RuntimeError('Incompatible saved result: ' + str(p))
    if r['status'] == 'ok':
        a = OUT / r['artifact']
        if not a.is_file() or sha(a) != r['artifact_sha256']:
            raise RuntimeError('Missing or changed saved separator: ' + str(a))
    return r['status']


def status():
    p, frozen = config(), verify_hashes()
    totals = {'ok': 0, 'error': 0, 'pending': 0}
    for key in p['method_order']:
        counts = dict.fromkeys(totals, 0)
        for seed in p['seeds']:
            s = state(key, seed, frozen)
            counts[s] += 1
            totals[s] += 1
        print(p['methods'][key]['label'] + ': ' + json.dumps(counts))
    print('NEW FITS: ' + json.dumps(totals))
    print('EXISTING TABLE4: 120 rows reused; full table requires 220 rows (11 methods x 20).')


def worker(method, seed, attempt):
    started = time.perf_counter()
    p, frozen = config(), verify_hashes()
    if method not in p['methods'] or seed not in p['seeds']:
        raise ValueError('Unknown method or seed')
    target = result_path(method, seed)
    if target.exists():
        raise FileExistsError(str(target))
    m = p['methods'][method]
    rec = {'method_key': method, 'method': m['label'], 'seed': seed, 'fingerprint': frozen,
           'attempt': attempt, 'started_utc': utc(), 'hyperparameters': m['config'],
           'source': 'new_fit', 'source_scores_used_for_selection': False}
    try:
        np, torch, env = runtime_environment()
        metrics_lib = importlib.import_module('experience_2.benchmark_utils')
        func = getattr(importlib.import_module(m['module']), m['function'])
        X, S, A, digest = load_data(seed, np)
        rec.update(dataset_sha256=digest, environment=env)
        if m['device'] == 'cuda':
            torch.cuda.synchronize()
        operational_start = time.perf_counter()
        if m['whiten']:
            Xi, Ai, whitener, _ = metrics_lib.whiten_observations_np(X, A)
        else:
            Xi, Ai, whitener = X, A, np.eye(2)
        kwargs = dict(m['config'])
        if method == 'radical':
            kwargs['seed'] = seed
        else:
            kwargs['device'] = 'cuda'
            kwargs['torch_seed'] = 42 if m['torch_seed'] == 'fixed_42' else seed
        call_start = time.perf_counter()
        if method == 'radical':
            result = func(Xi, **kwargs)
        else:
            result = func(Xi, S, **kwargs)
        if m['device'] == 'cuda':
            torch.cuda.synchronize()
        call_seconds = time.perf_counter() - call_start
        Y, W = np.asarray(result['Y']), np.asarray(result['W'])
        if Y.shape != S.shape or W.shape != (2, 2) or not np.isfinite(Y).all() or not np.isfinite(W).all():
            raise FloatingPointError('Invalid output shape or non-finite separator')
        metrics = metrics_lib.evaluate_method(m['label'], Y, W, S, Ai)
        if not all(math.isfinite(float(metrics[k])) for k in ('SNR(dB)', 'Amari', 'MSE', '|r|')):
            raise FloatingPointError('Non-finite metric')
        rec.update(metrics)
        rec['method_call_seconds'] = call_seconds
        rec['method_internal_seconds'] = float(result['elapsed'])
        rec['operational_seconds'] = time.perf_counter() - operational_start
        rec['condition_W_input_coordinates'] = float(np.linalg.cond(W))
        rec['sigma_min_W_input_coordinates'] = float(np.linalg.svd(W, compute_uv=False)[-1])
        rec['meta'] = result.get('meta', {})
        rec['history'] = {k: result[k] for k in ('history','loss_hist','mean_snr_hist','snr_hists') if k in result}
        artefact = OUT / 'artifacts' / method / ('seed%02d_%s.npz' % (seed, attempt))
        artefact.parent.mkdir(parents=True, exist_ok=True)
        with artefact.open('xb') as f:
            np.savez_compressed(f, W=W, W_standardized=W @ whitener, Y=Y, whitener=whitener)
        rec.update(artifact=artefact.relative_to(OUT).as_posix(), artifact_sha256=sha(artefact), status='ok')
    except Exception as exc:
        rec.update(status='error', error=repr(exc), traceback=traceback.format_exc())
        print(rec['traceback'], file=sys.stderr, flush=True)
    rec.update(finished_utc=utc(), worker_body_seconds=time.perf_counter() - started)
    write_new(target, rec)
    return 0 if rec['status'] == 'ok' else 1


def run():
    p, frozen = config(), verify_hashes()
    lock = OUT / 'validation_lock.json'
    if not lock.exists() or read_json(lock)['fingerprint'] != frozen:
        raise RuntimeError('Run validate first; no training has started')
    for key in p['method_order']:
        for seed in p['seeds']:
            if state(key, seed, frozen) == 'error':
                raise RuntimeError('An error result is retained. Stop and report; automatic retry is disabled.')
    if STOP.exists():
        print('STOP_AFTER_RUN exists: no fit started.')
        return 0
    no_competing_campaign()
    with LEASE.open('x', encoding='utf-8') as f:
        json.dump({'pid': os.getpid(), 'started_utc': utc()}, f)
    session = {'started_utc': utc(), 'pid': os.getpid(), 'fingerprint': frozen, 'completed': 0}
    session_id = token()
    start = time.perf_counter()
    child = None
    awake = None
    try:
        prevent_sleep = ctypes.windll.kernel32.SetThreadExecutionState
        prevent_sleep.argtypes = [ctypes.c_uint]
        prevent_sleep.restype = ctypes.c_uint
        awake = prevent_sleep(0x80000001)
        if not awake:
            raise OSError('Could not inhibit sleep temporarily; no fit started')
        for seed in p['seeds']:
            for key in p['method_order']:
                if STOP.exists():
                    session['state'] = 'stopped_after_fit'
                    return 0
                if state(key, seed, frozen) == 'ok':
                    continue
                verify_hashes()
                no_competing_campaign()
                attempt = token()
                log = OUT / 'logs' / ('%02d_%s_%s.log' % (seed, key, attempt))
                log.parent.mkdir(parents=True, exist_ok=True)
                cmd = [p['execution']['python'], '-B', '-u', str(Path(__file__).resolve()),
                       '_worker', '--method', key, '--seed', str(seed), '--attempt', attempt]
                print('START seed=%d method=%s -> %s' % (seed, key, log), flush=True)
                task_start = time.perf_counter()
                with log.open('x', encoding='utf-8') as handle:
                    child = subprocess.Popen(cmd, cwd=str(ROOT), stdout=handle, stderr=subprocess.STDOUT)
                    code = child.wait()
                    child = None
                write_new(OUT / 'timings' / (attempt + '.json'),
                          {'method_key': key, 'seed': seed, 'exit_code': code,
                           'wall_including_process_seconds': time.perf_counter() - task_start})
                if code or state(key, seed, frozen) != 'ok':
                    if not result_path(key, seed).exists():
                        write_new(result_path(key, seed), {'method_key': key, 'method': p['methods'][key]['label'],
                                  'seed': seed, 'fingerprint': frozen, 'status': 'error',
                                  'error': 'Worker failed; complete log: ' + str(log), 'exit_code': code})
                    STOP.touch(exist_ok=True)
                    raise RuntimeError('Campaign stopped after error. Full log: ' + str(log))
                session['completed'] += 1
                print('OK seed=%d method=%s' % (seed, key), flush=True)
        session['state'] = 'complete'
        verify_hashes()
        return 0
    except BaseException as exc:
        session.update(state='interrupted_or_error', error=repr(exc))
        if child is not None:
            child.terminate()
            child.wait()
        raise
    finally:
        if awake:
            prevent_sleep(0x80000000)
        session.update(finished_utc=utc(), wall_seconds=time.perf_counter() - start)
        write_new(OUT / 'sessions' / (session_id + '.json'), session)
        LEASE.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', nargs='?', default='plan', choices=['plan','validate','status','run','_worker'])
    parser.add_argument('--method')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--attempt')
    a = parser.parse_args()
    if a.command == 'plan':
        verify_hashes()
        print(json.dumps(config(), indent=2, ensure_ascii=False))
        return 0
    if a.command == 'validate':
        validate()
        return 0
    if a.command == 'status':
        status()
        return 0
    if a.command == 'run':
        return run()
    if not a.method or a.seed is None or not a.attempt:
        parser.error('_worker requires method, seed and attempt')
    return worker(a.method, a.seed, a.attempt)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise SystemExit(1)
