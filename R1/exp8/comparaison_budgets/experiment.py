import argparse
import ast
import csv
import ctypes
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback

os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
R1 = ROOT / 'R1'
SNAPSHOT = R1 / 'source_snapshot'
OLD = R1 / 'remaining/source_snapshot'
HISTORY = OLD / 'historical_results/table11_runs.csv'
OUT = BASE / 'outputs'
STOP = BASE / 'STOP_AFTER_RUN'
LOCK = OUT / 'lock.json'


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(clean(value), f, indent=2, allow_nan=False)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cfg():
    return read(BASE / 'protocol.json')


def protected():
    paths = set(BASE.glob('*.py')) | {BASE / 'protocol.json', HISTORY,
        OLD / 'historical_results/table11_published_summary.csv',
        R1 / 'remaining/protocol/extended.json', R1 / 'remaining/protocol/profiles.json'}
    paths.update(SNAPSHOT.rglob('*.py'))
    paths.update((OLD / 'experience_6').glob('*.py'))
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}


def verify():
    saved = read(LOCK)['files']
    now = protected()
    changed = sorted(k for k in set(saved) | set(now) if saved.get(k) != now.get(k))
    if changed:
        raise RuntimeError('Frozen files changed; no relock or execution: ' + ', '.join(changed))
    return len(saved)


def historical():
    with HISTORY.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    methods = {'Copula DV': 'CopulaDV', 'Keziou 2014 (matched copula)': 'Keziou_full'}
    return {(r['source_copula_family'], r['source_profile'], int(r['seed']), methods[r['Method']]): r
            for r in rows if r['Method'] in methods}


def tasks(config):
    for family in config['families']:
        for pi, profile in enumerate(config['profiles']):
            for seed in config['seeds']:
                methods = config['methods']
                offset = (pi * len(config['seeds']) + seed) % len(methods)
                for method in methods[offset:] + methods[:offset]:
                    yield family, profile, seed, method


def folder_for(family, profile, seed, method):
    return OUT / 'results' / family / profile / f'seed{seed:02d}' / method


def validate():
    config = cfg()
    planned = list(tasks(config))
    assert len(planned) == len(set(planned)) == config['expected_fits'] == 720
    assert config['N'] == 4000 and config['D'] == 2 and config['seeds'] == list(range(20))
    assert config['methods'] == ['CopulaDV', 'Keziou_full', 'Keziou_mini']
    previous = read(R1 / 'remaining/protocol/extended.json')
    assert config['budgets_seconds'] == previous['timing']['budgets_seconds']
    for p in BASE.glob('*.py'):
        ast.parse(p.read_text(encoding='utf-8'), filename=str(p))
    archived = historical()
    assert len(archived) == 120
    for family in config['families']:
        for profile in config['profiles']:
            for seed in range(5):
                for method in ('CopulaDV', 'Keziou_full'):
                    row = archived[(family, profile, seed, method)]
                    assert int(row['N_samples']) == 4000 and int(row['method_N_samples']) == 4000
                    assert 'whitened' in row['preprocess'] and row['status'] == 'ok'
                    assert abs(float(row['source_copula_kendall_tau']) - .3) < 1e-10
                    assert int(row['meta.num_epochs']) == config['methods_detail'][method]['fixed_updates']
                    if method == 'CopulaDV':
                        assert json.loads(row['meta.milestones']) == [300]
                        assert float(row['meta.batch_size']) == 1024 and float(row['meta.hidden_dim']) == 128
                    else:
                        assert float(row['meta.learning_rate']) == 1.0 and float(row['meta.schedule_power']) == .8
    if not LOCK.exists():
        save(LOCK, {'utc': utc(), 'files': protected(), 'planned_fits': planned,
                    'offline_validation_only': True, 'numerical_parity_pending': True})
    count = verify()
    print(f'OFFLINE VALIDATION OK: 240 cases, 720 fits, 120 historical rows checked, {count} frozen files.', flush=True)
    print('No fitting performed. Numerical update parity and CUDA warmup will occur only on run.', flush=True)


def status():
    config = cfg()
    counts = {'ok': 0, 'error': 0, 'incomplete': 0, 'missing': 0}
    for task in tasks(config):
        path = folder_for(*task) / 'result.json'
        key = read(path)['status'] if path.exists() else 'missing'
        counts[key if key in counts else 'error'] += 1
    print(json.dumps({'total_expected': 720, **counts, 'stop_requested': STOP.exists()}, indent=2), flush=True)
    return counts


def estimate():
    config = cfg()
    rows = historical().values()
    observed = {}
    for name in ('Copula DV', 'Keziou 2014 (matched copula)'):
        times = [float(r['time_total(s)']) for r in rows if r['Method'] == name]
        observed[name] = {'historical_mean_seconds': statistics.mean(times),
                          'historical_median_seconds': statistics.median(times), 'n': len(times)}
    seconds = config['expected_fits'] * max(config['budgets_seconds'])
    result = {'fits': config['expected_fits'], 'cases': config['expected_cases'],
              'budgets_from_each_trajectory': 3, 'nominal_method_seconds': seconds,
              'nominal_method_hours': seconds / 3600,
              'planning_wall_hours': config['planning_duration_hours'], 'historical': observed,
              'note': 'Not a measured campaign duration; extra recording, fixed endpoint overruns and checks are excluded from the nominal total.'}
    print(json.dumps(result, indent=2), flush=True)
    return result


def load_originals():
    sys.path.insert(0, str(OLD))
    sys.path.insert(0, str(SNAPSHOT))
    from experience_6 import benchmark_utils as helpers
    from experience_6.run_exp6_multi_copula import make_multi_copula_scenario_d2
    from methodes import copula_dv_method, keziou_method
    assert Path(helpers.__file__).resolve() == (OLD / 'experience_6/benchmark_utils.py').resolve()
    assert Path(copula_dv_method.__file__).resolve() == (SNAPSHOT / 'methodes/copula_dv_method.py').resolve()
    assert Path(keziou_method.__file__).resolve() == (SNAPSHOT / 'methodes/keziou_method.py').resolve()
    return helpers, make_multi_copula_scenario_d2


def historical_check(task, metrics, archive):
    if task not in archive:
        return {'checked': False}
    row = archive[task]
    ds = metrics['SNR_dB'] - float(row['SNR(dB)'])
    da = metrics['Amari'] - float(row['Amari'])
    return {'checked': True, 'SNR_difference': ds, 'Amari_difference': da,
            'passed': abs(ds) <= .01 and abs(da) <= 1e-6}


def worker(family, max_fits):
    import gc
    import numpy as np
    import torch
    from training import train, metrics, last_before, numerical_parity
    config = cfg()
    verify()
    if not torch.cuda.is_available() or 'RTX 2060' not in torch.cuda.get_device_name(0):
        raise RuntimeError('CUDA RTX 2060 required; no CPU fallback.')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    helpers, generator = load_originals()
    archive = historical()
    session = OUT / 'sessions' / f'{datetime.now(timezone.utc):%Y%m%dT%H%M%S_%f}_{family}'
    session.mkdir(parents=True)
    start_wall = time.perf_counter()
    save(session / 'environment.json', {'utc': utc(), 'python': sys.version, 'executable': sys.executable,
        'torch': torch.__version__, 'cuda': torch.version.cuda, 'GPU': torch.cuda.get_device_name(0),
        'threads': 1, 'family': family, 'pid': os.getpid()})
    local_config = {**config, 'families': [family]}
    save(session / 'numerical_checks.json', {'utc': utc(), 'checks': numerical_parity(local_config, helpers, 'cuda')})
    from methodes._copula_utils import copula_param_from_kendall_tau
    parameter = copula_param_from_kendall_tau(family, .3)
    warm = np.random.default_rng(221208992).normal(size=(4000, 2))
    for method in config['methods']:
        train(warm, family, parameter, method, config, helpers, min_updates=2, target_seconds=0)
        torch.cuda.empty_cache()
    done = 0
    current_case = None
    scenario = None
    for task in tasks(config):
        fam, profile, seed, method = task
        if fam != family:
            continue
        dest = folder_for(*task)
        if (dest / 'result.json').exists():
            if read(dest / 'result.json')['status'] != 'ok':
                print(f'PRESERVED FAILED FIT: {task}; no retry.', flush=True)
            continue
        if STOP.exists() or (max_fits is not None and done >= max_fits):
            break
        if (fam, profile, seed) != current_case:
            scenario = generator(n_samples=config['N'], source_profile=profile, seed=seed,
                                 cond_max=config['cond_max'], copula_family=fam, copula_kendall_tau=.3)
            current_case = (fam, profile, seed)
            data_dir = OUT / 'datasets' / fam / profile
            data_path = data_dir / f'seed{seed:02d}.npz'
            keys = ('S_np', 'X_np', 'A_true_np', 'A_eff_np')
            if data_path.exists():
                with np.load(data_path) as previous:
                    for key in keys:
                        if not np.array_equal(previous[key], scenario[key]):
                            raise RuntimeError(f'Dataset mismatch: {data_path}, {key}')
            else:
                data_dir.mkdir(parents=True, exist_ok=True)
                with data_path.open('xb') as f:
                    np.savez_compressed(f, **{key: scenario[key] for key in keys})
            data_hash = sha(data_path)
        dest.mkdir(parents=True, exist_ok=True)
        attempt = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f')
        parameters = {'family': fam, 'profile': profile, 'seed': seed, 'method': method,
                      'reference_parameter': float(scenario['copula_meta']['param']),
                      'data_sha256': data_hash, 'protocol_sha256': sha(BASE / 'protocol.json')}
        print(f'{utc()} START {fam}/{profile}/seed{seed:02d}/{method}', flush=True)
        out = None
        fit_wall = time.perf_counter()
        try:
            gc.collect()
            torch.cuda.empty_cache()
            free, total = torch.cuda.mem_get_info()
            out = train(scenario['X_np'], fam, parameters['reference_parameter'], method, config, helpers)
            trace_path = dest / f'trajectory_{attempt}.npz'
            with trace_path.open('xb') as f:
                np.savez_compressed(f, B=out['B'], times=out['times'], transform=out['transform'],
                                    objective=out['objective'], bandwidths=out['bandwidths'])
            endpoints = []
            fixed = config['methods_detail'][method]['fixed_updates']
            choices = [('fixed_updates', None, fixed if len(out['times']) > fixed else None)]
            choices += [('matched_time', budget, last_before(out['times'], budget)) for budget in config['budgets_seconds']]
            for kind, budget, index in choices:
                available = index is not None and np.isfinite(out['B'][index]).all()
                row = {'kind': kind, 'budget_seconds': budget, 'available': bool(available),
                       'iteration': index, 'actual_method_seconds': float(out['times'][index]) if available else None}
                if available:
                    row.update(metrics(out, index, scenario, helpers, fam))
                endpoints.append(row)
            check = historical_check(task, endpoints[0], archive) if endpoints[0]['available'] else {'checked': False}
            valid = out['complete'] and check.get('passed', True)
            record = {**parameters, 'utc': utc(), 'status': 'ok' if valid else 'incomplete',
                      'iterations': out['iterations'], 'method_seconds': out['method_seconds'],
                      'training_wall_seconds': out['wall_seconds'], 'total_case_wall_seconds': time.perf_counter()-fit_wall,
                      'recording_overhead_seconds': out['wall_seconds']-out['method_seconds'],
                      'historical_reproduction': check, 'endpoints': endpoints,
                      'free_gpu_bytes_before': free, 'total_gpu_bytes': total,
                      'trace': str(trace_path.relative_to(BASE)),
                      'source_dependence': helpers.summarize_source_dependence(scenario['S_np'])}
            save(dest / 'result.json', record)
            if not valid:
                raise RuntimeError(f'Incomplete fit or historical reproduction mismatch: {check}')
            done += 1
            print(f'{utc()} DONE {method}: {out["iterations"]} updates, {out["method_seconds"]:.2f} method s, {out["wall_seconds"]:.2f} wall s.', flush=True)
        except Exception:
            error = {**parameters, 'utc': utc(), 'status': 'error', 'traceback': traceback.format_exc()}
            save(dest / f'error_{attempt}.json', error)
            if not (dest / 'result.json').exists():
                save(dest / 'result.json', error)
            STOP.touch(exist_ok=True)
            raise
        finally:
            del out
            gc.collect()
            torch.cuda.empty_cache()
    unchanged = verify()
    save(session / 'end.json', {'utc': utc(), 'new_successes': done,
         'elapsed_wall_seconds': time.perf_counter()-start_wall, 'protected_unchanged': unchanged})


def assert_no_other_python():
    if os.name != 'nt':
        raise RuntimeError('This campaign is prepared for the Windows RTX 2060 workstation.')
    command = 'Get-Process -Name python,pythonw -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Id'
    p = subprocess.run(['powershell.exe', '-NoProfile', '-Command', command], capture_output=True, text=True)
    if p.returncode not in (0, 1):
        raise RuntimeError('Cannot check concurrent Python processes: ' + p.stderr)
    other = [int(v) for v in p.stdout.split() if v.isdigit() and int(v) != os.getpid()]
    if other:
        raise RuntimeError(f'Other Python process(es) active: {other}. Do not overlap timed campaigns.')
    query = subprocess.run(['nvidia-smi', '--query-gpu=name,utilization.gpu,memory.used', '--format=csv,noheader'],
                           check=True, capture_output=True, text=True)
    print('GPU before run:', query.stdout.strip(), flush=True)


def run(max_fits=None):
    verify()
    if STOP.exists():
        print('STOP_AFTER_RUN present; no training launched.', flush=True)
        return
    assert_no_other_python()
    if not ctypes.windll.kernel32.SetThreadExecutionState(0x80000001):
        raise RuntimeError('Temporary sleep prevention failed.')
    before = status()['ok']
    try:
        for family in cfg()['families']:
            remaining = None if max_fits is None else max_fits - (status()['ok'] - before)
            if STOP.exists() or (remaining is not None and remaining <= 0):
                break
            pending = [t for t in tasks(cfg()) if t[0] == family and not (folder_for(*t) / 'result.json').exists()]
            if not pending:
                continue
            args = [sys.executable, '-B', '-u', str(Path(__file__)), 'worker', '--family', family]
            if remaining is not None:
                args += ['--max-fits', str(remaining)]
            completed = subprocess.run(args, cwd=ROOT)
            if completed.returncode:
                STOP.touch(exist_ok=True)
                raise RuntimeError(f'Worker {family} stopped with code {completed.returncode}; see saved traceback.')
        counts = status()
        verify()
        if counts['missing'] == 0:
            from analysis import analyze
            print('ANALYSIS:', analyze(), flush=True)
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['validate', 'estimate', 'status', 'run', 'worker', 'analyze'])
    parser.add_argument('--family', choices=['gaussian', 'amh', 'gumbel'])
    parser.add_argument('--max-fits', type=int, help='Stop cleanly after this many new successful fits; resume with run.')
    args = parser.parse_args()
    if args.max_fits is not None and args.max_fits < 1:
        parser.error('--max-fits must be positive')
    if args.command == 'validate':
        validate()
    elif args.command == 'estimate':
        estimate()
    elif args.command == 'status':
        status()
    elif args.command == 'run':
        run(args.max_fits)
    elif args.command == 'worker':
        if args.family is None:
            parser.error('worker requires --family')
        worker(args.family, args.max_fits)
    else:
        verify()
        from analysis import analyze
        print(analyze())
