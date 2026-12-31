import argparse
import ast
from contextlib import contextmanager
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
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
ARCHIVE = BASE.parent / 'comparaison_budgets'
SNAPSHOT = R1 / 'source_snapshot'
OLD = R1 / 'remaining/source_snapshot'
OUT = BASE / 'outputs'
STOP = BASE / 'STOP_AFTER_RUN'
FAILED = BASE / 'VALIDATION_FAILED'
LOCK = OUT / 'validation_lock.json'
MANIFEST = BASE / 'inputs_manifest.json'


def utc():
    return datetime.now(timezone.utc).isoformat()


def stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f')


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
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(clean(value), f, indent=2, ensure_ascii=False, allow_nan=False)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def cfg():
    return read(BASE / 'protocol.json')


def verify_inputs():
    manifest = read(MANIFEST)
    changed = [name for name, digest in manifest['files'].items()
               if not (ROOT / name).is_file() or sha(ROOT / name) != digest]
    if changed:
        raise RuntimeError('Protected/input files changed; no relock: ' + ', '.join(changed))
    return len(manifest['files'])


def verify():
    count = verify_inputs()
    if not LOCK.exists():
        raise RuntimeError('Successful validation lock required. Use run or validate, never worker directly.')
    lock = read(LOCK)
    if lock['manifest_sha256'] != sha(MANIFEST) or not lock.get('all_checks_passed'):
        raise RuntimeError('Validation lock does not match this preparation.')
    decision=read(OUT/'settings_frozen.json')
    if decision['manifest_sha256']!=sha(MANIFEST) or decision['settings']!=cfg()['methods_detail']:
        raise RuntimeError('Settings differ from the tested freeze')
    return count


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


def archived_result(family, profile, seed, method):
    path = ARCHIVE / 'outputs/results' / family / profile / f'seed{seed:02d}' / method / 'result.json'
    result = read(path)
    if result['status'] != 'ok':
        raise RuntimeError(f'Archived result is not successful: {path}')
    return result


def load_originals():
    sys.path.insert(0, str(OLD))
    sys.path.insert(0, str(SNAPSHOT))
    from experience_6 import benchmark_utils as helpers
    from methodes import copula_dv_method, keziou_method
    paths = [(helpers, OLD / 'experience_6/benchmark_utils.py'),
             (copula_dv_method, SNAPSHOT / 'methodes/copula_dv_method.py'),
             (keziou_method, SNAPSHOT / 'methodes/keziou_method.py')]
    for module, expected in paths:
        if Path(module.__file__).resolve() != expected.resolve():
            raise RuntimeError(f'Unexpected import {module.__file__}; expected {expected}')
    return helpers


def load_dataset(family, profile, seed):
    import numpy as np
    path = ARCHIVE / 'outputs/datasets' / family / profile / f'seed{seed:02d}.npz'
    digest = sha(path)
    references = [archived_result(family, profile, seed, m) for m in cfg()['methods']]
    if any(r['data_sha256'] != digest for r in references):
        raise RuntimeError(f'Archived methods do not share the exact dataset: {path}')
    with np.load(path, allow_pickle=False) as data:
        scenario = {k: data[k].copy() for k in ('S_np', 'X_np', 'A_true_np', 'A_eff_np')}
    if any(scenario[k].shape != (4000, 2) for k in ('S_np', 'X_np')):
        raise RuntimeError('Wrong dataset shape')
    if not all(np.isfinite(v).all() for v in scenario.values()):
        raise RuntimeError('Non-finite archived dataset')
    return scenario, references[0]['reference_parameter'], digest


def archive_comparison(task, measured, precision='mixed32'):
    previous = archived_result(*task)
    original = next(e for e in previous['endpoints'] if e['kind']=='fixed_updates')
    if not original['available']:
        raise RuntimeError('Archived fixed endpoint unavailable')
    ds=measured['SNR_dB']-original['SNR_dB']; da=measured['Amari']-original['Amari']
    dv=task[3]=='CopulaDV'
    limits=read(BASE/'validation.json')['DV_instrumentation']
    return dict(checked=True, comparison='new_minus_historical_fixed_endpoint',
        SNR_difference=ds, Amari_difference=da, reproduction_required=dv,
        passed=(abs(ds)<=limits['archive_SNR_atol_db'] and abs(da)<=limits['archive_Amari_atol']) if dv else True,
        scope='DV unchanged; Keziou orientation/step intentionally changed, no historical-score equality gate.')


def environment(allowed_pids=()):
    from launch_guard import guard
    smi = guard(allowed_pids)
    import torch
    if sys.version_info[:2] != (3, 10) or not torch.cuda.is_available():
        raise RuntimeError('Python 3.10 with CUDA required; no fallback.')
    if 'RTX 2060' not in torch.cuda.get_device_name(0):
        raise RuntimeError('RTX 2060 required')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return {'utc': utc(), 'python': sys.version, 'executable': sys.executable,
            'torch': torch.__version__, 'cuda': torch.version.cuda,
            'gpu': torch.cuda.get_device_name(0), 'threads': 1, 'pid': os.getpid(),
            'nvidia_smi': smi}


def environment_signature(info):
    return {k: info[k] for k in ('python', 'executable', 'torch', 'cuda', 'gpu', 'threads')}


def status():
    counts = {'ok': 0, 'error': 0, 'missing': 0}
    for task in tasks(cfg()):
        path = folder_for(*task) / 'result.json'
        counts['missing' if not path.exists() else ('ok' if read(path)['status'] == 'ok' else 'error')] += 1
    result = {'expected': 720, **counts, 'validated': LOCK.exists(),
              'validation_failed': FAILED.exists(), 'stop_requested': STOP.exists()}
    print(json.dumps(result, indent=2), flush=True)
    return counts


def block_on_stop():
    if FAILED.exists():
        raise RuntimeError('VALIDATION_FAILED present. Resolve the recorded failure before any retry; no automatic recovery.')
    if STOP.exists():
        raise RuntimeError('STOP_AFTER_RUN present. No validation or fit started.')


def failure_record(stage, exc, dest):
    value = {'utc': utc(), 'stage': stage, 'error': str(exc), 'traceback': traceback.format_exc()}
    save(dest / 'failure.json', value)
    STOP.touch(exist_ok=True)
    if stage == 'validation':
        FAILED.touch(exist_ok=True)
    return value


@contextmanager
def awake():
    if os.name != 'nt' or not ctypes.windll.kernel32.SetThreadExecutionState(0x80000001):
        raise RuntimeError('Temporary Windows sleep prevention failed')
    try:
        yield
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


def validate():
    block_on_stop()
    from launch_guard import guard
    guard()
    directory = OUT / 'validation' / stamp()
    directory.mkdir(parents=True)
    start = time.perf_counter()
    try:
        verify_inputs()
        with awake():
            with (directory / 'static_tests.log').open('x', encoding='utf-8') as log:
                subprocess.run([sys.executable, '-B', str(BASE / 'test_preparation.py'), '--parent-pid', str(os.getpid())], cwd=ROOT,
                               stdout=log, stderr=subprocess.STDOUT, check=True, timeout=120)
            if LOCK.exists():
                verify()
                with (directory / 'environment_check.log').open('x', encoding='utf-8') as log:
                    subprocess.run([sys.executable, '-B', str(BASE / 'validation.py'),
                        '--parent-pid', str(os.getpid()), '--output', str(directory), '--environment-only'],
                        cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=120)
                save(directory / 'result.json', {'utc': utc(), 'all_checks_passed': True,
                    'numerical_validation_reused': True, 'manifest_sha256': sha(MANIFEST),
                    'wall_seconds': time.perf_counter()-start})
                return
            with (directory / 'numerical_checks.log').open('x', encoding='utf-8') as log:
                subprocess.run([sys.executable, '-B', str(BASE / 'validation.py'),
                    '--parent-pid', str(os.getpid()), '--output', str(directory)], cwd=ROOT,
                    stdout=log, stderr=subprocess.STDOUT, check=True, timeout=3600)
        outcome = read(directory / 'numerical_result.json')
        if not outcome.get('all_checks_passed'):
            raise RuntimeError('Numerical validation did not report complete success')
        verify_inputs()
        save(OUT/'settings_frozen.json', dict(utc=utc(), settings=cfg()['methods_detail'],
            manifest_sha256=sha(MANIFEST), validation_directory=str(directory.relative_to(BASE)),
            provenance='Kaggle development followed by limited local transfer; no automatic re-tuning'))
        save(LOCK, {'utc': utc(), 'all_checks_passed': True, 'manifest_sha256': sha(MANIFEST),
                    'validation_directory': str(directory.relative_to(BASE)),
                    'environment': outcome['environment'], 'result_sha256': sha(directory / 'numerical_result.json')})
        save(directory / 'result.json', {'utc': utc(), 'all_checks_passed': True,
                    'wall_seconds': time.perf_counter()-start})
        print('VALIDATION OK. Every required test passed; training is now eligible.', flush=True)
    except Exception as exc:
        failure_record('validation', exc, directory)
        raise


def worker(family, max_fits, parent_pid):
    import gc
    block_on_stop()
    verify()
    info = environment((parent_pid,))
    if environment_signature(info) != environment_signature(read(LOCK)['environment']):
        raise RuntimeError('Environment differs from successful numerical validation')
    import numpy as np
    import torch
    from training import train, metrics, last_before
    from launch_guard import guard
    config = cfg()
    helpers = load_originals()
    session = OUT / 'sessions' / (stamp() + '_' + family)
    session.mkdir(parents=True)
    save(session / 'environment.json', info)
    start = time.perf_counter()
    from methodes._copula_utils import copula_param_from_kendall_tau
    parameter = copula_param_from_kendall_tau(family, config['kendall_tau'])
    warm = np.random.default_rng(231208992).normal(size=(config['N'], 2))
    for method in config['methods']:
        warm_result = train(warm, family, parameter, method, config, helpers,
                            min_updates=2, target_seconds=0)
        if not warm_result['complete']:
            raise RuntimeError('Independent warm-up is non-finite')
        del warm_result
        torch.cuda.empty_cache()
    done = 0
    for task in tasks(config):
        fam, profile, seed, method = task
        if fam != family:
            continue
        dest = folder_for(*task)
        if (dest / 'result.json').exists():
            if read(dest / 'result.json')['status'] != 'ok':
                raise RuntimeError(f'Existing unsuccessful result preserved: {task}. No retry.')
            continue
        if STOP.exists() or (max_fits is not None and done >= max_fits):
            break
        guard((parent_pid,))
        scenario, parameter, digest = load_dataset(fam, profile, seed)
        if parameter != copula_param_from_kendall_tau(fam, config['kendall_tau']):
            raise RuntimeError('Reference parameter differs from historical protocol')
        dest.mkdir(parents=True, exist_ok=True)
        attempt = stamp()
        identity = {'family': fam, 'profile': profile, 'seed': seed, 'method': method,
                    'reference_parameter': parameter, 'data_sha256': digest,
                    'protocol_sha256': sha(BASE / 'protocol.json'), 'manifest_sha256': sha(MANIFEST)}
        out = None
        start_fit = time.perf_counter()
        print(f'{utc()} START {fam}/{profile}/{seed}/{method}', flush=True)
        try:
            gc.collect()
            torch.cuda.empty_cache()
            with (dest / f'partial_{attempt}.jsonl').open('x', encoding='utf-8') as stream:
                out = train(scenario['X_np'], fam, parameter, method, config, helpers, trace_stream=stream)
            trace = dest / f'trajectory_{attempt}.npz'
            with trace.open('xb') as stream:
                np.savez_compressed(stream, **{k: out[k] for k in ('B', 'times', 'transform', 'objective', 'bandwidths', 'memory')})
            fixed = config['methods_detail'][method]['fixed_updates']
            choices = [('fixed_updates', None, fixed if len(out['times']) > fixed else None)]
            choices += [('matched_time', budget, last_before(out['times'], budget)
                         if out['times'][-1] >= budget else None) for budget in config['budgets_seconds']]
            if method != 'CopulaDV':
                choices += [(f'diagnostic_updates_{n}', None, n if len(out['times'])>n else None) for n in (60,120)]
            endpoints = []
            for kind, budget, index in choices:
                available = index is not None and np.isfinite(out['B'][index]).all()
                row = {'kind': kind, 'budget_seconds': budget, 'available': bool(available),
                       'iteration': index, 'actual_method_seconds': float(out['times'][index]) if available else None}
                if available:
                    row.update(metrics(out, index, scenario, helpers, fam))
                    row.update(peak_allocated_bytes=int(out['memory'][index, 0]),
                               peak_reserved_bytes=int(out['memory'][index, 1]))
                endpoints.append(row)
            comparison = archive_comparison(task, endpoints[0]) if endpoints[0]['available'] else {'passed': False}
            valid = out['complete'] and all(e['available'] for e in endpoints) and comparison['passed']
            record = {**identity, 'utc': utc(), 'status': 'ok' if valid else 'incomplete',
                      'iterations': out['iterations'], 'method_seconds': out['method_seconds'],
                      'training_wall_seconds': out['wall_seconds'],
                      'total_case_wall_seconds': time.perf_counter()-start_fit,
                      'recording_overhead_seconds': out['wall_seconds']-out['method_seconds'],
                      'historical_reproduction': comparison, 'endpoints': endpoints,
                      'numerical_precision': out['numerical_precision'], 'query_block_rows': out['query_block_rows'],
                      'peak_allocated_bytes': int(out['memory'][-1, 0]),
                      'peak_reserved_bytes': int(out['memory'][-1, 1]),
                      'trace': str(trace.relative_to(BASE)),
                      'source_dependence': helpers.summarize_source_dependence(scenario['S_np'])}
            save(dest / 'result.json', record)
            if not valid:
                raise RuntimeError(f'Incomplete fit or precision/reproduction gate failed: {comparison}')
            done += 1
            print(f'{utc()} DONE {method}: {out["iterations"]} updates, {out["method_seconds"]:.3f}s.', flush=True)
        except Exception as exc:
            error = {**identity, 'utc': utc(), 'status': 'error', 'traceback': traceback.format_exc()}
            save(dest / f'error_{attempt}.json', error)
            if not (dest / 'result.json').exists():
                save(dest / 'result.json', error)
            STOP.touch(exist_ok=True)
            raise
        finally:
            del out
            gc.collect()
            torch.cuda.empty_cache()
    save(session / 'end.json', {'utc': utc(), 'new_successes': done,
         'elapsed_wall_seconds': time.perf_counter()-start, 'protected_unchanged': verify()})


def run(max_fits=None):
    block_on_stop()
    validate()
    from launch_guard import guard
    directory = OUT / 'launches' / stamp()
    directory.mkdir(parents=True)
    before = status()['ok']
    start = time.perf_counter()
    try:
        with awake():
            for family in cfg()['families']:
                if STOP.exists():
                    break
                guard()
                remaining = None if max_fits is None else max_fits - (status()['ok']-before)
                if remaining is not None and remaining <= 0:
                    break
                if not any(t[0] == family and not (folder_for(*t) / 'result.json').exists() for t in tasks(cfg())):
                    continue
                command = [sys.executable, '-B', '-u', str(BASE / 'experiment.py'), 'worker',
                           '--family', family, '--parent-pid', str(os.getpid())]
                if remaining is not None:
                    command += ['--max-fits', str(remaining)]
                with (directory / f'{family}.log').open('x', encoding='utf-8') as log:
                    subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                   check=True, timeout=4*3600)
                verify()
            counts = status()
            if counts['error']:
                raise RuntimeError('Unsuccessful results preserved; campaign halted')
            if not counts['missing'] and not STOP.exists():
                from analysis import analyze
                print('ANALYSIS:', analyze(), flush=True)
        save(directory / 'end.json', {'utc': utc(), 'counts': counts,
                    'wall_seconds': time.perf_counter()-start, 'protected_unchanged': verify()})
    except Exception as exc:
        failure_record('campaign', exc, directory)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['status', 'validate', 'run', 'worker', 'analyze'])
    parser.add_argument('--max-fits', type=int)
    parser.add_argument('--family', choices=['gaussian', 'amh', 'gumbel'])
    parser.add_argument('--parent-pid', type=int)
    args = parser.parse_args()
    if args.max_fits is not None and args.max_fits < 1:
        parser.error('--max-fits must be positive')
    if args.command == 'status':
        status()
    elif args.command == 'validate':
        validate()
    elif args.command == 'run':
        run(args.max_fits)
    elif args.command == 'worker':
        if not args.family or args.parent_pid != os.getppid():
            parser.error('worker requires the actual parent supervisor; use run')
        worker(args.family, args.max_fits, args.parent_pid)
    else:
        from launch_guard import guard
        guard()
        verify()
        from analysis import analyze
        print(analyze())


if __name__ == '__main__':
    main()
