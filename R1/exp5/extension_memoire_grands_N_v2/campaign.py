import argparse
import csv
import ctypes
import os
from pathlib import Path
import sys
import time
import traceback

from runtime import (BASE, ROOT, R1, OUT, STOP, LOCK, cfg, sizes, utc, stamp, sha,
                     modules, source_study, case_path, warmup, gpu_memory,
                     peak_working_set, keziou_loop, dataset, validate_keziou)
from launch_guard import guard
from campaign_support import (read, save_new, IntegrityError, EnvironmentFailure,
                              append_trace, read_trace, at_step, at_time,
                              failure_kind, launch, supervise_jobs)


def protected():
    initial = read(BASE/'preparation/protected_before.json')
    names = [n for n in initial if not n.startswith('R1/SOUMISSION_R1/')]
    files = {ROOT/n for n in names}
    files.update(BASE.glob('*.py'))
    files.add(BASE/'protocol.json')
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(files)}


def verify():
    if not LOCK.exists():
        raise IntegrityError('Numerical validation not executed; run is locked.')
    record = read(LOCK)
    changed = [n for n, h in record['files'].items()
               if not (ROOT/n).is_file() or sha(ROOT/n) != h]
    if changed:
        raise IntegrityError('Protected files changed: '+repr(changed))
    return len(record['files'])


def endpoints(method, records, budgets=None):
    if method == 'dv':
        return {'fixed': at_step(records, cfg()['dv']['updates_fixed']),
                'extended': at_step(records, cfg()['dv']['updates_extended'])}
    budgets = budgets or {}
    horizon = records[-1]['seconds'] if records else None
    return {'fixed': at_step(records, cfg()['keziou']['updates_fixed']),
            'matched800': at_time(records, budgets.get('800'), horizon) if records else None,
            'matched1600': at_time(records, budgets.get('1600'), horizon) if records else None}


def get_budgets(n, seed, digest):
    path = case_path(n, seed, 'dv')
    if not path.exists():
        raise IntegrityError('The new paired DV result must precede Keziou; no archived-time fallback.')
    d = read(path)
    if d.get('dataset_sha256') != digest:
        if d.get('dataset_sha256') is None and not any(d.get('endpoints',{}).values()):
            return {}
        raise IntegrityError('DV/Keziou dataset hashes differ')
    return {key: d['endpoints'][label]['seconds']
            for key, label in (('800', 'fixed'), ('1600', 'extended'))
            if d.get('endpoints', {}).get(label) is not None}


def worker(n, seed, method, attempt):
    target = case_path(n, seed, method)
    if target.exists():
        raise IntegrityError('Existing result cannot be overwritten')
    attempt = Path(attempt)
    trace = attempt.with_suffix('.jsonl')
    meta = {'utc_start': utc(), 'N': n, 'seed': seed, 'method': method,
            'trace_path': str(trace.relative_to(ROOT)), 'pid': os.getpid()}
    state, error = 'ok', None
    try:
        verify()
        np, torch, kz, dv, bu = modules()
        dpath = OUT/'datasets'/f'N{n}_seed{seed:02d}.npz'
        with np.load(dpath) as data:
            x, ae = data['X'], data['A_eff']
        meta.update(dataset_sha256=sha(dpath), dtype=cfg()['dtype'],
                    torch_version=torch.__version__, gpu=torch.cuda.get_device_name(0))
        budgets = get_budgets(n, seed, meta['dataset_sha256']) if method == 'keziou' else {}
        meta['matched_budgets_seconds'] = budgets
        if method == 'keziou':
            source = case_path(n, seed, 'dv')
            meta['budget_source'] = {'path':str(source.relative_to(ROOT)), 'sha256':sha(source)}
        warmup(torch)
        free, total = torch.cuda.mem_get_info()
        meta.update(gpu_free_before_bytes=int(free), gpu_total_bytes=int(total),
                    baseline_allocated_bytes=int(torch.cuda.memory_allocated()),
                    baseline_reserved_bytes=int(torch.cuda.memory_reserved()))
        save_new(attempt.with_suffix('.meta.json'), meta)
        with trace.open('x', encoding='utf-8') as stream:
            emit = lambda row: append_trace(stream, row)
            if method == 'dv':
                from dv_trace import fit
                torch.cuda.synchronize()
                start = time.perf_counter()
                xw, _, q, _ = bu.whiten_observations_np(x, ae)
                preprocessing = time.perf_counter()-start
                meta['whitening_seconds'] = preprocessing
                fit(xw, q, dv, np, torch, cfg(), emit, gpu_memory, preprocessing)
            else:
                keziou_loop(np, torch, kz, x, cfg()['dtype'],
                            max(budgets.values(), default=0.0), emit=emit)
        meta['process_peak_working_set_bytes'] = peak_working_set()
        verify()
    except Exception as exc:
        state, error = failure_kind(exc), traceback.format_exc()
        print(error, file=sys.stderr, flush=True)
        try:
            if 'torch' in locals() and torch.cuda.is_available():
                meta['memory_at_failure'] = gpu_memory(torch)
        except Exception:
            pass
    records = read_trace(trace)
    save_new(target, {**meta, 'status': state, 'traceback': error,
        'utc_finish': utc(), 'endpoints': endpoints(method, records, meta.get('matched_budgets_seconds')),
        'last_completed_step': records[-1]['step'] if records else None})
    return 0 if state == 'ok' else (86 if state == 'fatal_error' else 1)


def validate():
    if LOCK.exists():
        print(f'Existing validation: {verify()} hashes OK; no repeat or relock.')
        return
    start = time.perf_counter()
    smi = guard()
    before = protected()
    validation_path = OUT/'validation'/f'{stamp()}.json'
    try:
        np, torch, kz, dv, bu = modules()
        evidence = validate_keziou(np, torch, kz, dv, bu)
        _, x, _, ae = source_study().make_case(0, 1000)
        xw, _, q, _ = bu.whiten_observations_np(x, ae)
        from dv_trace import fit
        records = []
        losses = fit(xw, q, dv, np, torch, cfg(), records.append, gpu_memory, 0.0)
        dv_checks = []
        for count in (800, 1600):
            original = dv.run_copula_dv(xw, S_np=None, device='cuda', num_epochs=count,
                batch_size=1024, hidden_dim=128, lr=.001, milestones=[300], critic_steps=1,
                torch_seed=42, copula_seed=1234, copula_family='fgm', copula_param=.9,
                return_best=False)
            got = np.asarray(at_step(records, count)['W'])
            w_error = float(np.max(np.abs(got-original['W']@q)))
            loss_error = float(np.max(np.abs(np.asarray(losses[:count])-original['loss_hist'])))
            if w_error > 1e-5 or loss_error > 1e-4:
                raise AssertionError(f'DV instrumentation parity failed: {count}, W={w_error}, loss={loss_error}')
            dv_checks.append({'updates': count, 'W_max_abs': w_error, 'loss_max_abs': loss_error})
        if protected() != before:
            raise IntegrityError('Inputs changed during validation')
        report = {'status': 'ok', 'utc': utc(), 'elapsed_seconds': time.perf_counter()-start,
                  'keziou': evidence, 'dv': dv_checks, 'nvidia_smi': smi}
        save_new(validation_path, report)
        save_new(LOCK, {'utc': utc(), 'files': before,
            'validation_report': str(validation_path.relative_to(ROOT)),
            'scope': 'Small-N numerical gates; not equivalence at every larger N.'})
        print('Validation OK. Campaign cases still unexecuted.')
    except Exception:
        if not validation_path.exists():
            save_new(validation_path, {'status': 'failed', 'traceback': traceback.format_exc(),
                                      'elapsed_seconds': time.perf_counter()-start, 'utc': utc()})
        raise


def execute(job):
    n, seed, method = job
    verify()
    guard()
    dpath = dataset(n, seed)
    token = f'{stamp()}_N{n}_seed{seed:02d}_{method}'
    attempt = OUT/'attempts'/token
    attempt.parent.mkdir(parents=True, exist_ok=True)
    log = OUT/'logs'/f'{token}.log'
    print(f'{utc()} N={n} seed={seed} {method}', flush=True)
    supervision = launch([sys.executable, '-B', str(BASE/'campaign.py'), '_worker',
        '--N', str(n), '--seed', str(seed), '--method', method, '--attempt', str(attempt)],
        ROOT, log, cfg()['failure']['worker_timeout_seconds'][method],
        {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONIOENCODING': 'utf-8'})
    save_new(attempt.with_suffix('.supervisor.json'), {**supervision,
             'log_path': str(log.relative_to(ROOT)), 'job': list(job)})
    path = case_path(n, seed, method)
    if not path.exists():
        meta_path = attempt.with_suffix('.meta.json')
        meta = read(meta_path) if meta_path.exists() else {}
        trace = attempt.with_suffix('.jsonl')
        records = read_trace(trace)
        state = 'timeout' if supervision['supervisor_status'] == 'timeout' else 'crashed'
        if supervision['returncode'] == 86:
            state = 'fatal_error'
        save_new(path, {**meta, 'N': n, 'seed': seed, 'method': method, 'utc_finish': utc(),
            'status': state, 'dataset_sha256': sha(dpath), 'supervision': supervision,
            'trace_path': str(trace.relative_to(ROOT)), 'log_path': str(log.relative_to(ROOT)),
            'traceback': log.read_text(encoding='utf-8', errors='replace'),
            'endpoints': endpoints(method, records, meta.get('matched_budgets_seconds'))})
    record = read(path)
    print(f'  {record["status"]}; completed checkpoints preserved; log: {log}', flush=True)
    return record


def run(stage, max_cases):
    verify()
    if STOP.exists():
        raise EnvironmentFailure('STOP_AFTER_RUN present; remove only on authorized resume.')
    guard()
    for path in (OUT/'results').glob('*.json'):
        if read(path)['status'] == 'fatal_error':
            raise IntegrityError(f'Unresolved fatal result retained: {path}')
    jobs, selected = [], 0
    for seed in cfg()['seeds']:
        for n in sizes(stage):
            pair = [(n, seed, m) for m in ('dv', 'keziou')]
            if all(case_path(*job).exists() for job in pair):
                continue
            if max_cases is not None and selected >= max_cases:
                break
            selected += 1
            jobs.extend(pair)
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.SetThreadExecutionState.argtypes = [ctypes.c_uint]
    kernel.SetThreadExecutionState.restype = ctypes.c_uint
    if not kernel.SetThreadExecutionState(0x80000001):
        raise ctypes.WinError(ctypes.get_last_error())
    start, state, outcomes = time.perf_counter(), 'interrupted', []
    error = None
    try:
        existing = lambda j: read(case_path(*j)) if case_path(*j).exists() else None
        outcomes, state = supervise_jobs(jobs, existing, execute, STOP.exists)
    except BaseException:
        error = traceback.format_exc()
        raise
    finally:
        kernel.SetThreadExecutionState(0x80000000)
        save_new(OUT/'sessions'/f'{stamp()}.json', {'utc': utc(), 'status': state,
            'elapsed_seconds': time.perf_counter()-start, 'outcomes': outcomes, 'error': error})
    print('Session:', state, '; use status, then analyze even with case failures.')
    if state == 'fatal_error':
        raise EnvironmentFailure('Fatal worker error retained; resolve before resuming. See case log.')


def status():
    total = errors = 0
    for n in sizes():
        good = bad = endpoints_fixed = 0
        for seed in cfg()['seeds']:
            for method in ('dv', 'keziou'):
                p = case_path(n, seed, method)
                if p.exists():
                    r = read(p)
                    good += r['status'] == 'ok'
                    bad += r['status'] != 'ok'
                    endpoints_fixed += r.get('endpoints', {}).get('fixed') is not None
        total += good+bad
        errors += bad
        print(f'N={n}: {good} ok, {bad} failures, {40-good-bad} pending; {endpoints_fixed}/40 fixed checkpoints')
    print(f'TOTAL: {total}/280 terminal records; {errors} failures retained')
    print('Validation:', 'completed; hashes need verification' if LOCK.exists() else 'NOT EXECUTED')
    print('STOP_AFTER_RUN:', STOP.exists())


def estimate():
    total = new = 0.
    print('Unmeasured extrapolation; DV1600=18s, Kz30=2.2183861099*(N/4000)^2')
    for n in sizes():
        k = 2.2183861099*(n/4000.)**2
        pair = 20*(18+max(k, 18))
        total += pair
        if n in cfg()['sizes_new']:
            new += pair
        print(f'N={n}: Keziou30 ~{k:.1f}s/case; 20 pairs ~{pair/60:.1f}min before overhead')
    print(f'Central total {total/3600:.2f}h; new N {new/3600:.2f}h. Planning all 3.5-6h, new 3-5h.')
    print('Keziou worker timeout 15min, DV 5min: resource safeguards, not expected durations.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['status', 'estimate', 'validate', 'run', 'analyze', '_worker'])
    parser.add_argument('--stage', choices=['all', 'control', 'new'], default='all')
    parser.add_argument('--max-cases', type=int)
    parser.add_argument('--N', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--method', choices=['dv', 'keziou'])
    parser.add_argument('--attempt')
    a = parser.parse_args()
    if a.max_cases is not None and a.max_cases < 1:
        parser.error('--max-cases must be positive')
    if a.command == '_worker':
        if a.N not in sizes() or a.seed not in cfg()['seeds'] or not a.method or not a.attempt:
            parser.error('Invalid worker arguments')
        return worker(a.N, a.seed, a.method, a.attempt)
    if a.command == 'run':
        run(a.stage, a.max_cases)
    elif a.command == 'analyze':
        from analyze_campaign import analyze
        analyze()
    else:
        {'status': status, 'estimate': estimate, 'validate': validate}[a.command]()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
