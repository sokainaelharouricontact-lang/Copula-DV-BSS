import argparse
import csv
import ctypes
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from common_diag import (BASE, ROOT, OUT, STOP, FAILED, config, read, sha, utc, save_new,
    status_file, verify_preparation, verify_lock, jobs, settings_map, result_path, checked_result, choose_setting, at_time)

sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['PYTHONIOENCODING'] = 'utf-8'


def guard():
    if os.name != 'nt':
        OUT.mkdir(parents=True, exist_ok=True)
        try:
            smi = subprocess.run(['nvidia-smi'], capture_output=True, text=True)
            state = smi.stdout + smi.stderr
        except FileNotFoundError:
            state = 'nvidia-smi not found'
        (OUT / 'gpu_state_last.txt').write_text(state, encoding='utf-8')
        return
    result = subprocess.run(['powershell.exe', '-NoProfile', '-Command',
        'Get-Process | Select-Object Id,ProcessName | ConvertTo-Json -Compress'],
        capture_output=True, text=True, check=True)
    processes = json.loads(result.stdout)
    if isinstance(processes, dict):
        processes = [processes]
    inventory = {int(p['Id']): p['ProcessName'].lower() for p in processes}
    numerical = [pid for pid, name in inventory.items()
                 if pid != os.getpid() and name in ('python', 'pythonw', 'octave', 'octave-cli', 'matlab')]
    if numerical:
        raise RuntimeError('Other numerical process active; no tests or fits started: ' + repr(numerical))
    allowed = {'dwm','explorer','shellhost','shellexperiencehost','crossdeviceresume',
        'startmenuexperiencehost','searchhost','textinputhost','tabtip','msedge','msedgewebview2',
        'phoneexperiencehost','widgetboard','widgets','whatsapp.root',
        'applicationframehost','systemsettings','lockapp','snippingtool'}
    smi = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'],
                         capture_output=True, text=True, check=True)
    unknown = []
    for row in csv.reader(smi.stdout.splitlines()):
        if row and row[0].strip().isdigit():
            pid = int(row[0].strip())
            if pid != os.getpid() and inventory.get(pid) not in allowed:
                unknown.append(dict(pid=pid, name=inventory.get(pid)))
    if unknown:
        raise RuntimeError('Other/unknown GPU workload: ' + repr(unknown))


def fail_record(kind, exc, details=None):
    stamp = str(time.time_ns())
    save_new(OUT / 'errors' / (stamp + '.json'), dict(utc=utc(), kind=kind, error=str(exc),
        traceback=traceback.format_exc(), details=details))
    STOP.touch(exist_ok=True)
    if kind == 'validation':
        FAILED.touch(exist_ok=True)


def freeze_selection():
    path = OUT / 'selection_frozen.json'
    records = [checked_result(j) for j in jobs('development')]
    if any(r is None for r in records):
        raise RuntimeError('Development incomplete; no candidate frozen')
    hashes = {j['id']: sha(result_path(j)) for j in jobs('development')}
    winner, summaries = choose_setting(records)
    if path.exists():
        old = read(path)
        if old['development_hashes'] != hashes or old['selected'] != winner['setting']:
            raise RuntimeError('Frozen selection or development results changed')
        return old['selected']
    if list((OUT / 'results').glob('check_*.json')) or list((OUT / 'datasets').glob('check_*.npz')):
        raise RuntimeError('Check data exist before the selection freeze')
    save_new(path, dict(utc=utc(), selected=winner['setting'], summaries=summaries,
                       development_hashes=hashes, manifest_sha256=sha(BASE / 'preparation_manifest.json')))
    return winner['setting']


def worker(job, attempt):
    verify_lock()
    from backend import np, torch, make_case, train, score, criterion_diagnostics
    cfg = config()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    if job['stage'] == 'check':
        selected = read(OUT / 'selection_frozen.json')['selected']
        if job not in jobs('check', selected):
            raise RuntimeError('Check job not authorized by frozen selection')
    elif job not in jobs('development'):
        raise RuntimeError('Unknown job')
    if result_path(job).exists():
        raise RuntimeError('Refusing to overwrite an existing result')
    attempt = Path(attempt).resolve()
    if (OUT / 'attempts').resolve() not in attempt.parents:
        raise RuntimeError('Attempt path outside this diagnostic')
    started = time.perf_counter()
    record = dict(job=job, utc_start=utc(), manifest_sha256=sha(BASE / 'preparation_manifest.json'))
    try:
        data_path = OUT / 'datasets' / f"{job['stage']}_{job['family']}_D{job['D']}_seed{job['seed']}.npz"
        meta_path = data_path.with_suffix('.json')
        if data_path.exists():
            if sha(data_path) != read(meta_path)['sha256']:
                raise RuntimeError('Saved dataset changed')
            with np.load(data_path, allow_pickle=False) as z:
                sc = {k: z[k] for k in z.files if k != 'parameter'}
                parameter = float(z['parameter'])
        else:
            sc, parameter = make_case(job['family'], job['D'], job['seed'])
            data_path.parent.mkdir(parents=True, exist_ok=True)
            with data_path.open('xb') as stream:
                np.savez_compressed(stream, **sc, parameter=parameter)
            save_new(meta_path, dict(utc=utc(), sha256=sha(data_path)))
        record['data_seconds'] = time.perf_counter() - started
        record['dataset_sha256'] = sha(data_path)
        setting = settings_map()[job['setting']]
        warm_begin = time.perf_counter()
        warm_x = np.random.default_rng(2312230700 + job['D']).normal(size=(cfg['N'], job['D']))
        train(warm_x, job['family'], parameter, setting, cfg['execution']['warmup_updates'], lambda row: None)
        record['warmup_seconds'] = time.perf_counter() - warm_begin
        torch.cuda.reset_peak_memory_stats()
        rows = []
        trace_path = attempt / 'trajectory.jsonl'
        with trace_path.open('x', encoding='utf-8') as stream:
            def emit(row):
                stream.write(json.dumps(row, allow_nan=False) + '\n')
                stream.flush()
                rows.append(row)
                if row['step'] % 20 == 0:
                    print(job['id'], row['step'], round(row['seconds'], 2), flush=True)
            timing = train(sc['X_np'], job['family'], parameter, setting, job['updates'], emit)
        record.update(timing)
        record['peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
        record['peak_reserved_bytes'] = torch.cuda.max_memory_reserved()
        diagnostic_begin = time.perf_counter()
        endpoints = {}
        wanted = {r['step'] for r in rows if r['step'] % 10 == 0}
        wanted.update(k for k in cfg['fixed_endpoints'] if k <= job['updates'])
        for budget in cfg['time_endpoints_seconds']:
            row = at_time(rows, budget)
            if row:
                wanted.add(row['step'])
        metrics = {i: score(sc, np.asarray(rows[i]['W'])) for i in sorted(wanted)}
        for step in cfg['fixed_endpoints']:
            if step <= job['updates']:
                endpoints['updates' + str(step)] = dict(step=step, seconds=rows[step]['seconds'], **metrics[step])
        for budget in cfg['time_endpoints_seconds']:
            row = at_time(rows, budget)
            endpoints['time' + str(budget)] = None if row is None else dict(
                step=row['step'], seconds=row['seconds'], budget_seconds=budget, **metrics[row['step']])
        final = metrics[job['updates']]
        save_new(attempt / 'scored_trajectory.json', [dict(step=i, seconds=rows[i]['seconds'], **m) for i, m in metrics.items()])
        record.update(status='ok', final=final, endpoints=endpoints,
            criterion_diagnostic_only=criterion_diagnostics(sc, job['family'], parameter, setting, np.asarray(rows[-1]['W'])),
            postfit_seconds=time.perf_counter() - diagnostic_begin,
            worker_wall_seconds=time.perf_counter() - started, utc_finish=utc(),
            torch_version=torch.__version__, gpu=torch.cuda.get_device_name(0),
            artifacts={str(p.relative_to(ROOT)).replace('\\', '/'): sha(p)
                       for p in (trace_path, attempt / 'scored_trajectory.json', data_path, meta_path)})
        verify_lock()
        save_new(result_path(job), record)
    except Exception as exc:
        record.update(status='failed', utc_finish=utc(), error=str(exc), traceback=traceback.format_exc(),
                      worker_wall_seconds=time.perf_counter() - started)
        save_new(attempt / 'failure.json', record)
        raise


def execute_job(job):
    guard()
    verify_lock()
    attempt = OUT / 'attempts' / (str(time.time_ns()) + '_' + job['id'])
    attempt.mkdir(parents=True, exist_ok=False)
    job_path = attempt / 'job.json'
    save_new(job_path, job)
    begin = time.perf_counter()
    with (attempt / 'stdout.log').open('x', encoding='utf-8') as stdout, (attempt / 'stderr.log').open('x', encoding='utf-8') as stderr:
        proc = subprocess.Popen([sys.executable, '-B', '-u', str(BASE / 'campaign.py'), 'worker',
            '--job', str(job_path), '--attempt', str(attempt)], cwd=ROOT, stdout=stdout, stderr=stderr,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        status_file(dict(utc=utc(), state='running', supervisor_pid=os.getpid(), child_pid=proc.pid,
                         current=job, attempt=str(attempt)))
        try:
            code = proc.wait(timeout=config()['execution']['worker_timeout_seconds'])
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            save_new(attempt / 'timeout.json', dict(utc=utc(), job=job, timeout_seconds=config()['execution']['worker_timeout_seconds']))
            raise RuntimeError('Worker timeout: ' + str(attempt))
    save_new(attempt / 'supervisor.json', dict(utc=utc(), returncode=code, wall_seconds=time.perf_counter()-begin))
    if code != 0 or not result_path(job).exists():
        raise RuntimeError('Worker failed; inspect ' + str(attempt / 'stderr.log'))
    return checked_result(job)


def run(max_fits):
    verify_lock()
    done = 0
    for stage in ('development', 'check'):
        if STOP.exists():
            status_file(dict(utc=utc(), state='stopped_after_fit', phase=stage))
            return
        selected = freeze_selection() if stage == 'check' else None
        for job in jobs(stage, selected):
            if checked_result(job):
                continue
            if STOP.exists() or done >= max_fits:
                status_file(dict(utc=utc(), state='paused_at_session_limit' if not STOP.exists() else 'stopped_after_fit',
                                 phase=stage, fits_this_session=done))
                return
            print(utc(), 'START', job['id'], flush=True)
            result = execute_job(job)
            done += 1
            print('OK', result['final'], flush=True)
    if STOP.exists():
        status_file(dict(utc=utc(), state='stopped_before_analysis', fits_this_session=done))
        return
    from report import build
    build()
    status_file(dict(utc=utc(), state='completed', fits_this_session=done, final_campaign_started=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['validate','run','status','analyze','worker','validation-worker'])
    parser.add_argument('--max-fits', type=int, default=120)
    parser.add_argument('--job')
    parser.add_argument('--attempt')
    args = parser.parse_args()
    if args.command == 'worker':
        worker(read(args.job), args.attempt)
        return
    if args.command == 'validation-worker':
        import validation
        validation.run()
        return
    if args.command == 'status':
        records = list((OUT / 'results').glob('*.json'))
        print(json.dumps(dict(results=len(records), validation=(OUT/'validation.lock.json').exists(),
            stop=STOP.exists(), state=read(OUT/'status.json') if (OUT/'status.json').exists() else 'not_started'), indent=2))
        return
    guard()
    if STOP.exists() or FAILED.exists():
        raise RuntimeError('Stop/failure marker present. Inspect the cause before any explicit resume.')
    mutex = None
    awake = False
    try:
        if os.name == 'nt':
            kernel = ctypes.windll.kernel32
            kernel.CreateMutexW.restype = ctypes.c_void_p
            mutex = kernel.CreateMutexW(None, False, 'Local\\Article5_2_Dimension_Keziou_Diagnostic_20261223')
            if not mutex or kernel.GetLastError() == 183:
                raise RuntimeError('Diagnostic launcher already active')
            awake = bool(kernel.SetThreadExecutionState(0x80000001))
        verify_preparation()
        if args.command in ('validate', 'run'):
            if not (OUT / 'validation.lock.json').exists():
                try:
                    subprocess.run([sys.executable, '-B', '-u', str(BASE / 'campaign.py'), 'validation-worker'],
                                   cwd=ROOT, check=True, timeout=1800)
                except Exception as exc:
                    fail_record('validation', exc)
                    raise
            else:
                verify_lock()
        if args.command == 'run':
            if args.max_fits < 1:
                raise ValueError('--max-fits must be positive')
            run(args.max_fits)
        elif args.command == 'analyze':
            verify_lock()
            from report import build
            build()
    except Exception as exc:
        if not STOP.exists():
            fail_record('campaign', exc)
        status_file(dict(utc=utc(), state='failed', error=str(exc), traceback=traceback.format_exc()))
        raise
    finally:
        if os.name == 'nt':
            if awake:
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
            if mutex:
                ctypes.windll.kernel32.CloseHandle(ctypes.c_void_p(mutex))


if __name__ == '__main__':
    main()
