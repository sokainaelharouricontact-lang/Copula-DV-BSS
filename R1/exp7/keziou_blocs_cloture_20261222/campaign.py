import argparse
import ctypes
import os
from pathlib import Path
import sys
import time
import traceback
from runtime import BASE, ROOT, OUT, STOP, cfg, utc, stamp, sha, warmup, gpu_memory, peak_working_set
from launch_guard import guard
from support import (read, save_new, IntegrityError, EnvironmentFailure, failure_kind,
                     read_trace, append_trace, launch, supervise_jobs)
from experiment import endpoints


def jobs(part='all', pilot=False):
    return [j for j in read(BASE/'jobs.json') if (part=='all' or j['part']==part) and (not pilot or j['pilot'])]


def method_job(job, method):
    return {**job, 'method':method, 'dtype':'float32' if method=='dv' else job['dtype']}


def path(job):
    return OUT/'results'/job['part']/(job['id']+'_'+job.get('method','keziou')+'.json')


def paired_tasks(plan):
    return [method_job(job, method) for job in plan for method in ('dv','keziou')]


def get_budgets(job, dataset_sha):
    source = path(method_job(job, 'dv'))
    if not source.exists():
        raise IntegrityError('New DV result must precede Keziou: '+job['id'])
    record = read(source)
    if record.get('dataset_sha256') != dataset_sha:
        if record.get('dataset_sha256') is None and not any(record.get('endpoints',{}).values()):
            return {}, dict(path=str(source.relative_to(ROOT)), sha256=sha(source), status=record['status'])
        raise IntegrityError('DV/Keziou dataset hashes differ')
    result = {}
    for label, name in [('short','DV800'),('long','DV1600' if job['part']=='strong' else 'DV3200')]:
        point = record.get('endpoints',{}).get(name)
        if point is not None:
            result[label] = point['seconds']
    return result, dict(path=str(source.relative_to(ROOT)),sha256=sha(source),status=record['status'])


def pending_plan(part, pilot, max_cases):
    selected = [j for j in jobs(part,pilot)
                if any(not path(method_job(j,m)).exists() for m in ('dv','keziou'))]
    if max_cases is not None:
        selected = selected[:max_cases]
    return paired_tasks(selected)


def manifest():
    return read(BASE/'preparation/protected_before.json')


def code_hashes():
    initial=manifest()
    names = [n for n in initial if n.endswith('.py') or
             (n.endswith('.json') and '/outputs/' not in n) or n.endswith('/selection_frozen.json')]
    for name in names:
        if not (ROOT/name).is_file() or sha(ROOT/name)!=initial[name]:
            raise IntegrityError('Original protected input changed: '+name)
    paths = [ROOT/n for n in names]
    paths += list(BASE.glob('*.py'))+[BASE/'protocol.json', BASE/'jobs.json']
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(set(paths))}


def verify(part):
    lock = OUT/'validation'/(part+'.lock.json')
    if not lock.exists():
        raise IntegrityError(f'{part}: CUDA validation has not passed; no run allowed')
    record = read(lock)
    if record['archive_manifest_sha256']!=sha(BASE/'preparation/protected_before.json'):
        raise IntegrityError('Archive provenance manifest changed')
    for name, digest in record['code_hashes'].items():
        if not (ROOT/name).is_file() or sha(ROOT/name) != digest:
            raise IntegrityError(f'Locked code/config changed: {name}')
    return len(record['code_hashes'])


def verify_sources(job):
    hashes = manifest()
    for name in job['sources'].values():
        if name not in hashes or not (ROOT/name).is_file() or sha(ROOT/name) != hashes[name]:
            raise IntegrityError('Archived source changed or missing: '+name)


def check_inputs():
    plan = jobs()
    if len(plan)!=560 or len({j['id'] for j in plan})!=560:
        raise IntegrityError('Expected 560 unique paired datasets')
    from collections import Counter
    if Counter(j['part'] for j in plan) != {'fgm':200, 'strong':360}:
        raise IntegrityError('Case counts differ from protocol')
    for job in plan:
        verify_sources(job)
    selected = read(ROOT/'R1/exp7/audit_keziou_20261221/outputs/selection_frozen.json')['setting']
    if selected != dict(name='forward_003',cdf='forward',lr=.03,power=0.,h=1.,H=1.):
        raise IntegrityError('Frozen strong-dependence setting changed')
    return len(plan)


def validation_worker(part):
    from validation import validate_part
    report = OUT/'validation'/(stamp()+'_'+part+'.json')
    before, start = code_hashes(), time.perf_counter()
    try:
        evidence = validate_part(part, jobs(part))
        from validation import validate_dv
        evidence.extend(validate_dv(part, jobs(part)))
        if before != code_hashes():
            raise IntegrityError('Code changed during validation')
        save_new(report, dict(part=part,status='ok',evidence=evidence,seconds=time.perf_counter()-start,utc=utc()))
        save_new(OUT/'validation'/(part+'.lock.json'),dict(part=part,utc=utc(),code_hashes=before,
            report=str(report.relative_to(ROOT)),archive_manifest_sha256=sha(BASE/'preparation/protected_before.json')))
        print(part, 'validation passed; campaign fits remain unexecuted.')
        return 0
    except Exception:
        save_new(report,dict(part=part,status='failed',traceback=traceback.format_exc(),seconds=time.perf_counter()-start,utc=utc()))
        raise


def validate(part):
    guard()
    check_inputs()
    for block in (['fgm','strong'] if part=='all' else [part]):
        if (OUT/'validation'/(block+'.lock.json')).exists():
            print(block, 'existing lock verified:', verify(block)); continue
        log=OUT/'validation'/(stamp()+'_'+block+'.log')
        result=launch([sys.executable,'-B',str(BASE/'campaign.py'),'_validate','--part',block],
                      ROOT,log,1800,{**os.environ,'PYTHONIOENCODING':'utf-8'})
        if result['returncode'] != 0:
            raise EnvironmentFailure(f'Validation {block} failed; inspect complete log {log}')
        verify(block)


def worker(job, attempt):
    from experiment import numerical, scenario, data_gate, trajectory, reference_warmup, criterion_diagnostics
    trace_path=attempt.with_suffix('.jsonl')
    if path(job).exists():
        raise IntegrityError('Existing terminal result cannot be overwritten')
    meta=dict(id=job['id'],part=job['part'],method=job['method'],dtype=job['dtype'],budgets={},utc_start=utc(),
              trace_path=str(trace_path.relative_to(ROOT)),pid=os.getpid())
    status, error='ok',None
    try:
        verify(job['part']); verify_sources(job)
        np,torch,kz,er=numerical()
        start=time.perf_counter(); sc=scenario(job); gate=data_gate(job,sc)
        meta.update(data_gate=gate,data_seconds=time.perf_counter()-start)
        dataset=OUT/'datasets'/(job['id']+'.npz');dataset.parent.mkdir(parents=True,exist_ok=True)
        if dataset.exists():
            with np.load(dataset) as existing:
                for key in ('X_np','S_np','A_eff_np'):
                    if not np.array_equal(existing[key],sc[key]):
                        raise IntegrityError('Saved and regenerated data differ')
        else:
            with dataset.open('xb') as f:
                np.savez_compressed(f,**{key:sc[key] for key in ('X_np','S_np','A_eff_np')})
        meta.update(dataset_path=str(dataset.relative_to(ROOT)),dataset_sha256=sha(dataset))
        if job['method']=='keziou':
            budgets, source = get_budgets(job, meta['dataset_sha256'])
            job = {**job,'budgets':budgets}
            meta.update(budgets=budgets,budget_source=source)
        start=time.perf_counter()
        if job['method']=='keziou':reference_warmup(job,np,torch)
        warmup(torch)
        meta.update(warmup_seconds=time.perf_counter()-start,torch_version=torch.__version__,gpu=torch.cuda.get_device_name(0))
        save_new(attempt.with_suffix('.meta.json'),meta)
        with trace_path.open('x',encoding='utf-8') as stream:
            emit=lambda r:append_trace(stream,r)
            if job['method']=='dv':
                from dv_trace import fit
                fit(sc['X_np'],job,np,torch,emit)
            else:
                trajectory(sc['X_np'],job,np,torch,kz,emit)
        meta['fit_memory']=gpu_memory(torch)
        meta['process_peak_working_set_bytes']=peak_working_set()
        trace=read_trace(trace_path);ends=endpoints(job,trace)
        start=time.perf_counter()
        try:
            if job['method']=='keziou':
                meta['criterion_diagnostic_only']=criterion_diagnostics(job,sc,ends,np,torch,kz)
        except (RuntimeError,FloatingPointError):
            meta['criterion_diagnostic_error']=traceback.format_exc()
        meta['post_fit_diagnostic_seconds']=time.perf_counter()-start
        verify(job['part']);verify_sources(job)
    except Exception as exc:
        status,error=failure_kind(exc),traceback.format_exc()
        print(error,file=sys.stderr,flush=True)
    trace=read_trace(trace_path)
    save_new(path(job),{**meta,'status':status,'traceback':error,'utc_finish':utc(),
                       'endpoints':endpoints(job,trace),'last_completed_step':trace[-1]['step'] if trace else None})
    return 0 if status=='ok' else (86 if status=='fatal_error' else 1)


def execute(job):
    verify(job['part']);verify_sources(job);guard()
    attempt=OUT/'attempts'/(stamp()+'_'+job['id']+'_'+job['method']);attempt.parent.mkdir(parents=True,exist_ok=True)
    log=OUT/'logs'/(attempt.name+'.log')
    print(utc(),job['id'],job['method'],job['dtype'],flush=True)
    result=launch([sys.executable,'-B',str(BASE/'campaign.py'),'_worker','--id',job['id'],
                  '--method',job['method'],'--attempt',str(attempt)],
                  ROOT,log,cfg()['worker_timeout_seconds'][job['method']],
                  {**os.environ,'PYTHONIOENCODING':'utf-8','PYTHONDONTWRITEBYTECODE':'1'})
    save_new(attempt.with_suffix('.supervisor.json'),{**result,'id':job['id'],'method':job['method'],'log_path':str(log.relative_to(ROOT))})
    if not path(job).exists():
        meta=read(attempt.with_suffix('.meta.json')) if attempt.with_suffix('.meta.json').exists() else {}
        trace=read_trace(attempt.with_suffix('.jsonl'))
        status='timeout' if result['supervisor_status']=='timeout' else 'crashed'
        if result['returncode']==86:status='fatal_error'
        effective_job={**job,'budgets':meta.get('budgets',{})}
        save_new(path(job),{**meta,'id':job['id'],'part':job['part'],'method':job['method'],'dtype':job['dtype'],'status':status,
            'trace_path':str(attempt.with_suffix('.jsonl').relative_to(ROOT)),
            'traceback':log.read_text(encoding='utf-8',errors='replace'),
            'endpoints':endpoints(effective_job,trace),'supervision':result,'utc_finish':utc()})
    record=read(path(job));print(' ',record['status'],flush=True);return record


def run(part,pilot,max_cases):
    selected=jobs(part,pilot)
    for block in sorted({j['part'] for j in selected}):verify(block)
    if STOP.exists():raise EnvironmentFailure('STOP_AFTER_RUN present; remove only on authorized resume')
    for existing in (OUT/'results').rglob('*.json'):
        if read(existing)['status']=='fatal_error':raise IntegrityError(f'Unresolved fatal error: {existing}')
    selected=pending_plan(part,pilot,max_cases)
    guard()
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.SetThreadExecutionState.argtypes=[ctypes.c_uint];kernel.SetThreadExecutionState.restype=ctypes.c_uint
    if not kernel.SetThreadExecutionState(0x80000001):raise ctypes.WinError(ctypes.get_last_error())
    start=time.perf_counter();state='interrupted';outcomes=[];error=None
    try:
        outcomes,state=supervise_jobs(selected,lambda j:read(path(j)) if path(j).exists() else None,execute,STOP.exists)
    except BaseException:
        error=traceback.format_exc();raise
    finally:
        kernel.SetThreadExecutionState(0x80000000)
        save_new(OUT/'sessions'/(stamp()+'.json'),dict(part=part,pilot=pilot,status=state,
            seconds=time.perf_counter()-start,outcomes=outcomes,error=error,utc=utc()))
    if state=='fatal_error':raise EnvironmentFailure('Fatal worker error: inspect archived log')
    print('Session:',state,'; analyze also accepts partial results and retained case errors.')


def status():
    total=0
    for part in ('fgm','strong'):
        for method in ('dv','keziou'):
            plan=[method_job(j,method) for j in jobs(part)]
            records=[read(path(j)) for j in plan if path(j).exists()]
            good=sum(r['status']=='ok' for r in records);total+=len(records)
            print(f'{part}/{method}: {len(records)}/{len(plan)} terminal, {good} ok, {len(records)-good} retained errors')
        print(' CUDA validation:',(OUT/'validation'/(part+'.lock.json')).exists())
    print(f'TOTAL: {total}/1120 method fits across 560 paired datasets')
    print('STOP_AFTER_RUN:',STOP.exists())


def estimate():
    for part in ('fgm','strong'):
        plan=jobs(part)
        historical=sum(max(j['archived_budgets'].values()) for j in plan)
        print(f'{part}: {len(plan)} pairs / {2*len(plan)} fits; old DV time sum {historical/3600:.3f}h; planning {cfg()["estimate_hours"][part]}h')
    print('TOTAL planning 12-15h, unmeasured. Old times only estimate duration; new DV clocks determine actual budgets.')
    print('Reusable production pilot:',len(jobs(pilot=True)),'pairs /',2*len(jobs(pilot=True)),'fits (3 FGM pairs, 6 strong pairs).')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=['status','estimate','validate','run','analyze','_worker','_validate'])
    parser.add_argument('--part',choices=['all','fgm','strong'],default='all')
    parser.add_argument('--pilot',action='store_true');parser.add_argument('--max-cases',type=int)
    parser.add_argument('--id');parser.add_argument('--attempt')
    parser.add_argument('--method',choices=['dv','keziou'])
    a=parser.parse_args()
    if a.max_cases is not None and a.max_cases<1:parser.error('--max-cases must be positive')
    if a.command=='_worker':
        matching=[j for j in jobs() if j['id']==a.id]
        if len(matching)!=1 or not a.attempt or not a.method:parser.error('Invalid worker arguments')
        return worker(method_job(matching[0],a.method),Path(a.attempt))
    if a.command=='_validate':
        if a.part=='all':parser.error('Validation worker requires one part')
        return validation_worker(a.part)
    if a.command=='validate':validate(a.part)
    elif a.command=='run':run(a.part,a.pilot,a.max_cases)
    elif a.command=='analyze':
        from analysis import analyze
        analyze(a.part)
    else:{'status':status,'estimate':estimate}[a.command]()
    return 0


if __name__=='__main__':
    raise SystemExit(main())
