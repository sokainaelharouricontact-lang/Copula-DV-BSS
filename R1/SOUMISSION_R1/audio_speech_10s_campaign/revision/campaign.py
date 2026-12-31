import argparse
import ctypes
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from common_audio import *
from endpoint_plan import minimum_updates,endpoint_plan

def guard():
    from launch_guard import guard as check
    allowed=[int(p) for p in os.environ.get('AUDIO_SUPERVISOR_PID','').split(',') if p]
    return check(allowed)

def worker(job,path):
    import numpy as np
    from data_audio import make_scenario,fit_gaussian
    from training_audio import fit_iterative,fit_classical,last_before
    from reporting_metrics import score
    verify_inputs(); verify_lock(); env=environment(); gpu=guard()
    (path/'gpu_before.txt').write_text(gpu,encoding='utf-8')
    start=time.perf_counter(); scenario=make_scenario(job)
    reference=read(OUT/'calibration_references.json')[job['condition']]['rho']
    if job['method'] in ('DV_independence','DV_joint'): reference=0.
    elif job['method']=='DV_test_reference': reference=fit_gaussian([scenario['S_np']])
    budgets=read(OUT/'budgets_frozen.json')['budgets_seconds']
    save(path/'job.json',{'job':job,'protocol_sha256':sha(BASE/'protocol.json'),'environment':env,
                         'input_sha256':scenario['input_sha256'],'mix_seed':scenario['mix_seed'],
                         'rho_input':reference,'source_assisted':job['method']=='DV_test_reference'})
    numerical=np.random.default_rng(2412249000).normal(size=(128,2))
    iterative=job['method'].startswith(('DV_','Keziou'))
    if iterative:
        fit_iterative(numerical,0.,job['method'],123,0.,min_updates=2)
        with (path/'trace.jsonl').open('x',encoding='utf-8') as tr:
            result=fit_iterative(scenario['X_np'],reference,job['method'],42+scenario['mix_seed'],max(budgets),min_updates=minimum_updates(job),trace=tr)
        np.savez_compressed(path/'trajectory.npz',**result)
        decisions=endpoint_plan(job,result['times'],budgets)
    else:
        result=fit_classical(scenario['X_np'],job['method'],scenario['mix_seed'],path/'classical')
        if not np.isfinite(result['W']).all(): raise FloatingPointError('Nonfinite classical estimate')
        np.savez_compressed(path/'trajectory.npz',W=result['W'])
        decisions=endpoint_plan(job,[],budgets,iterative=False,classical_seconds=result['fit_seconds'])
    save(path/'endpoints.json',decisions)
    scoring_start=time.perf_counter(); rows=[]; cache={}
    for decision in decisions:
        idx=decision['index']
        if idx is None:
            rows.append({**decision,'available':False}); continue
        bss=decision['endpoint'] in ('primary','fixed') or (not iterative and decision['endpoint']=='final')
        key=(idx,bss)
        if key not in cache:
            w=result['W'][idx] if iterative else result['W']
            cache[key]=score(w,scenario,bss=bss)
        rows.append({**decision,**cache[key],'available':True,
                     'iteration':idx if iterative else None,
                     'actual_seconds':float(result['times'][idx]) if iterative else result['fit_seconds'],
                     'rho_final':float(result['rho'][idx]) if iterative else None})
    save(path/'evaluation.json',rows)
    record={'job':job,'status':'ok','protocol_sha256':sha(BASE/'protocol.json'),
            'fit_seconds':result['fit_seconds'],'fitting_wall_seconds':result['wall_seconds'],
            'scoring_seconds':time.perf_counter()-scoring_start,'total_seconds':time.perf_counter()-start,
            'device':result['device'],'source_assisted':job['method']=='DV_test_reference',
            'dtype':result.get('dtype','float64'),'input_sha256':scenario['input_sha256'],
            'peak_allocated_bytes':int(result['memory'][:,0].max()) if iterative else None,
            'peak_reserved_bytes':int(result['memory'][:,1].max()) if iterative else None,
            'artifacts':{f.name:sha(f) for f in path.iterdir()
                         if f.is_file() and f.name not in ('stdout.log','stderr.log')}}
    save(path/'result.json',record)
    return record

def launch_child(command,path):
    path.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy(); env['AUDIO_SUPERVISOR_PID']=str(os.getpid())
    process_start=time.perf_counter()
    with (path/'stdout.log').open('x',encoding='utf-8') as out, (path/'stderr.log').open('x',encoding='utf-8') as err:
        child=subprocess.Popen([sys.executable,'-B','-u',str(BASE/'campaign.py'),*command],cwd=ROOT,env=env,stdout=out,stderr=err)
        status({'state':'running','supervisor_pid':os.getpid(),'child_pid':child.pid,'command':command,'folder':str(path)})
        try:
            code=child.wait(timeout=cfg()['timing']['worker_timeout_seconds'])
        except subprocess.TimeoutExpired:
            subprocess.run(['taskkill','/PID',str(child.pid),'/T','/F'],capture_output=True)
            child.wait()
            raise RuntimeError('Worker timeout; partial files preserved: '+str(path))
        if code: raise RuntimeError(f'Child failed (exit {code}); see {path}/stderr.log')
    save(path/'process_cost.json',{'process_seconds':time.perf_counter()-process_start,'command':command,'utc':utc()})

def verify_result(path):
    r=read(path/'result.json')
    if r['status']!='ok' or r['protocol_sha256']!=sha(BASE/'protocol.json'):
        raise RuntimeError('Existing result incompatible or failed; no automatic retry: '+str(path))
    for name,h in r['artifacts'].items():
        if not (path/name).is_file() or sha(path/name)!=h: raise RuntimeError('Saved result artifact changed: '+str(path/name))
    return r

def one_job(job,stage):
    name=job_id(job); path=OUT/stage/name
    if (path/'result.json').exists(): return verify_result(path)
    if path.exists(): raise RuntimeError('Incomplete attempt preserved; inspect before retry: '+str(path))
    if STOP.exists(): return None
    guard()
    launch_child(['worker','--job',json.dumps(job,separators=(',',':')),'--folder',str(path)],path)
    return verify_result(path)

def prepare_budgets():
    verify_inputs(); verify_lock(); guard()
    parent=ROOT/'R1/exp9/audio_validation_20261224'/'outputs'
    refs=read(parent/'calibration_references.json')
    budgets=read(parent/'budgets_frozen.json')
    budgets['source_protocol_sha256']=budgets['protocol_sha256']
    budgets['protocol_sha256']=sha(BASE/'protocol.json')
    budgets['reused_from']=str(parent/'budgets_frozen.json')
    if not (OUT/'calibration_references.json').exists(): save(OUT/'calibration_references.json',refs)
    if not (OUT/'budgets_frozen.json').exists(): save(OUT/'budgets_frozen.json',budgets)


def validation():
    guard(); verify_inputs()
    if (OUT/'validation.lock.json').exists(): verify_lock(); return
    folder=OUT/'validation'/stamp()
    launch_child(['validate-worker','--folder',str(folder)],folder)
    r=read(folder/'checks.json')
    if not r['passed']: raise RuntimeError('Validation failed; no campaign')
    save(OUT/'validation.lock.json',{'passed':True,'manifest_sha256':sha(BASE/'inputs_manifest.json'),
                                   'validation_folder':str(folder),'environment':r['environment'],'utc':utc()})

def pilot():
    validation()
    if not (OUT/'budgets_frozen.json').exists():
        folder=OUT/'budget_logs'/stamp(); launch_child(['budget-worker'],folder)
    for condition in ('speech_shared_gain','natural_music'):
        for method in cfg()['methods']:
            if STOP.exists(): return
            one_job({'condition':condition,'pair':1,'seed':0,'method':method,'group':'calibration'},'pilot')
    from analysis_audio import pilot_estimate
    pilot_estimate()
    verify_inputs()
    status({'state':'pilot_complete_confirmation_not_started','next':'Explicit -Campaign required'})

def confirmation(max_fits):
    validation()
    if not (OUT/'pilot_estimate.json').exists():
        raise RuntimeError('Run calibration-only pilot first and review measured duration before confirmation')
    done=0
    for job in tasks():
        if STOP.exists() or done>=max_fits: break
        path=OUT/'results'/job_id(job)
        if (path/'result.json').exists(): verify_result(path); continue
        one_job(job,'results'); done+=1
    verify_inputs()
    existing=list((OUT/'results').glob('*/result.json')) if (OUT/'results').exists() else []
    if len(existing)==cfg()['expected_fits']:
        from analysis_audio import analyze
        analyze()
        status({'state':'complete','fits':len(existing)})
    else: status({'state':'paused' if STOP.exists() else 'session_complete','fits':len(existing),'expected':cfg()['expected_fits']})

def main():
    p=argparse.ArgumentParser(); p.add_argument('command',choices=['validate','pilot','run','status','analyze','worker','validate-worker','budget-worker'])
    p.add_argument('--folder',type=Path); p.add_argument('--job'); p.add_argument('--max-fits',type=int,default=1500)
    a=p.parse_args()
    if a.command=='status':
        print(json.dumps(read(OUT/'status.json') if (OUT/'status.json').exists() else {'state':'prepared_not_run'},indent=2)); return
    if a.command=='worker': worker(json.loads(a.job),a.folder); return
    if a.command=='validate-worker':
        from validation_audio import validate
        validate(a.folder); return
    if a.command=='budget-worker': prepare_budgets(); return
    if FAILED.exists(): raise RuntimeError('FAILED marker present; inspect error before any resume')
    if STOP.exists(): raise RuntimeError('STOP_AFTER_RUN present; explicit resume required')
    guard(); OUT.mkdir(parents=True,exist_ok=True)
    kernel=ctypes.windll.kernel32
    kernel.CreateMutexW.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_wchar_p]
    kernel.CreateMutexW.restype=ctypes.c_void_p
    handle=kernel.CreateMutexW(None,False,'Local\\article5_2_audio_validation_20261224')
    if not handle: raise OSError('Could not create audio supervisor mutex')
    if kernel.GetLastError()==183:
        kernel.CloseHandle.argtypes=[ctypes.c_void_p]; kernel.CloseHandle(handle)
        raise RuntimeError('Audio supervisor already running')
    kernel.SetThreadExecutionState(0x80000001)
    try:
        if a.command=='validate': validation()
        elif a.command=='pilot': pilot()
        elif a.command=='run': confirmation(a.max_fits)
        elif a.command=='analyze':
            verify_inputs()
            from analysis_audio import analyze
            analyze()
    except Exception:
        detail=traceback.format_exc(); folder=OUT/'failures'/stamp()
        save(folder/'error.json',{'utc':utc(),'command':a.command,'traceback':detail})
        if not FAILED.exists(): FAILED.write_text(detail,encoding='utf-8')
        status({'state':'failed','error_folder':str(folder)})
        raise
    finally:
        kernel.SetThreadExecutionState(0x80000000)
        kernel.CloseHandle.argtypes=[ctypes.c_void_p]; kernel.CloseHandle(handle)

if __name__=='__main__': main()
