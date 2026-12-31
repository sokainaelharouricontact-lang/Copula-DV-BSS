from pathlib import Path
import argparse, contextlib, csv, ctypes, hashlib, importlib, json, os
import signal, subprocess, sys, time, traceback, unittest
from datetime import datetime, timezone

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[2]
OUT=BASE/'outputs'
STOP=BASE/'STOP_AFTER_RUN'
FAILED=BASE/'FAILED.json'
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
sys.dont_write_bytecode=True

def now(): return datetime.now(timezone.utc).isoformat()
def stamp(): return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def cfg(): return read(BASE/'protocol.json')
def save(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_name(p.name+'.tmp')
    temp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    os.replace(temp,p)
def write_csv(path,rows):
    if not rows: raise RuntimeError(f'No rows: {path}')
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def case_key(d,seed,name): return f'D{d}/{name}/seed{seed:02d}'
def tasks(config=None):
    config=cfg() if config is None else config
    variants=[c for c in config['configurations'] if c['extend']]
    for d in config['dimensions']:
        for seed in config['new_seeds']:
            offset=seed%len(variants)
            for c in variants[offset:]+variants[:offset]:
                yield {'D':d,'seed':seed,'config':c['name'],'hidden':c['hidden'],'batch':c['batch']}
def result_path(task): return OUT/'results'/case_key(task['D'],task['seed'],task['config'])/'result.json'
def verify_manifest():
    manifest=read(BASE/'preparation_manifest.json')
    for name,digest in manifest['files'].items():
        p=ROOT/name
        if not p.is_file() or sha(p)!=digest:
            raise RuntimeError(f'Protected/prepared input changed: {name}')
    return len(manifest['files'])
def check_completed(task,path):
    r=read(path)
    if r['status']!='ok': raise RuntimeError(f'Previous failure retained: {path}')
    for key in ('D','seed','config','hidden','batch'):
        if r[key]!=task[key]:raise RuntimeError(f'Case mismatch: {path}')
    if r['protocol_sha256']!=sha(BASE/'protocol.json') or r['manifest_sha256']!=sha(BASE/'preparation_manifest.json'):
        raise RuntimeError(f'Protocol mismatch: {path}')
    for relative,digest in r['artifacts'].items():
        if sha(BASE/relative)!=digest:raise RuntimeError(f'Output changed: {relative}')
    return r
def counts():
    out={'expected_new':120,'reused':120,'ok':0,'error':0,'pending':0,'stop_requested':STOP.exists(),'failed':FAILED.exists()}
    for task in tasks():
        p=result_path(task)
        if not p.exists():out['pending']+=1
        else:out['ok' if read(p)['status']=='ok' else 'error']+=1
    return out

class EnvironmentBusy(RuntimeError): pass
DESKTOP={
 'dwm','explorer','shellhost','shellexperiencehost','crossdeviceresume',
 'startmenuexperiencehost','searchhost','textinputhost','tabtip','msedge',
 'chrome','firefox','msedgewebview2','phoneexperiencehost','widgetboard','widgets',
 'whatsapp.root',
 'applicationframehost','systemsettings','lockapp','snippingtool',
 'calculatorapp','calculator','notepad','windowsterminal','code'
}
def conflicting_processes(inventory,compute_pids,own_pid):
    bad=[]
    for pid,name in inventory.items():
        if pid==own_pid:continue
        if name in {'python','pythonw','octave','octave-cli','matlab'}:
            bad.append({'pid':pid,'name':name,'reason':'another computational process'})
    seen={x['pid'] for x in bad}
    for pid in compute_pids:
        if pid==own_pid or pid in seen:continue
        name=inventory.get(pid)
        if name not in DESKTOP:bad.append({'pid':pid,'name':name,'reason':'unrecognized GPU client'})
    return bad
def guard():
    if os.name!='nt':raise RuntimeError('This launcher is prepared for Windows.')
    p=subprocess.run(['powershell.exe','-NoProfile','-Command','Get-Process | Select-Object Id,ProcessName | ConvertTo-Json -Compress'],capture_output=True,text=True,check=True)
    entries=json.loads(p.stdout)
    if isinstance(entries,dict):entries=[entries]
    inventory={int(x['Id']):x['ProcessName'].lower() for x in entries}
    smi=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],capture_output=True,text=True,check=True)
    pids=[int(r[0].strip()) for r in csv.reader(smi.stdout.splitlines()) if r and r[0].strip().isdigit()]
    conflict=conflicting_processes(inventory,pids,os.getpid())
    if conflict:raise EnvironmentBusy('Other computation; nothing killed: '+json.dumps(conflict))
    return {'utc':now(),'compute_pids':pids,'desktop_clients_allowed':True}

@contextlib.contextmanager
def session_resources():
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.CreateMutexW.argtypes=[ctypes.c_void_p,ctypes.c_bool,ctypes.c_wchar_p]
    kernel.CreateMutexW.restype=ctypes.c_void_p
    kernel.CloseHandle.argtypes=[ctypes.c_void_p]
    handle=kernel.CreateMutexW(None,False,'Local\\article5_2_exp3_twenty_seeds')
    if not handle:raise ctypes.WinError(ctypes.get_last_error())
    if ctypes.get_last_error()==183:
        kernel.CloseHandle(handle);raise EnvironmentBusy('This campaign is already running.')
    kernel.SetThreadExecutionState.argtypes=[ctypes.c_uint]
    kernel.SetThreadExecutionState.restype=ctypes.c_uint
    if not kernel.SetThreadExecutionState(0x80000001):
        kernel.CloseHandle(handle);raise ctypes.WinError(ctypes.get_last_error())
    try:yield
    finally:
        kernel.SetThreadExecutionState(0x80000000)
        kernel.CloseHandle(handle)

def runtime():
    if sys.version_info[:2]!=(3,10):raise RuntimeError('Use the specified Python3.10 interpreter.')
    sys.path.insert(0,str(ROOT/'R1/src'))
    common=importlib.import_module('common')
    training=importlib.import_module('training')
    if Path(training.__file__).resolve()!=ROOT/'R1/src/training.py':raise RuntimeError('Wrong training import')
    if Path(common.dv.__file__).resolve()!=ROOT/'R1/source_snapshot/methodes/copula_dv_method.py':raise RuntimeError('Wrong method import')
    if not common.torch.cuda.is_available():raise RuntimeError('CUDA unavailable; no CPU fallback')
    name=common.torch.cuda.get_device_name(0)
    if 'RTX 2060' not in name:raise RuntimeError('Expected RTX2060, got '+name)
    return common,training
def load_data(d,seed,common):
    entries=read(BASE/'datasets_index.json')
    item=next(x for x in entries if x['D']==d and x['seed']==seed)
    p=ROOT/item['path']
    if sha(p)!=item['sha256']:raise RuntimeError('Dataset hash mismatch')
    with common.np.load(p,allow_pickle=False) as z:
        data={k:z[k].copy() for k in ('X_np','S_np','A_eff_np')}
        theta=float(z['theta'])
    if data['X_np'].shape!=(4000,d) or data['S_np'].shape!=(4000,d):raise RuntimeError('Dataset shape mismatch')
    if not all(common.np.isfinite(v).all() for v in data.values()):raise RuntimeError('Nonfinite data')
    expected=.9/(d*(d-1)/2)
    if abs(theta-expected)>1e-14:raise RuntimeError('Incorrect generating parameter')
    centered=data['S_np']-data['S_np'].mean(0)
    if not common.np.allclose(data['X_np']-data['X_np'].mean(0),centered@data['A_eff_np'].T,atol=1e-10,rtol=1e-10):
        raise RuntimeError('Mixing relation mismatch')
    return data,theta,item['sha256']
def score(W,data,common):
    y=(data['X_np']-data['X_np'].mean(0))@W.T
    return {k:float(v) for k,v in common.metrics(y,W,data['S_np'],data['A_eff_np']).items()}
def one_archived_endpoint(entry):
    p=ROOT/entry['folder']/'evaluation.csv'
    with p.open(encoding='utf-8-sig',newline='') as f:
        rows=[r for r in csv.DictReader(f) if float(r['iteration'])==800]
    if len(rows)!=1:raise RuntimeError(f'No unique update800 in {p}')
    return {k:float(v) for k,v in rows[0].items() if v!=''}
def orchestration_tests():
    import test_preparation
    suite=unittest.defaultTestLoader.loadTestsFromModule(test_preparation)
    result=unittest.TextTestRunner(stream=sys.stdout,verbosity=1).run(suite)
    if not result.wasSuccessful():raise RuntimeError('Preparation tests failed')
def validate(common,training):
    count=verify_manifest()
    orchestration_tests()
    c=cfg();index=read(BASE/'reuse_index.json')
    if len(index)!=120:raise RuntimeError('Wrong reused endpoint count')
    for d in c['dimensions']:
        for seed in c['seeds']:load_data(d,seed,common)
    for entry in index:
        r=read(ROOT/entry['folder']/'result.json')
        if r['status']!='ok' or r['dataset_sha256']!=entry['dataset_sha256'] or r['sources_used_in_training']:
            raise RuntimeError('Incompatible reused result')
        one_archived_endpoint(entry)
    identity={'torch':common.torch.__version__,'cuda':common.torch.version.cuda,'gpu':common.torch.cuda.get_device_name(0),'python':sys.version.split()[0]}
    lock=OUT/'LOCK.json'
    signatures={'manifest_sha256':sha(BASE/'preparation_manifest.json'),'protocol_sha256':sha(BASE/'protocol.json')}
    if lock.exists():
        old=read(lock)
        if any(old[k]!=v for k,v in signatures.items()) or old['environment']!=identity:
            raise RuntimeError('Validated protocol/environment changed; no automatic relock')
        print('Saved validation verified; numerical replays not repeated.',flush=True)
        return
    common.warm_cuda()
    reports=[]
    for d in c['dimensions']:
        data,theta,_=load_data(d,0,common)
        for v in [v for v in c['configurations'] if v['extend']]:
            guard()
            out=training.train(data['X_np'],theta,method='DV',min_steps=30,max_steps=30,target_seconds=0.,batch=v['batch'],hidden=v['hidden'])
            entry=next(x for x in index if x['D']==d and x['seed']==0 and x['config']==v['name'])
            with common.np.load(ROOT/entry['folder']/'states.npz',allow_pickle=False) as z:oldW=z['W'][:31].copy()
            if not out['completed'] or out['W_history'].shape!=oldW.shape:raise RuntimeError('Incomplete short replay')
            error=float(common.np.max(common.np.abs(out['W_history']-oldW)))
            if not common.np.allclose(out['W_history'],oldW,atol=1e-6,rtol=1e-6):raise RuntimeError(f'30-update replay mismatch D{d} {v["name"]}: {error}')
            a=score(out['W_history'][-1],data,common);b=score(oldW[-1],data,common)
            ds=abs(a['SNR(dB)']-b['SNR(dB)']);da=abs(a['Amari']-b['Amari'])
            if ds>.01 or da>1e-4:raise RuntimeError('Replay recovery mismatch')
            reports.append({'D':d,'config':v['name'],'steps':30,'max_W_error':error,'SNR_error_db':ds,'Amari_error':da})
            del out
            common.torch.cuda.empty_cache()
    save(OUT/'validation/replays.json',reports)
    verify_manifest()
    save(lock,{**signatures,'validated_utc':now(),'environment':identity,'protected_inputs':count,'replays':len(reports)})
    print('Validation OK: eight short replays; no archived complete fit replaced.',flush=True)

def fit(task,common,training):
    path=result_path(task)
    if path.exists():return check_completed(task,path)
    folder=path.parent/'attempts'/stamp();folder.mkdir(parents=True,exist_ok=False)
    data,theta,digest=load_data(task['D'],task['seed'],common)
    record={**task,'N':4000,'theta':theta,'status':'running','dataset_sha256':digest,
            'protocol_sha256':sha(BASE/'protocol.json'),'manifest_sha256':sha(BASE/'preparation_manifest.json'),
            'started_utc':now(),'sources_used_in_training':False,'iteration':800,'dtype':'float32','device':'cuda',
            'attempt_folder':folder.relative_to(BASE).as_posix()}
    save(folder/'started.json',record)
    print('START '+case_key(task['D'],task['seed'],task['config']),flush=True)
    start=time.perf_counter()
    try:
        out=training.train(data['X_np'],theta,method='DV',min_steps=800,max_steps=800,target_seconds=0.,batch=task['batch'],hidden=task['hidden'])
        out['trace'].to_csv(folder/'training_trace.csv',index=False)
        common.np.savez_compressed(folder/'states.npz',W=out['W_history'])
        if not out['completed'] or len(out['trace'])!=801:raise RuntimeError('Nonfinite or incomplete fit; partial trajectory saved')
        chosen=set(common.np.linspace(0,800,121).round().astype(int));chosen.update([0,30,60,120,300,800])
        evaluation=[]
        for i in sorted(chosen):
            row=out['trace'].iloc[i].to_dict()
            evaluation.append({k:float(v) for k,v in row.items()}|score(out['W_history'][i],data,common))
        common.pd.DataFrame(evaluation).to_csv(folder/'evaluation.csv',index=False)
        endpoint=evaluation[-1]
        for key in ('SNR(dB)','Amari','|r|','MSE_legacy'):
            if not common.np.isfinite(endpoint[key]):raise RuntimeError('Nonfinite recovery metric')
        record.update(status='ok',finished_utc=now(),iterations=800,method_seconds=float(out['method_seconds']),
                      wall_seconds=float(out['wall_seconds']),total_case_wall_seconds=time.perf_counter()-start,
                      critic_parameters=int(out['critic_parameters']),final_SNR_dB=float(endpoint['SNR(dB)']),final_Amari=float(endpoint['Amari']))
        record['artifacts']={p.relative_to(BASE).as_posix():sha(p) for p in [folder/'training_trace.csv',folder/'states.npz',folder/'evaluation.csv']}
        save(path,record)
        del out
        common.torch.cuda.empty_cache()
        print(f'DONE {case_key(task["D"],task["seed"],task["config"])} SNR={endpoint["SNR(dB)"]:.3f}',flush=True)
        return record
    except BaseException as exc:
        (folder/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        record.update(status='error',error=str(exc),finished_utc=now())
        save(path,record)
        raise

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=['run','validate','status','analyze'])
    parser.add_argument('--max-fits',type=int,default=120)
    args=parser.parse_args()
    if args.command=='status':print(json.dumps(counts(),indent=2));return 0
    if args.max_fits<1 or args.max_fits>120:raise RuntimeError('max-fits must be1..120')
    if STOP.exists():print('STOP_AFTER_RUN present; use -Resume only after a voluntary pause.');return 2
    if FAILED.exists():raise RuntimeError('Previous failure retained in FAILED.json; inspect it before any continuation.')
    session=OUT/'sessions'/stamp();session.mkdir(parents=True,exist_ok=False)
    stage='preflight'
    try:
        verify_manifest()
        if args.command=='analyze':
            from analysis import analyze
            analyze();return 0
        save(session/'environment_guard.json',guard())
        with session_resources():
            def request_stop(signum,frame):
                STOP.write_text('Voluntary console stop '+now(),encoding='utf-8')
                print('Stop requested; current fit will finish and be saved.',flush=True)
            signal.signal(signal.SIGINT,request_stop)
            stage='validation';common,training=runtime();validate(common,training)
            if args.command=='validate':return 0
            stage='fits';done=0;start=time.perf_counter()
            for task in tasks():
                p=result_path(task)
                if p.exists():check_completed(task,p);continue
                if STOP.exists() or done>=args.max_fits:break
                save(session/'last_guard.json',guard())
                fit(task,common,training);done+=1
                current=counts();current.update(updated_utc=now(),session_new_fits=done,session_seconds=time.perf_counter()-start)
                save(OUT/'progress.json',current)
                print(f'PROGRESS {current["ok"]}/120 new fits; {current["pending"]} remaining.',flush=True)
            stage='integrity';verify_manifest()
            current=counts();save(OUT/'progress.json',{**current,'updated_utc':now()})
            if current['ok']==120 and not STOP.exists():
                stage='analysis'
                from analysis import analyze
                analyze()
            save(session/'end.json',{'utc':now(),'status':'complete' if current['ok']==120 else 'paused','counts':current})
            return 0
    except EnvironmentBusy as exc:
        save(session/'blocked.json',{'utc':now(),'reason':str(exc),'stage':stage})
        print(str(exc)+'\nNo result deleted. Relaunch when other computation has ended.',flush=True)
        return 3
    except BaseException as exc:
        trace=traceback.format_exc();(session/'error.txt').write_text(trace,encoding='utf-8')
        save(FAILED,{'utc':now(),'stage':stage,'error':str(exc),'traceback':(session/'error.txt').relative_to(BASE).as_posix()})
        print(trace,flush=True);return 1

if __name__=='__main__':raise SystemExit(main())
