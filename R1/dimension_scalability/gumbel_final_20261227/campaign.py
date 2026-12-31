import os, sys, json, time, hashlib, argparse, subprocess, traceback, ctypes
from pathlib import Path
BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
OUT = BASE / 'outputs'
sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,obj):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f: json.dump(obj,f,indent=2,allow_nan=False)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def cfg(): return read(BASE/'protocol.json')
def verify():
    m=read(BASE/'manifest.json')
    bad=[p for p,h in m.items() if not (ROOT/p).exists() or sha(ROOT/p)!=h]
    if bad: raise RuntimeError('Integrity mismatch: '+repr(bad))
    return len(m)
def imports():
    sys.path.insert(0,str(BASE.parent/'diagnostic_keziou_20261223'))
    import backend as b
    from entrainement_q3 import train
    from baselines_remaining import classical
    return b,train,classical
def ktrain(x_np,subsample,updates,seed,block=True):
    b,_,_=imports(); np,torch=b.np,b.torch
    torch.cuda.synchronize(); start=time.perf_counter()
    raw=torch.as_tensor(x_np,dtype=torch.float64,device='cuda')
    x=b.kz._centreduit_t(raw); scale=raw.std(0,unbiased=False).clamp_min(1e-8)
    w=torch.eye(x.shape[1],dtype=x.dtype,device=x.device)
    rng=np.random.default_rng(seed)
    torch.cuda.synchronize(); elapsed=time.perf_counter()-start
    states=[(w/scale[None,:]).cpu().numpy()]; times=[elapsed]
    setting=cfg()['keziou']['setting']
    with torch.no_grad(),b.context(block):
        for step in range(1,updates+1):
            torch.cuda.synchronize(); t=time.perf_counter()
            xb=x if not subsample else x[torch.as_tensor(rng.choice(len(x),min(1024,len(x)),replace=False),device=x.device)]
            y=xb@w.T; h,H=b.bandwidths(y,setting)
            grad,_=b.components(y,xb,h,H,'gumbel',2.)
            w=w-setting['lr']*grad
            torch.cuda.synchronize(); elapsed+=time.perf_counter()-t
            if not bool(torch.isfinite(w).all()): raise FloatingPointError('Nonfinite Keziou update')
            states.append((w/scale[None,:]).cpu().numpy()); times.append(elapsed)
    return np.stack(states),np.array(times)
def jobs(pilot=False):
    c=cfg(); seeds=[c['pilot_seed']] if pilot else c['seeds']
    return [(s,d,m) for s in seeds for d in c['dimensions'] for m in c['methods']]
def ident(s,d,m): return f'seed{s}_D{d}_{m}'
def worker(s,d,m,pilot):
    verify(); b,train,classical=imports(); np,torch=b.np,b.torch
    if not torch.cuda.is_available() or 'RTX 2060' not in torch.cuda.get_device_name(0): raise RuntimeError('RTX2060 CUDA required')
    sc,param=b.make_case('gumbel',d,s,n=cfg()['N'])
    folder=OUT/('pilot' if pilot else 'final')/ident(s,d,m)
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').exists(): raise RuntimeError('Refusing overwrite')
    warm,_=b.make_case('gumbel',d,2312270900+d,n=64)
    if m.startswith('DV'):
        train(warm['X_np'],family='gumbel' if m=='DV' else 'fgm',param=2. if m=='DV' else 0.,critic_updates=3,milestones=(1400,),min_steps=2,max_steps=2)
    elif m.startswith('Keziou'): ktrain(warm['X_np'],m=='Keziou_subs',2,99)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); wall=time.perf_counter()
    if m.startswith('DV'):
        r=train(sc['X_np'],family='gumbel' if m=='DV' else 'fgm',param=2. if m=='DV' else 0.,critic_updates=3,milestones=(1400,),min_steps=1600,max_steps=1600)
        if not r['completed']: raise RuntimeError('DV incomplete')
        states=r['W_history']; times=r['trace'].method_seconds.to_numpy(); r['trace'].to_csv(folder/'training.csv',index=False)
        endpoints=[800,1600]
    elif m.startswith('Keziou'):
        states,times=ktrain(sc['X_np'],m=='Keziou_subs',120,s); endpoints=[30,60,120]
    else:
        r,seconds=classical(sc['X_np'],m,seed=s); states=np.asarray([r['W']]);times=np.asarray([seconds]); endpoints=[0]
    fitwall=time.perf_counter()-wall; peak=torch.cuda.max_memory_allocated()/2**20 if m not in ('FastICA','JADE') else None
    metrics={str(i):dict(**b.score(sc,states[i]),seconds=float(times[i])) for i in endpoints}
    trajectory=[dict(update=i,seconds=float(times[i]),**b.score(sc,states[i])) for i in sorted(set(range(0,len(states),20))|set(endpoints))]
    import pandas as pd
    pd.DataFrame(trajectory).to_csv(folder/'trajectory.csv',index=False)
    np.savez_compressed(folder/'states.npz',W=states,seconds=times)
    np.savez_compressed(folder/'data.npz',**{k:v for k,v in sc.items() if isinstance(v,np.ndarray)})
    verify()
    save(folder/'result.json',dict(status='ok',seed=s,D=d,method=m,pilot=pilot,protocol_sha256=sha(BASE/'protocol.json'),metrics=metrics,fit_seconds=float(times[-1]),instrumented_seconds=fitwall,peak_allocated_MiB=peak,data_sha256=sha(folder/'data.npz'),states_sha256=sha(folder/'states.npz')))
    print(ident(s,d,m),metrics[str(endpoints[-1])],flush=True)
def validate():
    verify(); b,train,_=imports(); np,torch=b.np,b.torch
    from scipy.special import kve
    checks=[]
    for d in (2,5,10):
        rng=np.random.default_rng(2312270800+d); u=rng.uniform(.15,.85,(19,d)); ss=np.sum((-np.log(u))**2,axis=1); z=np.sqrt(ss); nu=d-.5
        expected=-.5*np.log(np.pi)-.5*nu*np.log(4*ss)+np.log(kve(nu,z))-z+np.sum(np.log(2)+np.log(-np.log(u))-np.log(u),axis=1)
        np.testing.assert_allclose(b.densities.gumbel_logpdf(u,2.),expected,atol=1e-8,rtol=0)
        sc,_=b.make_case('gumbel',d,2312270800+d,n=64)
        assert b.score(sc,np.linalg.inv(sc['A_eff_np']))['Amari']<1e-8
        x=b.kz._centreduit_t(torch.as_tensor(sc['X_np'],dtype=torch.float64,device='cuda'))
        mat=torch.eye(d,dtype=x.dtype,device=x.device); y=x@mat.T
        h,H=b.bandwidths(y,cfg()['keziou']['setting']); gradient,_=b.components(y,x,h,H,'gumbel',2.)
        direction=torch.as_tensor(rng.normal(size=(d,d)),dtype=x.dtype,device=x.device);direction/=direction.norm()
        fd=(b.objective_fixed(mat+1e-6*direction,x,h,H,'gumbel',2.)-b.objective_fixed(mat-1e-6*direction,x,h,H,'gumbel',2.))/2e-6
        analytic=float((gradient*direction).sum())
        if abs(fd-analytic)/max(1.,abs(fd),abs(analytic))>.005:raise AssertionError('CDF/gradient directional check failed')
        dense,_=ktrain(sc['X_np'],False,4,99,False); blocked,_=ktrain(sc['X_np'],False,4,99,True)
        np.testing.assert_allclose(dense,blocked,atol=1e-7,rtol=1e-8)
        old=[]; b.train(sc['X_np'],'gumbel',2.,cfg()['keziou']['setting'],4,old.append)
        np.testing.assert_allclose(blocked,np.asarray([r['W'] for r in old]),atol=1e-7,rtol=1e-8)
        sub,_=ktrain(sc['X_np'],True,4,99)
        np.testing.assert_allclose(sub,blocked,atol=1e-7,rtol=1e-8)
        for family,param in [('gumbel',2.),('fgm',0.)]:
            r=train(sc['X_np'],family=family,param=param,critic_updates=3,milestones=(1400,),min_steps=3,max_steps=3)
            assert r['completed'] and np.isfinite(r['W_history']).all()
        checks.append(dict(D=d,dense_block_max_error=float(np.max(np.abs(dense-blocked))),directional_error=abs(fd-analytic)))
    verify();save(OUT/'validation.json',dict(passed=True,manifest_sha256=sha(BASE/'manifest.json'),checks=checks));print('Validation OK',flush=True)
def analyze(pilot=False):
    import pandas as pd
    records=[]; missing=[]
    for s,d,m in jobs(pilot):
        p=OUT/('pilot' if pilot else 'final')/ident(s,d,m)/'result.json'
        if not p.exists():missing.append(ident(s,d,m));continue
        r=read(p)
        for ep,v in r['metrics'].items():records.append(dict(seed=s,D=d,method=m,update=int(ep),**v,peak_allocated_MiB=r['peak_allocated_MiB']))
    dest=OUT/('pilot_analysis' if pilot else 'analysis');dest.mkdir(parents=True,exist_ok=True)
    df=pd.DataFrame(records);df.to_csv(dest/'individual_results.csv',index=False)
    if len(df):df.groupby(['D','method','update']).agg({k:['mean','std','min','median'] for k in ['SNR_dB','Amari','abs_r','MSE','seconds']}).to_csv(dest/'summary.csv')
    timing={}
    for d in cfg()['dimensions']:
        rows=[read(p) for p in (OUT/('pilot' if pilot else 'final')).glob(f'*_D{d}_*/result.json')]
        timing[str(d)]=sum(r['instrumented_seconds'] for r in rows)
    savefile=dest/'status.json';savefile.write_text(json.dumps(dict(completed=len(records),missing=missing,per_dimension_seconds=timing,estimated_20_seed_fit_hours=sum(timing.values())*20/3600 if pilot and not missing else None),indent=2))
    if not pilot and not missing:
        from scipy.stats import ttest_rel,t
        import numpy as np
        from statsmodels.stats.multitest import multipletests
        tests=[];diffs=[]
        final=df[((df.method.str.startswith('DV'))&(df['update']==1600))|((df.method.str.startswith('Keziou'))&(df['update']==120))|df.method.isin(['FastICA','JADE'])]
        for d in cfg()['dimensions']:
            for method in cfg()['methods'][1:]:
                a=final[(final.D==d)&(final.method=='DV')].set_index('seed');v=final[(final.D==d)&(final.method==method)].set_index('seed')
                for metric in ['SNR_dB','Amari']:
                    delta=a[metric]-v[metric];se=delta.std(ddof=1)/np.sqrt(len(delta));half=t.ppf(.975,len(delta)-1)*se
                    p=1. if np.all(delta==0) else float(ttest_rel(a[metric],v[metric]).pvalue)
                    tests.append(dict(D=d,comparator=method,metric=metric,mean_difference=float(delta.mean()),ci_low=float(delta.mean()-half),ci_high=float(delta.mean()+half),p_raw=p,wins=int((delta>0).sum()) if metric=='SNR_dB' else int((delta<0).sum()),ties=int((delta==0).sum())))
                    diffs.extend(dict(D=d,comparator=method,metric=metric,seed=int(s),difference=float(x)) for s,x in delta.items())
        adjusted=multipletests([r['p_raw'] for r in tests],method='holm')[1]
        for r,p in zip(tests,adjusted):r['p_Holm']=float(p)
        pd.DataFrame(tests).to_csv(dest/'paired_tests.csv',index=False);pd.DataFrame(diffs).to_csv(dest/'paired_differences.csv',index=False)
    print(savefile.read_text(),flush=True)
def run(pilot):
    verify()
    if not (OUT/'validation.json').exists():validate()
    if read(OUT/'validation.json')['manifest_sha256']!=sha(BASE/'manifest.json'):raise RuntimeError('Invalid validation lock')
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        for s,d,m in jobs(pilot):
            if (BASE/'STOP_AFTER_RUN').exists():print('Clean stop requested',flush=True);return
            folder=OUT/('pilot' if pilot else 'final')/ident(s,d,m)
            if (folder/'result.json').exists():
                r=read(folder/'result.json')
                assert r['protocol_sha256']==sha(BASE/'protocol.json') and r['states_sha256']==sha(folder/'states.npz')
                continue
            print('START',ident(s,d,m),flush=True)
            subprocess.run([sys.executable,'-B','-u',str(__file__),'worker','--seed',str(s),'--dimension',str(d),'--method',m]+(['--pilot'] if pilot else []),cwd=ROOT,check=True,timeout=3600)
        analyze(pilot)
    finally:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['validate','pilot','run','worker','analyze']);p.add_argument('--seed',type=int);p.add_argument('--dimension',type=int);p.add_argument('--method');p.add_argument('--pilot',action='store_true');a=p.parse_args()
    try:
        if a.command=='worker':worker(a.seed,a.dimension,a.method,a.pilot)
        elif a.command=='validate':validate()
        elif a.command=='analyze':analyze(a.pilot)
        else:run(a.command=='pilot')
    except Exception:
        OUT.mkdir(parents=True,exist_ok=True);(BASE/'STOP_AFTER_RUN').touch();(OUT/f'error_{time.time_ns()}.txt').write_text(traceback.format_exc());raise
