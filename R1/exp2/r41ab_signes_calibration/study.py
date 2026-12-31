import sys,time,itertools,traceback,argparse
from pathlib import Path
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parent/'equite_reference_selection'))
import infra as I
import factorial as F
from selection import target_grid as old_grid
from methodes._copula_utils import kendall_tau_from_copula_param
sys.path.insert(0,str(BASE.parent/'r41d_statistiques'))
from r41_stats import preflight as stats_preflight
np,torch,ref=I.np,I.torch,I.ref
OUT=BASE/'outputs';CFG=I.read(BASE/'protocol.json');SEEDS=CFG['seeds'];KINDS=list(dict.fromkeys(CFG['a_targets']+CFG['b_targets']))
class RequestedStop(Exception):pass

def case(seed):return dict(block='families',group='fgm',seed=seed,id=f'families/fgm/{seed}')
def old_data(seed):return I.previous.OUT/'data/families'/str(seed)/'fgm'
def old_case(seed):return I.previous.OUT/'cases/families/fgm'/str(seed)
def specs():
    return [(f'fastica_p{p}_s{s}',list(perm),sign) for p,perm in enumerate(((0,1),(1,0))) for s,sign in enumerate(((1,1),(-1,1),(1,-1),(-1,-1)))]
def fingerprints():
    files=[p for p in BASE.iterdir() if p.suffix in ('.py','.json','.txt')]
    files+=[BASE.parent/'r41d_statistiques/r41_stats.py']
    return {I.previous.relative(p):I.sha(p) for p in sorted(files)}
def inputs():
    paths=[]
    for seed in SEEDS:
        paths+=[old_data(seed)/'observations.npz',old_data(seed)/'metadata.json',old_case(seed)/'heldout_test.npz',old_case(seed)/'result.json']
        for name in ('fastica_p0_s0','fastica_p0_s1'):
            paths.extend([old_case(seed)/'fits'/(name+suffix) for suffix in ('.json','.npz')])
    return {I.previous.relative(p):I.sha(p) for p in paths}
def check(full=False):
    F.check()
    if (BASE/'STOP_AFTER_RUN').exists():raise RequestedStop('Local STOP_AFTER_RUN present')
    if (OUT/'lock.json').exists():
        lock=I.read(OUT/'lock.json');assert lock['files']==fingerprints(),'R41ab code lock mismatch'
        if full:assert lock['inputs']==inputs(),'R41ab input lock mismatch'
def obs(seed):
    folder=old_data(seed);meta=I.read(folder/'metadata.json');assert meta['arrays_sha256']==I.sha(folder/'observations.npz')
    return I.load_npz(folder/'observations.npz'),meta
def sources(seed,stream,n=4000):return I.diag.quantile(ref.Target('fgm',.9,2).sample(n,I.rng(seed,stream)))
def calibration(seed):
    folder=OUT/'calibration'/str(seed);path=folder/'fit.json'
    if not path.exists():
        start=time.perf_counter();fit=sources(seed,203);val=sources(seed,204,2000);generation=time.perf_counter()-start
        candidates=I.previous.lc.protocol()['parametric_reference']['families_D2'];r=ref.calibrate(fit,val,candidates)
        started=time.perf_counter();ranks=ref.ranks(fit);beta_seconds=time.perf_counter()-started
        I.save_npz(folder/'fit.npz',fit=fit,validation=val,ranks=ranks)
        I.write(path,dict(utc=I.utc(),**r,generation_seconds=generation,beta_seconds=beta_seconds,state_sha256=I.sha(folder/'fit.npz')))
    r=I.read(path);assert r['state_sha256']==I.sha(folder/'fit.npz');return r,I.load_npz(folder/'fit.npz')
def target(seed,kind):
    if kind=='fgm_exact':return ref.Target('fgm',.9,2),0.
    if kind=='gaussian_tau':return I.previous.family_target('gaussian'),0.
    if kind=='amh_tau':return I.previous.family_target('amh'),0.
    if kind=='independence':return ref.Target('independence',0.,2),0.
    r,z=calibration(seed)
    if kind=='beta':return ref.Target('beta',0.,2,z['ranks']),r['generation_seconds']+r['beta_seconds']
    selected=next(c for c in r['candidates'] if c['family']=='fgm') if kind=='fgm_estimated' else r['selected']
    fitting=selected['seconds'] if kind=='fgm_estimated' else r['seconds_parametric']
    return ref.Target(selected['family'],selected['parameter'],2),r['generation_seconds']+fitting
def same_target(a,b):
    return a.family==b.family and float(a.param).hex()==float(b.param).hex() and ((a.beta_ranks is None and b.beta_ranks is None) or (a.beta_ranks is not None and b.beta_ranks is not None and np.array_equal(a.beta_ranks,b.beta_ranks)))
def grid(t,bins):return np.full((bins,bins),1./bins**2) if t.family=='independence' else old_grid(t,bins)
def fit_path(seed,kind,name):return OUT/'fits'/kind/str(seed)/(name+'.json')
def get_fit(seed,kind,name):
    r=I.read(fit_path(seed,kind,name));assert r['status']=='ok'
    if 'source_record' in r:assert I.sha(I.ROOT/r['source_record'])==r['source_sha256']
    p=I.ROOT/r['state_path'];assert I.sha(p)==r['state_sha256'];z=I.load_npz(p)
    assert np.isfinite(z['B']).all() and np.isfinite(z['loss']).all();return r,z

def ensure_fit(seed,kind,name,b0,d,t):
    path=fit_path(seed,kind,name)
    if path.exists():
        r,z=get_fit(seed,kind,name);assert np.array_equal(z['B0'],b0) and r['target']==t.description();return
    check();origin=None;prior=None
    if kind=='fgm_exact' and name in ('fastica_p0_s0','fastica_p0_s1'):
        source=old_case(seed)/'fits'/(name+'.json');prior=I.read(source);state=source.with_suffix('.npz')
        assert prior['status']=='ok' and prior['state_sha256']==I.sha(state) and prior['target']==t.description();origin='old_exact_FGM'
    else:
        for earlier in KINDS[:KINDS.index(kind)]:
            source=fit_path(seed,earlier,name)
            if source.exists() and same_target(t,target(seed,earlier)[0]):
                prior,z=get_fit(seed,earlier,name);state=I.ROOT/prior['state_path'];origin='identical_target_alias';break
    if origin:
        z=I.load_npz(state);assert np.array_equal(z['B0'],b0)
        I.write(path,dict(utc=I.utc(),status='ok',origin=origin,source_record=I.previous.relative(source),source_sha256=I.sha(source),state_path=I.previous.relative(state),state_sha256=I.sha(state),seconds=prior['seconds'],target=t.description(),source_inputs=False))
        print(I.utc(),'REUSE',seed,kind,name,origin,flush=True);return
    print(I.utc(),'FIT',seed,kind,name,flush=True)
    result=I.previous.fit_dv(d['X_train'],b0,t,seed);state=path.with_suffix('.npz')
    I.save_npz(state,B0=b0,B=result['B'],loss=result['loss'])
    I.write(path,dict(utc=I.utc(),status='ok',origin='new',state_path=I.previous.relative(state),state_sha256=I.sha(state),seconds=result['seconds'],target=t.description(),source_inputs=False))

def one_case(seed,kind):
    check();folder=OUT/'cases'/kind/str(seed);d,meta=obs(seed);t,cal_seconds=target(seed,kind)
    for name,perm,sign in specs():ensure_fit(seed,kind,name,d['B0_fastica'][perm]*np.asarray(sign)[:,None],d,t)
    selection_path=folder/'selection.json'
    if not selection_path.exists():
        scores={};grid_times={};selection_times={}
        for bins in (30,10,20):
            started=time.perf_counter();q=grid(t,bins);grid_times[str(bins)]=time.perf_counter()-started
            I.save_npz(folder/f'grid{bins}.npz',q=q);scores[str(bins)]={};durations=[]
            for name,_,_ in specs():
                _,z=get_fit(seed,kind,name);started=time.perf_counter();u=ref.pseudo(d['X_validation']@z['B'].T)
                empirical=np.histogram2d(u[:,0],u[:,1],bins=[np.linspace(0,1,bins+1)]*2)[0]/len(u);mask=empirical>0
                score=float((empirical[mask]*np.log(empirical[mask]/q[mask])).sum());assert np.isfinite(score)
                scores[str(bins)][name]=score;durations.append(time.perf_counter()-started)
            selection_times[str(bins)]=sum(durations)
        records=[get_fit(seed,kind,name)[0] for name,_,_ in specs()]
        costs=dict(fits_seconds=sum(r['seconds'] for r in records),preprocessing_seconds=meta['pre_seconds'],initializer_seconds=meta['initializer_seconds']['fastica'],calibration_seconds=cal_seconds,
            grid_seconds=grid_times,selection_seconds=selection_times)
        choices={bins:min(values,key=values.get) for bins,values in scores.items()}
        I.write(selection_path,dict(utc=I.utc(),choices=choices,scores=scores,costs=costs,primary='30',target=t.description(),source_metrics_used=False))
    result_path=folder/'result.json'
    if not result_path.exists():
        selection=I.read(selection_path);s=I.load_npz(old_case(seed)/'heldout_test.npz')['S_test'];raw=s@d['A'].T;metrics={}
        for name,_,_ in specs():
            _,z=get_fit(seed,kind,name);w=z['B']@d['P'];metrics[name]=I.previous.evaluate(s,(raw-d['center'])@w.T,w,d['A'])
        for init in ('fastica','jade'):
            w=d['B0_'+init]@d['P'];metrics['bare_'+init]=I.previous.evaluate(s,(raw-d['center'])@w.T,w,d['A'])
        I.write(result_path,dict(utc=I.utc(),metrics=metrics,selection_sha256=I.sha(selection_path)))
    print(I.utc(),'CASE COMPLETE',seed,kind,flush=True)

def smoke():
    check(full=True);env=I.previous.environment();checks=stats_preflight();folder=OUT/'preflight'/I.stamp()
    for seed in SEEDS:
        d,_=obs(seed)
        for name,perm,sign in specs()[:2]:
            p=old_case(seed)/'fits'/(name+'.json');r=I.read(p);z=I.load_npz(p.with_suffix('.npz'))
            assert r['state_sha256']==I.sha(p.with_suffix('.npz')) and np.array_equal(z['B0'],d['B0_fastica'][perm]*np.asarray(sign)[:,None])
    checks['compatible_reused_fits']=40
    for kind in CFG['a_targets']:
        t,_=target(SEEDS[0],kind);q=grid(t,10);assert abs(q.sum()-1)<1e-8 and np.max(abs(q.sum(0)-.1))<1e-6
        tau=0. if t.family=='independence' else kendall_tau_from_copula_param(t.family,t.param)
        assert abs(tau-(0. if kind=='independence' else .2))<1e-12
    reserved=1899400000;r,z=calibration(reserved)
    for kind in CFG['b_targets']:
        t,_=target(reserved,kind);q=grid(t,10);assert abs(q.sum()-1)<1e-8
    s=sources(reserved,200);raw=s@I.ld.mixing(2,reserved).T;xc=raw-raw.mean(0);eig,vec=np.linalg.eigh(xc.T@xc/len(xc));x=xc@((vec/np.sqrt(eig))@vec.T).T
    print('SMOKE independent reference,800 original DV updates',flush=True)
    pilot=I.previous.fit_dv(x,np.eye(2),ref.Target('independence',0.,2),reserved)
    I.save_npz(folder/'independence_pilot.npz',B=pilot['B'],loss=pilot['loss'])
    I.write(folder/'passed.json',dict(ok=True,utc=I.utc(),files=fingerprints(),inputs=inputs(),checks=checks,environment=env,pilot_seconds=pilot['seconds']))
    print('Smoke test OK.',flush=True)
def freeze():
    check(full=True)
    if (OUT/'lock.json').exists():print('Existing R41ab lock verified');return
    p=sorted((OUT/'preflight').glob('*/passed.json'))[-1];r=I.read(p);assert r['ok'] and r['files']==fingerprints() and r['inputs']==inputs()
    I.write(OUT/'lock.json',dict(utc=I.utc(),files=fingerprints(),inputs=inputs(),preflight=I.previous.relative(p)))
    print('Validation OK; a<=600 new, b<=480 new; no relock',flush=True)
def campaign(panel):
    check(full=True);assert (OUT/'lock.json').exists();started=time.perf_counter();session=I.stamp()
    I.write(OUT/'sessions'/(session+'_start.json'),dict(utc=I.utc(),panel=panel,pid=I.os.getpid()))
    outcome='interrupted'
    try:
        for seed in SEEDS:
            for kind in CFG[panel+'_targets']:one_case(seed,kind)
        check(full=True);outcome='complete'
    except RequestedStop:outcome='requested_stop';raise
    except Exception:outcome='error';raise
    finally:I.write(OUT/'sessions'/(session+'_end.json'),dict(utc=I.utc(),panel=panel,outcome=outcome,seconds=time.perf_counter()-started))
def status():
    rows=[]
    for kind in KINDS:
        records=[I.read(p) for p in (OUT/'fits'/kind).glob('*/*.json')]
        rows.append(dict(target=kind,ok=len(records),expected=160,new=sum(r['origin']=='new' for r in records),reused=sum(r['origin']!='new' for r in records),cases=len(list((OUT/'cases'/kind).glob('*/result.json')))))
    print(I.json.dumps(rows,indent=2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['smoke','freeze','a','b','status']);arg=p.parse_args()
    try:
        with I.Awake():
            if arg.command in ('a','b'):campaign(arg.command)
            else:globals()[arg.command]()
    except RequestedStop:print('Stopped cleanly after current fit.',flush=True)
    except Exception:
        tb=traceback.format_exc();I.write(OUT/'errors'/(I.stamp()+'.json'),dict(utc=I.utc(),command=arg.command,traceback=tb));(BASE/'STOP_AFTER_RUN').touch();print(tb,flush=True);raise
