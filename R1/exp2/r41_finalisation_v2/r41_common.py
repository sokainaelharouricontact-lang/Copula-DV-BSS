import sys,os,time,traceback,argparse,importlib.util,warnings
from pathlib import Path
BASE=Path(__file__).resolve().parent
def module_path(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module;spec.loader.exec_module(module);return module
OLD=module_path('_r41_previous_study',BASE.parent/'r41ab_signes_calibration/study.py')
I=OLD.I;np=I.np;torch=I.torch;ref=I.ref
sys.path.insert(0,str(BASE))
ROOT=I.ROOT;OUT=BASE/'outputs';CFG=I.read(BASE/'protocol.json')
read,write,save_npz,load_npz,sha,utc,stamp,rng=I.read,I.write,I.save_npz,I.load_npz,I.sha,I.utc,I.stamp,I.rng
relative=I.previous.relative
DOUT=BASE.parent/'r41d_statistiques/outputs/20261209T125050_839663'
class RequestedStop(Exception):pass
def files():return {relative(p):sha(p) for p in sorted(BASE.iterdir()) if p.suffix in ('.py','.json','.txt')}
def protected(full=False):
    OLD.F.check();lock=read(OLD.OUT/'lock.json')
    assert lock['files']==OLD.fingerprints(),'Previous AB code changed'
    if full:assert lock['inputs']==OLD.inputs(),'Previous AB inputs changed'
    dlock=read(DOUT.parent/'lock.json')
    for p,h in dlock['files'].items():assert sha(ROOT/p)==h,p
    if full:
        for p,h in read(DOUT/'audit.json')['files'].items():assert sha(DOUT/p)==h,p
def check(full=False):
    protected(full)
    if (BASE/'STOP_AFTER_RUN').exists():raise RequestedStop('Local STOP_AFTER_RUN present')
    if (OUT/'lock.json').exists():
        lock=read(OUT/'lock.json');assert lock['files']==files(),'Extension code/protocol changed'
        if full:
            for p,h in lock['inputs'].items():assert sha(ROOT/p)==h,p
def old_inputs():
    paths=list(OLD.OUT.glob('fits/*/*/*'))+list(OLD.OUT.glob('cases/*/*/*'))
    for seed in CFG['a_seeds']:paths.extend((OLD.old_case(seed)/'fits').glob('identity.*'))
    paths.extend(DOUT.glob('*'))
    return {relative(p):sha(p) for p in sorted(paths) if p.is_file()}
def sources(seed,stream,n=4000):return OLD.sources(seed,stream,n)
def prepare(seed):
    if seed in CFG['a_seeds']:return OLD.obs(seed)
    folder=OUT/'b/data'/str(seed);path=folder/'observations.npz';meta=folder/'metadata.json'
    if not path.exists():
        start=time.perf_counter();a=I.ld.mixing(2,seed);s=sources(seed,200);raw=s@a.T;center=raw.mean(0);xc=raw-center
        eig,vec=np.linalg.eigh(xc.T@xc/len(xc));assert eig.min()>1e-12
        p=(vec/np.sqrt(eig))@vec.T;x=xc@p.T;val=(sources(seed,201)@a.T-center)@p.T;pre=time.perf_counter()-start
        start=time.perf_counter()
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter('always');r=I.lm.run_fastica(x,random_state=seed,max_iter=2000,tol=1e-4)
        b=I.diag.orient(r['W'],x);init=time.perf_counter()-start
        save_npz(path,X_train=x,X_validation=val,A=a,P=p,center=center,B0_fastica=b)
        write(meta,dict(utc=utc(),pre_seconds=pre,initializer_seconds={'fastica':init},warnings=[str(w.message) for w in captured],arrays_sha256=sha(path)))
    m=read(meta);assert m['arrays_sha256']==sha(path);return load_npz(path),m
def calibration(seed):
    folder=OUT/'b/calibration'/str(seed);path=folder/'fit.json'
    if not path.exists():
        start=time.perf_counter();fit=sources(seed,203);val=sources(seed,204,2000);generation=time.perf_counter()-start
        r=ref.calibrate(fit,val,I.previous.lc.protocol()['parametric_reference']['families_D2'])
        start=time.perf_counter();ranks=ref.ranks(fit);beta_seconds=time.perf_counter()-start
        save_npz(folder/'fit.npz',fit=fit,validation=val,ranks=ranks)
        write(path,dict(utc=utc(),**r,generation_seconds=generation,beta_seconds=beta_seconds,state_sha256=sha(folder/'fit.npz')))
    r=read(path);assert r['state_sha256']==sha(folder/'fit.npz');return r,load_npz(folder/'fit.npz')
def target(seed,kind):
    if kind in CFG['a_targets']:return OLD.target(seed,kind)
    r,z=calibration(seed)
    if kind=='beta':return ref.Target('beta',0.,2,z['ranks']),r['generation_seconds']+r['beta_seconds']
    c=next(v for v in r['candidates'] if v['family']=='fgm') if kind=='fgm_estimated' else r['selected']
    setup=max(0.,r['seconds_parametric']-sum(v['seconds'] for v in r['candidates']))
    seconds=c['seconds']+setup if kind=='fgm_estimated' else r['seconds_parametric']
    return ref.Target(c['family'],c['parameter'],2),r['generation_seconds']+seconds
def specs():return OLD.specs()
def fit_path(panel,seed,kind,name):return OUT/panel/'fits'/kind/str(seed)/(name+'.json')
def get_fit(panel,seed,kind,name):
    if panel=='a' and name!='identity':return OLD.get_fit(seed,kind,name)
    path=fit_path(panel,seed,kind,name);r=read(path);assert r['status']=='ok'
    if 'source_record' in r:assert sha(ROOT/r['source_record'])==r['source_sha256']
    p=ROOT/r['state_path'];assert sha(p)==r['state_sha256'];return r,load_npz(p)
def ensure_fit(panel,seed,kind,name,b0,x,t):
    path=fit_path(panel,seed,kind,name)
    if path.exists():
        r,z=get_fit(panel,seed,kind,name);assert np.array_equal(z['B0'],b0) and r['target']==t.description();return
    check();source=None;state=None;origin='new'
    if panel=='a' and kind=='fgm_exact':
        source=OLD.old_case(seed)/'fits/identity.json';prior=read(source);state=source.with_suffix('.npz');origin='old_identity'
        assert prior['status']=='ok' and prior['target']==t.description() and prior['state_sha256']==sha(state)
    if panel=='b':
        for earlier in CFG['b_targets'][:CFG['b_targets'].index(kind)]:
            candidate=fit_path(panel,seed,earlier,name)
            if candidate.exists() and OLD.same_target(t,target(seed,earlier)[0]):
                source=candidate;prior,z=get_fit(panel,seed,earlier,name);state=ROOT/prior['state_path'];origin='identical_target_alias';break
    if source:
        z=load_npz(state);assert np.array_equal(z['B0'],b0)
        record=dict(status='ok',origin=origin,seconds=prior['seconds'],source_record=relative(source),source_sha256=sha(source),state_path=relative(state),state_sha256=sha(state),target=t.description(),source_inputs=False,utc=utc())
        print(utc(),'REUSE',panel,seed,kind,name,flush=True)
    else:
        print(utc(),'FIT',panel,seed,kind,name,flush=True);r=I.previous.fit_dv(x,b0,t,seed);state=path.with_suffix('.npz')
        save_npz(state,B0=b0,B=r['B'],loss=r['loss'])
        record=dict(status='ok',origin=origin,seconds=r['seconds'],state_path=relative(state),state_sha256=sha(state),target=t.description(),source_inputs=False,utc=utc())
    write(path,record)
def selection_path(seed,kind):return OUT/'b/cases'/kind/str(seed)/'selection.json'
def select_b(seed,kind,d,meta):
    path=selection_path(seed,kind)
    if path.exists():return read(path)
    t,cal_seconds=target(seed,kind);scores={};gt={};st={}
    for bins in (30,10,20):
        start=time.perf_counter();q=OLD.grid(t,bins);gt[str(bins)]=time.perf_counter()-start
        save_npz(path.parent/f'grid{bins}.npz',q=q);scores[str(bins)]={};elapsed=0.
        for name,_,_ in specs():
            _,z=get_fit('b',seed,kind,name);start=time.perf_counter();u=ref.pseudo(d['X_validation']@z['B'].T)
            prob=hist(u,bins);v=kl(prob,q);elapsed+=time.perf_counter()-start;scores[str(bins)][name]=v
        st[str(bins)]=elapsed
    choices={bins:min(values,key=values.get) for bins,values in scores.items()}
    fits=sum(get_fit('b',seed,kind,n)[0]['seconds'] for n,_,_ in specs())
    r=dict(utc=utc(),choices=choices,scores=scores,source_metrics_used=False,primary='30',target=t.description(),costs=dict(fits_seconds=fits,preprocessing_seconds=meta['pre_seconds'],initializer_seconds=meta['initializer_seconds']['fastica'],calibration_seconds=cal_seconds,grid_seconds=gt,selection_seconds=st))
    write(path,r);return r
def hist(u,bins):
    index=np.minimum((np.asarray(u)*bins).astype(np.int64),bins-1)
    return np.bincount(index[:,0]*bins+index[:,1],minlength=bins*bins).reshape(bins,bins)/len(u)
def kl(p,q):
    mask=p>0;v=float(np.sum(p[mask]*np.log(p[mask]/q[mask])));assert np.isfinite(v);return v
def test_sources(seed):
    if seed in CFG['a_seeds']:return load_npz(OLD.old_case(seed)/'heldout_test.npz')['S_test']
    assert all(selection_path(seed,k).exists() for k in CFG['b_targets']),'All variants selected before test access'
    path=OUT/'b/data'/str(seed)/'heldout_test.npz'
    if not path.exists():save_npz(path,S_test=sources(seed,202))
    return load_npz(path)['S_test']
def metrics(s,b,d):
    w=b@d['P'];y=(s@d['A'].T-d['center'])@w.T;r=I.previous.evaluate(s,y,w,d['A'])
    sc=s-s.mean(0);yc=y-y.mean(0);cols=r['permutation'];yc=yc[:,cols]
    projected=sc@np.linalg.lstsq(sc,yc,rcond=None)[0];alpha=(sc*yc).sum(0)/(sc*sc).sum(0);desired=sc*alpha;interference=projected-desired
    sir=10*np.log10(((desired**2).mean(0)+1e-14)/((interference**2).mean(0)+1e-14))
    gain=(w@d['A'])[cols];desired_gain=sc*np.diag(gain);interference_gain=sc@gain.T-desired_gain
    gain_sir=10*np.log10(((desired_gain**2).mean(0)+1e-14)/((interference_gain**2).mean(0)+1e-14))
    r.update(SIR_dB=float(sir.mean()),SIR_per_source=sir.tolist(),SIR_gain_dB=float(gain_sir.mean()),success=int(r['SNR_dB']>=CFG['success_threshold_dB']))
    assert np.isfinite([r['SNR_dB'],r['Amari'],r['SIR_dB'],r['SIR_gain_dB']]).all();return r
def evaluate_b(seed,d):
    path=OUT/'b/results'/f'{seed}.json'
    if path.exists():return
    s=test_sources(seed);rows={}
    for kind in CFG['b_targets']:
        rows[kind]={name:metrics(s,get_fit('b',seed,kind,name)[1]['B'],d) for name,_,_ in specs()}
    write(path,dict(utc=utc(),metrics=rows,selection_sha256={k:sha(selection_path(seed,k)) for k in CFG['b_targets']}))
def campaign(panel):
    check(full=True);assert (OUT/'lock.json').exists();I.previous.environment();session=stamp();started=time.perf_counter();outcome='interrupted'
    write(OUT/'sessions'/(session+'_start.json'),dict(panel=panel,utc=utc(),pid=os.getpid()))
    try:
        for seed in CFG[panel+'_seeds']:
            d,meta=prepare(seed)
            for kind in CFG[panel+'_targets']:
                t,_=target(seed,kind)
                ss=[('identity',[0,1],[1,1])] if panel=='a' else specs()
                for name,perm,sign in ss:
                    b0=np.eye(2) if panel=='a' else d['B0_fastica'][perm]*np.asarray(sign)[:,None]
                    ensure_fit(panel,seed,kind,name,b0,d['X_train'],t)
                if panel=='b':select_b(seed,kind,d,meta)
                print(utc(),'CASE COMPLETE',panel,seed,kind,flush=True)
            if panel=='b':evaluate_b(seed,d)
        check(full=True);outcome='complete'
    except RequestedStop:outcome='requested_stop';raise
    except Exception:outcome='error';raise
    finally:write(OUT/'sessions'/(session+'_end.json'),dict(panel=panel,utc=utc(),seconds=time.perf_counter()-started,outcome=outcome))
def smoke():
    check(full=True);env=I.previous.environment();folder=OUT/'preflight'/stamp();checks={}
    for seed in CFG['a_seeds']:
        d,_=prepare(seed)
        for kind in CFG['a_targets']:
            t,_=target(seed,kind)
            for name,perm,sign in specs():
                r,z=OLD.get_fit(seed,kind,name);assert r['target']==t.description() and np.array_equal(z['B0'],d['B0_fastica'][perm]*np.asarray(sign)[:,None])
        old=OLD.old_case(seed)/'fits/identity.json';r=read(old);assert r['state_sha256']==sha(old.with_suffix('.npz'))
        assert np.array_equal(load_npz(old.with_suffix('.npz'))['B0'],np.eye(2))
    checks['compatible_previous_candidates']=660
    seed=1899500000;d,_=prepare(seed);r,z=calibration(seed)
    for kind in CFG['b_targets']:
        q=OLD.grid(target(seed,kind)[0],10);assert abs(q.sum()-1)<1e-10
    result=I.previous.fit_dv(d['X_train'],d['B0_fastica'],target(seed,'beta')[0],seed)
    save_npz(folder/'reserved_beta_fit.npz',B=result['B'],loss=result['loss'])
    truth=np.linalg.inv(d['P']@d['A']);m=metrics(sources(seed,202),truth,d);assert m['SNR_dB']>100 and m['SIR_dB']>100 and m['Amari']<1e-12
    m=metrics(sources(seed,202),result['B'],d);assert abs(m['SIR_dB']-m['SNR_dB'])<1e-7
    from r41_diagnostics import numerical_smoke
    checks.update(numerical_smoke())
    from r41_analysis import statistical_smoke
    checks.update(statistical_smoke())
    check(full=True);write(folder/'passed.json',dict(ok=True,utc=utc(),environment=env,checks=checks,files=files(),inputs=old_inputs(),pilot_seconds=result['seconds']))
    print('Smoke test OK.',flush=True)
def freeze():
    check(full=True)
    if (OUT/'lock.json').exists():print('Existing lock verified');return
    p=sorted((OUT/'preflight').glob('*/passed.json'))[-1];r=read(p);assert r['files']==files() and r['inputs']==old_inputs()
    assert not any((OUT/'b/data'/str(seed)).exists() for seed in CFG['b_seeds'])
    write(OUT/'lock.json',dict(utc=utc(),files=files(),inputs=r['inputs'],preflight=relative(p)))
    print('Validation OK: A60 new; B<=640 new; no relock',flush=True)
def guarded(command,fn):
    try:
        with I.Awake():fn()
    except RequestedStop:print('Stopped cleanly after current fit.',flush=True)
    except Exception:
        tb=traceback.format_exc();write(OUT/'errors'/(stamp()+'.json'),dict(utc=utc(),command=command,traceback=tb));(BASE/'STOP_AFTER_RUN').touch();print(tb,flush=True);raise
if __name__=='__main__':
    sys.modules['r41_common']=sys.modules[__name__]
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['smoke','freeze','a','b']);arg=parser.parse_args()
    guarded(arg.command,lambda:campaign(arg.command) if arg.command in ('a','b') else globals()[arg.command]())
