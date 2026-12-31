import argparse
from infra import *
from scores import grid_cached,reference_sample,kernel_mean,rank_scores
from phase1 import rank_correlation,summarize_regret,mean_defined
from training import objective

S2=OUT/'stage2';P2=read(BASE/'stage2_protocol.json')
def files():
    return {previous.relative(BASE/p):sha(BASE/p) for p in ('stage2_protocol.json','stage2.py')}
def check():
    verify();stop()
    if (S2/'lock.json').exists():assert read(S2/'lock.json')['files']==files(),'Stage2 lock mismatch'
def freeze():
    check()
    if not (S2/'lock.json').exists():
        pilots=sorted((S2/'preflight').glob('*.json'));assert pilots,'Preflight required'
        pilot=read(pilots[-1]);assert pilot['ok'] and pilot['files']==files()
        write(S2/'lock.json',dict(utc=utc(),files=files(),phase1_sha=sha(OUT/'phase1_lock.json'),preflight=previous.relative(pilots[-1])))
def specs():
    for init in P2['initializers']:
        for p,perm in enumerate(P2['permutations']):
            for s,sign in enumerate(P2['signs']):yield f'{init}_p{p}_s{s}',init,perm,sign
def path_for(seed,kind,name):
    legacy=old_case(seed,kind)/'fits'/(name+'.json')
    return legacy if legacy.exists() else S2/'fits'/kind/str(seed)/(name+'.json')
def record(seed,kind,name):
    path=path_for(seed,kind,name);r=read(path)
    assert r['status']=='ok' and r['state_sha256']==sha(path.with_suffix('.npz'))
    return r,load_npz(path.with_suffix('.npz'))
def new_fit(seed,kind,name,b0,d,reference):
    path=path_for(seed,kind,name)
    if path.exists():
        r,z=record(seed,kind,name);assert np.array_equal(b0,z['B0']),'Initial candidate mismatch';return
    check();print(utc(),'DV FIT',seed,kind,name,flush=True)
    result=previous.fit_dv(d['X_train'],b0,reference,seed)
    save_npz(path.with_suffix('.npz'),B0=b0,B=result['B'],loss=result['loss'])
    write(path,dict(utc=utc(),status='ok',seed=seed,target=kind,candidate=name,seconds=result['seconds'],source_inputs=False,
        state_sha256=sha(path.with_suffix('.npz')),reference=reference.description()))

def score_state(seed,kind,name,b,reference,d,grids,sample,vv):
    prior=OUT/'selection'/kind/str(seed)/'scores'/(name+'.json')
    if prior.exists():return read(prior)
    path=S2/'scores'/kind/str(seed)/(name+'.json')
    if not path.exists():
        result=rank_scores(ref.pseudo(d['X_validation']@b.T),grids,sample,vv)
        write(path,dict(utc=utc(),source_metrics_used=False,**result))
    return read(path)

def assess(seed,kind):
    folder=S2/'cases'/kind/str(seed)
    if (folder/'result.json').exists():return
    d=obs(seed);reference=target(seed,kind);grids={b:grid_cached(seed,reference.family,reference,b) for b in (10,20,30)}
    sample=reference_sample(seed,reference.family,reference);vv=kernel_mean(sample,sample);scores={};states={};records={}
    for name,_,_,_ in specs():
        records[name],z=record(seed,kind,name);states[name]=z['B']
    records['oracle5'],z=record(seed,kind,'oracle5');states['oracle5']=z['B']
    states['true_separator']=diag.normalize(np.linalg.inv(d['P']@d['A']))
    for name,b in states.items():scores[name]=score_state(seed,kind,name,b,reference,d,grids,sample,vv)
    choices={}
    for init in P2['initializers']:
        names=[name for name,which,_,_ in specs() if which==init]
        choices[init]={metric:min(names,key=lambda n:scores[n]['values'][metric]) for metric in P2['criteria']}
    selection=folder/'selection.json'
    if not selection.exists():write(selection,dict(utc=utc(),choices=choices,source_metrics_used=False))
    else:assert read(selection)['choices']==choices
    s=load_npz(previous.latent_paths(seed)[0])['S_test'];raw=s@d['A'].T
    metrics={}
    for name,b in states.items():
        w=b@d['P'];metrics[name]=previous.evaluate(s,(raw-d['center'])@w.T,w,d['A'])
    write(folder/'result.json',dict(utc=utc(),metrics=metrics,scores=scores,choices=choices,seconds={n:r['seconds'] for n,r in records.items()},selection_sha256=sha(selection)))

def harmonize():
    for seed in SEEDS:
        d=obs(seed);true_b=diag.normalize(np.linalg.inv(d['P']@d['A']))
        angles=np.deg2rad(5)*rng(seed,841).choice([-1,1],2);oracle=np.empty((2,2))
        for j,a in enumerate(angles):oracle[j]=true_b[j]@np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
        for kind in ('parametric','beta'):
            reference=target(seed,kind)
            for name,init,perm,sign in specs():
                b0=d['B0_'+init][perm]*np.asarray(sign)[:,None];new_fit(seed,kind,name,b0,d,reference)
            new_fit(seed,kind,'oracle5',oracle,d,reference);assess(seed,kind)
        print(utc(),'HARMONIZED SEED',seed,flush=True)
    report()

def fixed_critic(xf,xv,b,reference,seed):
    dv=diag.dv;torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    net=dv.DVTestFunction(2,128).cuda();yf=torch.as_tensor(xf@b.T,dtype=torch.float32,device='cuda');yv=torch.as_tensor(xv@b.T,dtype=torch.float32,device='cuda')
    def negative(y,generator):
        u=torch.as_tensor(reference.sample(len(y),generator),dtype=torch.float32,device='cuda');z=torch.empty_like(y)
        for j in range(2):z[:,j]=torch.sort(y[:,j]).values[torch.argsort(torch.argsort(u[:,j]))]
        return z
    generator=np.random.default_rng(seed+100000);opt=torch.optim.Adam(net.parameters(),lr=.001)
    scheduler=torch.optim.lr_scheduler.MultiStepLR(opt,[300],gamma=.1);trace=[];torch.cuda.synchronize();started=time.perf_counter()
    for k in range(800):
        y=dv.sample_batch_torch(yf,1024);value=objective(net,y,negative(y,generator))
        opt.zero_grad(set_to_none=True);(-value).backward();torch.nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step();scheduler.step();trace.append(float(value))
    with torch.no_grad():
        heldout=float(objective(net,yv,negative(yv,rng(seed,201))));fit_value=float(objective(net,yf,negative(yf,rng(seed,202))))
    torch.cuda.synchronize();seconds=time.perf_counter()-started
    assert np.isfinite(trace+[heldout,fit_value]).all(),'Nonfinite independent DV critic'
    return dict(DV_validation=heldout,DV_fit=fit_value,seconds=seconds),dict(trace=np.asarray(trace),**{'critic__'+k:v.detach().cpu().numpy() for k,v in net.state_dict().items()})

def critics():
    for seed in SEEDS:
        d=obs(seed);xf=(ld.sources('factor',2,4000,seed,83)@d['A'].T-d['center'])@d['P'].T
        data_path=S2/'critic_data'/f'{seed}.npz'
        if not data_path.exists():save_npz(data_path,X_fit=xf)
        else:assert np.array_equal(load_npz(data_path)['X_fit'],xf)
        for kind in ('parametric','beta'):
            reference=target(seed,kind);names=[n for n,i,_,_ in specs() if i=='fastica']+['true_separator']
            for name in names:
                b=diag.normalize(np.linalg.inv(d['P']@d['A'])) if name=='true_separator' else record(seed,kind,name)[1]['B']
                for repetition in range(3):
                    path=S2/'critics'/kind/str(seed)/name/(str(repetition)+'.json')
                    if path.exists():continue
                    check();print(utc(),'FIXED CRITIC',seed,kind,name,repetition,flush=True)
                    result,state=fixed_critic(xf,d['X_validation'],b,reference,seed+700000+repetition*10000)
                    save_npz(path.with_suffix('.npz'),**state);write(path,dict(utc=utc(),source_metrics_used=False,state_sha256=sha(path.with_suffix('.npz')),**result))
            scores={n:float(np.mean([read(S2/'critics'/kind/str(seed)/n/(str(r)+'.json'))['DV_validation'] for r in range(3)])) for n in names}
            path=S2/'critic_selection'/kind/(str(seed)+'.json');choice=min(names[:-1],key=lambda n:scores[n])
            if not path.exists():write(path,dict(utc=utc(),scores=scores,selected=choice,source_metrics_used=False))
    report()

def preflight():
    check();previous.environment();reused=0
    for seed in SEEDS:
        d=obs(seed)
        for kind in ('parametric','beta'):
            for name,init,perm,sign in specs():
                if path_for(seed,kind,name).exists():
                    r,z=record(seed,kind,name);assert np.array_equal(z['B0'],d['B0_'+init][perm]*np.asarray(sign)[:,None]);reused+=1
    assert reused==412,reused
    seed=1899200000;d=ld.dataset('factor',2,seed);cal,_=ld.calibration_data('factor',2,seed,'nominal');times={}
    for reference in (ref.Target('gaussian',.35,2),ref.Target('beta',0.,2,ref.ranks(cal))):
        result,state=fixed_critic(d['X_train'],d['X_test'],np.eye(2),reference,seed+700000);times[reference.family]=result['seconds']
    record_out=dict(ok=True,utc=utc(),files=files(),reused=reused,new_harmonization=640-reused,new_oracle=40,critic_seconds=times,critic_estimated_hours=540*sum(times.values())/3600)
    write(S2/'preflight'/(stamp()+'.json'),record_out);print(json.dumps(record_out,indent=2),flush=True)

def report():
    folder=S2/'analysis'/stamp();rows=[];candidate_rows=[];oracle_rows=[]
    for seed in SEEDS:
        for kind in ('parametric','beta'):
            path=S2/'cases'/kind/str(seed)/'result.json'
            if not path.exists():continue
            r=read(path);met=r['metrics'];scores={n:v['values'] for n,v in r['scores'].items()}
            for init in P2['initializers']:
                names=[n for n,i,_,_ in specs() if i==init];criteria=dict(r['choices'][init])
                cp=S2/'critic_selection'/kind/(str(seed)+'.json')
                if init=='fastica' and cp.exists():
                    cr=read(cp);criteria['DV_independent']=cr['selected']
                    for n,v in cr['scores'].items():scores[n]['DV_independent']=v
                for criterion,chosen in criteria.items():
                    best=max(met[n]['SNR_dB'] for n in names)
                    rows.append(dict(seed=seed,target=kind,strategy=init,criterion=criterion,selected=chosen,
                        selected_SNR=met[chosen]['SNR_dB'],oracle_SNR=best,regret=best-met[chosen]['SNR_dB'],Amari=met[chosen]['Amari'],
                        rho_divergence_SNR=rank_correlation([scores[n][criterion] for n in names],[met[n]['SNR_dB'] for n in names]),
                        true_divergence=scores['true_separator'][criterion],selected_divergence=scores[chosen][criterion],fit_seconds=sum(r['seconds'][n] for n in names)))
            oracle_rows.append(dict(seed=seed,target=kind,SNR_dB=met['oracle5']['SNR_dB'],Amari=met['oracle5']['Amari'],seconds=r['seconds']['oracle5']))
            for n in met:
                candidate_rows.append(dict(seed=seed,target=kind,candidate=n,SNR_dB=met[n]['SNR_dB'],Amari=met[n]['Amari'],**{c:scores[n].get(c) for c in P2['criteria']+['DV_independent']}))
    csv_new(folder/'selection_individual.csv',rows);csv_new(folder/'candidate_individual.csv',candidate_rows);csv_new(folder/'oracle_individual.csv',oracle_rows)
    summary=[]
    for kind,init,criterion in sorted({(r['target'],r['strategy'],r['criterion']) for r in rows}):
        sub=[r for r in rows if (r['target'],r['strategy'],r['criterion'])==(kind,init,criterion)]
        summary.append(dict(target=kind,strategy=init,criterion=criterion,**summarize_regret(sub),
            SNR_std=float(np.std([r['selected_SNR'] for r in sub],ddof=1)),Amari_mean=float(np.mean([r['Amari'] for r in sub])),rho_mean=mean_defined([r['rho_divergence_SNR'] for r in sub])))
    csv_new(folder/'selection_summary.csv',summary);write(folder/'status.json',dict(utc=utc(),cases=len(oracle_rows),critics=len(list((S2/'critics').glob('*/*/*/*.json')))))
    print('STAGE2 ANALYSIS',folder,flush=True)

def run(command):
    check();assert (S2/'lock.json').exists(),'Freeze first';previous.environment();session=stamp();started=time.perf_counter();outcome='interrupted'
    write(S2/'sessions'/(session+'_start.json'),dict(utc=utc(),command=command,pid=os.getpid()))
    try:
        with Awake():globals()[command]();check()
        outcome='complete'
    except Exception:
        outcome='error';failure('stage2 '+command);raise
    finally:write(S2/'sessions'/(session+'_end.json'),dict(utc=utc(),command=command,outcome=outcome,wall_seconds=time.perf_counter()-started))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['preflight','freeze','harmonize','critics','report']);args=p.parse_args()
    if args.command in ('freeze','report','preflight'):
        try:
            with Awake():globals()[args.command]()
        except Exception:failure('stage2 '+args.command);raise
    else:run(args.command)
