import argparse,warnings
from infra import *
import stage2
from beta_adapter import fit as keziou_fit
from scores import grid_cached,reference_sample,kernel_mean,rank_scores
from scipy.stats import t as student_t

F=OUT/'factorial';FC=read(BASE/'factorial_protocol.json')
def files():
    return {previous.relative(BASE/p):sha(BASE/p) for p in ('factorial.py','factorial_protocol.json','beta_adapter.py','adapter_preflight.py')}
def check():
    stage2.check()
    if (F/'lock.json').exists():assert read(F/'lock.json')['files']==files(),'Factorial lock mismatch'
def freeze():
    check()
    if (F/'lock.json').exists():return
    pilots=sorted((OUT/'adapter_preflight').glob('*/passed.json'));assert pilots,'Adapter preflight required'
    pilot=read(pilots[-1]);assert pilot['ok']
    for path,h in pilot['files'].items():assert sha(ROOT/path)==h
    assert not (F/'confirmation').exists(),'Freeze before confirmation'
    write(F/'lock.json',dict(utc=utc(),files=files(),adapter_preflight=previous.relative(pilots[-1]),
        phase1=sha(OUT/'phase1_lock.json'),stage2=sha(stage2.S2/'lock.json'),primary_selection='KL30'))
    print('Factorial primary selection frozen: KL30; confirmation seeds 1830000000..1830000019',flush=True)
def seeds(cohort):return SEEDS if cohort=='development' else range(FC['confirmation_seed_base'],FC['confirmation_seed_base']+20)
def specs(cohort):return [s for s in stage2.specs() if s[1] in FC[cohort+'_initializers']]
def data_folder(seed):return F/'confirmation'/'data'/str(seed)
def prepare(cohort,seed):
    if cohort=='development':return obs(seed),read(previous.OUT/'data/latent'/str(seed)/'metadata.json')
    folder=data_folder(seed);path=folder/'observations.npz';meta=folder/'metadata.json'
    if not path.exists():
        started=time.perf_counter();a=ld.mixing(2,seed);s=ld.sources('factor',2,4000,seed,20);raw=s@a.T
        center=raw.mean(0);std=np.maximum(raw.std(0),1e-8);z=(raw-center)/std
        eig,vec=np.linalg.eigh(z.T@z/len(z));assert eig.min()>1e-12
        q=(vec/np.sqrt(eig))@vec.T;p=q/std[None,:];x=z@q.T
        val=(ld.sources('factor',2,4000,seed,81)@a.T-center)@p.T
        arrays=dict(X_train=x,X_validation=val,A=a,center=center,P=p);pre_seconds=time.perf_counter()-started;costs={};warns={}
        for init in FC['confirmation_initializers']:
            started=time.perf_counter()
            with warnings.catch_warnings(record=True) as captured:
                warnings.simplefilter('always');r=lm.run_fastica(x,random_state=seed,max_iter=2000,tol=1e-4) if init=='fastica' else lm.run_jade(x)
            arrays['B0_'+init]=diag.orient(r['W'],x);costs[init]=time.perf_counter()-started;warns[init]=[str(w.message) for w in captured]
        save_npz(path,**arrays);write(meta,dict(utc=utc(),pre_seconds=pre_seconds,initializer_seconds=costs,warnings=warns,arrays_sha256=sha(path)))
    metadata=read(meta);assert metadata['arrays_sha256']==sha(path)
    return load_npz(path),metadata
def reference_for(cohort,seed,kind):
    if cohort=='development':return previous.target_for_latent(seed,kind)
    folder=data_folder(seed);path=folder/'calibration.json';state=folder/'calibration.npz'
    if not path.exists():
        calibration,validation=ld.calibration_data('factor',2,seed,'nominal')
        families=previous.lc.protocol()['parametric_reference']['families_D2']
        r=ref.calibrate(calibration,validation,families);started=time.perf_counter();ranks=ref.ranks(calibration);r['seconds_beta']=time.perf_counter()-started
        save_npz(state,fit=calibration,validation=validation,ranks=ranks);write(path,dict(utc=utc(),calibration_sha256=sha(state),**r))
    r=read(path);assert r['calibration_sha256']==sha(state)
    if kind=='beta':return ref.Target('beta',0.,2,load_npz(state)['ranks']),r['seconds_beta']
    return ref.Target(r['selected']['family'],r['selected']['parameter'],2),r['seconds_parametric']
def fit_path(cohort,algorithm,kind,seed,name):return F/cohort/'fits'/algorithm/kind/str(seed)/(name+'.json')
def get_fit(cohort,algorithm,kind,seed,name):
    if cohort=='development' and algorithm=='DV':return stage2.record(seed,kind,name)
    path=fit_path(cohort,algorithm,kind,seed,name);r=read(path);assert r['status']=='ok' and r['state_sha256']==sha(path.with_suffix('.npz'))
    return r,load_npz(path.with_suffix('.npz'))
def dv_fit(cohort,kind,seed,name,b0,d,reference):
    if cohort=='development' or fit_path(cohort,'DV',kind,seed,name).exists():
        r,z=get_fit(cohort,'DV',kind,seed,name);assert np.array_equal(z['B0'],b0);return
    check();print(utc(),'CONFIRM DV',seed,kind,name,flush=True);r=previous.fit_dv(d['X_train'],b0,reference,seed)
    path=fit_path(cohort,'DV',kind,seed,name);save_npz(path.with_suffix('.npz'),B0=b0,B=r['B'],loss=r['loss'])
    write(path,dict(utc=utc(),status='ok',seconds=r['seconds'],source_inputs=False,state_sha256=sha(path.with_suffix('.npz'))))
def fit_keziou(cohort,kind,seed,name,b0,d,reference,budget,dv_budget):
    path=fit_path(cohort,'Keziou_adapted',kind,seed,name)
    if path.exists():
        r,z=get_fit(cohort,'Keziou_adapted',kind,seed,name);assert np.array_equal(z['B0'],b0);return
    check();print(utc(),'KEZIOU',cohort,seed,kind,name,'cap',round(budget,3),flush=True)
    r=keziou_fit(d['X_train'],b0,reference,epochs=1000,budget_seconds=budget)
    assert r['elapsed'][-1]>budget,'Iteration safety cap reached before time budget'
    same_ref_index=max(i for i,t in enumerate(r['elapsed']) if t<=dv_budget)
    save_npz(path.with_suffix('.npz'),B0=b0,B=r['B'],B_history=r['B_history'],elapsed=r['elapsed'],gradnorm=r['gradnorm'],B_at_DV_budget=r['B_history'][same_ref_index])
    write(path,dict(utc=utc(),status='ok',seconds=r['seconds'],source_inputs=False,state_sha256=sha(path.with_suffix('.npz')),
        selected_step=r['selected_step'],selected_seconds=r['selected_seconds'],common_budget_seconds=budget,DV_same_reference_budget_seconds=dv_budget,
        same_reference_step=same_ref_index,same_reference_seconds=float(r['elapsed'][same_ref_index]),reference=reference.description()))

def score_and_select(cohort,seed,algorithm,kind,d,reference,metadata,cal_seconds):
    folder=F/cohort/'cases'/algorithm/kind/str(seed);selection_path=folder/'selection.json'
    if selection_path.exists():return
    started=time.perf_counter();grids={b:grid_cached(seed,reference.family,reference,b) for b in (10,20,30)}
    sample=reference_sample(seed,reference.family,reference);vv=kernel_mean(sample,sample);reference_seconds=time.perf_counter()-started
    scores={};records={};same_time_scores={}
    for name,_,_,_ in specs(cohort):
        records[name],z=get_fit(cohort,algorithm,kind,seed,name)
        scores[name]=rank_scores(ref.pseudo(d['X_validation']@z['B'].T),grids,sample,vv)
        if algorithm=='Keziou_adapted':same_time_scores[name]=rank_scores(ref.pseudo(d['X_validation']@z['B_at_DV_budget'].T),grids,sample,vv)
    choices={};costs={};same_time_choices={}
    for init in FC[cohort+'_initializers']:
        names=[n for n,i,_,_ in specs(cohort) if i==init]
        choices[init]={c:min(names,key=lambda n:scores[n]['values'][c]) for c in stage2.P2['criteria']}
        costs[init]=dict(fit_actual_seconds=sum(records[n]['seconds'] for n in names),
            shared_pre_seconds=metadata['pre_seconds'],initializer_seconds=metadata['initializer_seconds'][init],calibration_seconds=cal_seconds,
            reference_score_preparation_seconds=reference_seconds,selection_seconds={c:sum(scores[n]['seconds'][c] for n in names) for c in stage2.P2['criteria']})
        if same_time_scores:same_time_choices[init]={c:min(names,key=lambda n:same_time_scores[n]['values'][c]) for c in stage2.P2['criteria']}
    write(selection_path,dict(utc=utc(),choices=choices,costs=costs,scores=scores,same_time_choices=same_time_choices,same_time_scores=same_time_scores,primary='KL30',source_metrics_used=False))

def evaluate_seed(cohort,seed,d):
    for algorithm in FC['algorithms']:
        for kind in FC['reference_kinds']:assert (F/cohort/'cases'/algorithm/kind/str(seed)/'selection.json').exists()
    if cohort=='development':s=load_npz(previous.latent_paths(seed)[0])['S_test']
    else:
        path=data_folder(seed)/'heldout_test.npz'
        if not path.exists():save_npz(path,S_test=ld.sources('factor',2,4000,seed,21))
        s=load_npz(path)['S_test']
    raw=s@d['A'].T
    for algorithm in FC['algorithms']:
        for kind in FC['reference_kinds']:
            folder=F/cohort/'cases'/algorithm/kind/str(seed);path=folder/'result.json'
            if path.exists():continue
            metrics={};same_time={};records={}
            for name,_,_,_ in specs(cohort):
                records[name],z=get_fit(cohort,algorithm,kind,seed,name);w=z['B']@d['P']
                metrics[name]=previous.evaluate(s,(raw-d['center'])@w.T,w,d['A'])
                if algorithm=='Keziou_adapted':
                    w=z['B_at_DV_budget']@d['P'];same_time[name]=previous.evaluate(s,(raw-d['center'])@w.T,w,d['A'])
            write(path,dict(utc=utc(),metrics=metrics,same_time_metrics=same_time,fit_records=records,selection_sha256=sha(folder/'selection.json')))

def campaign(cohort):
    for seed in seeds(cohort):
        check();d,metadata=prepare(cohort,seed);references={};costs={}
        for kind in FC['reference_kinds']:references[kind],costs[kind]=reference_for(cohort,seed,kind)
        for name,init,perm,sign in specs(cohort):
            b0=d['B0_'+init][perm]*np.asarray(sign)[:,None]
            for kind in FC['reference_kinds']:dv_fit(cohort,kind,seed,name,b0,d,references[kind])
            budgets={kind:get_fit(cohort,'DV',kind,seed,name)[0]['seconds'] for kind in FC['reference_kinds']};budget=max(budgets.values())
            for kind in FC['reference_kinds']:fit_keziou(cohort,kind,seed,name,b0,d,references[kind],budget,budgets[kind])
        for algorithm in FC['algorithms']:
            for kind in FC['reference_kinds']:score_and_select(cohort,seed,algorithm,kind,d,references[kind],metadata,costs[kind])
        evaluate_seed(cohort,seed,d);print(utc(),'FACTORIAL SEED COMPLETE',cohort,seed,flush=True)
    report()

def paired(values):
    a=np.asarray(values);n=len(a);mean=float(a.mean());sd=float(a.std(ddof=1));half=float(student_t.ppf(.975,n-1)*sd/np.sqrt(n))
    return dict(n=n,mean_difference=mean,CI95_low=mean-half,CI95_high=mean+half,sd_difference=sd)
def report():
    folder=F/'analysis'/stamp();rows=[];candidates=[];time_rows=[]
    for cohort in ('development','confirmation'):
        for seed in seeds(cohort):
            for algorithm in FC['algorithms']:
                for kind in FC['reference_kinds']:
                    parent=F/cohort/'cases'/algorithm/kind/str(seed);path=parent/'result.json'
                    if not path.exists():continue
                    r=read(path);sel=read(parent/'selection.json')
                    for init,criteria in sel['choices'].items():
                        names=[n for n,i,_,_ in specs(cohort) if i==init];best=max(r['metrics'][n]['SNR_dB'] for n in names)
                        for criterion,name in criteria.items():
                            metric=r['metrics'][name];cost=sel['costs'][init]
                            total=sum(cost[k] for k in ('fit_actual_seconds','shared_pre_seconds','initializer_seconds','calibration_seconds','reference_score_preparation_seconds'))+cost['selection_seconds'][criterion]
                            rows.append(dict(cohort=cohort,seed=seed,algorithm=algorithm,target=kind,strategy=init,criterion=criterion,selected=name,
                                SNR_dB=metric['SNR_dB'],Amari=metric['Amari'],oracle_available_SNR=best,regret=best-metric['SNR_dB'],fit_actual_seconds=cost['fit_actual_seconds'],total_seconds=total))
                            if algorithm=='Keziou_adapted':
                                n=sel['same_time_choices'][init][criterion];m=r['same_time_metrics'][n]
                                time_rows.append(dict(cohort=cohort,seed=seed,target=kind,strategy=init,criterion=criterion,selected=n,SNR_dB=m['SNR_dB'],Amari=m['Amari']))
                    for n,m in r['metrics'].items():
                        fr=r['fit_records'][n];candidates.append(dict(cohort=cohort,seed=seed,algorithm=algorithm,target=kind,candidate=n,SNR_dB=m['SNR_dB'],Amari=m['Amari'],seconds=fr['seconds'],
                            selected_step=fr.get('selected_step',800),common_budget=fr.get('common_budget_seconds'),selected_seconds=fr.get('selected_seconds',fr['seconds'])))
    csv_new(folder/'individual.csv',rows);csv_new(folder/'candidates.csv',candidates);csv_new(folder/'Keziou_same_DV_time.csv',time_rows)
    summary=[]
    for group in sorted({(r['cohort'],r['algorithm'],r['target'],r['strategy'],r['criterion']) for r in rows}):
        sub=[r for r in rows if (r['cohort'],r['algorithm'],r['target'],r['strategy'],r['criterion'])==group]
        summary.append(dict(zip(['cohort','algorithm','target','strategy','criterion'],group),n=len(sub),SNR_mean=float(np.mean([r['SNR_dB'] for r in sub])),
            SNR_std=float(np.std([r['SNR_dB'] for r in sub],ddof=1)),Amari_mean=float(np.mean([r['Amari'] for r in sub])),regret_mean=float(np.mean([r['regret'] for r in sub])),
            best_count=sum(r['regret']<1e-8 for r in sub),regret_le1=sum(r['regret']<=1 for r in sub),regret_le3=sum(r['regret']<=3 for r in sub),regret_le5=sum(r['regret']<=5 for r in sub),
            total_seconds_median=float(np.median([r['total_seconds'] for r in sub])),fit_seconds_median=float(np.median([r['fit_actual_seconds'] for r in sub]))))
    csv_new(folder/'summary.csv',summary);contrasts=[]
    for cohort,init,criterion in sorted({(r['cohort'],r['strategy'],r['criterion']) for r in rows}):
        table={(r['seed'],r['algorithm'],r['target']):r for r in rows if (r['cohort'],r['strategy'],r['criterion'])==(cohort,init,criterion)}
        eligible=[s for s in seeds(cohort) if all((s,a,t) in table for a in FC['algorithms'] for t in FC['reference_kinds'])]
        if len(eligible)<2:continue
        terms={'beta_minus_parametric_DV':[(1,'DV','beta'),(-1,'DV','parametric')],
               'beta_minus_parametric_Keziou':[(1,'Keziou_adapted','beta'),(-1,'Keziou_adapted','parametric')],
               'DV_minus_Keziou_parametric':[(1,'DV','parametric'),(-1,'Keziou_adapted','parametric')],
               'DV_minus_Keziou_beta':[(1,'DV','beta'),(-1,'Keziou_adapted','beta')],
               'reference_algorithm_interaction':[(1,'DV','beta'),(-1,'DV','parametric'),(-1,'Keziou_adapted','beta'),(1,'Keziou_adapted','parametric')]}
        for label,term in terms.items():
            for metric in ('SNR_dB','Amari'):
                values=[sum(sign*table[s,a,t][metric] for sign,a,t in term) for s in eligible]
                contrasts.append(dict(cohort=cohort,strategy=init,criterion=criterion,contrast=label,metric=metric,**paired(values)))
    csv_new(folder/'paired_contrasts.csv',contrasts);write(folder/'status.json',dict(utc=utc(),cases=len({(r['cohort'],r['seed'],r['algorithm'],r['target']) for r in rows}),primary_criterion='KL30'))
    print('FACTORIAL ANALYSIS',folder,flush=True)

def run(cohort):
    check();assert (F/'lock.json').exists();previous.environment();session=stamp();started=time.perf_counter();outcome='interrupted'
    write(F/'sessions'/(session+'_start.json'),dict(utc=utc(),cohort=cohort,pid=os.getpid()))
    try:
        with Awake():campaign(cohort);check()
        outcome='complete'
    except Exception:
        outcome='error';failure('factorial '+cohort);raise
    finally:write(F/'sessions'/(session+'_end.json'),dict(utc=utc(),cohort=cohort,outcome=outcome,wall_seconds=time.perf_counter()-started))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['freeze','development','confirmation','report']);args=p.parse_args()
    if args.command in ('freeze','report'):
        try:globals()[args.command]()
        except Exception:failure('factorial '+args.command);raise
    else:run(args.command)
