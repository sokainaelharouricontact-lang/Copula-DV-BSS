import argparse
from infra import *
from scores import kernel_mean,mmd,cpu_mmd,grid_cached,reference_sample,rank_scores
from scipy.stats import spearmanr

def rank_correlation(a,b):
    if len(set(a))<2 or len(set(b))<2:return None
    return float(spearmanr(a,b).statistic)
def mean_defined(values):
    values=[v for v in values if v is not None]
    return float(np.mean(values)) if values else None

def summarize_regret(rows):
    return dict(n=len(rows),oracle_available_mean=float(np.mean([r['oracle_SNR'] for r in rows])),selected_mean=float(np.mean([r['selected_SNR'] for r in rows])),
        regret_mean=float(np.mean([r['regret'] for r in rows])),regret_median=float(np.median([r['regret'] for r in rows])),regret_max=max(r['regret'] for r in rows),
        best_count=sum(r['regret']<=1e-8 for r in rows),regret_le1=sum(r['regret']<=1 for r in rows),regret_le3=sum(r['regret']<=3 for r in rows),regret_le5=sum(r['regret']<=5 for r in rows))

def quick():
    verify();rows=[]
    for seed in SEEDS:
        for kind in ('parametric','beta'):
            folder=old_case(seed,kind);r=read(folder/'result.json');selection=read(folder/'selection.json')
            for strategy,choice in selection['choices'].items():
                names=choice['candidates'];chosen=choice['selected'];oracle=max(r['metrics'][name]['SNR_dB'] for name in names)
                rho=rank_correlation([selection['scores'][name]['KL10'] for name in names],[r['metrics'][name]['SNR_dB'] for name in names])
                rows.append(dict(seed=seed,target=kind,strategy=strategy,n_candidates=len(names),selected=chosen,oracle_SNR=oracle,selected_SNR=r['metrics'][chosen]['SNR_dB'],regret=oracle-r['metrics'][chosen]['SNR_dB'],rho_KL_SNR=rho))
    folder=OUT/'quick'/stamp();csv_new(folder/'regret_individual.csv',rows);summary=[]
    for kind,strategy in sorted({(r['target'],r['strategy']) for r in rows}):
        sub=[r for r in rows if r['target']==kind and r['strategy']==strategy]
        summary.append(dict(target=kind,strategy=strategy,**summarize_regret(sub),rho_KL_SNR_mean=mean_defined([r['rho_KL_SNR'] for r in sub])))
    csv_new(folder/'regret_summary.csv',summary);write(folder/'summary.json',summary)
    print(json.dumps(summary,indent=2),flush=True)

def preflight():
    verify();previous.environment();generator=rng(1899100000,1);u=generator.random((513,2));v=generator.random((511,2))
    a=cpu_mmd(u,v);b=mmd(u,v);assert abs(a-b)<1e-11,(a,b)
    u=generator.random((4000,2));v=generator.random((4000,2));t0=time.perf_counter();b=mmd(u,v);elapsed=time.perf_counter()-t0
    a=cpu_mmd(u,v);assert abs(a-b)<1e-11,(a,b)
    seed=SEEDS[0];d=obs(seed);old=read(old_case(seed,'beta')/'selection.json');reference=target(seed,'beta');q=target_grid(reference,10)
    for name,bmat in old_states(seed,'beta').items():
        score=validation_score(bmat,d['X_validation'],q)['KL10'];assert abs(score-old['scores'][name]['KL10'])<1e-12
    record=dict(utc=utc(),ok=True,files=hashes(),MMD_full_error=abs(a-b),MMD_full_seconds=elapsed,KL_replay=True)
    write(OUT/'preflight'/(stamp()+'.json'),record);print(json.dumps(record,indent=2),flush=True)

def freeze():
    if (OUT/'phase1_lock.json').exists():verify();return
    records=sorted((OUT/'preflight').glob('*.json'))
    if not records:raise RuntimeError('Preflight required')
    r=read(records[-1]);assert r['ok'] and r['files']==hashes()
    write(OUT/'phase1_lock.json',dict(utc=utc(),files=hashes(),preflight=previous.relative(records[-1])))

def quality(seed):
    path=OUT/'quality'/f'{seed}.json'
    if path.exists():return
    stop();print(utc(),'QUALITY',seed,flush=True)
    _,folder=previous.latent_paths(seed);cal=read(folder/'reference.json');reference_holdout=ref.pseudo(ld.sources('factor',2,4000,seed,82));uu=kernel_mean(reference_holdout,reference_holdout)
    data_path=OUT/'calibration_assessment'/f'{seed}.npz'
    if not data_path.exists():save_npz(data_path,pseudo=reference_holdout)
    rows=[]
    refs=[ref.Target(r['family'],r['parameter'],2) for r in cal['candidates'] if r['family']!='independence']+[target(seed,'beta')]
    for reference in refs:
        grids={b:grid_cached(seed,reference.family,reference,b) for b in (10,20)}
        sample=reference_sample(seed,reference.family,reference);vv=kernel_mean(sample,sample)
        score=rank_scores(reference_holdout,grids,sample,vv,uu)
        rows.append(dict(seed=seed,family=reference.family,parameter=reference.param,**score['values']))
    write(path,dict(utc=utc(),rows=rows,independent_source_stream=82,refit=False))

def score_case(seed,kind):
    folder=OUT/'selection'/kind/str(seed)
    if (folder/'result.json').exists():return
    stop();print(utc(),'SCORES',seed,kind,flush=True);d=obs(seed);reference=target(seed,kind)
    grids={b:grid_cached(seed,reference.family,reference,b) for b in (10,20,30)}
    sample=reference_sample(seed,reference.family,reference);vv=kernel_mean(sample,sample)
    states=old_states(seed,kind);states['true_separator']=diag.normalize(np.linalg.inv(d['P']@d['A']))
    scores={}
    for name,b in states.items():
        stop();path=folder/'scores'/(name+'.json')
        if not path.exists():
            score=rank_scores(ref.pseudo(d['X_validation']@b.T),grids,sample,vv)
            write(path,dict(utc=utc(),seed=seed,target=kind,candidate=name,source_metrics_used=False,**score))
        scores[name]=read(path)
    old_selection=read(old_case(seed,kind)/'selection.json');choices={}
    for strategy,choice in old_selection['choices'].items():
        names=choice['candidates'];choices[strategy]={metric:min(names,key=lambda name:scores[name]['values'][metric]) for metric in ('KL10','KL20','KL30','CDF','MMD')}
        assert choices[strategy]['KL10']==choice['selected'],'KL10 replay changed'
    if not (folder/'selection.json').exists():write(folder/'selection.json',dict(utc=utc(),choices=choices,source_metrics_used=False))
    else:assert read(folder/'selection.json')['choices']==choices
    metrics=read(old_case(seed,kind)/'result.json')['metrics'];rows=[];candidate_rows=[]
    for strategy,criteria in choices.items():
        names=old_selection['choices'][strategy]['candidates'];oracle=max(metrics[name]['SNR_dB'] for name in names)
        for criterion,name in criteria.items():
            rho=rank_correlation([scores[n]['values'][criterion] for n in names],[metrics[n]['SNR_dB'] for n in names])
            rows.append(dict(seed=seed,target=kind,strategy=strategy,criterion=criterion,n_candidates=len(names),selected=name,selected_SNR=metrics[name]['SNR_dB'],oracle_SNR=oracle,regret=oracle-metrics[name]['SNR_dB'],Amari=metrics[name]['Amari'],rho_divergence_SNR=rho,true_divergence=scores['true_separator']['values'][criterion],selected_divergence=scores[name]['values'][criterion]))
    for name in states:
        candidate_rows.append(dict(seed=seed,target=kind,candidate=name,SNR_dB=None if name=='true_separator' else metrics[name]['SNR_dB'],**scores[name]['values']))
    write(folder/'result.json',dict(utc=utc(),rows=rows,candidates=candidate_rows,selection_sha256=sha(folder/'selection.json')))

def report():
    folder=OUT/'phase1_analysis'/stamp();rows=[];candidates=[];quality_rows=[]
    for path in sorted((OUT/'selection').glob('*/*/result.json')):
        r=read(path);rows+=r['rows'];candidates+=r['candidates']
    for path in sorted((OUT/'quality').glob('*.json')):quality_rows+=read(path)['rows']
    csv_new(folder/'selection_individual.csv',rows);csv_new(folder/'candidates.csv',candidates);csv_new(folder/'calibration_quality_individual.csv',quality_rows)
    summaries=[]
    for kind,strategy,criterion in sorted({(r['target'],r['strategy'],r['criterion']) for r in rows}):
        sub=[r for r in rows if (r['target'],r['strategy'],r['criterion'])==(kind,strategy,criterion)]
        summaries.append(dict(target=kind,strategy=strategy,criterion=criterion,**summarize_regret(sub),rho_divergence_SNR_mean=mean_defined([r['rho_divergence_SNR'] for r in sub])))
    csv_new(folder/'selection_summary.csv',summaries);qs=[]
    for family in sorted({r['family'] for r in quality_rows}):
        sub=[r for r in quality_rows if r['family']==family];row=dict(family=family,n=len(sub))
        for metric in ('KL10','CDF','MMD'):
            row[metric+'_mean']=float(np.mean([r[metric] for r in sub]));row[metric+'_std']=float(np.std([r[metric] for r in sub],ddof=1))
        qs.append(row)
    csv_new(folder/'calibration_quality_summary.csv',qs)
    write(folder/'status.json',dict(selection_cases=len(list((OUT/'selection').glob('*/*/result.json'))),quality_cases=len(list((OUT/'quality').glob('*.json'))),new_separator_fits=0))
    print('PHASE1 ANALYSIS',folder,flush=True)

def run():
    verify();previous.environment();stop();guard=OUT/'RUNNING.json';session=stamp();write(guard,dict(pid=os.getpid(),utc=utc(),stage='phase1'));started=time.perf_counter()
    try:
        with Awake():
            for seed in SEEDS:
                quality(seed)
                for kind in ('parametric','beta'):score_case(seed,kind)
            verify();report()
        write(OUT/'sessions'/(session+'.json'),dict(stage='phase1',outcome='complete',wall_seconds=time.perf_counter()-started,utc=utc()))
    finally:guard.unlink(missing_ok=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['quick','preflight','freeze','run','report']);args=parser.parse_args()
    try:globals()[args.command]()
    except Exception:failure(args.command);raise
