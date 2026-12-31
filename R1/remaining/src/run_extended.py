from environment_remaining import *
from extended_training import train
from copulas_remaining import direct_sources,fit_ranks
from baselines_remaining import neural,classical
import time,traceback,argparse,gc
CFG=json.loads((REMAIN/'protocol/extended.json').read_text(encoding='utf-8'))
CFG_HASH=sha(REMAIN/'protocol/extended.json')
BUDGETS=CFG['timing']['budgets_seconds']


def extra_metrics(y,w,sc):
    from scipy.optimize import linear_sum_assignment
    s=sc['S_np']-sc['S_np'].mean(0);yc=y-y.mean(0)
    c=np.corrcoef(s.T,yc.T)[:s.shape[1],s.shape[1]:]
    ii,jj=linear_sum_assignment(-np.abs(c));yc=yc[:,jj[np.argsort(ii)]]
    proj=s@np.linalg.lstsq(s,yc,rcond=None)[0]
    target=s*np.sum(s*yc,0)/np.sum(s*s,0)
    interference=proj-target;artifact=yc-proj
    ratio=lambda a,b:float(np.mean(10*np.log10(np.maximum(np.sum(a*a,0),1e-30)/np.maximum(np.sum(b*b,0),1e-30))))
    return {'SIR_instantaneous_dB':ratio(target,interference),'SAR_instantaneous_dB':ratio(proj,artifact),
            'SDR_instantaneous_dB':ratio(target,yc-target)}


def fit(study,case,sc,method,family='fgm',param=0.,joint=None,extra=None,steps=800,timed=False):
    folder=RESULTS/study/case/method;folder.mkdir(parents=True,exist_ok=True)
    config={'study':study,'case':case,'method':method,'family':family,'param':param,'joint':list(joint) if joint else None,
            'steps':steps,'timed':timed,'protocol_sha256':CFG_HASH,
            'runtime_interpretation':'matched isolated GPU budgets' if timed else 'descriptive only; fixed-update accuracy; separate CPU TCA may be running',**(extra or {})}
    config['initial_training_reference_family']='fgm' if method=='DV_independence' else family
    config['initial_training_reference_param']=0. if method=='DV_independence' else param
    old=folder/'result.json'
    if old.exists():
        saved=json.loads(old.read_text(encoding='utf-8'));assert saved['config']==config;return saved
    save_json(folder/'config.json',config);print('START',study,case,method,flush=True)
    try:
        x=sc['X_np']
        if method in ('DV','DV_independence','Keziou_mini','Keziou_full'):
            fam,p=('fgm',0.) if method=='DV_independence' else (family,param)
            out=train(x,p,family=fam,joint_families=joint,method='DV' if method.startswith('DV') else method,
                      min_steps=(1 if timed else steps),max_steps=(10000 if timed else steps),
                      target_seconds=BUDGETS[-1] if timed else 0.)
        elif method in ('DVICA','ANICA','DDICA'):
            out=neural(x,method,seconds=BUDGETS[-1])
        elif method=='GBICA_author_port':
            from gbica_publication import train as train_gb
            out=train_gb(x,BUDGETS[-1])
        else:
            if method=='OnlineBCA2019':
                sys.path.insert(0,str(REMAIN/'third_party'))
                from BCA import OnlineBCA
                start=time.perf_counter();xw,_,t,_=whiten_observations_np(x,np.eye(x.shape[1]));np.random.seed(42)
                bca=OnlineBCA(x.shape[1],x.shape[1],set_ground_truth=False)
                bca.fit_batch_antisparse(xw.T,plot_in_jupyter=False)
                w=bca.compute_overall_mapping(return_mapping=True)@t
                elapsed=time.perf_counter()-start;result={'W':w,'Y':(x-x.mean(0))@w.T}
            else:result,elapsed=classical(x,method,seed=config.get('seed',0))
            w=result['W'];y=result['Y'];row={**metrics(y,w,sc['S_np'],sc['A_eff_np']),**extra_metrics(y,w,sc)}
            pd.DataFrame([row]).to_csv(folder/'evaluation.csv',index=False);np.savez_compressed(folder/'states.npz',W=w[None])
            record={'config':config,'status':'ok','device':'cpu','method_seconds':elapsed,'final_SNR_dB':float(row['SNR(dB)']),
                    'final_Amari':float(row['Amari']),'sources_used_in_training':False,**extra_metrics(y,w,sc)}
            save_json(old,record);print('DONE',case,method,record['final_SNR_dB'],flush=True);return record
        record=score_states(folder,out,sc,{'config':config,'device':'cuda'})
        w=out['W_history'][-1];y=(x-x.mean(0))@w.T;record.update(extra_metrics(y,w,sc))
        matched=[]
        for budget in (BUDGETS if timed else []):
            available=np.flatnonzero(out['trace'].method_seconds.to_numpy()<=budget)
            if not len(available):continue
            i=available[-1];ww=out['W_history'][i];yy=(x-x.mean(0))@ww.T
            matched.append({'budget_seconds':budget,'actual_seconds':float(out['trace'].method_seconds.iloc[i]),
                            'iteration':int(out['trace'].iteration.iloc[i]),'budget_reached':out['method_seconds']>=budget,
                            **metrics(yy,ww,sc['S_np'],sc['A_eff_np']),**extra_metrics(yy,ww,sc)})
        if matched:pd.DataFrame(matched).to_csv(folder/'matched_time.csv',index=False)
        save_json(old,record)
        print('DONE',case,method,record['final_SNR_dB'],flush=True);return record
    except Exception as exc:
        record={'config':config,'status':'error','error':str(exc),'traceback':traceback.format_exc()}
        save_json(old,record);print('ERROR',case,method,str(exc),flush=True);return record
    finally:
        gc.collect();torch.cuda.empty_cache()


def warm_baselines(d=3):
    x=np.random.default_rng(998).normal(size=(4000,d))
    for method in ('DV','Keziou_mini'):
        train(x,.9/(d*(d-1)/2),method=method,min_steps=2,max_steps=2)
    for method in ('DVICA','ANICA','DDICA'):neural(x,method,seconds=float('inf'),num_epochs=2)
    from gbica_publication import train as train_gb
    train_gb(x,seconds=0.,max_estimator_steps=1)


def main(stage):
    assert json.loads((RESULTS/'extension_validation.json').read_text())['passed']
    warm_cuda()
    if stage in ('all','estimated'):
        for d in (2,5):
            for seed in CFG['seeds']:
                sc,p,_=data(d,seed);cal,_,_=data(d,10000+seed)
                est,details=fit_ranks(cal['S_np'],('fgm',))
                base={'D':d,'seed':seed,'true_param':p}
                fit('estimated',f'D{d}_seed{seed}_calibration',sc,'DV',param=est['param'],extra={**base,'calibration_fit':details})
                fit('estimated',f'D{d}_seed{seed}_jointFGM',sc,'DV',param=0.,joint=('fgm',),extra=base)
                if d==2:fit('estimated',f'D{d}_seed{seed}_jointAIC',sc,'DV',param=0.,joint=('fgm','gaussian','amh','gumbel'),extra=base)
    if stage in ('all','dimension'):
        for d in CFG['dimension']['D']:
            warm_baselines(d)
            for seed in CFG['seeds']:
                sc,p,_=data(d,seed);methods=CFG['dimension']['methods'];offset=seed%len(methods)
                for method in methods[offset:]+methods[:offset]:
                    fit('dimension',f'D{d}_seed{seed}',sc,method,param=p,timed=True,extra={'D':d,'seed':seed})
    if stage in ('all','strong','fixed_dimension','bounded'):
        studies=['strong','fixed_dimension','bounded'] if stage=='all' else [stage]
        for study in studies:
            if study=='strong':cfg=CFG['strong_dependence'];families=cfg['families'];taus=cfg['tau']
            elif study=='fixed_dimension':cfg=CFG['fixed_dependence_dimension'];families=[cfg['family']];taus=[cfg['tau']]
            else:cfg=CFG['bounded'];families=[cfg['family']];taus=cfg['tau']
            if study=='bounded':
                sys.path.insert(0,str(REMAIN/'third_party'))
                from BCA import OnlineBCA
                warm=OnlineBCA(2,2,set_ground_truth=False)
                warm.fit_batch_antisparse(np.random.default_rng(998).normal(size=(2,128)),plot_in_jupyter=False)
            for d in cfg['D']:
                for family in families:
                    for tau in taus:
                        for seed in CFG['seeds']:
                            sc,p=direct_sources(CFG['N'],d,seed,family,tau,cfg['profile'])
                            case=f'{family}_tau{tau}_D{d}_seed{seed}'
                            for method in cfg['methods']:
                                fit(study,case,sc,method,family,p,extra={'D':d,'seed':seed,'tau':tau,'profile':cfg['profile']})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['all','estimated','dimension','strong','fixed_dimension','bounded']);main(p.parse_args().stage)
