from environment_remaining import *
from core_training import train
import argparse,traceback

CFG=REMAIN/'protocol/core.json'
CONFIG=json.loads(CFG.read_text())

def fit(D,seed,theta=.9,method='DV',hidden=128,normalize=True,study='theta'):
    tag=f'{study}_D{D}_seed{seed}_{method}_theta{theta}_h{hidden}_norm{int(normalize)}'
    folder=RESULTS/'core'/tag;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').exists():
        r=json.loads((folder/'result.json').read_text());assert r['protocol_sha256']==sha(CFG)
        return r
    scenario,true_theta,digest=data(D,seed)
    record={'case':tag,'D':D,'N':4000,'seed':seed,'true_theta':true_theta,'assumed_theta':theta,
            'method':method,'hidden':hidden,'batch':1024,'normalize_rows':normalize,'study':study,
            'protocol_sha256':sha(CFG),'dataset_sha256':digest,'device':'cuda'}
    print('START',tag,flush=True)
    try:
        out=train(scenario['X_np'],theta,method,min_steps=800,max_steps=800,hidden=hidden,normalize_rows=normalize)
        record=score_states(folder,out,scenario,record)
    except Exception as exc:
        record.update(status='error',error=str(exc));save_json(folder/'result.json',record)
        (folder/'error.txt').write_text(traceback.format_exc(),encoding='utf-8')
    print('DONE',tag,record['status'],record.get('final_SNR_dB'),flush=True)
    return record

def validate():
    from training import train as previous_train
    scenario,theta,_=data(2,0)
    previous=previous_train(scenario['X_np'][:192],theta,min_steps=3,max_steps=3)
    current=train(scenario['X_np'][:192],theta,min_steps=3,max_steps=3)
    error=float(np.max(np.abs(previous['W_history']-current['W_history'])))
    assert error==0.
    X=scenario['X_np'][:192];Xw,_,Q,_=whiten_observations_np(X,np.eye(2))
    raw=train(X,theta,min_steps=3,max_steps=3,normalize_rows=False)
    sys.path.insert(0,str(REMAIN/'source_snapshot/Exp11_ablation_study'))
    import config_exp11
    config_exp11.MILESTONES=[300]
    from run_exp11_ablation import run_copula_dv_ablation
    original=run_copula_dv_ablation(Xw,np.zeros_like(Xw),num_epochs=3,use_row_normalization=False,track_training_snr=False,device='cuda')
    error_without=float(np.max(np.abs(raw['W_history'][-1]-original['W']@Q)))
    assert error_without<1e-7
    save_json(RESULTS/'core_validation.json',{'instrumented_default_max_W_error':error,'passed_default':True,
              'without_normalization_max_W_error':error_without,'passed':True,'core_protocol_sha256':sha(CFG)})
    print('VALIDATED',error,error_without,flush=True)

def main(stage):
    warm_cuda();s,theta,_=data(2,0)
    train(s['X_np'][:128],theta,min_steps=2,max_steps=2)
    if stage=='validate':validate();return
    if stage in ('theta','all'):
        for seed in CONFIG['data_seeds']:
            grid=CONFIG['assumed_theta_grid'];grid=grid[seed%len(grid):]+grid[:seed%len(grid)]
            for value in grid:fit(2,seed,theta=value)
    if stage in ('normalization','all'):
        for D in (2,5):
            for seed in CONFIG['data_seeds']:
                for norm in (True,False):
                    if D==2 and norm:continue
                    fit(D,seed,theta=.9/(D*(D-1)/2),normalize=norm,study='normalization')
    if stage in ('replications','all'):
        for seed in range(5,20):
            for method in ('NWJ','InfoNCE_PQ'):fit(2,seed,method=method,study='replications')
            for D in (2,5):fit(D,seed,theta=.9/(D*(D-1)/2),hidden=256,study='replications')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['validate','theta','normalization','replications','all'])
    main(p.parse_args().stage)
