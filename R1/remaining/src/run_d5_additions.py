from environment_remaining import *
from run_extended import fit
from core_training import train

def main():
    cfg=json.loads((REMAIN/'protocol/d5_additions.json').read_text());digest=sha(REMAIN/'protocol/d5_additions.json')
    warm_cuda()
    for seed in cfg['seeds']:
        sc,p,_=data(5,seed)
        for ratio in cfg['assumed_theta_ratio_grid']:
            if ratio==.9:continue
            fit('theta_D5',f'ratio{ratio}_D5_seed{seed}',sc,'DV',param=ratio/10,
                extra={'D':5,'seed':seed,'ratio':ratio,'true_param':p,'D5_protocol_sha256':digest})
        for method in cfg['estimators']:
            folder=RESULTS/'estimators_D5'/f'D5_seed{seed}'/method;folder.mkdir(parents=True,exist_ok=True)
            if (folder/'result.json').exists():continue
            print('START estimator D5',seed,method,flush=True)
            out=train(sc['X_np'],p,method,min_steps=800,max_steps=800)
            rec=score_states(folder,out,sc,{'D':5,'seed':seed,'method':method,'protocol_sha256':digest,'device':'cuda'})
            print('DONE estimator D5',seed,method,rec['final_SNR_dB'],flush=True)

if __name__=='__main__':main()
