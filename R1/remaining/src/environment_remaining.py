from pathlib import Path
import sys,os
sys.dont_write_bytecode=True
REMAIN=Path(__file__).resolve().parents[1]
R1=REMAIN.parent
sys.path.insert(0,str(REMAIN/'source_snapshot'))
sys.path.insert(0,str(R1/'src'))
from common import *
RESULTS=REMAIN/'outputs'
def save_json(p,x):dump(p,x)

def score_states(folder,out,scenario,extra):
    trace=out['trace'];trace.to_csv(folder/'training_trace.csv',index=False)
    states=out['W_history'];np.savez_compressed(folder/'states.npz',W=states)
    chosen=set(np.linspace(0,len(trace)-1,min(121,len(trace))).round().astype(int))
    chosen.update(i for i in (0,30,60,120,300,800) if i<len(trace))
    rows=[]
    for i in sorted(chosen):
        W=states[i];Y=(scenario['X_np']-scenario['X_np'].mean(0))@W.T
        rows.append({**trace.iloc[i].to_dict(),**metrics(Y,W,scenario['S_np'],scenario['A_eff_np'])})
    scored=pd.DataFrame(rows);scored.to_csv(folder/'evaluation.csv',index=False)
    record={**extra,'status':'ok' if out['completed'] else 'incomplete','iterations':int(trace.iteration.iloc[-1]),
            'method_seconds':out['method_seconds'],'wall_seconds':out['wall_seconds'],
            'critic_parameters':out['critic_parameters'],'final_SNR_dB':float(scored['SNR(dB)'].iloc[-1]),
            'final_Amari':float(scored.Amari.iloc[-1]),'sources_used_in_training':False}
    if 'module_parameter_counts' in out:record['module_parameter_counts']=out['module_parameter_counts']
    save_json(folder/'result.json',record)
    return record
