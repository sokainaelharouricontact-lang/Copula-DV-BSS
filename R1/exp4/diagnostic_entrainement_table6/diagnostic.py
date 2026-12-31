from __future__ import annotations
import os
os.environ['PYTHONDONTWRITEBYTECODE']='1'
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import sys
sys.dont_write_bytecode=True
import argparse
import csv
import ctypes
import hashlib
import html
import importlib.util
import inspect
import json
import time
import traceback
from datetime import datetime,timezone
from pathlib import Path

import numpy as np
import torch

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[2]
PREVIOUS=BASE.parent/'diagnostic_local_table6'
OUT=BASE/'outputs'
CFG=json.loads((BASE/'protocol.json').read_text(encoding='utf-8-sig'))


def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


D=load_module('_training_diagnostic_data',PREVIOUS/'diagnostic.py')
sys.path.insert(0,str(D.ORIGINAL))
from methodes import copula_dv_method as M
ORIGINAL_CFG=load_module('_training_original_exp12_config',D.EXP/'config_exp12.py')
torch.set_num_threads(6)
sha,read,write,csvwrite,utc=D.sha,D.read,D.write,D.csvwrite,D.utc


def kwargs(target,epochs=800):
    c=ORIGINAL_CFG
    return dict(copula_family=target.lower(),copula_param=float(D.PARAM[target]),device='cuda',
                num_epochs=epochs,batch_size=c.BATCH_SIZE,lr=c.LEARNING_RATE,
                hidden_dim=c.HIDDEN_DIM,log_every=c.LOG_EVERY,output_clip=c.OUTPUT_CLIP,
                critic_steps=c.CRITIC_STEPS,lr_gamma=c.LR_GAMMA,milestones=c.MILESTONES,
                torch_seed=c.TORCH_SEED,copula_seed=c.COPULA_SEED,verbose=False)


def cpu_state(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value,dict):
        return {k:cpu_state(v) for k,v in value.items()}
    if isinstance(value,list):
        return [cpu_state(v) for v in value]
    if isinstance(value,tuple):
        return tuple(cpu_state(v) for v in value)
    return value


def gradient_norm(parameters):
    terms=[p.grad.detach().square().sum() for p in parameters if p.grad is not None]
    return float(torch.sqrt(torch.stack(terms).sum()).item()) if terms else 0.


class Observer:
    def __init__(self,epochs):
        source,start=inspect.getsourcelines(M.run_copula_dv)
        anchors={
            'initial':'t0 = time.perf_counter()',
            'critic':'torch.nn.utils.clip_grad_norm_(t_network.parameters(), 5.0)',
            'separator':'torch.nn.utils.clip_grad_norm_([B], 5.0)',
            'post':'loss_hist.append(float(dv_obj.item()))'}
        self.lines={}
        for name,text in anchors.items():
            found=[start+i for i,line in enumerate(source) if line.strip()==text]
            if len(found)!=1:
                raise RuntimeError('Ambiguous or changed original observation point: '+name)
            self.lines[found[0]]=name
        self.epochs=epochs
        self.code=M.run_copula_dv.__code__
        self.rows=[]
        self.b_history=[]
        self.critics={}
        self.pre=None
        self.critic_raw=0.
        self.optimizer_final=None

    def snapshot(self,epoch,loc):
        self.critics[epoch]=cpu_state(loc['t_network'].state_dict())

    def trace(self,frame,event,arg):
        if frame.f_code is not self.code:
            return None
        loc=frame.f_locals
        if event=='return':
            self.optimizer_final=cpu_state(dict(critic=loc['opt_T'].state_dict(),separator=loc['opt_B'].state_dict(),
                                               scheduler_critic=loc['sch_T'].state_dict(),scheduler_separator=loc['sch_B'].state_dict()))
        if event!='line' or frame.f_lineno not in self.lines:
            return self.trace
        which=self.lines[frame.f_lineno]
        if which=='initial':
            self.b_history.append(loc['B'].detach().cpu().numpy().copy())
            self.snapshot(0,loc)
        elif which=='critic':
            self.critic_raw=gradient_norm(loc['t_network'].parameters())
        elif which=='separator':
            b=loc['B']
            self.pre=dict(B=b.detach().cpu().numpy().copy(),gradient=b.grad.detach().cpu().numpy().copy(),
                          lr=float(loc['opt_B'].param_groups[0]['lr']),loss=float(loc['dv_obj'].detach().item()),
                          negative_clip=float((loc['Ti'].detach().abs()>=loc['output_clip']).float().mean().item()))
        elif which=='post':
            epoch=int(loc['epoch'])+1
            b=loc['B'].detach().cpu().numpy().copy()
            grad=loc['B'].grad.detach().cpu().numpy().copy()
            singular=np.linalg.svd(b.astype(float),compute_uv=False)
            p=self.pre
            row=dict(epoch=epoch,DV_training_pre_update=p['loss'],
                     gradient_norm_raw=float(np.linalg.norm(p['gradient'])),
                     gradient_norm_clipped=float(np.linalg.norm(grad)),
                     critic_gradient_norm_raw=self.critic_raw,
                     actual_normalized_step=float(np.linalg.norm(b-p['B'])),
                     learning_rate_used=p['lr'],learning_rate_next=float(loc['opt_B'].param_groups[0]['lr']),
                     negative_clip_fraction=p['negative_clip'],sigma_min=float(singular[-1]),
                     condition_number=float(singular[0]/singular[-1]))
            for i in range(2):
                for j in range(2):
                    row[f'gradient_raw_{i}{j}']=float(p['gradient'][i,j])
                    row[f'gradient_applied_{i}{j}']=float(grad[i,j])
            self.rows.append(row)
            self.b_history.append(b)
            if epoch%20==0 or epoch==self.epochs:
                self.snapshot(epoch,loc)
        return self.trace


def fit(x,target,epochs=800,observed=True):
    observer=Observer(epochs) if observed else None
    previous_trace=sys.gettrace()
    if previous_trace is not None:
        raise RuntimeError('Another Python tracing observer is active')
    torch.cuda.synchronize()
    start=time.perf_counter()
    try:
        if observed:
            sys.settrace(observer.trace)
        result=M.run_copula_dv(x,None,**kwargs(target,epochs))
    finally:
        sys.settrace(previous_trace)
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    return result,observer,elapsed


def rng_state():
    return [torch.random.get_rng_state().clone(),*[s.clone() for s in torch.cuda.get_rng_state_all()]]


def selftest():
    if not torch.cuda.is_available() or '2060' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Expected CUDA RTX2060')
    D.check_lock()
    x=D.scenario(0)['X']
    checks=[]
    for target in CFG['targets']:
        plain,_,t0=fit(x,target,epochs=16,observed=False)
        state0=rng_state()
        traced,obs,t1=fit(x,target,epochs=16,observed=True)
        state1=rng_state()
        assert np.array_equal(plain['W'],traced['W']),target
        assert np.array_equal(plain['Y'],traced['Y']),target
        assert np.array_equal(plain['loss_hist'],traced['loss_hist']),target
        assert all(torch.equal(a,b) for a,b in zip(state0,state1)),target
        assert np.array_equal(obs.b_history[-1].astype(float),traced['W'])
        assert len(obs.rows)==16 and len(obs.b_history)==17 and set(obs.critics)=={0,16}
        checks.append(dict(target=target,bitwise_weights=True,bitwise_outputs=True,bitwise_losses=True,
                           RNG_unchanged=True,plain_seconds=t0,observed_seconds=t1))
    OUT.mkdir(exist_ok=True)
    write(OUT/f'selftest_{datetime.now(timezone.utc):%Y%m%dT%H%M%S}.json',dict(ok=True,utc=utc(),checks=checks,
          original_source_sha256=sha(Path(M.__file__)),torch=torch.__version__,device=torch.cuda.get_device_name(0)))
    print('SELFTEST OK: observed/plain bitwise parity for both references, including RNG.',flush=True)


def freeze():
    if (BASE/'lock.json').exists():
        check_lock()
        print('Existing lock verified; no relock.',flush=True)
        return
    if not list(OUT.glob('selftest_*.json')):
        raise RuntimeError('Selftest required')
    paths=set(D.protected_paths())
    paths.update(p.relative_to(ROOT).as_posix() for p in PREVIOUS.glob('*') if p.is_file())
    for seed in CFG['seeds']:
        for name in ('historical_scenario.npz','independent_sources.npz','result.json'):
            paths.add((PREVIOUS/'outputs/seeds'/str(seed)/name).relative_to(ROOT).as_posix())
    protected={p:sha(ROOT/p) for p in sorted(paths)}
    write(BASE/'protected_before.json',protected)
    write(BASE/'lock.json',dict(utc=utc(),code_hashes={p:sha(BASE/p) for p in ('diagnostic.py','protocol.json','README.md')},
                               protected_count=len(protected),protected_manifest_sha256=sha(BASE/'protected_before.json')))
    print('Frozen;',len(protected),'protected files.',flush=True)


def check_lock():
    lock=read(BASE/'lock.json')
    assert sha(BASE/'protected_before.json')==lock['protected_manifest_sha256']
    for name,h in lock['code_hashes'].items():
        if sha(BASE/name)!=h:
            raise RuntimeError('Frozen diagnostic file changed: '+name)
    return lock


def check_protected():
    before=read(BASE/'protected_before.json')
    changed=[p for p,h in before.items() if not (ROOT/p).exists() or sha(ROOT/p)!=h]
    if changed:
        raise RuntimeError('Protected files changed: '+repr(changed))
    return len(before)


def archive_row(seed,target):
    with (D.EXP/'results_exp12_bad_copula.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=[r for r in csv.DictReader(f) if int(r['seed'])==seed and r['Target']==target]
    assert len(rows)==1
    return rows[0]


def heldout_dv(net,b,x,target,seed):
    with torch.no_grad():
        y=torch.tensor(x.astype(np.float32),device='cuda')@b.T
        positive_raw=net(y)
        positive=torch.clamp(positive_raw,-8,8).mean()
        vals=[]
        clips=[]
        maxima=[float(positive_raw.abs().max().item())]
        for repeat in range(4):
            rng=np.random.default_rng(np.random.SeedSequence([20261220,seed,963,repeat]))
            neg=M.build_negative_sample_copula(y,2,target.lower(),D.PARAM[target],rng)
            negative_raw=net(neg)
            negative=torch.clamp(negative_raw,-8,8)
            value=positive-torch.log(M.clamp_exp_torch(negative).mean()+M.EPS)
            vals.append(float(value.item()))
            clips.append(float((negative_raw.abs()>=8).float().mean().item()))
            maxima.append(float(negative_raw.abs().max().item()))
        return dict(DV_heldout_mean=float(np.mean(vals)),DV_reference_sd=float(np.std(vals,ddof=1)),
                    DV_reference_min=min(vals),DV_reference_max=max(vals),
                    positive_clip_fraction=float((positive_raw.abs()>=8).float().mean().item()),
                    negative_clip_fraction=max(clips),max_absolute_critic_output=max(maxima))


def heldout_gradients(net,b_np,x,target,seed,epoch):
    rows=[]
    for repeat in range(8):
        rng=np.random.default_rng(np.random.SeedSequence([20261220,seed,974,repeat]))
        ix=rng.integers(0,len(x),size=1024)
        xb=torch.tensor(x[ix].astype(np.float32),device='cuda')
        b=torch.tensor(b_np,dtype=torch.float32,device='cuda',requires_grad=True)
        y=xb@b.T
        neg=M.build_negative_sample_copula(y,2,target.lower(),D.PARAM[target],rng)
        obj=torch.clamp(net(y),-8,8).mean()-torch.log(M.clamp_exp_torch(torch.clamp(net(neg),-8,8)).mean()+M.EPS)
        g=torch.autograd.grad(obj,b)[0].detach().cpu().numpy().astype(float)
        unit=b_np/np.linalg.norm(b_np,axis=1,keepdims=True)
        tangent=np.column_stack((-unit[:,1],unit[:,0]))
        ga=np.sum(g*tangent,axis=1)
        rows.append(dict(seed=seed,target=target,epoch=epoch,repeat=repeat,gradient_norm=float(np.linalg.norm(g)),
            angular_gradient1=float(ga[0]),angular_gradient2=float(ga[1]),objective=float(obj.item()),
            **{f'g{i}{j}':float(g[i,j]) for i in range(2) for j in range(2)}))
    return rows


def evaluate_run(folder,d,target,observer,seed):
    start=time.perf_counter()
    with np.load(PREVIOUS/'outputs/seeds'/str(seed)/'independent_sources.npz') as data:
        s_all=data['sources'].reshape(-1,2)
    x_all=s_all@d['L'].T
    x_dv=x_all[:16000]
    grids=D.reference_grids()
    truth=D.score(x_all,d['true'],grids)
    for row,b in zip(observer.rows,observer.b_history[1:]):
        m=D.recovery(d['S'],b.astype(float),d['L'])
        row.update({f'train_{k}':v for k,v in m.items()})
        row.update(seed=seed,target=target)
    csvwrite(folder/'training_trajectory.csv',observer.rows)
    checkpoint_rows=[]
    gradients=[]
    net=M.DVTestFunction(2,128).to('cuda')
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    for epoch,state in sorted(observer.critics.items()):
        net.load_state_dict(state)
        b_np=observer.b_history[epoch].astype(float)
        b=torch.tensor(b_np,dtype=torch.float32,device='cuda')
        dv=heldout_dv(net,b,x_dv,target,seed)
        scores=D.score(x_all,b_np,grids)
        train=D.recovery(d['S'],b_np,d['L'])
        assessment=D.recovery(s_all,b_np,d['L'])
        record=dict(seed=seed,target=target,epoch=epoch,**dv,
            **{f'train_{k}':v for k,v in train.items()},
            **{f'independent_{k}':v for k,v in assessment.items()})
        for bins in D.BINS:
            for k,name in enumerate(D.TARGETS):
                record[f'KL{bins}_{name}']=float(scores[bins][k])
                record[f'excess_KL{bins}_{name}']=float(scores[bins][k]-truth[bins][k])
        checkpoint_rows.append(record)
        if epoch in (0,100,200,300,400,600,800):
            gradients.extend(heldout_gradients(net,b_np,x_all,target,seed,epoch))
    csvwrite(folder/'checkpoint_evaluation.csv',checkpoint_rows)
    csvwrite(folder/'independent_gradient_repetitions.csv',gradients)
    summaries=[]
    for epoch in (0,100,200,300,400,600,800):
        rr=[r for r in gradients if r['epoch']==epoch]
        g=np.array([[r['angular_gradient1'],r['angular_gradient2']] for r in rr])
        mean=g.mean(axis=0)
        sd=g.std(axis=0,ddof=1)
        summaries.append(dict(seed=seed,target=target,epoch=epoch,mean_g1=float(mean[0]),mean_g2=float(mean[1]),
            sd_g1=float(sd[0]),sd_g2=float(sd[1]),mean_angular_norm=float(np.linalg.norm(mean)),
            rms_angular_variation=float(np.sqrt(np.mean(np.sum((g-mean)**2,axis=1)))),
            g1_positive=int(np.sum(g[:,0]>0)),g2_positive=int(np.sum(g[:,1]>0)),repetitions=8))
    csvwrite(folder/'gradient_summary.csv',summaries)
    return checkpoint_rows,time.perf_counter()-start


def run_one(seed,target):
    folder=OUT/'runs'/f'{seed}_{target}'
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'error.json').exists() or (folder/'final_fit.json').exists():
        raise RuntimeError('Prior incomplete/error run retained; inspect before retry: '+str(folder))
    d=D.scenario(seed)
    result,observer,elapsed=fit(d['X'],target)
    metrics=D.U.evaluate_method(target,result['Y'],result['W'],d['S'],d['L'])
    archived=archive_row(seed,target)
    difference=float(metrics['SNR(dB)'])-float(archived['snr_db'])
    amari_difference=float(metrics['Amari'])-float(archived['amari'])
    np.savez_compressed(folder/'separator_history.npz',B=np.stack(observer.b_history),
                        final_Y=result['Y'],final_W=result['W'],original_loss=np.array(result['loss_hist']),
                        S=d['S'],X=d['X'],A=d['A'],method_mixing=d['L'])
    torch.save(observer.critics,folder/'critic_checkpoints.pt')
    torch.save(observer.optimizer_final,folder/'optimizer_final.pt')
    parity=abs(difference)<=.05 and abs(amari_difference)<=.0001
    final=dict(seed=seed,target=target,scenario_digest=d['scenario_digest'],SNR_dB=float(metrics['SNR(dB)']),
        Amari=float(metrics['Amari']),archived_SNR_dB=float(archived['snr_db']),archived_Amari=float(archived['amari']),
        difference_from_archived_SNR_dB=difference,difference_from_archived_Amari=amari_difference,
        historical_parity=parity,instrumented_fit_seconds=elapsed,original_function_elapsed=float(result['elapsed']),
        iterations=len(observer.rows),critic_checkpoints=len(observer.critics),meta=result['meta'],utc=utc())
    write(folder/'final_fit.json',final)
    print(f'FIT seed={seed} target={target}: SNR={final["SNR_dB"]:.5f}; archive delta={difference:.6g}; {elapsed:.1f}s',flush=True)
    if not parity:
        raise RuntimeError('Historical metric replication tolerance exceeded; no further fits or tuning.')
    checkpoints,eval_seconds=evaluate_run(folder,d,target,observer,seed)
    best=max(observer.rows,key=lambda r:r['train_SNR_dB'])
    final.update(status='ok',evaluation_seconds=eval_seconds,posthoc_peak_SNR_dB=best['train_SNR_dB'],
                 posthoc_peak_epoch=best['epoch'],peak_is_not_selected=True,
                 max_gradient_raw=max(r['gradient_norm_raw'] for r in observer.rows),
                 max_critic_gradient_raw=max(r['critic_gradient_norm_raw'] for r in observer.rows),
                 maximum_condition_number=max(r['condition_number'] for r in observer.rows),
                 minimum_singular_value=min(r['sigma_min'] for r in observer.rows),
                 max_training_negative_clip_fraction=max(r['negative_clip_fraction'] for r in observer.rows),
                 max_assessment_positive_clip_fraction=max(r['positive_clip_fraction'] for r in checkpoints),
                 max_assessment_negative_clip_fraction=max(r['negative_clip_fraction'] for r in checkpoints),
                 initial_checkpoint=checkpoints[0],last_checkpoint=checkpoints[-1])
    write(folder/'result.json',final)
    print(f'COMPLETE seed={seed} target={target}: independent assessments {eval_seconds:.1f}s',flush=True)


def run(max_runs=None):
    check_lock()
    n=check_protected()
    print(utc(),'START;',n,'protected files; original CUDA implementation,6 CPU threads',flush=True)
    if not torch.cuda.is_available() or '2060' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Expected RTX2060 CUDA')
    if os.name=='nt':
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    start=time.perf_counter()
    done=0
    try:
        for seed in CFG['seeds']:
            for target in CFG['targets']:
                folder=OUT/'runs'/f'{seed}_{target}'
                if (BASE/'STOP_AFTER_RUN').exists():
                    print('Clean stop requested.',flush=True)
                    return
                if (folder/'result.json').exists():
                    print('Reuse completed diagnostic:',seed,target,flush=True)
                    continue
                try:
                    run_one(seed,target)
                except Exception:
                    error=traceback.format_exc()
                    if not (folder/'error.json').exists():
                        write(folder/'error.json',dict(utc=utc(),traceback=error))
                    raise
                done+=1
                if max_runs is not None and done>=max_runs:
                    return
        check_protected()
    finally:
        if os.name=='nt':
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        write(OUT/'sessions'/f'{datetime.now(timezone.utc):%Y%m%dT%H%M%S_%f}.json',
              dict(ended_utc=utc(),elapsed_seconds=time.perf_counter()-start,runs_computed=done))
        status()


def status():
    completed=[]
    errors=[]
    for seed in CFG['seeds']:
        for target in CFG['targets']:
            f=OUT/'runs'/f'{seed}_{target}'
            if (f/'result.json').exists():
                completed.append(read(f/'result.json'))
            if (f/'error.json').exists():
                errors.append(f.name)
    seconds=sum(r['instrumented_fit_seconds']+r['evaluation_seconds'] for r in completed)
    print(f'STATUS {len(completed)}/6 completed; errors={errors}; fit+assessment={seconds:.1f}s',flush=True)
    if completed:
        print(f'Estimated remaining fit+assessment: {(6-len(completed))*seconds/len(completed)/60:.1f} min',flush=True)


def csvread(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def analyze():
    check_lock()
    count=check_protected()
    results=[read(OUT/'runs'/f'{s}_{t}'/'result.json') for s in CFG['seeds'] for t in CFG['targets']]
    folder=OUT/'analysis'
    folder.mkdir(exist_ok=False)
    summary=[]
    rows,checkpoints,grads=[],[],[]
    for r in results:
        sub=OUT/'runs'/f'{r["seed"]}_{r["target"]}'
        rows.extend(csvread(sub/'training_trajectory.csv'))
        checkpoints.extend(csvread(sub/'checkpoint_evaluation.csv'))
        grads.extend(csvread(sub/'gradient_summary.csv'))
        last=r['last_checkpoint']
        summary.append({k:r[k] for k in ('seed','target','archived_SNR_dB','SNR_dB','Amari',
            'difference_from_archived_SNR_dB','historical_parity','posthoc_peak_SNR_dB','posthoc_peak_epoch',
            'instrumented_fit_seconds','evaluation_seconds','max_gradient_raw','max_critic_gradient_raw',
            'maximum_condition_number','minimum_singular_value','max_training_negative_clip_fraction',
            'max_assessment_positive_clip_fraction','max_assessment_negative_clip_fraction')})
        summary[-1].update(final_independent_SNR_dB=last['independent_SNR_dB'],
            final_DV_heldout=last['DV_heldout_mean'],final_KL30_own=last['KL30_'+r['target']],
            final_excess_KL30_own=last['excess_KL30_'+r['target']],
            final_excess_KL30_FGM=last['excess_KL30_FGM'])
    csvwrite(folder/'summary.csv',summary)
    csvwrite(folder/'all_training_steps.csv',rows)
    csvwrite(folder/'all_checkpoint_evaluations.csv',checkpoints)
    csvwrite(folder/'all_gradient_summaries.csv',grads)
    windows=[]
    for seed in CFG['seeds']:
        for target in CFG['targets']:
            rr=[r for r in rows if int(r['seed'])==seed and r['target']==target]
            for low,high in ((1,100),(201,300),(301,400),(701,800)):
                ww=[r for r in rr if low<=int(r['epoch'])<=high]
                windows.append(dict(seed=seed,target=target,epoch_from=low,epoch_to=high,
                    **{k+'_mean':float(np.mean([float(r[k]) for r in ww])) for k in
                       ('DV_training_pre_update','gradient_norm_raw','actual_normalized_step','train_SNR_dB')}))
    csvwrite(folder/'fixed_window_summaries.csv',windows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors={'FGM':'#1769AA','Gaussian':'#CA402F'}
    fig,axes=plt.subplots(3,3,figsize=(13,10),constrained_layout=True)
    for i,seed in enumerate(CFG['seeds']):
        for target in CFG['targets']:
            rr=[r for r in rows if int(r['seed'])==seed and r['target']==target]
            cc=[r for r in checkpoints if int(r['seed'])==seed and r['target']==target]
            epoch=[int(r['epoch']) for r in rr]
            ce=[int(r['epoch']) for r in cc]
            axes[i,0].plot(epoch,[float(r['train_SNR_dB']) for r in rr],color=colors[target],label=target)
            axes[i,1].plot(ce,[float(r['excess_KL30_'+target]) for r in cc],color=colors[target],label=target)
            axes[i,2].plot(ce,[float(r['DV_heldout_mean']) for r in cc],color=colors[target],label=target)
        axes[i,0].set(ylabel=f'Seed {seed}: SNR (dB)',title='Recovery on historical fitting data')
        axes[i,1].set(ylabel='KL30(B) - KL30(true)',title='Independent target-specific copula criterion')
        axes[i,2].set(ylabel='Fixed-critic held-out DV',title='Saved critic; not an optimized KL')
        for ax in axes[i]:
            ax.set_xlabel('Update')
            ax.axvline(300,color='gray',linestyle=':',linewidth=1)
            ax.grid(alpha=.15)
    axes[0,0].legend()
    fig.savefig(folder/'training_and_independent_criteria.png',dpi=150)
    fig.savefig(folder/'training_and_independent_criteria.pdf')
    plt.close(fig)
    fig,axes=plt.subplots(3,3,figsize=(13,9.5),constrained_layout=True)
    for i,seed in enumerate(CFG['seeds']):
        for target in CFG['targets']:
            rr=[r for r in rows if int(r['seed'])==seed and r['target']==target]
            gg=[r for r in grads if int(r['seed'])==seed and r['target']==target]
            x=[int(r['epoch']) for r in rr]
            g=np.array([float(r['gradient_norm_raw']) for r in rr])
            smoothed=np.convolve(g,np.ones(21)/21,mode='valid')
            axes[i,0].semilogy(x[10:-10],smoothed,color=colors[target],label=target)
            axes[i,1].plot(x,[float(r['condition_number']) for r in rr],color=colors[target],label=target)
            axes[i,2].plot([int(r['epoch']) for r in gg],[float(r['mean_angular_norm']) for r in gg],color=colors[target],label=target+' mean')
            axes[i,2].plot([int(r['epoch']) for r in gg],[float(r['rms_angular_variation']) for r in gg],color=colors[target],linestyle='--',label=target+' variation')
        axes[i,0].set(ylabel=f'Seed {seed}: gradient norm',title='Raw batch gradient, 21-step average')
        axes[i,1].set(ylabel='cond(B)',title='Separator conditioning')
        axes[i,2].set(ylabel='Angular-gradient norm',title='8 independent diagnostic batches')
        for ax in axes[i]:
            ax.set_xlabel('Update')
            ax.axvline(300,color='gray',linestyle=':',linewidth=1)
            ax.grid(alpha=.15)
    axes[0,2].legend(fontsize=7)
    fig.savefig(folder/'gradients_and_conditioning.png',dpi=150)
    fig.savefig(folder/'gradients_and_conditioning.pdf')
    plt.close(fig)
    total_fit=sum(r['instrumented_fit_seconds'] for r in results)
    total_evaluation=sum(r['evaluation_seconds'] for r in results)
    lines=['# Diagnostic des six entrainements originaux','',
        'Graines0,1,2; FGM et gaussienne a tau0.2. Generateur et matrices exactes du Tableau6. Fonction originale inchangee; depart identite,800 mises a jour, un pas de critique, baisse du pas a300.',
        '', '| Graine | Reference | SNR archive | SNR reproduit | Maximum retrospectif | Iteration du maximum | Amari final |',
        '|---|---|---:|---:|---:|---:|---:|']
    for r in summary:
        lines.append(f'| {r["seed"]} | {r["target"]} | {r["archived_SNR_dB"]:.4f} | {r["SNR_dB"]:.4f} | {r["posthoc_peak_SNR_dB"]:.4f} | {r["posthoc_peak_epoch"]} | {r["Amari"]:.6f} |')
    lines+=['', 'Le maximum de SNR est un diagnostic calcule apres l entrainement; il ne remplace jamais le resultat final. Les sources vraies ne sont pas transmises a la fonction d entrainement.',
        '', '## Quantites distinguees', '',
        '- DV_training_pre_update : valeur du minibatch qui produit la mise a jour, avec le critique courant et B avant la mise a jour.',
        '- DV_heldout_mean : meme critique sauvegarde, B apres la mise a jour,16000 autres observations et quatre references independantes. La variation entre references est conservee; ces valeurs ne sont pas des KL optimisees ni des estimations directement comparables entre reseaux comme si le critique etait optimal.',
        '- KL10/20/30/40 : divergences de copule discretisees evaluees sans reseau sur80000 observations independantes, avec la reference FGM, gaussienne, AMH et independance. Resolution et biais de discretisation restent presents.',
        '- Gradients independants : huit batches a critique et B fixes; ils documentent la variabilite du gradient du programme de rangs, pas son biais par rapport a la KL de population.',
        '', '## Limites', '',
        'Trois graines exploratoires, aucun test de superiorite ou conclusion generale sur les20 cas. Le suivi decrit les trajectoires; il ne separe pas causalement erreur d approximation du critique, optimisation du critique, bruit du minibatch et mauvaise specification. Aucun ajustement de budget, nouvelle initialisation ou selection SNR.',
        '', f'Couts mesures : entrainements instrumentes {total_fit:.1f}s; evaluations independantes {total_evaluation:.1f}s. Ces temps incluent les copies et synchronisations de diagnostic, et ne remplacent pas les temps publies.',
        '', f'Empreintes protegees verifiees : {count}. Article et supplement inchanges.',
        '', 'Resultats : summary.csv, all_training_steps.csv, all_checkpoint_evaluations.csv, all_gradient_summaries.csv, fixed_window_summaries.csv. Poids et critiques complets dans outputs/runs/.']
    (folder/'rapport.md').write_text('\n'.join(lines),encoding='utf-8')
    doc='<!doctype html><html lang="fr"><meta charset="utf-8"><title>Diagnostic de l entrainement DV</title><style>body{font:16px/1.5 system-ui;max-width:1300px;margin:30px auto;color:#1c3041}pre{white-space:pre-wrap}img{width:100%}</style><h1>Diagnostic de l entrainement DV — Tableau6</h1>'
    doc+='<pre>'+html.escape('\n'.join(lines))+'</pre>'
    for name in ('training_and_independent_criteria','gradients_and_conditioning'):
        doc+=f'<img src="{name}.png" alt="{name}">'
    (folder/'rapport.html').write_text(doc+'</html>',encoding='utf-8')
    check_protected()
    write(folder/'audit_final.json',dict(ok=True,utc=utc(),completed_runs=6,errors=0,protected_count=count,
        all_historical_scores_reproduced=all(r['historical_parity'] for r in results),
        max_SNR_discrepancy=max(abs(r['difference_from_archived_SNR_dB']) for r in results),
        instrumented_fit_seconds=total_fit,independent_evaluation_seconds=total_evaluation,
        source_sha256=sha(Path(M.__file__)),protocol_sha256=sha(BASE/'protocol.json'),
        files={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    print('ANALYSIS COMPLETE:',folder,flush=True)
    for r in summary:
        print(r['seed'],r['target'],'final SNR',r['SNR_dB'],'peak',r['posthoc_peak_SNR_dB'],'at',r['posthoc_peak_epoch'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=('selftest','freeze','run','status','analyze'))
    parser.add_argument('--max-runs',type=int)
    args=parser.parse_args()
    if args.command=='run':
        run(args.max_runs)
    else:
        globals()[args.command]()
