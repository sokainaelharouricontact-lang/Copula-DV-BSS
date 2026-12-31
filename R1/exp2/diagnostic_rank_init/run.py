from __future__ import annotations
from study_common import *
from training import fit_separator,fixed_critic,current_critic_dv,objective
import argparse, ctypes, traceback, warnings, subprocess

def stamp():return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f')
def selected(seed):return seed-CFG['seed_base'] in CFG['diagnostic_repetitions']
def seeds():return range(CFG['seed_base'],CFG['seed_base']+CFG['seeds'])
def fit_path(seed,arm,init):return OUT/'fits'/str(seed)/arm/init
def critic_path(seed,arm,candidate,sign,rep):return OUT/'critics'/str(seed)/arm/candidate/f'{sign}_{rep}.json'

def status():
    out={}
    for phase,folder,pattern,expected in [('separators','fits','result.json',200),('fixed_critics','critics','*.json',288)]:
        records=[read(p) for p in (OUT/folder).rglob(pattern)]
        out[phase]={'ok':sum(r['status']=='ok' for r in records),'error':sum(r['status']=='error' for r in records),'expected':expected}
    for name in ('landscape','trajectories','grid'):
        out[name]={'complete':(OUT/f'{name}.json').exists()}
    out['stopped']=(BASE/'STOP_AFTER_RUN').exists()
    print(json.dumps(out),flush=True);return out

def checkpoint():
    verify()
    if (BASE/'STOP_AFTER_RUN').exists():raise StopIteration('STOP_AFTER_RUN')

def fit_one(seed,arm,init):
    folder=fit_path(seed,arm,init);rp=folder/'result.json'
    if rp.exists():
        if read(rp)['status']=='error':raise RuntimeError('Existing error; no automatic retry: '+str(rp))
        return
    checkpoint();d=dataset(seed);print(utc(),'FIT',seed,arm,init,flush=True)
    record=dict(seed=seed,arm=arm,initialization=init,started_utc=utc(),source_metrics_used_in_fit=False)
    try:
        result=fit_separator(d[f'X_{arm}_train'],d[f'B0_{init}'],seed,save_critics=selected(seed))
        arrays={k:result[k] for k in ('B','trace','B_history','steps')}
        if 'critics' in result:arrays.update({'critic__'+k:v for k,v in result['critics'].items()})
        state_path=folder/f'states_{stamp()}.npz';save_npz(state_path,**arrays)
        record.update(status='ok',seconds=result['seconds'],state_file=state_path.name,state_sha256=sha(state_path),
                      data_sha256=sha(OUT/'data'/f'{seed}.npz'),initial=metrics(d[f'B0_{init}'],d,arm),final=metrics(result['B'],d,arm),
                      W_raw=result['B']@d['P'],B_initial=d[f'B0_{init}'],B_final=result['B'],finished_utc=utc())
        write(rp,record);print(utc(),'OK',seed,arm,init,round(result['seconds'],2),'seconds',flush=True)
    except Exception as e:
        record.update(status='error',message=str(e),traceback=traceback.format_exc(),finished_utc=utc())
        if not rp.exists():write(rp,record)
        (BASE/'STOP_AFTER_RUN').touch(exist_ok=True)
        raise

def candidates(seed,arm,d):
    values={'true':d['B_true'],'FastICA':d[f'B_fastica_{arm}'],'JADE':d[f'B_jade_{arm}']}
    for init in CFG['initializations']:values['DV_'+init]=np.array(read(fit_path(seed,arm,init)/'result.json')['B_final'])
    return values

def signed_candidate(b,sign):
    if sign=='single_flip':b=np.array(b)*np.array([1,-1])[:,None]
    return canonical(b)

def landscape():
    path=OUT/'landscape.json'
    if path.exists():return
    rows=[]
    for seed in seeds():
        checkpoint();d=dataset(seed)
        for arm in CFG['generators']:
            for label,b in candidates(seed,arm,d).items():
                for sign in ('native','single_flip'):
                    bb=signed_candidate(b,sign)
                    rows.append(dict(seed=seed,arm=arm,candidate=label,sign_class=sign,
                                     **metrics(bb,d,arm),**copula_diagnostics(d[f'X_{arm}_dtest']@bb.T)))
    write(path,rows);print('LANDSCAPE',len(rows),'records',flush=True)

def critics():
    for seed in seeds():
        if not selected(seed):continue
        d=dataset(seed)
        for arm in CFG['generators']:
            for label,b in candidates(seed,arm,d).items():
                for sign in ('native','single_flip'):
                    bb=signed_candidate(b,sign)
                    uf=ranks(d[f'X_{arm}_dfit']@bb.T);ut=ranks(d[f'X_{arm}_dtest']@bb.T)
                    for rep in range(CFG['fixed_critic']['repeats']):
                        path=critic_path(seed,arm,label,sign,rep)
                        if path.exists():
                            if read(path)['status']=='error':raise RuntimeError('Existing fixed critic error; no retry')
                            continue
                        checkpoint();print(utc(),'CRITIC',seed,arm,label,sign,rep,flush=True)
                        record=dict(seed=seed,arm=arm,candidate=label,sign_class=sign,repeat=rep,started_utc=utc())
                        try:
                            result,net=fixed_critic(uf,ut,seed+200000+rep*10000)
                            payload={'trace':result.pop('trace'),**{'critic__'+k:v.detach().cpu().numpy() for k,v in net.state_dict().items()}}
                            state=path.with_name(path.stem+'_'+stamp()+'.npz');save_npz(state,**payload)
                            record.update(status='ok',**result,state_file=state.name,state_sha256=sha(state),finished_utc=utc())
                            write(path,record)
                        except Exception as e:
                            record.update(status='error',message=str(e),traceback=traceback.format_exc())
                            if not path.exists():write(path,record)
                            (BASE/'STOP_AFTER_RUN').touch(exist_ok=True);raise

def trajectories():
    path=OUT/'trajectories.json'
    if path.exists():return
    rows=[]
    for seed in seeds():
        if not selected(seed):continue
        d=dataset(seed)
        for arm in CFG['generators']:
            for init in CFG['initializations']:
                checkpoint();folder=fit_path(seed,arm,init);record=read(folder/'result.json')
                state=load_npz(folder/record['state_file'])
                critics={k[len('critic__'):]:v for k,v in state.items() if k.startswith('critic__')}
                for j,(step,b) in enumerate(zip(state['steps'],state['B_history'])):
                    row=dict(seed=seed,arm=arm,initialization=init,step=int(step),**metrics(b,d,arm),
                             train_SNR_dB=metrics(b,d,arm,'train')['SNR_dB'],
                             DV_frozen_critic_test=current_critic_dv(d[f'X_{arm}_dtest'],b,critics,j,seed),
                             **copula_diagnostics(d[f'X_{arm}_dtest']@b.T))
                    if step:
                        t=state['trace'][int(step)-1]
                        row.update(DV_minibatch=float(t[1]),grad_B_norm=float(t[2]),grad_B_tangent_norm=float(t[3]),grad_critic_norm=float(t[4]))
                    rows.append(row)
                print('TRAJECTORY',seed,arm,init,flush=True)
    write(path,rows)

def grid():
    path=OUT/'grid.json'
    if path.exists():return
    rows=[]
    for seed in seeds():
        if not selected(seed):continue
        d=dataset(seed);angles=np.arctan2(d['B_true'][:,1],d['B_true'][:,0])
        for arm in CFG['generators']:
            checkpoint()
            for a in range(-30,31,5):
                for b in range(-30,31,5):
                    aa=angles+np.deg2rad([a,b]);bb=np.column_stack((np.cos(aa),np.sin(aa)))
                    rows.append(dict(seed=seed,arm=arm,angle1=a,angle2=b,sigma_min_B=float(np.linalg.svd(bb,compute_uv=False)[-1]),
                                     **copula_diagnostics(d[f'X_{arm}_dtest']@bb.T)))
    write(path,rows);print('GRID',len(rows),'points',flush=True)

def preflight():
    env=environment();check_previous();seed=CFG['reserved_seed'];checks={}
    probes=np.r_[np.geomspace(1e-10,.01,100),np.linspace(.01,.99,401),1-np.geomspace(1e-10,.01,100)]
    yy=quantile(np.column_stack((probes,probes)))[:,1]
    v=np.arctanh(yy);phase=2*np.pi*(np.arange(1024)+.5)/1024
    cdf=ndtr((v[:,None]-.4*np.sin(phase)[None,:])/.8).mean(axis=1)
    residual=float(np.max(abs(cdf-probes)));assert residual<3e-8,residual
    checks['quantile_CDF_max_residual']=residual
    d=build_data(seed)
    for split in ('train','test','dfit','dtest'):
        assert np.array_equal(rankdata(d[f'S_rank_{split}'],axis=0),rankdata(d[f'S_quantile_{split}'],axis=0))
    checks['identical_source_copula_ranks']=True
    pooled=np.concatenate([d[f'X_{arm}_train'] for arm in CFG['generators']])
    assert np.max(abs(pooled.T@pooled/len(pooled)-np.eye(2)))<1e-10
    checks['common_whitening']=True
    true=metrics(d['B_true'],d,'rank');assert true['SNR_dB']>100 and true['distance_B_aligned']<1e-12
    checks['true_separator_affine_SNR']=true['SNR_dB']
    u=ranks(d['X_rank_dtest']);dd=copula_diagnostics(u)
    for transformed in (u[:,::-1],1-u):
        alt=copula_diagnostics(transformed)
        assert abs(alt['KL_grid10']-dd['KL_grid10'])<1e-12
    checks['admissible_symmetries_KL']=True
    y=torch.tensor(rng(seed,130).normal(size=(17,2)),dtype=torch.float64,device='cuda')
    torch.manual_seed(seed);net=dv.DVTestFunction(2,16).double().cuda()
    b=torch.tensor([[1.,.1],[-.05,1.]],dtype=torch.float64,device='cuda',requires_grad=True)
    def value(bb):
        yy=y@bb.T;neg=dv.build_negative_sample_copula(yy,2,'fgm',.9,rng(seed,131))
        return objective(net,yy,neg)
    f=value(b);g=torch.autograd.grad(f,b)[0].detach().cpu().numpy();approx=np.zeros((2,2))
    for i in range(2):
        for j in range(2):
            delta=torch.zeros_like(b);delta[i,j]=1e-6
            approx[i,j]=float((value(b+delta)-value(b-delta)).item())/2e-6
    grad_error=float(np.max(abs(g-approx)));assert grad_error<1e-5,grad_error
    checks['gradient_finite_difference_max_error']=grad_error
    x=d['X_rank_train'][:512]
    ours=fit_separator(x,np.eye(2),seed,epochs=12)
    original=dv.run_copula_dv(x,device='cuda',num_epochs=12,hidden_dim=128,batch_size=1024,lr=.001,
                             milestones=[300],torch_seed=seed,copula_seed=seed+100000,copula_family='fgm',copula_param=.9,return_best=False)
    w_error=float(np.max(abs(ours['B']-original['W'])))
    loss_error=float(np.max(abs(ours['trace'][:,1]-np.array(original['loss_hist']))))
    assert w_error<1e-7 and loss_error<1e-7,(w_error,loss_error)
    checks.update(original_W_max_error=w_error,original_DV_history_max_error=loss_error)
    print('PREFLIGHT numerical checks OK',checks,flush=True)
    pilot=fit_separator(d['X_rank_train'],np.eye(2),seed)
    fixed,_=fixed_critic(ranks(d['X_rank_dfit']),ranks(d['X_rank_dtest']),seed+200000)
    estimate=200*pilot['seconds']+288*fixed['seconds']
    record=dict(ok=True,utc=utc(),files=fingerprints(),environment=env,checks=checks,
                timing_separator_s=pilot['seconds'],timing_critic_s=fixed['seconds'],estimated_training_seconds=estimate,
                timing_note='Sequential training only; allow 10-25 percent for data, diagnostics, IO and plotting.')
    write(OUT/'preflight'/f'{stamp()}.json',record)
    print('Preflight OK. Estimated training hours:',estimate/3600,flush=True)

def validate():
    environment();check_previous()
    if (OUT/'lock.json').exists():verify();print('Existing lock verified');return
    records=sorted((OUT/'preflight').glob('*.json'))
    if not records:raise RuntimeError('Successful preflight required')
    result=read(records[-1]);assert result['ok'] and result['files']==fingerprints()
    write(OUT/'lock.json',dict(utc=utc(),files=fingerprints(),preflight=str(records[-1].relative_to(BASE)),expected=CFG['expected']))
    print('Validation OK: 200 separators, 288 independent critics.',flush=True)

def run():
    verify();environment()
    if (BASE/'STOP_AFTER_RUN').exists():print('Local stop marker exists; no launch.');return
    guard=OUT/'RUNNING.json';write(guard,dict(pid=os.getpid(),utc=utc()))
    run_id=stamp();start=time.perf_counter();awake=False
    write(OUT/'sessions'/f'{run_id}_start.json',dict(utc=utc(),environment=environment(),pid=os.getpid()))
    try:
        if os.name=='nt':
            fn=ctypes.windll.kernel32.SetThreadExecutionState;fn.argtypes=[ctypes.c_uint32];fn.restype=ctypes.c_uint32
            if not fn(0x80000001):raise OSError('Temporary keep-awake request failed')
            awake=True
        for init in CFG['initializations']:
            for seed in seeds():
                for arm in CFG['generators']:fit_one(seed,arm,init)
        landscape();trajectories();grid();critics()
        checkpoint()
        subprocess.run([sys.executable,'-B',str(BASE/'report.py')],cwd=ROOT,check=True)
        outcome='complete'
    except StopIteration:
        outcome='stopped';print('Stopped after current completed unit.',flush=True)
    except Exception:
        outcome='error';(BASE/'STOP_AFTER_RUN').touch(exist_ok=True)
        error=traceback.format_exc();print(error,flush=True)
        write(OUT/'sessions'/f'{run_id}_error.json',dict(utc=utc(),traceback=error));raise
    finally:
        write(OUT/'sessions'/f'{run_id}_end.json',dict(utc=utc(),wall_seconds=time.perf_counter()-start,outcome=locals().get('outcome','interrupted'),status=status()))
        if awake:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        guard.unlink(missing_ok=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['preflight','validate','status','run'])
    globals()[parser.parse_args().command]()
