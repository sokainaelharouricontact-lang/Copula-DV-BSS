import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from study_common import *
from training import objective
from run import candidates,signed_candidate
import ctypes,traceback,argparse
import pandas as pd
VOUT=HERE/'outputs'
VCFG=read(HERE/'protocol.json')

def files():
    return {str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in sorted(list(HERE.glob('*.py'))+list(HERE.glob('*.json')))}

def validate():
    verify()
    path=VOUT/'lock.json'
    if path.exists():
        if read(path)['files']!=files():raise RuntimeError('Supplement hash mismatch; no relock')
    else:write(path,dict(utc=utc(),files=files(),parent_lock_sha256=sha(OUT/'lock.json')))
    print('Value-space supplement validated: 144 fixed critics.',flush=True)

def fixed_value(xf,xt,b,seed,epochs=800):
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    net=dv.DVTestFunction(2,128).cuda()
    yf=torch.as_tensor(xf@b.T,dtype=torch.float32,device='cuda')
    yt=torch.as_tensor(xt@b.T,dtype=torch.float32,device='cuda')
    generator=np.random.default_rng(seed+100000)
    opt=torch.optim.Adam(net.parameters(),lr=.001)
    schedule=torch.optim.lr_scheduler.MultiStepLR(opt,[m for m in [300] if m<epochs],gamma=.1)
    trace=[];sync();started=time.perf_counter()
    for k in range(epochs):
        y=dv.sample_batch_torch(yf,1024)
        negative=dv.build_negative_sample_copula(y,2,'fgm',.9,generator)
        value=objective(net,y,negative)
        opt.zero_grad(set_to_none=True);(-value).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),5.);opt.step();schedule.step()
        trace.append(float(value.item()))
    with torch.no_grad():
        negative=dv.build_negative_sample_copula(yt,2,'fgm',.9,rng(seed,201))
        test_value=float(objective(net,yt,negative).item())
        negative_fit=dv.build_negative_sample_copula(yf,2,'fgm',.9,rng(seed,202))
        fit_value=float(objective(net,yf,negative_fit).item())
    sync()
    if not np.isfinite(trace+[test_value,fit_value]).all():raise FloatingPointError('Nonfinite fixed value-space critic')
    return dict(DV_test=test_value,DV_fit=fit_value,seconds=time.perf_counter()-started),dict(trace=np.array(trace),**{'critic__'+k:v.detach().cpu().numpy() for k,v in net.state_dict().items()})

def report():
    rows=[read(p) for p in (VOUT/'results').glob('*.json')]
    errors=[r for r in rows if r['status']!='ok'];good=[r for r in rows if r['status']=='ok']
    dest=VOUT/'analysis'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f');dest.mkdir(parents=True,exist_ok=False)
    frame=pd.DataFrame(good);frame.to_csv(dest/'all_value_critics.csv',index=False)
    if len(frame):
        per_seed=frame.groupby(['seed','arm','candidate','sign_class']).agg(n_critics=('DV_test','count'),DV_test_mean=('DV_test','mean'),
                   DV_test_std=('DV_test','std'),DV_fit_mean=('DV_fit','mean')).reset_index()
        per_seed.to_csv(dest/'per_seed.csv',index=False)
        summary=per_seed.groupby(['arm','candidate','sign_class']).agg(n_seeds=('seed','count'),DV_test_mean=('DV_test_mean','mean'),
                   DV_test_std_seeds=('DV_test_mean','std'),critic_std_mean=('DV_test_std','mean')).reset_index()
        summary.to_csv(dest/'summary.csv',index=False)
        (dest/'rapport.txt').write_text('Original value-space fixed-critic DV. Final critic, independent evaluation, no test selection.\n'+summary.to_string(index=False),encoding='utf-8')
    write(dest/'status.json',dict(ok=len(good),errors=len(errors),expected=144,complete=len(good)==144 and not errors))
    print('VALUE-SPACE ANALYSIS',dest,flush=True)

def run():
    validate();environment()
    if (OUT/'RUNNING.json').exists():raise RuntimeError('Parent campaign is still running; sequential execution required')
    if (BASE/'STOP_AFTER_RUN').exists():print('Parent stop marker present; nothing launched');return
    guard=VOUT/'RUNNING.json';write(guard,dict(pid=os.getpid(),utc=utc()));awake=False;start=time.perf_counter()
    run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f')
    write(VOUT/'sessions'/f'{run_id}_start.json',dict(utc=utc(),pid=os.getpid()))
    try:
        if os.name=='nt':
            fn=ctypes.windll.kernel32.SetThreadExecutionState;fn.argtypes=[ctypes.c_uint32];fn.restype=ctypes.c_uint32
            if not fn(0x80000001):raise OSError('Keep-awake failed')
            awake=True
        for repetition in VCFG['repetitions']:
            seed=CFG['seed_base']+repetition;d=dataset(seed)
            for arm in VCFG['arms']:
                values=candidates(seed,arm,d)
                for candidate in VCFG['candidates']:
                    for sign in VCFG['sign_classes']:
                        b=signed_candidate(values[candidate],sign)
                        for rep in range(3):
                            if (BASE/'STOP_AFTER_RUN').exists():raise StopIteration()
                            path=VOUT/'results'/f'{seed}_{arm}_{candidate}_{sign}_{rep}.json'
                            if path.exists():
                                if read(path)['status']=='error':raise RuntimeError('Existing failure; no retry')
                                continue
                            verify()
                            if read(VOUT/'lock.json')['files']!=files():raise RuntimeError('Supplement hash mismatch')
                            print(utc(),'VALUE CRITIC',seed,arm,candidate,sign,rep,flush=True)
                            record=dict(seed=seed,arm=arm,candidate=candidate,sign_class=sign,repeat=rep,started_utc=utc())
                            try:
                                result,arrays=fixed_value(d[f'X_{arm}_dfit'],d[f'X_{arm}_dtest'],b,seed+300000+rep*10000)
                                state=path.with_suffix('.npz');save_npz(state,**arrays)
                                record.update(status='ok',**result,state_sha256=sha(state),finished_utc=utc());write(path,record)
                            except Exception as e:
                                record.update(status='error',message=str(e),traceback=traceback.format_exc())
                                if not path.exists():write(path,record)
                                raise
        report();outcome='complete'
    except StopIteration:outcome='stopped'
    except Exception:
        outcome='error';(BASE/'STOP_AFTER_RUN').touch(exist_ok=True)
        error=traceback.format_exc();write(VOUT/'sessions'/f'{run_id}_error.json',dict(traceback=error));print(error,flush=True);raise
    finally:
        write(VOUT/'sessions'/f'{run_id}_end.json',dict(utc=utc(),wall_seconds=time.perf_counter()-start,outcome=locals().get('outcome','interrupted')))
        if awake:ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        guard.unlink(missing_ok=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['validate','run','report'])
    globals()[parser.parse_args().command]()
