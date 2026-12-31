from contextlib import nullcontext
import sys
import time
from support import *


def runtime(block):
    import numpy as np
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    if sys.version_info[:2]!=(3,10) or not torch.cuda.is_available() or 'RTX 2060' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Python3.10 and CUDA RTX2060 required')
    old = None
    if block=='latent':
        old=load_module('latent_original_study',LATENT/'study.py')
        old_modules=old._imports()
        from beta_adapter import BetaDensity
        import evaluate
        extras=(old_modules,BetaDensity,evaluate.evaluate)
        kz=old_modules[3].private_module('keziou_method')
    else:
        sys.path.insert(0,str(R1/'source_snapshot'))
        from methodes import keziou_method as kz
        from experience_4.benchmark_utils import evaluate_method as metric4
        from experience_2.benchmark_utils import evaluate_method as metric2
        if block=='quantile':
            old=load_module('quantile_original_study',GENERATION/'study.py')
        extras=(metric4,metric2)
    return np,torch,kz,old,extras


def blocking(kz,torch,enabled=True):
    if not enabled:
        return nullcontext()
    module=load_module('precision_blocking',PRECISION/'blocked.py')
    return module.blocked_kernels(kz,torch,cfg()['numerics']['block_rows'])


def warmup(torch):
    a=torch.ones((128,128),device='cuda')
    (a@a).sum().item()
    del a
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def reference_module(target,extras,torch):
    old_modules,BetaDensity,_=extras
    lm=old_modules[3]
    if target.family!='beta':
        return lm.keziou_module(target),None
    module=lm.private_module('keziou_method')
    density=BetaDensity(target.beta_ranks)
    def score(u,*args,**kwargs):
        return (-density.evaluate(1-u.to(torch.float64))[1]).to(u.dtype)
    module._reference_log_density_score_t=score
    return module,density


def fit(x_np,np,torch,kz,dtype='float32',mini=False,batch=1024,budgets=(),
        min_updates=30,max_updates=100000,reference=None,extras=None,use_blocks=True):
    latent=reference is not None
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    wall=begin=time.perf_counter()
    if latent:
        kz,density=reference_module(reference,extras,torch)
    with torch.no_grad(),blocking(kz,torch,use_blocks):
        raw=torch.as_tensor(np.asarray(x_np,dtype=np.float64),dtype=getattr(torch,dtype),device='cuda')
        std=raw.std(dim=0,unbiased=False).clamp_min(1e-8)
        x=kz._centreduit_t(raw)
        b=torch.eye(x.shape[1],dtype=x.dtype,device=x.device)
        if latent:
            b=b*std[None,:]
        y=x@b.T
        transform=np.diag(1/std.cpu().numpy())
        generator=torch.Generator(device='cuda').manual_seed(42)
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-begin
        times=[elapsed]
        def separator():
            return ((b/std[None,:]).cpu().numpy().astype(float) if latent else
                    b.cpu().numpy().astype(float)@transform)
        states=[separator()]
        local=[b.cpu().numpy().astype(float)]
        norms=[None]
        bands=[None]
        target=max(budgets,default=0.)
        for step in range(1,max_updates+1):
            torch.cuda.synchronize()
            segment=time.perf_counter()
            if mini and batch<len(x):
                idx=torch.randperm(len(x),generator=generator,device='cuda')[:batch]
                xb=x.index_select(0,idx)
                yb=xb@b.T
            else:
                xb,yb=x,y
            h=kz._bandwidth_marginal_t(yb)
            u=kz._marginal_cdf_t(yb,h)
            H=kz._bandwidth_copula_t(u)
            grad=kz._gradient_klm_t(yb,xb,h,H,theta_pair=0. if latent else .9,
                copula_family='gaussian' if latent else 'fgm',copula_param=0. if latent else .9)
            b=b-grad/(step**.8) if latent else b-(1.0/(step**.8))*grad
            y=x@b.T
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-wall if latent else elapsed+time.perf_counter()-segment
            times.append(elapsed)
            states.append(separator())
            local.append(b.cpu().numpy().astype(float))
            norms.append(float(torch.linalg.norm(grad).item()))
            bands.append([h.cpu().tolist(),H.cpu().tolist()])
            if not np.isfinite(states[-1]).all() or not np.isfinite(norms[-1]):
                raise FloatingPointError(f'Non-finite state/gradient at update{step}')
            if step>=min_updates and elapsed>=target:
                break
        if step<min_updates or elapsed<target:
            raise RuntimeError('Update cap reached before required endpoints')
        chosen=[]
        for budget in budgets:
            eligible=[i for i,t in enumerate(times) if t<=budget]
            if not eligible:
                raise RuntimeError(f'No completed initialization within budget {budget}; retain failure')
            i=eligible[-1]
            chosen.append({'budget':float(budget),'step':i,'seconds':float(times[i]),'W':states[i].tolist()})
        peak={'peak_allocated_bytes':int(torch.cuda.max_memory_allocated()),
              'peak_reserved_bytes':int(torch.cuda.max_memory_reserved())}
        return {'chosen':chosen,'W':np.stack(states),'B':np.stack(local),
                'times':np.asarray(times),'gradient_norm':norms,'bandwidths':bands,
                'wall_seconds':time.perf_counter()-wall,'method_seconds':float(elapsed),**peak}


def metric(np,block,extras,S,X,W,A):
    if block=='latent':
        return extras[2](S,X@W.T,W,A)
    function=extras[0] if block=='matched' else extras[1]
    m=function('Keziou',(X-X.mean(0))@W.T,W,S,A)
    return {'SNR_dB':float(m['SNR(dB)']),'Amari':float(m['Amari']),
            'MSE':float(m['MSE']),'abs_r':float(m['|r|'])}


def get_data(block,seed,np,old,extras):
    if block=='matched':
        path=R1/f'outputs/datasets/D2_seed{seed}.npz'
        with np.load(path) as z:
            data={name:z[name] for name in z.files}
        return {'X':data['X_np'],'S':data['S_np'],'A':data['A_eff_np'],
                'budgets':cfg()['matched']['budgets_seconds'],'data_sha256':sha(path)}
    if block=='quantile':
        arms,a,u=old.make_pair(seed)
        x,ae=old.observations(arms['quantile'],a)
        return {'X':x,'S':arms['quantile'],'A':ae,'U':u,'budgets':[],
                'data_sha256':hashlib.sha256(x.tobytes()+arms['quantile'].tobytes()+ae.tobytes()).hexdigest()}
    d=old.prepare(seed,extras[0])
    refs,cal=old.references(seed,extras[0])
    cap=max(read(latent_result(seed,label))['seconds'] for label in ('DV_beta','DV_parametric'))
    return {'X':d['X_train'],'S':d['S_test'],'A':d['A'],'P':d['P'],
            'test_centered_raw':d['S_test']@d['A'].T-d['center'],'references':refs,
            'budgets':[cap],'calibration':cal,
            'data_sha256':hashlib.sha256(d['X_train'].tobytes()+d['A'].tobytes()+d['S_test'].tobytes()).hexdigest()}


def worker(block,seed,method):
    destination=result_path(block,seed,method)
    if destination.exists():
        raise FileExistsError(destination)
    try:
        verify()
        np,torch,kz,old,extras=runtime(block)
        before=time.perf_counter()
        d=get_data(block,seed,np,old,extras)
        prep=time.perf_counter()-before
        warmup(torch)
        warm_started=time.perf_counter()
        fit(np.random.default_rng(2261227).normal(size=(128,2)),np,torch,kz,
            mini=method=='mini',batch=64,min_updates=2,max_updates=2,
            reference=d['references'][method] if block=='latent' else None,extras=extras)
        warm_seconds=time.perf_counter()-warm_started
        minimum=120 if block=='matched' else 30 if block=='quantile' else 0
        fitted=fit(d['X'],np,torch,kz,mini=method=='mini',budgets=d['budgets'],
            min_updates=minimum,reference=d['references'][method] if block=='latent' else None,extras=extras)
        endpoints=list(fitted['chosen'])
        if block=='quantile':
            endpoints=[{'budget':None,'step':30,'seconds':float(fitted['times'][30]),'W':fitted['W'][30].tolist()}]
        if block=='matched' and method=='full':
            prior=read(PRECISION/f'outputs/results/seed{seed:02d}/float32/result.json')
            for ep in prior['endpoints']:
                difference=float(np.max(np.abs(fitted['W'][ep['iterations']]-np.asarray(ep['W']))))
                if difference>1e-5:
                    raise RuntimeError(f'Previously validated fixed-update separator differs: {difference}')
        score_start=time.perf_counter()
        for ep in endpoints:
            w=np.asarray(ep['W'])
            if block=='latent':
                w=w@d['P']
                ep['metrics']=metric(np,block,extras,d['S'],d['test_centered_raw'],w,d['A'])
            else:
                ep['metrics']=metric(np,block,extras,d['S'],d['X'],w,d['A'])
        scoring=time.perf_counter()-score_start
        attempt=OUT/'artifacts'/f'{block}_{seed}_{method}'/stamp()
        attempt.mkdir(parents=True)
        with (attempt/'trajectory.npz').open('xb') as f:
            np.savez_compressed(f,W=fitted['W'],B=fitted['B'],times=fitted['times'])
        with (attempt/'data.npz').open('xb') as f:
            np.savez_compressed(f,**{k:v for k,v in d.items() if isinstance(v,np.ndarray)})
        save(attempt/'trace.json',{'gradient_norm':fitted['gradient_norm'],'bandwidths':fitted['bandwidths']})
        verify()
        save(destination,{'status':'ok','utc':utc(),'block':block,'seed':seed,'method':method,
            'dtype':'mixed32/64' if block=='latent' else 'float32','data_sha256':d['data_sha256'],
            'reference':d['references'][method].description() if block=='latent' else {'family':'fgm','parameter':.9},
            'endpoints':endpoints,'iterations':len(fitted['times'])-1,
            'method_seconds':fitted['method_seconds'],'wall_seconds':fitted['wall_seconds'],
            'preparation_seconds':prep,'scoring_seconds':scoring,'warmup_seconds':warm_seconds,
            'peak_allocated_bytes':fitted['peak_allocated_bytes'],'peak_reserved_bytes':fitted['peak_reserved_bytes'],
            'artifact_dir':str(attempt.relative_to(ROOT)),
            'environment':{'python':sys.version,'torch':torch.__version__,'cuda':torch.version.cuda,
                           'gpu':torch.cuda.get_device_name(0),'threads':torch.get_num_threads(),'tf32':False},
            'sources_used_for_training':False})
    except Exception:
        import traceback
        text=traceback.format_exc()
        if not destination.exists():
            save(destination,{'status':'error','utc':utc(),'block':block,'seed':seed,'method':method,'traceback':text})
        raise
