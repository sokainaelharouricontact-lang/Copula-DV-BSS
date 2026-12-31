from contextlib import nullcontext
import time
import json
import numpy as np
from common_audio import cfg, originals, REMAIN
from blocked_full import fully_blocked
from numerics import reference_precision

def last_before(times,budget):
    idx=np.flatnonzero(np.asarray(times)<=budget)
    return int(idx[-1]) if len(idx) else None

def fit_iterative(observations,rho,method,seed,budget,min_updates=None,dtype=None,blocks=True,trace=None):
    import torch
    from data_audio import fit_gaussian
    helpers,dv,kz=originals(); c=cfg(); is_dv=method.startswith('DV_')
    ds=c['dv']; ks=c['keziou']; dev=torch.device('cuda')
    minimum=(ds['fixed_updates'] if is_dv else 1) if min_updates is None else min_updates
    dt=getattr(torch,dtype or ks['dtype'])
    def sync(): torch.cuda.synchronize()
    sync(); torch.cuda.reset_peak_memory_stats(); wall=segment=time.perf_counter()
    n,d=observations.shape; mean=observations.mean(0)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    if is_dv:
        white,_,transform,_=helpers.whiten_observations_np(observations,np.eye(d))
        x=torch.as_tensor(white,dtype=torch.float32,device=dev)
        B=torch.nn.Parameter(torch.eye(d,device=dev)); critic=dv.DVTestFunction(d,ds['hidden']).to(dev)
        optT=torch.optim.Adam(critic.parameters(),lr=ds['lr']); optB=torch.optim.Adam([B],lr=ds['lr'])
        schT=torch.optim.lr_scheduler.MultiStepLR(optT,milestones=ds['milestones'],gamma=ds['gamma'])
        schB=torch.optim.lr_scheduler.MultiStepLR(optB,milestones=ds['milestones'],gamma=ds['gamma'])
        rng=np.random.default_rng(1234+seed)
    else:
        raw=torch.as_tensor(observations,dtype=dt,device=dev)
        scale=raw.std(0,unbiased=False).clamp_min(1e-8)
        x=kz._centreduit_t(raw); transform=np.diag(1/scale.cpu().numpy())
        B=torch.eye(d,dtype=dt,device=dev)
        rng=torch.Generator(device=dev); rng.manual_seed(seed)
    sync(); elapsed=time.perf_counter()-segment
    times=[]; states=[]; parameters=[]; objectives=[]; norms=[]; memory=[]
    def record(value=np.nan,grad=np.nan):
        w=B.detach().cpu().numpy().astype(np.float64)@transform
        if not np.isfinite(w).all(): raise FloatingPointError('Nonfinite separator')
        times.append(elapsed); states.append(w); parameters.append(rho)
        objectives.append(value); norms.append(grad)
        memory.append([torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved()])
        if trace is not None:
            trace.write(json.dumps({'iteration':len(times)-1,'fit_seconds':elapsed,'rho':rho,'W':w.tolist()})+'\n')
            trace.flush()
    def objective(y):
        neg=dv.build_negative_sample_copula(y,d,'gaussian',rho,rng)
        tp=torch.clamp(critic(y),-ds['clip'],ds['clip'])
        tq=torch.clamp(critic(neg),-ds['clip'],ds['clip'])
        return tp.mean()-torch.log(dv.clamp_exp_torch(tq).mean()+dv.EPS)
    record()
    context=fully_blocked(kz,torch,ks['block_rows']) if (not is_dv and blocks) else nullcontext()
    precision=reference_precision(kz,torch) if not is_dv else nullcontext()
    with context,precision:
        for step in range(1,c['timing']['max_updates']+1):
            segment=time.perf_counter()
            if method=='DV_joint':
                rho=fit_gaussian([(x@B.T).detach().cpu().numpy()])
            if is_dv:
                y=(dv.sample_batch_torch(x,ds['batch'])@B.T).detach()
                value=objective(y); optT.zero_grad(set_to_none=True); (-value).backward()
                torch.nn.utils.clip_grad_norm_(critic.parameters(),ds['gradient_clip']); optT.step()
                for p in critic.parameters(): p.requires_grad_(False)
                y=dv.sample_batch_torch(x,ds['batch'])@B.T
                value=objective(y); optB.zero_grad(set_to_none=True); value.backward()
                grad=float(torch.linalg.norm(B.grad).item())
                torch.nn.utils.clip_grad_norm_([B],ds['gradient_clip']); optB.step()
                with torch.no_grad(): B.div_(torch.linalg.norm(B,dim=1,keepdim=True).clamp_min(1e-6))
                for p in critic.parameters(): p.requires_grad_(True)
                schT.step(); schB.step(); value=float(value.item())
            else:
                with torch.no_grad():
                    xb=x
                    if method=='Keziou_mini' and n>ks['mini_batch']:
                        ids=torch.randperm(n,generator=rng,device=dev)[:ks['mini_batch']]
                        xb=x.index_select(0,ids)
                    yb=xb@B.T; h=kz._bandwidth_marginal_t(yb)
                    u=kz._marginal_cdf_t(yb,h); H=kz._bandwidth_copula_t(u)
                    g=kz._gradient_klm_t(yb,xb,h,H,theta_pair=rho,copula_family='gaussian',copula_param=rho)
                    if not torch.isfinite(g).all(): raise FloatingPointError('Nonfinite Keziou gradient')
                    B=B-ks['lr']/step**ks['schedule_power']*g
                    grad=float(torch.linalg.norm(g).item()); value=np.nan
            sync(); elapsed+=time.perf_counter()-segment
            record(value,grad)
            if step>=minimum and elapsed>=budget: break
        else: raise RuntimeError('Maximum updates reached before requested endpoints')
    sync()
    return {'times':np.asarray(times),'W':np.stack(states),'rho':np.asarray(parameters),
            'objective':np.asarray(objectives),'gradient_norm':np.asarray(norms),
            'memory':np.asarray(memory),'mean':mean,'fit_seconds':elapsed,
            'wall_seconds':time.perf_counter()-wall,'iterations':step,
            'dtype':'float32' if is_dv else str(dt),'device':'cuda'}

def fit_classical(observations,method,seed,folder):
    import subprocess
    import os
    from scipy.io import savemat,loadmat
    helpers,_,_=originals()
    start=time.perf_counter()
    if method=='FastICA':
        from methodes.fastica_method import run_fastica
        result=run_fastica(observations,random_state=seed,max_iter=3000,tol=1e-4,whiten='unit-variance')
        w=result['W']
    elif method=='JADE':
        from methodes.jade_method import run_jade
        w=run_jade(observations)['W']
    elif method=='AMUSE':
        x,_,transform,_=helpers.whiten_observations_np(observations,np.eye(2))
        cov=x[1:].T@x[:-1]/(len(x)-1); _,v=np.linalg.eigh((cov+cov.T)/2)
        w=v[:,::-1].T@transform
    elif method=='SOBI':
        folder.mkdir(parents=True,exist_ok=True)
        executable=REMAIN/'third_party/octave/octave-11.3.0-w64/mingw64/bin/octave-cli.exe'
        quote=lambda p:str(p.resolve()).replace('\\','/').replace("'","''")
        inp=folder/'input.mat'; output=folder/'output.mat'; script=folder/'run.m'
        savemat(inp,{'x':observations.T})
        script.write_text("addpath('"+quote(REMAIN/'third_party')+"');\nload('"+quote(inp)+"');\ntic;\n[H,Y]=sobi(x,2,100);\nW=pinv(H);\nelapsed=toc;\nsave('-mat7-binary','"+quote(output)+"','W','elapsed');\n",encoding='utf-8')
        env=os.environ.copy(); env['PATH']=str(executable.parent)+os.pathsep+env['PATH']
        with (folder/'octave.log').open('x',encoding='utf-8') as log:
            subprocess.run([str(executable),'--no-history','--no-init-file','--no-site-file','--quiet',str(script)],
                           stdout=log,stderr=subprocess.STDOUT,env=env,check=True,timeout=600,cwd=REMAIN)
        z=loadmat(output); w=np.real_if_close(z['W'])
        if np.iscomplexobj(w): raise ValueError('Materially complex SOBI estimate')
        return {'W':w,'fit_seconds':float(z['elapsed'][0,0]),'wall_seconds':time.perf_counter()-start,'device':'cpu'}
    else: raise ValueError(method)
    elapsed=time.perf_counter()-start
    return {'W':np.asarray(w),'fit_seconds':elapsed,'wall_seconds':elapsed,'device':'cpu'}
