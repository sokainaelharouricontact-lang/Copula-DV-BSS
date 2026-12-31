import time,traceback
from exp2_successor_support import *

def worker(block,seed,method):
    destination=result_path(block,seed,method)
    if destination.exists():raise FileExistsError(destination)
    try:
        verify()
        import numerics as num
        np,torch,kz,old,extras=num.runtime(block)
        t=time.perf_counter();d=num.get_data(block,seed,np,old,extras);prep=time.perf_counter()-t
        num.warmup(torch)
        t=time.perf_counter()
        num.fit(np.random.default_rng(2261227).normal(size=(128,2)),np,torch,kz,
            mini=method=='mini',batch=64,min_updates=2,max_updates=2,
            reference=d['references']['parametric'] if block=='latent' else None,extras=extras)
        warm=time.perf_counter()-t
        minimum=120 if block=='matched' else 30 if block=='quantile' else 0
        r=num.fit(d['X'],np,torch,kz,mini=method=='mini',budgets=d['budgets'],min_updates=minimum,
            reference=d['references']['parametric'] if block=='latent' else None,extras=extras)
        endpoints=list(r['chosen'])
        if block=='quantile':
            endpoints=[{'budget':None,'step':30,'seconds':float(r['times'][30]),'W':r['W'][30].tolist()}]
        if block=='matched' and method=='full':
            archive=read(original.PRECISION/f'outputs/results/seed{seed:02d}/float32/result.json')
            for ep in archive['endpoints']:
                error=float(np.max(np.abs(r['W'][ep['iterations']]-np.asarray(ep['W']))))
                if error>1e-5:raise RuntimeError(f'Fixed-update separator differs from validated archive: {error}')
        t=time.perf_counter()
        for ep in endpoints:
            w=np.asarray(ep['W'])
            if block=='latent':
                ep['metrics']=num.metric(np,block,extras,d['S'],d['test_centered_raw'],w@d['P'],d['A'])
            else:ep['metrics']=num.metric(np,block,extras,d['S'],d['X'],w,d['A'])
        scoring=time.perf_counter()-t
        artifact=OUT/'artifacts'/f'{block}_{seed}_{method}'/stamp();artifact.mkdir(parents=True)
        with (artifact/'trajectory.npz').open('xb') as f:np.savez_compressed(f,W=r['W'],B=r['B'],times=r['times'])
        with (artifact/'data.npz').open('xb') as f:np.savez_compressed(f,**{k:v for k,v in d.items() if isinstance(v,np.ndarray)})
        save(artifact/'trace.json',{'gradient_norm':r['gradient_norm'],'bandwidths':r['bandwidths']})
        verify()
        save(destination,{'status':'ok','utc':utc(),'block':block,'seed':seed,'method':method,
            'dtype':'mixed32/64' if block=='latent' else 'float32','data_sha256':d['data_sha256'],
            'reference':d['references']['parametric'].description() if block=='latent' else {'family':'fgm','parameter':.9},
            'endpoints':endpoints,'iterations':len(r['times'])-1,'method_seconds':r['method_seconds'],
            'wall_seconds':r['wall_seconds'],'preparation_seconds':prep,'scoring_seconds':scoring,'warmup_seconds':warm,
            'peak_allocated_bytes':r['peak_allocated_bytes'],'peak_reserved_bytes':r['peak_reserved_bytes'],
            'artifact_dir':str(artifact.relative_to(ROOT)),
            'environment':{'python':sys.version,'torch':torch.__version__,'cuda':torch.version.cuda,
                'gpu':torch.cuda.get_device_name(0),'threads':torch.get_num_threads(),'tf32':False},
            'sources_used_for_training':False,'numerics_source':str((OLD/'numerics.py').relative_to(ROOT))})
    except Exception:
        if not destination.exists():save(destination,{'status':'error','utc':utc(),'block':block,'seed':seed,'method':method,'traceback':traceback.format_exc()})
        raise
