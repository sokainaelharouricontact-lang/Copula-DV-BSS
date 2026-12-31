import os
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback
import zipfile

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / 'vendor'))


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, data):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)


def verify():
    manifest = read(BASE / 'manifest.json')
    for name, digest in manifest['files'].items():
        if not (BASE/name).exists() or sha(BASE/name) != digest:
            raise RuntimeError('Package changed: ' + name)
    return sha(BASE / 'manifest.json')


def environment():
    import numpy as np
    import scipy
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('Enable a GPU in Kaggle notebook settings. No CPU fallback.')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    return dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                numpy=np.__version__, scipy=scipy.__version__, gpu=torch.cuda.get_device_name(0),
                gpu_memory=int(torch.cuda.get_device_properties(0).total_memory), threads=1,
                tf32=False, device='cuda:0')


def scenario(family, profile, seed, n=4000):
    from scenario_original import make_multi_copula_scenario_d2
    return make_multi_copula_scenario_d2(n_samples=n, source_profile=profile, seed=seed,
                                      cond_max=15., copula_family=family, copula_kendall_tau=.3)


def check(output, name, ok, details):
    row = dict(name=name, passed=bool(ok), details=details)
    with (output/'checks.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(row, allow_nan=False) + '\n')
    print(('PASS ' if ok else 'FAIL ') + name, flush=True)
    if not ok:
        raise AssertionError(json.dumps(row))


def close(output, name, a, b, atol, rtol=0.):
    import numpy as np
    a, b = np.asarray(a), np.asarray(b)
    finite = np.isfinite(a).all() and np.isfinite(b).all()
    error = float(np.max(np.abs(a-b))) if finite else None
    check(output, name, finite and np.allclose(a,b,atol=atol,rtol=rtol),
          dict(max_abs_error=error,atol=atol,rtol=rtol))


def persist_trace(path, out):
    import numpy as np
    with path.open('xb') as f:
        np.savez_compressed(f, **{k:out[k] for k in ('B','times','transform','bandwidths','memory')})


def validate(output, cfg, fingerprint):
    import numpy as np
    import torch
    from adapter import kz, kernels, fit, metrics, helpers
    from methodes._copula_utils import copula_param_from_kendall_tau
    if (output/'validation.json').exists():
        if read(output/'validation.json')['fingerprint'] != fingerprint:
            raise RuntimeError('Validation belongs to another environment/package.')
        print('Successful validation reused in the same environment.', flush=True)
        return
    original = tuple(getattr(kz,k) for k in ('_marginal_cdf_t','_dFhat_dB_t','_copula_density_t','_grad_copula_t'))
    rng = np.random.default_rng(cfg['validation_seed'])
    raw = rng.normal(size=(65,2))
    for device in ('cpu','cuda'):
        for family in cfg['families']:
            par = copula_param_from_kendall_tau(family,.3)
            for precision in ('float64','float32'):
                x = torch.as_tensor(raw,dtype=getattr(torch,precision),device=device)
                b = torch.tensor([[1.,.13],[-.09,1.]],dtype=x.dtype,device=device)
                y = x@b.T; h=kz._bandwidth_marginal_t(y)
                vals=[]
                for blocked in (False,True):
                    with torch.no_grad(), kernels('forward',blocked,16):
                        u=kz._marginal_cdf_t(y,h); df=kz._dFhat_dB_t(y,x,h); H=kz._bandwidth_copula_t(u)
                        expected=torch.stack([kz._K_t((y[:,j,None]-y[None,:,j])/h[j]).mean(1) for j in range(2)],1)
                        atol,rtol=cfg['primitive_tolerances'][precision]
                        close(output,f'{device}/{family}/{precision}/{blocked}/increasing_CDF',u.cpu(),expected.cpu(),atol,rtol)
                        g=kz._gradient_klm_t(y,x,h,H,copula_family=family,copula_param=par)
                        vals.append([z.cpu().numpy() for z in (u,df,g)])
                        if precision=='float64' and blocked:
                            def objective(bb):
                                uu=kz._marginal_cdf_t(x@bb.T,h)
                                return (kz._copula_density_t(uu,H).clamp_min(kz.EPS).log()-kz._reference_copula_density_t(uu,family,par).clamp_min(kz.EPS).log()).mean()
                            numeric=torch.empty_like(b)
                            for i in range(2):
                                for j in range(2):
                                    plus,minus=b.clone(),b.clone(); plus[i,j]+=1e-6;minus[i,j]-=1e-6
                                    numeric[i,j]=(objective(plus)-objective(minus))/2e-6
                            rel=float(torch.linalg.norm(g-numeric)/torch.linalg.norm(numeric).clamp_min(1e-12))
                            check(output,f'{device}/{family}/frozen_bandwidth_gradient',rel<cfg['gradient_relative_tolerance'],dict(relative_error=rel))
                    with torch.no_grad(), kernels('survival',blocked,16):
                        yn=-y;hn=kz._bandwidth_marginal_t(yn);un=kz._marginal_cdf_t(yn,hn);Hn=kz._bandwidth_copula_t(un)
                        gn=kz._gradient_klm_t(yn,x,hn,Hn,copula_family=family,copula_param=par)
                    close(output,f'{device}/{family}/{precision}/{blocked}/sign_equivalence',g.cpu(),-gn.cpu(),atol,rtol)
                for k,name in enumerate(('cdf','cdf_derivative','gradient')):
                    close(output,f'{device}/{family}/{precision}/{name}/dense_blocked',vals[0][k],vals[1][k],atol,rtol)
    check(output,'original_functions_restored',original==tuple(getattr(kz,k) for k in ('_marginal_cdf_t','_dFhat_dB_t','_copula_density_t','_grad_copula_t')),dict())
    control=cfg['rules']['constant_003']
    for family in cfg['families']:
        for profile in cfg['profiles']:
            data=scenario(family,profile,cfg['validation_seed'])
            par=float(data['copula_meta']['param'])
            for method in cfg['methods']:
                endpoints={}
                for precision in ('float64','float32'):
                    traces=[]
                    for blocked in (False,True):
                        out=fit(data['X_np'],family,par,method,control,cfg,dtype=precision,blocked=blocked,
                                updates=cfg['trajectory_updates'])
                        traces.append(out)
                    tag=f'{family}_{profile}_{method}_{precision}'
                    for i,out in enumerate(traces):
                        persist_trace(output/f'validation_{tag}_{i}.npz',out)
                    close(output,tag+'/trajectory_dense_blocked',traces[0]['B'],traces[1]['B'],cfg['trajectory_B_atol'][precision])
                    ma=metrics(traces[0],-1,data,helpers,family); mb=metrics(traces[1],-1,data,helpers,family)
                    for metric,tol in cfg['metric_tolerances'].items():
                        close(output,tag+'/'+metric,ma[metric],mb[metric],tol)
                    out=fit(data['X_np'],family,par,method,control,cfg,dtype=precision,updates=30)
                    persist_trace(output/f'precision_{tag}.npz',out)
                    endpoints[precision]=metrics(out,-1,data,helpers,family)
                save(output/f'precision_{family}_{profile}_{method}.json',endpoints)
                for metric,tol in cfg['metric_tolerances'].items():
                    close(output,f'{family}/{profile}/{method}/precision/{metric}',endpoints['float32'][metric],endpoints['float64'][metric],tol)
                torch.cuda.empty_cache()
    save(output/'validation.json',dict(fingerprint=fingerprint,passed=True,
        scope='CPU/CUDA algebra, increasing CDF and derivative, sign equivalence, N4000 dense/blocked four-update trajectories, mixed/64 30-update endpoints. Not a convergence proof.'))


def tasks(cfg):
    choices=[('historical_survival','survival','historical')]+[(r,'forward',r) for r in cfg['rules']]
    for fi,family in enumerate(cfg['families']):
        for pi,profile in enumerate(cfg['profiles']):
            for si,seed in enumerate(cfg['development_seeds']):
                combos=[(m,*c) for m in cfg['methods'] for c in choices]
                offset=(fi+pi+si)%len(combos)
                for m,label,orientation,rule in combos[offset:]+combos[:offset]:
                    yield family,profile,seed,m,label,orientation,rule


def key_for(task):
    return '_'.join(str(v) for v in task[:5])


def develop(output,cfg,fingerprint):
    import numpy as np
    import torch
    from adapter import fit,metrics,helpers
    if not (output/'validation.json').exists() or read(output/'validation.json')['fingerprint']!=fingerprint:
        raise RuntimeError('Successful validation in this environment is required first.')
    for family in cfg['families']:
        z=scenario(family,cfg['profiles'][0],cfg['warmup_seed'])
        for method in cfg['methods']:
            fit(z['X_np'],family,float(z['copula_meta']['param']),method,cfg['rules']['constant_003'],cfg,updates=2)
    planned=list(tasks(cfg));results=output/'results';results.mkdir(exist_ok=True)
    for index,task in enumerate(planned):
        dest=results/(key_for(task)+'.json')
        if dest.exists():
            if read(dest)['fingerprint']!=fingerprint: raise RuntimeError('Incompatible existing result')
            continue
        if (output/'STOP_AFTER_RUN').exists():
            print('Clean stop requested. Existing results retained.',flush=True);return
        family,profile,seed,method,label,orientation,rule=task
        data=scenario(family,profile,seed);par=float(data['copula_meta']['param'])
        dataset=output/'datasets'/f'{family}_{profile}_{seed}.npz';dataset.parent.mkdir(exist_ok=True)
        if not dataset.exists():
            with dataset.open('xb') as f:np.savez_compressed(f,**{k:data[k] for k in ('S_np','X_np','A_true_np','A_eff_np')})
        else:
            with np.load(dataset) as stored:
                for name in stored.files:
                    if not np.array_equal(stored[name],data[name]):raise RuntimeError('Dataset mismatch on resume')
        out=fit(data['X_np'],family,par,method,cfg['rules'][rule],cfg,orientation=orientation,
                updates=30,seconds=cfg['budget_seconds'])
        persist_trace(results/(key_for(task)+'.npz'),out)
        eligible=np.flatnonzero(out['times']<=cfg['budget_seconds'])
        if len(eligible)==0:raise RuntimeError('No state available within budget; inspect, no substitution')
        selected=int(eligible[-1])
        row=dict(fingerprint=fingerprint,family=family,profile=profile,seed=seed,method=method,
                 configuration=label,orientation=orientation,rule=rule,dataset_sha256=sha(dataset),
                 reference_parameter=par,updates=int(out['iterations']),selected_update=selected,
                 selected_seconds=float(out['times'][selected]),fit_seconds=float(out['method_seconds']),
                 wall_seconds=float(out['wall_seconds']),peak_allocated_bytes=int(out['memory'][:,0].max()),
                 budget_metrics=metrics(out,selected,data,helpers,family),
                 fixed30_metrics=metrics(out,30,data,helpers,family))
        save(dest,row)
        print(f'{index+1}/{len(planned)} {key_for(task)} SNR={row["budget_metrics"]["SNR_dB"]:.2f}',flush=True)
    analyze(output,cfg,fingerprint)


def analyze(output,cfg,fingerprint):
    import numpy as np
    paths=[output/'results'/(key_for(t)+'.json') for t in tasks(cfg)]
    if not all(p.exists() for p in paths):raise RuntimeError('Incomplete diagnostics: no parameter selection')
    rows=[read(p) for p in paths]
    if any(r['fingerprint']!=fingerprint for r in rows):raise RuntimeError('Mixed environments')
    if (output/'selection.json').exists():return
    flat=[]
    for r in rows:
        common={k:r[k] for k in ('family','profile','seed','method','configuration','orientation','rule','updates','selected_update','selected_seconds','fit_seconds','wall_seconds','peak_allocated_bytes')}
        for endpoint in ('budget_metrics','fixed30_metrics'):
            flat.append(dict(common,endpoint=endpoint,**{k:v for k,v in r[endpoint].items() if not isinstance(v,list)}))
    with (output/'individual_results.csv').open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    summaries=[];selection={};contrasts=[]
    for method in cfg['methods']:
        values={}
        for label in ['historical_survival']+list(cfg['rules']):
            group=[r for r in rows if r['method']==method and r['configuration']==label]
            assert len(group)==24
            record=dict(method=method,configuration=label,n=24)
            for metric in ('SNR_dB','Amari','MSE_legacy','abs_r','SIR_linear_dB'):
                a=[r['budget_metrics'][metric] for r in group]
                record[metric+'_mean']=float(np.mean(a));record[metric+'_std']=float(np.std(a,ddof=1))
            record['wall_seconds_mean']=float(np.mean([r['wall_seconds'] for r in group]))
            summaries.append(record);values[label]=record['Amari_mean']
        minimum=min(values[r] for r in cfg['rules'])
        selected=next(r for r in cfg['rules'] if values[r]<=minimum+cfg['tie_tolerance'])
        selection[method]=dict(rule=selected,settings=cfg['rules'][selected],mean_development_Amari=values[selected])
        for r in [r for r in rows if r['method']==method and r['configuration']!='historical_survival']:
            base=next(b for b in rows if b['method']==method and b['configuration']=='historical_survival' and
                      (b['family'],b['profile'],b['seed'])==(r['family'],r['profile'],r['seed']))
            for endpoint in ('budget_metrics','fixed30_metrics'):
                contrasts.append(dict(method=method,family=r['family'],profile=r['profile'],seed=r['seed'],
                    configuration=r['configuration'],endpoint=endpoint,
                    delta_SNR=r[endpoint]['SNR_dB']-base[endpoint]['SNR_dB'],
                    delta_Amari=r[endpoint]['Amari']-base[endpoint]['Amari']))
    for name,items in [('summary.csv',summaries),('paired_differences.csv',contrasts)]:
        with (output/name).open('x',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(items[0]));w.writeheader();w.writerows(items)
    save(output/'selection.json',dict(fingerprint=fingerprint,selection=selection,
        interpretation='Supervised hyperparameter development on two separate seeds (24 cases), not a confirmatory significance test. Provisional on Kaggle hardware; time-budget rankings may change on RTX2060. No final campaign automatically launched.'))
    (output/'REPORT.txt').write_text('Diagnostics complete: 192 development fits, 144 forward + 48 survival controls.\n'
        'Use paired_differences.csv to separate orientation at the historical rule from changes of step.\n'
        'Read selection.json before deciding the scope of a final paired rerun. Small changes do not prove equivalence.\n'
        'No article, original results or final comparison have been replaced. Kaggle times cannot replace RTX2060 times.\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=['plan','validate','develop','run','analyze'])
    parser.add_argument('--output',type=Path,default=Path('/kaggle/working/exp8_diagnostic_results'))
    args=parser.parse_args();cfg=read(BASE/'protocol.json');package=verify()
    if args.command=='plan':
        print(json.dumps(dict(development_fits=len(list(tasks(cfg))),protocol=cfg),indent=2));return
    if not Path('/kaggle/working').is_dir() or platform.system()!='Linux':
        raise RuntimeError('This package is prepared for Kaggle only. No local training is authorized by this launcher.')
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    os.environ['EXP8_TRACE_DIR']=str(out/'partial_traces')
    if (out/'FAILED.json').exists():raise RuntimeError('Prior failure retained. Stop and inspect FAILED.json; no automatic retry.')
    lock=out/'RUNNING.lock'
    with lock.open('x') as f:f.write(str(os.getpid()))
    session=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f')
    try:
        env=environment();fingerprint=hashlib.sha256(json.dumps(dict(package=package,environment=env),sort_keys=True).encode()).hexdigest()
        if (out/'identity.json').exists():
            if read(out/'identity.json')['fingerprint']!=fingerprint:raise RuntimeError('Environment changed; use a separate output directory, never pool timings silently.')
        else:save(out/'identity.json',dict(fingerprint=fingerprint,package_sha256=package,environment=env))
        save(out/f'environment_{session}.json',dict(environment=env,nvidia_smi=subprocess.run(['nvidia-smi'],capture_output=True,text=True).stdout))
        if args.command in ('validate','run'):validate(out,cfg,fingerprint)
        if args.command in ('develop','run'):develop(out,cfg,fingerprint)
        if args.command=='analyze':analyze(out,cfg,fingerprint)
    except BaseException:
        save(out/'FAILED.json',dict(utc=session,traceback=traceback.format_exc(),action='Stop. Preserve all results; no automatic fallback or retry.'))
        raise
    finally:
        lock.unlink()
        archive=out.parent/(out.name+'.zip')
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            for path in out.rglob('*'):
                if path.is_file():z.write(path,path.relative_to(out))
        print('Results archive:',archive,flush=True)


if __name__=='__main__':
    main()
