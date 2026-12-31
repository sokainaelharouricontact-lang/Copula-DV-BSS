import argparse
import copy
import json
import os
from pathlib import Path
import traceback
import zipfile
import experiment as exp


def perform(directory, parent_pid):
    info=exp.environment((parent_pid,))
    import numpy as np
    import torch
    from contextlib import nullcontext
    from training import train, metrics, last_before
    from blocked_full import fully_blocked
    from numerics import reference_precision
    from forward_cdf import increasing_cdf
    helpers=exp.load_originals()
    from methodes import keziou_method as kz, copula_dv_method as dv
    from methodes._copula_utils import copula_param_from_kendall_tau
    config=exp.cfg();limits=exp.read(exp.BASE/'validation.json')
    exp.save(directory/'environment.json',info)
    checks=[];case_counter=0

    def gate(name,ok,details=None):
        row=dict(name=name,passed=bool(ok),details=details)
        checks.append(row)
        with (directory/'checks.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(exp.clean(row),allow_nan=False)+'\n')
        print(('PASS ' if ok else 'FAIL ')+name,flush=True)
        if not ok:raise AssertionError(json.dumps(exp.clean(row)))

    def close(name,a,b,atol,rtol=0):
        a,b=np.asarray(a),np.asarray(b)
        finite=np.isfinite(a).all() and np.isfinite(b).all()
        gate(name,finite and a.shape==b.shape and np.allclose(a,b,atol=atol,rtol=rtol),
             dict(max_error=float(np.max(np.abs(a-b))) if finite else None,atol=atol,rtol=rtol))

    def fit(label, observations, family, parameter, method, cfg, **kwargs):
        nonlocal case_counter
        exp.block_on_stop();case_counter+=1
        with (directory/f'{case_counter:03d}_{label}_partial.jsonl').open('x',encoding='utf-8') as stream:
            out=train(observations,family,parameter,method,cfg,helpers,trace_stream=stream,**kwargs)
        with (directory/f'{case_counter:03d}_{label}.npz').open('xb') as f:
            np.savez_compressed(f,**{k:out[k] for k in ('B','times','transform','memory')})
        gate(label+'/finite_complete',out['complete'] and out['finite'])
        return out

    raw=np.random.default_rng(limits['validation_seed']).normal(size=(65,2))
    for family in config['families']:
        parameter=copula_param_from_kendall_tau(family,.3)
        for dtype in ('float64','float32'):
            x=torch.as_tensor(raw,dtype=getattr(torch,dtype),device='cuda')
            b=torch.tensor([[1.,.13],[-.09,1.]],dtype=x.dtype,device=x.device)
            y=x@b.T;h=kz._bandwidth_marginal_t(y);values=[]
            tol=limits['primitive_tolerances'][dtype]
            for blocked in (False,True):
                with torch.no_grad(), (fully_blocked(kz,torch,16) if blocked else nullcontext()), increasing_cdf(kz), reference_precision(kz,torch):
                    u=kz._marginal_cdf_t(y,h);H=kz._bandwidth_copula_t(u)
                    df=kz._dFhat_dB_t(y,x,h)
                    g=kz._gradient_klm_t(y,x,h,H,copula_family=family,copula_param=parameter)
                    expected=torch.stack([kz._K_t((y[:,j,None]-y[None,:,j])/h[j]).mean(1) for j in range(2)],1)
                    close(f'{family}/{dtype}/{blocked}/increasing_CDF',u.cpu(),expected.cpu(),**tol)
                    values.append([v.cpu().numpy() for v in (u,df,g)])
                    if dtype=='float64' and blocked:
                        def objective(bb):
                            uu=kz._marginal_cdf_t(x@bb.T,h)
                            return (kz._copula_density_t(uu,H).clamp_min(kz.EPS).log()-kz._reference_copula_density_t(uu,family,parameter).clamp_min(kz.EPS).log()).mean()
                        numeric=torch.empty_like(b)
                        for i in range(2):
                            for j in range(2):
                                plus,minus=b.clone(),b.clone();plus[i,j]+=1e-6;minus[i,j]-=1e-6
                                numeric[i,j]=(objective(plus)-objective(minus))/2e-6
                        rel=float(torch.linalg.norm(g-numeric)/torch.linalg.norm(numeric).clamp_min(1e-12))
                        gate(f'{family}/frozen_bandwidth_derivative',rel<1e-5,dict(relative_error=rel))
                with torch.no_grad(), (fully_blocked(kz,torch,16) if blocked else nullcontext()), reference_precision(kz,torch):
                    hn=kz._bandwidth_marginal_t(-y);un=kz._marginal_cdf_t(-y,hn);Hn=kz._bandwidth_copula_t(un)
                    gn=kz._gradient_klm_t(-y,x,hn,Hn,copula_family=family,copula_param=parameter)
                close(f'{family}/{dtype}/{blocked}/sign_equivalence',g.cpu(),-gn.cpu(),**tol)
            for i,name in enumerate(('CDF','dCDF','gradient')):
                close(f'{family}/{dtype}/{name}/dense_blocks',values[0][i],values[1][i],**tol)
        short=fit('DV_native_control_'+family,raw[:48],family,parameter,'CopulaDV',config,
                  min_updates=3,target_seconds=0,hidden=16,batch=32)
        xw=helpers.whiten_observations_np(raw[:48],np.eye(2))[0]
        native=dv.run_copula_dv(xw,S_np=None,device='cuda',copula_family=family,copula_param=parameter,
            num_epochs=3,batch_size=32,hidden_dim=16,lr=.001,milestones=[300],
            torch_seed=42,copula_seed=1234,return_best=False,verbose=False)
        close(f'{family}/DV_native',short['B'][-1],native['W'],1e-5)

    import importlib.util
    generator_path=exp.ROOT/'R1/exp8/kaggle_diagnostic_20261224/exp8_kaggle_diagnostic/vendor/scenario_original.py'
    import sys
    sys.modules['benchmark_utils']=helpers
    spec=importlib.util.spec_from_file_location('local_transfer_generator',generator_path)
    generator=importlib.util.module_from_spec(spec);spec.loader.exec_module(generator)
    for family in config['families']:
        data=generator.make_multi_copula_scenario_d2(seed=limits['validation_seed'],copula_family=family)
        parameter=float(data['copula_meta']['param'])
        for method in ('Keziou_full','Keziou_mini'):
            precision_metrics={}
            for dtype in ('float64','float32'):
                traces=[]
                for blocked in (False,True):
                    traces.append(fit(f'{family}_{method}_{dtype}_{blocked}',data['X_np'],family,parameter,method,config,
                        min_updates=4,target_seconds=0,dtype=dtype,use_blocks=blocked))
                close(f'{family}/{method}/{dtype}/trajectory_dense_blocks',traces[0]['B'],traces[1]['B'],limits['trajectory_B_atol'][dtype])
                out=fit(f'{family}_{method}_{dtype}_precision30',data['X_np'],family,parameter,method,config,
                        min_updates=30,target_seconds=0,dtype=dtype)
                precision_metrics[dtype]=metrics(out,30,data,helpers,family)
            for metric,tol in limits['precision_metrics'].items():
                close(f'{family}/{method}/mixed64/{metric}',precision_metrics['float32'][metric],precision_metrics['float64'][metric],tol)

    comparisons=[]
    with zipfile.ZipFile(exp.ROOT/config['transfer']['archive']) as z:
        kaggle=[json.loads(z.read(n)) for n in z.namelist() if n.startswith('results/') and n.endswith('.json')]
        for family in config['families']:
            data_name=f'datasets/{family}_{limits["transfer_profile"]}_{limits["transfer_seed"]}.npz'
            import io
            with np.load(io.BytesIO(z.read(data_name)),allow_pickle=False) as a:data={k:a[k].copy() for k in a.files}
            parameter=copula_param_from_kendall_tau(family,.3)
            for method in ('Keziou_full','Keziou_mini'):
                for rule,setting in config['transfer']['rules'].items():
                    cfg=copy.deepcopy(config);cfg['methods_detail'][method].update(lr=setting['lr'],schedule_power=setting['power'])
                    out=fit(f'transfer_{family}_{method}_{rule}',data['X_np'],family,parameter,method,cfg,
                            min_updates=30,target_seconds=config['primary_budget_seconds'])
                    previous=next(r for r in kaggle if (r['family'],r['profile'],r['seed'],r['method'],r['configuration'])==
                        (family,limits['transfer_profile'],limits['transfer_seed'],method,rule))
                    m30=metrics(out,30,data,helpers,family)
                    index=last_before(out['times'],config['primary_budget_seconds'])
                    gate(f'{family}/{method}/{rule}/time_available',index is not None)
                    timed=metrics(out,index,data,helpers,family)
                    record=dict(family=family,method=method,rule=rule,fixed30_local=m30,fixed30_kaggle=previous['fixed30_metrics'],
                        local_budget=timed,kaggle_budget=previous['budget_metrics'],local_iteration=index,
                        kaggle_iteration=previous['selected_update'],fit_seconds=out['method_seconds'],wall_seconds=out['wall_seconds'])
                    comparisons.append(record)
                    exp.save(directory/f'transfer_{family}_{method}_{rule}.json',record)
                    if method == 'Keziou_mini':
                        vendor_path=exp.ROOT/'R1/exp8/kaggle_diagnostic_20261224/exp8_kaggle_diagnostic/vendor/training_original.py'
                        vendor_spec=importlib.util.spec_from_file_location('archived_transfer_loop',vendor_path)
                        vendor=importlib.util.module_from_spec(vendor_spec);vendor_spec.loader.exec_module(vendor)
                        with fully_blocked(kz,torch,config['numerics']['query_block_rows']), increasing_cdf(kz), reference_precision(kz,torch):
                            native=vendor._train(data['X_np'],family,parameter,method,cfg,helpers,min_updates=30,target_seconds=0)
                        close(f'{family}/{method}/{rule}/local_archived_loop_B',out['B'][:31],native['B'],limits['trajectory_B_atol']['float32'])
                        native_metrics=metrics(native,30,data,helpers,family)
                        for metric,tol in limits['precision_metrics'].items():
                            close(f'{family}/{method}/{rule}/local_archived_loop/{metric}',m30[metric],native_metrics[metric],tol)
                        exp.save(directory/f'cross_environment_{family}_{method}_{rule}.json',dict(
                            scope='Descriptive cross-environment difference, not a numerical equivalence test',
                            local=m30,kaggle=previous['fixed30_metrics']))
                    else:
                        for metric,tol in limits['precision_metrics'].items():
                            close(f'{family}/{method}/{rule}/Kaggle_fixed30/{metric}',m30[metric],previous['fixed30_metrics'][metric],tol)
    for method in ('Keziou_full','Keziou_mini'):
        group=[r for r in comparisons if r['method']==method]
        means={place:{rule:float(np.mean([r[place]['Amari'] for r in group if r['rule']==rule])) for rule in config['transfer']['rules']}
               for place in ('local_budget','kaggle_budget')}
        chosen=config['transfer']['selected_rules'][method]
        regrets={place:values[chosen]-min(values.values()) for place,values in means.items()}
        increment=regrets['local_budget']-regrets['kaggle_budget']
        gate(method+'/time_transfer_screen',increment<=limits['max_increase_development_regret_Amari'],
             dict(means=means,chosen=chosen,regrets=regrets,increase=increment,
                  tolerance=limits['max_increase_development_regret_Amari'],scope='Three development cases only; no guarantee of globally optimal settings.'))
    exp.verify_inputs()
    exp.save(directory/'numerical_result.json',dict(utc=exp.utc(),all_checks_passed=True,environment=info,
        checks=checks,transfer_fits=len(comparisons),settings=config['transfer']['selected_rules'],
        scope='Limited local transfer and numerical checks, not a repetition of 192 Kaggle fits. Fixed settings; no local automatic tuning.'))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--parent-pid',type=int,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--environment-only',action='store_true')
    args=parser.parse_args()
    if args.parent_pid!=os.getppid():parser.error('Use experiment.py validate or run')
    try:
        exp.block_on_stop();exp.verify_inputs()
        if args.environment_only:
            current=exp.environment((args.parent_pid,));exp.verify()
            if exp.environment_signature(current)!=exp.environment_signature(exp.read(exp.LOCK)['environment']):
                raise RuntimeError('Environment changed since local validation')
            exp.save(args.output/'environment.json',current)
        else:perform(args.output,args.parent_pid)
    except Exception:
        exp.save(args.output/'numerical_failure.json',dict(utc=exp.utc(),traceback=traceback.format_exc()))
        exp.FAILED.touch(exist_ok=True);exp.STOP.touch(exist_ok=True)
        raise
