import itertools
import time
import numpy as np
import pandas as pd
from scipy import stats
from common_audio import *
from endpoint_plan import required_mix_count

def holm(values):
    p=np.asarray(values,dtype=float); order=np.argsort(p,kind='stable')
    out=np.ones(len(p)); out[order]=np.minimum(1.,np.maximum.accumulate((len(p)-np.arange(len(p)))*p[order]))
    return out

def paired_summary(d):
    d=np.asarray(d,dtype=float); n=len(d); mean=float(d.mean()); sd=float(d.std(ddof=1))
    if sd==0:
        p=1. if mean==0 else 0.; low=high=mean
    else:
        p=float(stats.ttest_1samp(d,0.).pvalue); radius=float(stats.t.ppf(.975,n-1)*sd/np.sqrt(n))
        low,high=mean-radius,mean+radius
    signs=np.asarray(list(itertools.product((-1.,1.),repeat=n)))
    exact=float(np.mean(np.abs(signs@d/n)>=abs(mean)-1e-12))
    return {'mean_difference':mean,'sd_difference':sd,'ci95_low':low,'ci95_high':high,'p_raw':p,'p_signflip_raw':exact}

def pilot_estimate():
    files=sorted((OUT/'pilot').glob('*/result.json'))
    if len(files)!=20: raise RuntimeError('Pilot incomplete')
    results=[]
    for f in files:
        r=read(f)
        cost=f.parent/'process_cost.json'
        r['process_seconds']=read(cost)['process_seconds'] if cost.exists() else r['total_seconds']
        results.append(r)
    total=0.; parts=[]
    horizon=max(read(OUT/'budgets_frozen.json')['budgets_seconds'])
    for condition,multiplier,fixed_count in [('speech_shared_gain',100,20),('natural_music',50,10)]:
        chosen=[r for r in results if r['job']['condition']==condition]
        ordinary=extension=0.
        for r in chosen:
            extra=0.
            if r['job']['method'].startswith('Keziou'):
                with np.load(OUT/'pilot'/job_id(r['job'])/'trajectory.npz') as tr:
                    times=tr['times']; reached=np.flatnonzero(times[1:]>=horizon)
                    if not len(reached): raise RuntimeError('Pilot did not cover the short horizon')
                    short_index=int(reached[0]+1)
                    extra=max(0.,float(times[-1]-times[short_index]))
            ordinary+=max(0.,r['process_seconds']-extra); extension+=extra
        estimate_seconds=multiplier*ordinary+fixed_count*extension
        total+=estimate_seconds
        parts.append({'pilot_condition':condition,'confirmation_cases':multiplier,
                      'extended_cases':fixed_count,'ordinary_seconds_all_methods':ordinary,
                      'extra_fitting_seconds_fixed_case':extension,'estimated_seconds':estimate_seconds})
    budgets=read(OUT/'budgets_frozen.json')
    estimate={'T_seconds':budgets['T_seconds'],'expected_fits':1500,
              'extrapolated_worker_hours':total/3600,'planning_hours_with_overhead':[total/3600*1.1,total/3600*1.5],
              'parts':parts,'scope':'Two calibration-only cases; estimate not a guarantee. Includes warm-up/scoring within worker; process setup and analysis provision added.',
              'confirmation_started':False,'fixed_update_cases':30,'fixed_Keziou_updates':30,'nominal_iterative_fitting_lower_hours':1800*budgets['T_seconds']/3600}
    save(OUT/'pilot_estimate.json',estimate)

def analyze():
    from campaign import verify_result
    from data_audio import load_sources,dependence,reference_quality
    verify_inputs(); folder=OUT/'analysis'/stamp(); folder.mkdir(parents=True)
    expected=list(tasks()); records=[]; costs=[]; errors=[]
    for job in expected:
        path=OUT/'results'/job_id(job)
        if not (path/'result.json').exists():
            errors.append({**job,'reason':'missing_or_incomplete','path':str(path)}); continue
        record=verify_result(path)
        process_cost=path/'process_cost.json'
        costs.append({**job,'process_seconds':read(process_cost)['process_seconds'] if process_cost.exists() else None,
                      **{k:record.get(k) for k in ('fit_seconds','fitting_wall_seconds','scoring_seconds','total_seconds','device','dtype','peak_allocated_bytes','peak_reserved_bytes')}})
        for row in read(path/'evaluation.json'): records.append({**job,**row})
    pd.DataFrame(errors,columns=['condition','pair','seed','method','group','reason','path']).to_csv(folder/'errors.csv',index=False)
    if not records:
        save(folder/'audit.json',{'complete':False,'missing':len(errors)}); return
    df=pd.DataFrame(records); df.to_csv(folder/'individual_results.csv',index=False)
    pd.DataFrame(costs).to_csv(folder/'operational_costs.csv',index=False)
    metric_names=['SNR_dB','SI_SDR_dB','Amari','abs_r','MSE_source_aligned','MSE_legacy','SIR_linear_dB','BSS_SDR_dB','BSS_SIR_dB','BSS_SAR_dB','SI_SDR_worst_dB','SIR_linear_worst_dB','BSS_SDR_worst_dB','BSS_SIR_worst_dB','BSS_SAR_worst_dB']
    means=[]
    outside=(df['method'].str.startswith('Keziou') & df['endpoint'].str.startswith('update_') & (df['seed']!=cfg()['fixed_update_comparison']['mix_seed']))
    analysis_df=df.loc[~outside]
    for key,g in analysis_df.groupby(['condition','pair','method','endpoint'],sort=True):
        row=dict(zip(['condition','pair','method','endpoint'],key)); row['available_fits']=int(g['available'].sum())
        expected_mixes=required_mix_count(key[3],key[2])
        complete=len(g)==expected_mixes and row['available_fits']==expected_mixes
        row['expected_mixes']=expected_mixes
        row['actual_seconds']=float(g['actual_seconds'].mean()) if complete else np.nan
        row['iterations']=float(g['iteration'].mean()) if complete else np.nan
        for name in metric_names:
            values=pd.to_numeric(g[name],errors='coerce')
            row[name]=float(values.mean()) if complete and values.notna().sum()==expected_mixes else np.nan
            row[name+'_within_mix_sd']=float(values.std(ddof=1)) if complete and values.notna().sum()==expected_mixes else np.nan
        means.append(row)
    pair=pd.DataFrame(means); pair.to_csv(folder/'pair_means.csv',index=False)
    summary=[]
    for key,g in pair.groupby(['condition','method','endpoint'],sort=True):
        row=dict(zip(['condition','method','endpoint'],key))
        for name in metric_names+['actual_seconds','iterations']:
            v=g[name].dropna(); row[name+'_n_pairs']=len(v)
            for suffix,fun in [('mean','mean'),('std','std'),('median','median'),('min','min')]:
                row[name+'_'+suffix]=float(getattr(v,fun)()) if len(v) else np.nan
        summary.append(row)
    summary=pd.DataFrame(summary); summary.to_csv(folder/'summary_by_condition.csv',index=False)
    tests=[]; differences=[]
    for endpoint in ('primary','half','double','fixed'):
        for condition in cfg()['conditions']:
            for method in cfg()['methods']:
                if method=='DV_calibration': continue
                for metric in ('SI_SDR_dB','Amari'):
                    a=pair[(pair.condition==condition)&(pair.method=='DV_calibration')&(pair.endpoint==endpoint)].set_index('pair')[metric]
                    b=pair[(pair.condition==condition)&(pair.method==method)&(pair.endpoint==endpoint)].set_index('pair')[metric]
                    d=(a-b).reindex(range(10)); good=d.dropna(); tolerance=1e-10 if metric.endswith('_dB') else 1e-12
                    meta={'endpoint':endpoint,'condition':condition,'comparator':method,'metric':metric,
                          'family':'fixed_36' if endpoint=='fixed' else ('primary_36' if endpoint=='primary' else 'secondary_72')}
                    for idx,value in d.items(): differences.append({**meta,'pair':idx,'difference':value})
                    row={**meta,'n_pairs':len(good),'tested':len(good)==10,'p_raw':1.,'p_signflip_raw':1.}
                    if len(good)==10:
                        row.update(paired_summary(good))
                        direction=good if metric.endswith('_dB') else -good
                        row.update(wins=int((direction>tolerance).sum()),losses=int((direction< -tolerance).sum()),ties=int((abs(direction)<=tolerance).sum()))
                    tests.append(row)
    tests=pd.DataFrame(tests)
    for family,idx in tests.groupby('family').groups.items():
        tests.loc[idx,'p_Holm']=holm(tests.loc[idx,'p_raw'])
        tests.loc[idx,'p_signflip_Holm']=holm(tests.loc[idx,'p_signflip_raw'])
    tests.loc[~tests.tested,['p_raw','p_Holm','p_signflip_raw','p_signflip_Holm']]=np.nan
    tests.to_csv(folder/'paired_tests.csv',index=False)
    pd.DataFrame(differences).to_csv(folder/'paired_differences.csv',index=False)
    references=read(OUT/'calibration_references.json'); diagnostics=[]
    save(folder/'calibration_and_budget_costs.json',{'references':references,'budgets':read(OUT/'budgets_frozen.json'),
                                                  'pilot_estimate':read(OUT/'pilot_estimate.json')})
    for condition in cfg()['conditions']:
        for pair_id in range(10):
            s,_=load_sources(condition,pair_id)
            diagnostics.append({'condition':condition,'pair':pair_id,'rho_calibrated':references[condition]['rho'],
                                **dependence(s),**reference_quality(s,references[condition]['rho'])})
    pd.DataFrame(diagnostics).to_csv(folder/'dependence_and_reference_quality.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for metric in ('SI_SDR_dB','Amari'):
        fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
        for ax,condition in zip(axes,cfg()['conditions']):
            for method in cfg()['methods']:
                selected=summary[(summary.condition==condition)&(summary.method==method)].set_index('endpoint')
                x=read(OUT/'budgets_frozen.json')['budgets_seconds']; y=[selected.loc[e,metric+'_mean'] if e in selected.index else np.nan for e in ('half','primary','double')]
                ax.plot(x,y,marker='o',label=method)
            ax.set_title(condition); ax.set_xlabel('Synchronized fitting time (s)'); ax.set_ylabel(metric)
        axes[-1].legend(fontsize=6,loc='best')
        fig.savefig(folder/(metric+'_time.pdf')); fig.savefig(folder/(metric+'_time.png'),dpi=160); plt.close(fig)
    text=['# Audio validation report','',f"Fits: {len(costs)}/{cfg()['expected_fits']}. Missing/incomplete: {len(errors)}.",'',
          'Inference averages five mixing seeds within each recording pair; ten pairs are the units. Two conditions are not pooled. Confidence intervals are pointwise. Short-time primary and secondary Holm families contain 36 and 72 tests. The fixed endpoint uses only predefined mix seed 0, ten pairs per condition, and a separate 36-test Holm family; DV800 versus Keziou30 and final classical outputs are unequal-runtime comparisons.',
          '', 'DV_test_reference uses test-source information and is a diagnostic only. DV_joint is alternating Gaussian estimation from outputs, not a proof of blind identification. The Gaussian family may miss amplitude dependence.',
          '', 'Recovery is evaluated on the fitted recordings, which are distinct from external calibration recordings. Reference transfer is evaluated on unseen pairs. No claim of within-recording out-of-sample separation.',
          '', 'DV and Keziou times are CUDA; classical times are CPU. SOBI startup and I/O are operational overhead. No CPU/CUDA speedup inference. BSS-Eval uses 512-tap distortion filters; SI-SDR and Amari remain necessary.',
          '', 'The fixed-update endpoint forces 30 full-data Keziou updates on all 20 selected cases. Intermediate 1/5/10/30 checkpoints are descriptive and never selected by recovery. All per-endpoint iterations and actual times are exported. Full Keziou processes all samples. At long N a budget may contain no completed update beyond initialization; inspect iteration counts and missing coverage. The final crossing step is charged operationally and never used retrospectively.',
          '', 'All favorable and unfavorable cases are retained. These runs do not by themselves causally explain the 16.7 dB difference in the earlier single-pair benchmark. Noise, room acoustics, time-varying mixing and D>2 remain outside this campaign.',
          '', 'Files: individual_results.csv, pair_means.csv, summary_by_condition.csv, paired_differences.csv, paired_tests.csv, operational_costs.csv, dependence_and_reference_quality.csv, errors.csv.']
    (folder/'report.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    count=verify_inputs()
    save(folder/'audit.json',{'complete':len(costs)==cfg()['expected_fits'] and not errors,'successful_fits':len(costs),'missing':len(errors),
                            'protected_files':count,'statistical_family_counts':tests.groupby('family').size().to_dict(),
                            'protocol_sha256':sha(BASE/'protocol.json'),'manifest_sha256':sha(BASE/'inputs_manifest.json')})
