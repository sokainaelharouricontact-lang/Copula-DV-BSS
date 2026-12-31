import time
from runtime import BASE,ROOT,OUT,stamp,sha,read,cfg
from support import save_new,read_trace,IntegrityError
from statistics_helpers import csv_file,paired_summary,correct_family

METRICS=('SNR_dB','Amari','MSE','abs_r')


def cell(job):
    return (job['part'],job['D'],job['family'],job.get('theta',job['tau']))


def describe(c):
    return dict(part=c[0],D=c[1],family=c[2],level=c[3])


def analyze(part='all'):
    import numpy as np
    from campaign import jobs,path,verify,verify_sources,method_job
    from experiment import scores,reference_points
    begin=time.perf_counter()
    plan=jobs(part)
    for block in sorted({j['part'] for j in plan}):verify(block)
    if not any(path(method_job(j,m)).exists() for j in plan for m in ('dv','keziou')):
        raise RuntimeError('No new results to analyze')
    target=OUT/'analysis'/stamp();target.mkdir(parents=True)
    points={};individual=[];trajectory_rows=[];outcomes=[];diagnostics=[];retained=[];metric_errors=[];oracle=[]
    for job in plan:
        verify_sources(job)
        refs=reference_points(job)
        for name,values in refs.items():
            if name.startswith('DV'):
                name='archived_'+name
            points[job['id'],name]=values
            individual.append(dict(id=job['id'],seed=job['seed'],**describe(cell(job)),
                endpoint=name,origin='archived',numerical_implementation='see original protocol',**values))
        main=read(ROOT/job['sources']['main'])
        if job['part']=='fgm':
            record=dict(id=job['id'],source=job['sources']['main'],
                diagnostics=main.get('CopulaDV_diagnostics'),trajectory=main.get('CopulaDV_trajectory'),
                clip16=main.get('CopulaDV_clip16'),clip16_diagnostics=main.get('CopulaDV_clip16_diagnostics'))
            if 'long' in job['sources']:
                record['prolongation']=read(ROOT/job['sources']['long'])
            retained.append(record)
        else:
            retained.append(dict(id=job['id'],source=job['sources']['main'],
                                 DV_trajectory=main.get('Copula_DV_trajectory'),FastICA=main['FastICA']))
        paired_hash=None
        for method in ('dv','keziou'):
            task=method_job(job,method)
            if not path(task).exists():
                outcomes.append(dict(id=job['id'],part=job['part'],method=method,status='pending'));continue
            result=read(path(task))
            outcomes.append(dict(id=job['id'],part=job['part'],method=method,status=result['status'],
                traceback=result.get('traceback'),trace_path=result.get('trace_path')))
            diagnostics.append(dict(id=job['id'],part=job['part'],method=method,status=result['status'],
                data_seconds=result.get('data_seconds'),warmup_seconds=result.get('warmup_seconds'),
                post_fit_diagnostic_seconds=result.get('post_fit_diagnostic_seconds'),
                criterion_diagnostic_only=result.get('criterion_diagnostic_only'),
                criterion_diagnostic_error=result.get('criterion_diagnostic_error'),
                budget_source=result.get('budget_source'),budgets=result.get('budgets')))
            if method=='keziou' and result.get('budget_source'):
                source=result['budget_source']
                if sha(ROOT/source['path'])!=source['sha256']:
                    raise IntegrityError('Paired new DV budget source changed')
            trace=read_trace(ROOT/result['trace_path']) if result.get('trace_path') else []
            if not trace:continue
            data=ROOT/result['dataset_path']
            if sha(data)!=result['dataset_sha256']:raise IntegrityError('Generated dataset changed: '+str(data))
            if paired_hash is not None and paired_hash!=result['dataset_sha256']:
                raise IntegrityError('Paired DV/Keziou dataset hashes differ during analysis')
            paired_hash=result['dataset_sha256']
            with np.load(data) as stored:sc={k:stored[k] for k in stored.files}
            scored={}
            for row in trace:
                values=scores(job,sc,np.asarray(row['W']))
                if not all(np.isfinite(values[k]) for k in METRICS):
                    metric_errors.append(dict(id=job['id'],method=method,step=row['step'],reason='nonfinite external metric'));continue
                values={**values,'seconds':row['seconds'],'iterations':row['step'],
                        'peak_allocated_bytes':row['peak_allocated_bytes'],'peak_reserved_bytes':row['peak_reserved_bytes']}
                scored[row['step']]=values
                trajectory_rows.append(dict(id=job['id'],method=method,**values))
            for label,row in result.get('endpoints',{}).items():
                if row is None or row['step'] not in scored:continue
                values=dict(scored[row['step']]);name=label if method=='dv' else 'Keziou_'+label
                if method=='keziou' and label.startswith('matched_'):
                    budget=result.get('budgets',{}).get(label.removeprefix('matched_'))
                    if budget is None or row['seconds'] > budget+1e-10:
                        raise IntegrityError('Matched endpoint exceeds or lacks a new DV budget')
                    values.update(matched_budget_seconds=budget,unconsumed_budget_seconds=budget-row['seconds'])
                points[job['id'],name]=values
                individual.append(dict(id=job['id'],seed=job['seed'],**describe(cell(job)),
                    endpoint=name,origin='new',numerical_implementation=task['dtype']+(' blocked256' if method=='keziou' else ' original DV schedule'),
                    worker_status=result['status'],**values))
            if method=='keziou':
                horizons={**result.get('budgets',{}),'full_trajectory':trace[-1]['seconds']}
                for label,budget in horizons.items():
                    available=[v for v in scored.values() if v['seconds']<=budget]
                    if available:
                        best=max(available,key=lambda x:x['SNR_dB'])
                        oracle.append(dict(id=job['id'],**describe(cell(job)),horizon=label,
                            horizon_completed=trace[-1]['seconds']>=budget,worker_status=result['status'],
                            label='RETROSPECTIVE ORACLE ONLY; observed prefix if incomplete',**best))

    cells=list(dict.fromkeys(cell(j) for j in plan))
    grouped={c:[j for j in plan if cell(j)==c] for c in cells}
    summary=[]
    for c in cells:
        group=[r for r in individual if (r['part'],r['D'],r['family'],r['level'])==c]
        expected=['DV800','Keziou_fixed30','Keziou_matched_short']
        if c[0]=='strong':expected+=['DV1600']
        elif c[3]>=.9:expected+=['DV3200']
        if c[0]=='strong':expected+=['Keziou_fixed60','Keziou_matched_long']
        elif c[3]>=.9:expected+=['Keziou_matched_long']
        for endpoint in dict.fromkeys([r['endpoint'] for r in group]+expected):
            rows=[r for r in group if r['endpoint']==endpoint]
            row=dict(**describe(c),endpoint=endpoint,n_valid=len(rows),n_planned=20,n_missing=20-len(rows),
                     below25=sum(r['SNR_dB']<25 for r in rows),below10=sum(r['SNR_dB']<10 for r in rows))
            for metric in METRICS+('seconds','iterations','peak_allocated_bytes','peak_reserved_bytes',
                                  'matched_budget_seconds','unconsumed_budget_seconds'):
                vals=np.asarray([r[metric] for r in rows if r.get(metric) is not None],dtype=float)
                if len(vals):
                    row.update({metric+'_mean':float(vals.mean()),metric+'_sd':float(vals.std(ddof=1)) if len(vals)>1 else None,
                                metric+'_median':float(np.median(vals)),metric+'_min':float(vals.min()),metric+'_n':len(vals)})
            summary.append(row)

    families={};differences=[]
    def add(family,c,first,second,metric):
        vals=[]
        for job in grouped[c]:
            a,b=points.get((job['id'],first)),points.get((job['id'],second))
            if a is None or b is None:continue
            delta=a[metric]-b[metric];vals.append(delta)
            differences.append(dict(id=job['id'],seed=job['seed'],**describe(c),test_family=family,
                first=first,second=second,metric=metric,difference=delta))
        families.setdefault(family,[]).append(dict(**describe(c),test_family=family,first=first,second=second,
            metric=metric,**paired_summary(vals,higher_better=metric!='Amari')))
    for c in cells:
        if c[0]=='fgm':
            for metric in ('SNR_dB','Amari'):
                for end in ('fixed30','matched_short'):
                    add('fgm_primary_'+metric,c,'DV800','Keziou_'+end,metric)
            if c[3]>=.9:
                add('fgm_long_SNR',c,'DV3200','Keziou_matched_long','SNR_dB')
                add('fgm_long_Amari',c,'DV3200','Keziou_matched_long','Amari')
                add('fgm_Keziou_long_gain',c,'Keziou_matched_long','Keziou_fixed30','SNR_dB')
                add('fgm_DV_long_gain',c,'DV3200','DV800','SNR_dB')
        else:
            for metric in ('SNR_dB','Amari'):
                add('strong_primary_'+metric,c,'DV1600','Keziou_matched_long',metric)
                add('strong_short_'+metric,c,'DV800','Keziou_matched_short',metric)
                add('strong_new_minus_historical_'+metric,c,'Keziou_matched_long','historical_long',metric)
            add('strong_Keziou_long_gain',c,'Keziou_matched_long','Keziou_fixed60','SNR_dB')
            add('strong_DV_long_gain',c,'DV1600','DV800','SNR_dB')
    tests=[row for rows in families.values() for row in correct_family(rows)]
    numerical_differences=[];dv_reproduction=[]
    for job in plan:
        for name in ('DV800','DV1600','DV3200'):
            new,old=points.get((job['id'],name)),points.get((job['id'],'archived_'+name))
            if new and old:
                dv_reproduction.append(dict(id=job['id'],endpoint=name,
                    SNR_new_minus_archived=new['SNR_dB']-old['SNR_dB'],Amari_new_minus_archived=new['Amari']-old['Amari'],
                    new_seconds=new['seconds'],archived_seconds=old.get('seconds'),scope='Numerical reproducibility; timing conventions differ'))
        if job['part']!='fgm':continue
        new=points.get((job['id'],'Keziou_fixed30'));old=points.get((job['id'],'historical30'))
        if new and old:
            numerical_differences.append(dict(id=job['id'],theta=job['theta'],seed=job['seed'],
                SNR_new_minus_dense64=new['SNR_dB']-old['SNR_dB'],Amari_new_minus_dense64=new['Amari']-old['Amari'],
                scope='blocking plus float32; fixed30; descriptive numerical comparison'))
    for name,rows in [('individual',individual),('summary',summary),('trajectory_metrics',trajectory_rows),
        ('outcomes',outcomes),('paired_differences',differences),('paired_tests',tests),
        ('retrospective_oracle_bounds',oracle),('FGM_numerical_differences',numerical_differences),
        ('DV_reproduction',dv_reproduction),('metric_errors',metric_errors)]:
        csv_file(target/(name+'.csv'),rows)
    save_new(target/'reused_DV_diagnostics.json',retained)
    save_new(target/'criterion_and_setup_diagnostics.json',diagnostics)
    sessions=[read(p) for p in (OUT/'sessions').glob('*.json')]
    supervis=[read(p) for p in (OUT/'attempts').glob('*.supervisor.json')]
    validations=[read(p) for p in (OUT/'validation').glob('*.json') if not p.name.endswith('.lock.json')]
    counts={s:sum(r['status']==s for r in outcomes) for s in ('ok','case_error','timeout','crashed','fatal_error','pending')}
    save_new(target/'audit.json',dict(part=part,status_counts=counts,expected_cases=len(plan),expected_fits=2*len(plan),
        paired_family_sizes={k:len(v) for k,v in families.items()},
        all_session_seconds=sum(r['seconds'] for r in sessions),all_worker_seconds=sum(r['process_wall_seconds'] for r in supervis),
        validation_seconds=sum(r.get('seconds',0.) for r in validations),
        analysis_seconds_before_figures=time.perf_counter()-begin,code_locks={b:verify(b) for b in sorted({j['part'] for j in plan})},
        cost_scope='All session totals include prior partial/resumed sessions across both parts; workers are a subset, not additive. Gaps between sessions excluded.',
        timing_scope=cfg()['timing'],metric_errors=metric_errors))
    figures(target,summary)
    text=(f'# Exp7 blocked Keziou — {part}\n\n{counts}\n\n'
          'Fresh DV and Keziou supply the paired results; old DV/FastICA and historical Keziou are explicitly marked archived. Missing or failed cases are never assigned a score. '
          'Inference requires 20 valid pairs for its endpoint; all planned family slots remain in Holm correction. '
          'Confidence intervals are pointwise. Completed endpoints remain usable after an extension failure.\n\n'
          'FGM uses float32; strong dependence uses the independently frozen float64 setting. The float32 strong controls are diagnostic only. '
          'Historical-vs-new strong comparisons combine settings, blocking and update counts, not an isolated CDF effect. '
          'Budgets use only the newly paired DV fitting clocks; see the common timing scope.\n\n'
          'Oracle bounds are retrospective, never candidate selection. Within-horizon bounds and the full-trajectory historical convention '
          'are in separate rows. DV prolongation is remeasured; archived critic/clipping diagnostics remain separate.\n\n'
          'Integration map: ../../../integration_plan.md. Inspect figures and reconcile section3.8/S6 before publication.\n')
    (target/'README.md').write_text(text,encoding='utf-8')
    print(target)


def figures(target,summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fgm=[r for r in summary if r['part']=='fgm' and r['n_valid']]
    if fgm:
        fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
        for endpoint in ('DV800','Keziou_fixed30','Keziou_matched_short'):
            rows=sorted([r for r in fgm if r['endpoint']==endpoint],key=lambda r:r['level'])
            for ax,metric in zip(axes,('SNR_dB','Amari')):
                ax.errorbar([r['level'] for r in rows],[r[metric+'_mean'] for r in rows],
                            yerr=[r[metric+'_sd'] or 0. for r in rows],marker='o',capsize=2,label=endpoint)
                for r in rows:
                    if r['n_valid']<20:ax.annotate(f'n={r["n_valid"]}',(r['level'],r[metric+'_mean']),fontsize=7)
                ax.set(xlabel='Generating FGM theta',ylabel=metric);ax.grid(alpha=.2)
        axes[0].legend(fontsize=7)
        for suffix in ('pdf','png'):fig.savefig(target/('FGM_strength.'+suffix),dpi=180)
        plt.close(fig)
    strong=[r for r in summary if r['part']=='strong' and r['n_valid']]
    if strong:
        for metric in ('SNR_dB','Amari'):
            fig,axes=plt.subplots(2,3,figsize=(12,7),constrained_layout=True)
            for i,d in enumerate((2,5)):
                for j,family in enumerate(('clayton','gumbel','student_t4')):
                    ax=axes[i,j]
                    for endpoint in ('DV1600','Keziou_matched_long','FastICA'):
                        rows=sorted([r for r in strong if r['D']==d and r['family']==family and r['endpoint']==endpoint],key=lambda r:r['level'])
                        if not rows:continue
                        ax.plot([r['level'] for r in rows],[r[metric+'_mean'] for r in rows],'o-',label=endpoint)
                        for r in rows:
                            if r['n_valid']<20:ax.annotate(f'n={r["n_valid"]}',(r['level'],r[metric+'_mean']),fontsize=7)
                    ax.set(title=f'D={d}, {family}',xlabel='Kendall tau',ylabel=metric);ax.grid(alpha=.2)
            axes[0,0].legend(fontsize=7)
            for suffix in ('pdf','png'):fig.savefig(target/(f'strong_{metric}.'+suffix),dpi=180)
            plt.close(fig)


if __name__=='__main__':analyze()
