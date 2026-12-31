from exp2_successor_support import *
old_run=original.old_run
latent_result=original.latent_result
generation_result=original.generation_result
csv_rows=original.csv_rows
csv_save=original.csv_save
PRECISION=original.PRECISION


def normalize(row):
    return {'SNR_dB':float(row.get('SNR_dB',row.get('SNR(dB)',0))),
            'Amari':float(row['Amari']),
            **({'MSE':float(row.get('MSE',row.get('MSE_legacy')))} if 'MSE' in row or 'MSE_legacy' in row else {}),
            **({'abs_r':float(row.get('abs_r',row.get('|r|',row.get('abs_correlation'))))}
               if any(k in row for k in ('abs_r','|r|','abs_correlation')) else {})}


def analyze():
    import numpy as np
    from scipy import stats
    verify()
    rows=[]
    errors=[]
    complete={b:True for b in ('matched','latent','quantile')}
    results={}
    for task in tasks():
        p=result_path(*task)
        if not p.exists():
            complete[task[0]]=False
            continue
        r=read(p)
        if r['status']!='ok':
            errors.append(r)
            complete[task[0]]=False
            continue
        results[task]=r
        for ep in r['endpoints']:
            rows.append({'block':task[0],'seed':task[1], 'method':'Keziou_'+task[2],
                'arm':'quantile' if task[0]=='quantile' else 'main',
                'budget':ep['budget'],'iterations':ep['step'],'seconds':ep['seconds'],
                'origin':'new','precision':r['dtype'],**normalize(ep['metrics'])})
    for seed in cfg()['seeds']:
        for r in csv_rows(old_run(seed,'DV')/'matched_time.csv'):
            rows.append({'block':'matched','seed':seed,'method':'DV','arm':'main',
                'budget':float(r['budget_seconds']),'iterations':int(float(r['iteration'])),
                'seconds':float(r['method_seconds']),'origin':'reused','precision':'float32',**normalize(r)})
        s=seed+cfg()['latent_seed_offset']
        for label in ('DV_beta','DV_parametric','FastICA','Keziou_beta'):
            r=read(latent_result(s,label))
            rows.append({'block':'latent','seed':s,'method':label,'arm':'main','budget':None,
                'seconds':r['seconds'],'origin':'reused','precision':'float64_dense' if label=='Keziou_beta' else 'historical',**normalize(r)})
        for method in ('CopulaDV','FastICA'):
            for arm in ('rank','quantile'):
                r=read(generation_result(seed,arm,method))
                rows.append({'block':'quantile','seed':seed,'method':method,'arm':arm,
                    'budget':None,'seconds':r['seconds'],'origin':'reused','precision':'historical',**normalize(r)})
        r=read(PRECISION/f'outputs/results/seed{seed:02d}/float32/result.json')
        ep=next(ep for ep in r['endpoints'] if ep['iterations']==30)
        rows.append({'block':'quantile','seed':seed,'method':'Keziou_full','arm':'rank','budget':None,
            'seconds':ep['method_seconds'],'iterations':30,'origin':'reused','precision':'float32',**normalize(ep['metrics'])})
    if not results and not errors:
        raise RuntimeError('No new experiment results; analysis not generated')
    folder=OUT/'analysis'/stamp()
    folder.mkdir(parents=True)
    summary=[]
    def summary_key(r):
        return (r['block'],r['method'],r['arm'],r['budget'] if r['block']=='matched' else None)
    keys=sorted(set(summary_key(r) for r in rows),key=str)
    for key in keys:
        group=[r for r in rows if summary_key(r)==key]
        record=dict(zip(('block','method','arm','budget'),key))
        record.update(n=len(group),block_complete=complete[key[0]],successes_SNR30=sum(r['SNR_dB']>=30 for r in group))
        for metric in ('SNR_dB','Amari','MSE','abs_r','seconds'):
            vals=np.asarray([r[metric] for r in group if metric in r])
            if len(vals):
                record.update({metric+'_mean':float(vals.mean()),metric+'_sd':float(vals.std(ddof=1)) if len(vals)>1 else None,
                    metric+'_median':float(np.median(vals)),metric+'_min':float(vals.min())})
        summary.append(record)
    contrasts=[]
    differences=[]
    def contrast(block,family,label,method_a,method_b,metric,budget=None,arm_a='main',arm_b='main',tost=False):
        a={r['seed']:r[metric] for r in rows if r['block']==block and r['method']==method_a and r['arm']==arm_a
           and (budget is None or r['budget']==budget)}
        b={r['seed']:r[metric] for r in rows if r['block']==block and r['method']==method_b and r['arm']==arm_b
           and (budget is None or r['budget']==budget)}
        seeds=sorted(a.keys() & b.keys())
        vals=np.asarray([a[s]-b[s] for s in seeds])
        row={'block':block,'family':family,'contrast':label,'metric':metric,'budget':budget,'n':len(seeds),
             'inference_available':complete[block] and len(seeds)==20}
        for s,v in zip(seeds,vals):
            differences.append({'block':block,'contrast':label,'metric':metric,'budget':budget,'seed':s,'a_minus_b':float(v)})
        if len(vals):
            direction=vals if metric=='SNR_dB' else -vals
            row.update({'difference_mean':float(vals.mean()),'wins_a':int(np.sum(direction>1e-10)),
                        'losses_a':int(np.sum(direction<-1e-10)),'ties':int(np.sum(np.abs(direction)<=1e-10))})
        if row['inference_available']:
            mean=float(vals.mean())
            se=float(stats.sem(vals))
            t=float(stats.t.ppf(.975,19))
            p=float(stats.ttest_1samp(vals,0).pvalue) if se else (1. if mean==0 else 0.)
            row.update({'CI95_pointwise_low':mean-t*se,'CI95_pointwise_high':mean+t*se,'p_raw':p})
            if tost:
                row['TOST_margin_dB']=1.
                row['TOST_p_unadjusted']=max(float(stats.t.sf((mean+1)/se,19)),float(stats.t.cdf((mean-1)/se,19))) if se else float(abs(mean)>=1)
                t90=float(stats.t.ppf(.95,19))
                row.update(CI90_low=mean-t90*se,CI90_high=mean+t90*se)
        contrasts.append(row)
    for metric in ('SNR_dB','Amari'):
        for budget in cfg()['matched']['budgets_seconds']:
            for variant in ('full','mini'):
                contrast('matched','matched_'+metric,'DV-minus-Keziou_'+variant,'DV','Keziou_'+variant,metric,budget)
        pairs=[('DV_beta','DV_parametric'),('DV_beta','Keziou_beta'),('DV_parametric','Keziou_parametric'),
               ('DV_beta','FastICA'),('DV_parametric','FastICA')]
        for a,b in pairs:
            contrast('latent','latent_'+metric,a+'-minus-'+b,a,b,metric)
    for method in ('CopulaDV','Keziou_full','FastICA'):
        contrast('quantile','generation_SNR',method+'_quantile-minus-rank',method,method,'SNR_dB',
                 arm_a='quantile',arm_b='rank',tost=True)
    for family in set(r['family'] for r in contrasts):
        group=[r for r in contrasts if r['family']==family]
        p=np.asarray([r.get('p_raw',1.) for r in group])
        order=np.argsort(p)
        adjusted=np.empty(len(p))
        highest=0.
        for rank,idx in enumerate(order):
            highest=max(highest,(len(p)-rank)*p[idx])
            adjusted[idx]=min(1.,highest)
        for row,pval in zip(group,adjusted):
            row['family_size']=len(group)
            if row['inference_available']:
                row['p_Holm']=float(pval)
    csv_save(folder/'individual_results.csv',rows)
    csv_save(folder/'summary.csv',summary)
    csv_save(folder/'paired_differences.csv',differences)
    csv_save(folder/'paired_tests.csv',contrasts)
    costs=[{'block':b,'seed':s,'method':m,**{k:r[k] for k in ('iterations','method_seconds','wall_seconds',
            'preparation_seconds','scoring_seconds','warmup_seconds','peak_allocated_bytes','peak_reserved_bytes')}}
           for (b,s,m),r in results.items()]
    csv_save(folder/'operational_costs.csv',costs)
    changes=[]
    for (block,seed,method),r in results.items():
        for ep in r['endpoints']:
            if block=='matched':
                old=next(v for v in csv_rows(old_run(seed,'Keziou_'+method)/'matched_time.csv')
                         if abs(float(v['budget_seconds'])-ep['budget'])<1e-10)
            elif block=='latent':
                old=read(latent_result(seed,'Keziou_'+method))
            else:
                old=read(generation_result(seed,'quantile','Keziou30'))
            former=normalize(old)
            changes.append({'block':block,'seed':seed,'method':method,'budget':ep['budget'],
                'old_SNR':former['SNR_dB'],'new_SNR':ep['metrics']['SNR_dB'],
                'new_minus_old_SNR':ep['metrics']['SNR_dB']-former['SNR_dB'],
                'old_Amari':former['Amari'],'new_Amari':ep['metrics']['Amari'],
                'interpretation':'Precision/implementation change; at matched time also changed update count, not an isolated precision effect'})
    csv_save(folder/'changes_vs_historical.csv',changes)
    save(folder/'audit.json',{'utc':utc(),'complete_by_block':complete,'new_successful_fits':len(results),
        'expected_new_fits':80,'errors':errors,'protected_hashes':verify(),
        'scope':'Exp2 successor80; historical beta64 reused; no manuscript edits by analyzer; no Exp8',
        'session_seconds':sum(read(p)['elapsed_seconds'] for p in (OUT/'sessions').glob('*_end.json'))})
    lines=['# Exp2 — Keziou, compléments actualisés','',f'{len(results)}/80 nouveaux ajustements réussis.',
        'Précision float32 pour le séparateur et les noyaux; évaluation des références du facteur latent conservée en float64.',
        'Les données, calibrations, budgets et résultats réutilisés sont identifiés dans le protocole et le manifeste.',
        'Les chronométrages de Copula-DV réutilisés proviennent des sessions historiques, sur le même GPU; pas de revendication de simultanéité.',
        'Les IC sont ponctuels. Les familles de Holm et les conventions temporelles diffèrent entre les trois études et restent celles annoncées.',
        'Aucune statistique inférentielle pour un bloc incomplet. Les anciens résultats et les échecs sont conservés.',
        'À examiner avant publication : toutes les différences favorables et défavorables, les coûts complets et la précision mixte du facteur latent.',
        'Exp1 et le benchmark principal de Table4 ne sont pas réentraînés. Le manuscrit reste inchangé.',
        'Fichiers : summary.csv, individual_results.csv, paired_tests.csv, paired_differences.csv, operational_costs.csv, changes_vs_historical.csv, audit.json.']
    (folder/'README.md').write_text('\n\n'.join(lines),encoding='utf-8')
    print(folder)


if __name__=='__main__':
    analyze()
