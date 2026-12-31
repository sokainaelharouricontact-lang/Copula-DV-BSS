from pathlib import Path
import csv, json, math, sys
import numpy as np
from scipy import stats
import campaign as c

def holm(values):
    order=np.argsort(values,kind='stable');out=np.empty(len(values));last=0.
    for rank,i in enumerate(order):
        last=max(last,min(1.,float(values[i])*(len(values)-rank)));out[i]=last
    return out.tolist()

def paired(values):
    x=np.asarray(values,dtype=float);n=len(x)
    if n!=20 or not np.isfinite(x).all():raise RuntimeError('Every test requires twenty finite pairs')
    mean=float(x.mean());sd=float(x.std(ddof=1));se=sd/math.sqrt(n)
    if sd==0:
        p=1. if mean==0 else 0.;ci=(mean,mean)
    else:
        p=float(stats.ttest_1samp(x,0).pvalue)
        margin=float(stats.t.ppf(.975,n-1)*se);ci=(mean-margin,mean+margin)
    pw=1. if np.all(x==0) else float(stats.wilcoxon(x,zero_method='wilcox',alternative='two-sided',method='auto').pvalue)
    return dict(n=n,mean_difference=mean,sd_difference=sd,ci95_low=ci[0],ci95_high=ci[1],p_t_raw=p,p_w_raw=pw)

def analyze():
    c.verify_manifest()
    state=c.counts()
    if state['ok']!=120 or state['error']:raise RuntimeError('Final analysis requires all120 successful new fits')
    sys.path.insert(0,str(c.ROOT/'R1/src'))
    import common
    output=c.OUT/'analysis'/c.stamp();output.mkdir(parents=True,exist_ok=False)
    rows=[];costs=[];source_cache={}
    def dataset(d,seed):
        if (d,seed) not in source_cache:source_cache[d,seed]=c.load_data(d,seed,common)[0]
        return source_cache[d,seed]
    for e in c.read(c.BASE/'reuse_index.json'):
        metrics=c.one_archived_endpoint(e);folder=c.ROOT/e['folder'];record=c.read(folder/'result.json')
        with np.load(folder/'states.npz',allow_pickle=False) as z:W=z['W'][800].copy()
        checks=c.score(W,dataset(e['D'],e['seed']),common)
        for key in ('SNR(dB)','Amari','|r|','MSE_legacy'):
            if not np.isclose(metrics[key],checks[key],atol=1e-7,rtol=1e-7):raise RuntimeError('Archived metric mismatch: '+e['folder']+' '+key)
        rows.append({**{k:e[k] for k in ('D','seed','config','hidden','batch')},'origin':'reused','source_folder':e['folder'],**metrics})
        costs.append({'D':e['D'],'seed':e['seed'],'config':e['config'],'origin':'reused','method_seconds_at800':metrics['method_seconds'],'original_full_trajectory_wall_seconds':record.get('wall_seconds'),'new_case_wall_seconds':''})
    for task in c.tasks():
        r=c.check_completed(task,c.result_path(task));folder=c.BASE/r['attempt_folder']
        with (folder/'evaluation.csv').open(encoding='utf-8',newline='') as f:
            endpoint=[row for row in csv.DictReader(f) if float(row['iteration'])==800]
        if len(endpoint)!=1:raise RuntimeError('Wrong endpoint count')
        metrics={k:float(v) for k,v in endpoint[0].items() if v!=''}
        with np.load(folder/'states.npz',allow_pickle=False) as z:W=z['W'][800].copy()
        checks=c.score(W,dataset(task['D'],task['seed']),common)
        for key in ('SNR(dB)','Amari','|r|','MSE_legacy'):
            if not np.isclose(metrics[key],checks[key],atol=1e-7,rtol=1e-7):raise RuntimeError('New metric mismatch')
        rows.append({**task,'origin':'new','source_folder':r['attempt_folder'],**metrics})
        costs.append({**task,'origin':'new','method_seconds_at800':metrics['method_seconds'],'original_full_trajectory_wall_seconds':'','new_case_wall_seconds':r['total_case_wall_seconds']})
    if len(rows)!=240 or len({(r['D'],r['config'],r['seed']) for r in rows})!=240:raise RuntimeError('Incomplete or duplicated analysis population')
    rows.sort(key=lambda r:(r['D'],r['hidden'],r['batch'],r['seed']))
    lookup={(r['D'],r['config'],r['seed']):r for r in rows}
    summary=[]
    columns=['SNR(dB)','Amari','|r|','MSE_legacy','MSE_source_aligned','SNR_source_aligned_dB','method_seconds','sigma_min_B','condition_B','condition_W']
    for d in (2,5):
        for config in c.cfg()['configurations']:
            cell=[lookup[d,config['name'],seed] for seed in range(20)]
            row={'D':d,'config':config['name'],'hidden':config['hidden'],'batch':config['batch'],'n':20,'n_reused':sum(x['origin']=='reused' for x in cell),'n_new':sum(x['origin']=='new' for x in cell),'snr_ge30':sum(x['SNR(dB)']>=30 for x in cell)}
            for metric in columns:
                x=np.array([r[metric] for r in cell]);mean=float(x.mean());sd=float(x.std(ddof=1));margin=float(stats.t.ppf(.975,19)*sd/np.sqrt(20))
                for key,val in {'mean':mean,'sd':sd,'median':float(np.median(x)),'minimum':float(x.min()),'ci95_low':mean-margin,'ci95_high':mean+margin}.items():row[metric+'_'+key]=val
            summary.append(row)
    tests=[];differences=[]
    families={'width':['h64_b1024','h256_b1024'],'batch':['h128_b256','h128_b512','h128_b2048']}
    for family,variants in families.items():
        for metric in ['SNR(dB)','Amari']:
            group=[]
            for d in (2,5):
                for variant in variants:
                    diff=[]
                    for seed in range(20):
                        a=lookup[d,variant,seed][metric];b=lookup[d,'h128_b1024',seed][metric];diff.append(a-b)
                        differences.append({'family':family,'D':d,'variant':variant,'baseline':'h128_b1024','metric':metric,'seed':seed,'variant_value':a,'baseline_value':b,'difference':a-b})
                    eps=c.cfg()['statistics']['ties'][metric];direction=1 if metric=='SNR(dB)' else -1
                    oriented=np.asarray(diff)*direction
                    row={'family':family,'D':d,'variant':variant,'baseline':'h128_b1024','metric':metric,**paired(diff),'wins':int((oriented>eps).sum()),'losses':int((oriented < -eps).sum()),'ties':int((np.abs(oriented)<=eps).sum())}
                    group.append(row)
            for key in ['t','w']:
                adjusted=holm([r[f'p_{key}_raw'] for r in group])
                for row,p in zip(group,adjusted):row[f'p_{key}_holm']=p;row['holm_family_size']=len(group)
            tests.extend(group)
    c.write_csv(output/'individual_results.csv',rows)
    c.write_csv(output/'summary.csv',summary)
    c.write_csv(output/'width_summary.csv',[r for r in summary if r['batch']==1024])
    c.write_csv(output/'batch_summary.csv',[r for r in summary if r['hidden']==128])
    c.write_csv(output/'paired_differences.csv',differences)
    c.write_csv(output/'paired_tests.csv',tests)
    c.write_csv(output/'operational_costs.csv',costs)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,2,figsize=(10,7),sharey='row')
    for row,d in enumerate((2,5)):
        for col,(kind,config_names) in enumerate([('Critic width',['h64_b1024','h128_b1024','h256_b1024']),('Batch size',['h128_b256','h128_b512','h128_b1024','h128_b2048'])]):
            ax=axes[row,col]
            for seed in range(20):ax.plot(range(len(config_names)),[lookup[d,k,seed]['SNR(dB)'] for k in config_names],color='0.7',alpha=.5,linewidth=.7)
            vals=np.array([[lookup[d,k,seed]['SNR(dB)'] for seed in range(20)] for k in config_names])
            ax.errorbar(range(len(config_names)),vals.mean(1),yerr=vals.std(1,ddof=1),fmt='o-',color='#145c9e',capsize=4,label='Mean ± SD')
            ax.set_xticks(range(len(config_names)),[str(lookup[d,k,0]['hidden' if col==0 else 'batch']) for k in config_names]);ax.set_xlabel(kind);ax.set_title(f'D = {d}');ax.set_ylabel('SNR (dB)');ax.grid(alpha=.2)
    axes[0,0].legend();fig.tight_layout()
    fig.savefig(output/'sensitivity_20seeds.png',dpi=180);fig.savefig(output/'sensitivity_20seeds.pdf');plt.close(fig)
    lines=['# Extension des diagnostics à vingt graines','', '240 résultats uniques : 120 réutilisés et 120 nouveaux. Chaque cellule utilise les graines0–19, le dernier itéré800 et les données appariées. Aucun réglage sélectionné sur ces scores.','', '| D | Configuration | SNR moyen ± écart-type (dB) | Amari moyen |','|---|---|---:|---:|']
    for r in summary:lines.append(f'| {r["D"]} | {r["config"]} | {r["SNR(dB)_mean"]:.2f} ± {r["SNR(dB)_sd"]:.2f} | {r["Amari_mean"]:.5f} |')
    lines+=['','Les tests SNR utilisent Holm séparément pour les quatre contrastes de largeur et les six contrastes de mini-lot. Les tests Amari et les tests Wilcoxon ont leurs propres corrections. Les intervalles sont ponctuels. Tous les contrastes, y compris défavorables, sont exportés.','', 'Les premières graines avaient déjà été examinées : cette extension n’est pas une confirmation indépendante. Les temps proviennent de sessions distinctes et restent descriptifs. À D=5, le coefficient FGM0,09 correspond à une dépendance plus faible qu’à D=2 ; aucune robustesse à dépendance forte n’est déduite.','', 'Aucun texte du manuscrit ou du supplément n’a été modifié automatiquement.']
    (output/'RAPPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    protected=c.verify_manifest()
    c.save(output/'audit.json',{'utc':c.now(),'endpoints':240,'new':120,'reused':120,'all_20_pairs':True,'protected_inputs_checked':protected,'holm_families':{'width_SNR':4,'batch_SNR':6,'width_Amari':4,'batch_Amari':6},'training_performed_by_analysis':False})
    c.save(c.OUT/'analysis_latest.json',{'utc':c.now(),'folder':output.relative_to(c.BASE).as_posix()})
    print('ANALYSIS COMPLETE: '+str(output),flush=True)
    return output

if __name__=='__main__':analyze()
