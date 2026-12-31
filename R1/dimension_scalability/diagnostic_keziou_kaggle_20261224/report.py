import csv
import math
import os
import statistics
import time
from collections import defaultdict
from common_diag import BASE, ROOT, OUT, config, read, save_new, verify_lock, jobs, checked_result, utc


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def aggregates(values):
    values = list(values)
    return dict(mean=statistics.fmean(values), sd=statistics.stdev(values) if len(values)>1 else None,
                median=statistics.median(values), minimum=min(values), maximum=max(values))


def build():
    checked = verify_lock()
    all_jobs = jobs('development')
    selected = None
    if (OUT/'selection_frozen.json').exists():
        selected = read(OUT/'selection_frozen.json')['selected']
        all_jobs += jobs('check', selected)
    results = [checked_result(j) for j in all_jobs if (OUT/'results'/(j['id']+'.json')).exists()]
    target = OUT/'analysis'/str(time.time_ns())
    target.mkdir(parents=True, exist_ok=False)
    individuals, curves, groups = [], [], defaultdict(list)
    for result in results:
        job = result['job']
        prefix = {k:job[k] for k in ('stage','family','D','seed','setting')}
        for endpoint, values in result['endpoints'].items():
            row = dict(**prefix, endpoint=endpoint, available=values is not None)
            if values:
                row.update(values)
                groups[(job['stage'],job['family'],job['D'],job['setting'],endpoint)].append(row)
            individuals.append(row)
        scored_path = next(ROOT/p for p in result['artifacts'] if p.endswith('/scored_trajectory.json'))
        for row in read(scored_path):
            curves.append(dict(**prefix, **row))
    summary = []
    for keys, rows in sorted(groups.items()):
        rec = dict(zip(('stage','family','D','setting','endpoint'), keys))
        rec['n'] = len(rows)
        for metric in ('SNR_dB','SNR_source_aligned_dB','Amari','abs_r','MSE','seconds','condition_W'):
            rec.update({metric+'_'+key:value for key,value in aggregates(r[metric] for r in rows).items()})
        summary.append(rec)
    paired = []
    reference = config()['selection']['reference_setting']
    index = {(r['stage'],r['family'],r['D'],r['seed'],r['setting'],r['endpoint']):r
             for r in individuals if r['available']}
    for row in individuals:
        if not row['available'] or row['setting']==reference:
            continue
        key = (row['stage'],row['family'],row['D'],row['seed'],reference,row['endpoint'])
        if key in index:
            other = index[key]
            paired.append({**{k:row[k] for k in ('stage','family','D','seed','setting','endpoint')},
                'reference':reference,'delta_SNR_dB':row['SNR_dB']-other['SNR_dB'],
                'delta_Amari':row['Amari']-other['Amari']})
    write_csv(target/'individual_results.csv', individuals)
    write_csv(target/'summary.csv', summary)
    write_csv(target/'paired_differences.csv', paired)
    write_csv(target/'trajectories_scored.csv', curves)
    costs = []
    for r in results:
        rec = {**r['job'], **{k:r[k] for k in ('data_seconds','warmup_seconds','fit_seconds',
            'instrumented_wall_seconds','postfit_seconds','worker_wall_seconds','peak_allocated_bytes','peak_reserved_bytes')}}
        trace = next(ROOT/p for p in r['artifacts'] if p.endswith('/trajectory.jsonl'))
        supervisor = read(trace.parent/'supervisor.json')
        rec['process_wall_seconds_including_imports'] = supervisor['wall_seconds']
        costs.append(rec)
    write_csv(target/'costs.csv', costs)
    diagnostics = [{**r['job'],**r['criterion_diagnostic_only']} for r in results]
    write_csv(target/'criterion_diagnostics.csv', diagnostics)
    os.environ['MPLCONFIGDIR'] = str(OUT/'matplotlib_cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for stage in ('development','check'):
        subset = [r for r in curves if r['stage']==stage]
        if not subset:
            continue
        for metric in ('SNR_dB','Amari'):
            fig, axes = plt.subplots(2,2,figsize=(12,8),squeeze=False)
            for i,family in enumerate(config()['families']):
                for j,d in enumerate(config()['dimensions']):
                    ax = axes[i,j]
                    cell = [r for r in subset if r['family']==family and r['D']==d]
                    for setting in sorted({r['setting'] for r in cell}):
                        buckets = defaultdict(list)
                        for row in cell:
                            if row['setting']==setting:
                                buckets[row['step']].append(row[metric])
                        steps = sorted(buckets)
                        ax.plot(steps,[statistics.fmean(buckets[s]) for s in steps],label=setting)
                    ax.set(title=f'{family}, D={d}',xlabel='Completed updates',ylabel=metric)
                    ax.grid(alpha=.2)
                    ax.legend(fontsize=7)
            fig.suptitle(f'{stage}: means over available diagnostic seeds, not final confirmation')
            fig.tight_layout()
            fig.savefig(target/f'{stage}_{metric}.png',dpi=160)
            plt.close(fig)
    text = ["# Diagnostic Keziou — rapport descriptif", "", f"Généré : {utc()}.",
            f"Résultats réussis : {len(results)}. Fichiers protégés vérifiés : {checked}.",
            f"Réglage figé : {selected or 'développement incomplet'}.", "",
            "Les données de développement ont servi au choix du réglage global à 120 mises à jour. "
            "Les contrôles sur nouvelles graines ne servent pas à relancer la recherche. "
            "Aucune supériorité confirmatoire ni convergence mathématique n'est revendiquée.", "",
            "Les CSV conservent toutes les configurations, les résultats individuels, les différences appariées, "
            "les coûts complets et les diagnostics du critère au vrai séparateur. "
            "Les valeurs du critère utilisent les bandes passantes propres aux sorties évaluées. "
            "Une baisse de ce critère ne prouve pas la récupération des sources.", "",
            "Les points temporels hors de la trajectoire observée sont indisponibles, sans extrapolation. "
            "Le SNR principal est la convention historique, le SNR aligné sur les sources est conservé séparément.", "",
            "La campagne finale à 20 nouvelles graines n'a pas été lancée par ce diagnostic."]
    (target/'rapport.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    save_new(target/'audit.json',dict(utc=utc(),results=len(results),files_verified=checked,selected=selected,
        final_campaign_started=False,scope='descriptive diagnostic'))
    print('Report:', target, flush=True)


if __name__ == '__main__':
    raise SystemExit('Use campaign.py analyze to retain the concurrency guard.')
