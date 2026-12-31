from pathlib import Path
import os
import sys

sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

import csv
import ctypes
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import time
from collections import defaultdict
import numpy as np
from scipy import stats

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
CAMPAIGN = ROOT / 'R1/exp7/keziou_blocs_cloture_20261222'
SOURCE_OUT = CAMPAIGN / 'outputs'
EVIDENCE = ROOT / 'R1/SOUMISSION_R1/exp7_evidence'
PROTOCOL = json.loads((BASE / 'protocol.json').read_text(encoding='utf-8'))


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def relative(path):
    return Path(path).relative_to(ROOT).as_posix()


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def helper(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def component_sir(s_centered, gain):
    target = s_centered * np.diag(gain)
    off_diagonal = gain.copy()
    np.fill_diagonal(off_diagonal, 0.)
    interference = s_centered @ off_diagonal.T
    signal_energy = np.sum(target * target, axis=0)
    interference_energy = np.sum(interference * interference, axis=0)
    floor = PROTOCOL['metrics']['numerical_floor_energy']
    values = 10. * np.log10(np.maximum(signal_energy, floor) /
                           np.maximum(interference_energy, floor))
    second_moment = (s_centered.T @ s_centered) / len(s_centered)
    numerator = np.diag(gain)**2 * np.diag(second_moment)
    denominator = np.einsum('ij,jk,ik->i', off_diagonal, second_moment, off_diagonal)
    if np.any(denominator < -1e-12):
        raise ValueError('Negative interference quadratic form')
    covariance_values = 10. * np.log10(np.maximum(numerator, floor / len(s_centered)) /
                                      np.maximum(denominator, floor / len(s_centered)))
    return values, signal_energy, interference_energy, covariance_values


def selfchecks():
    base = np.array([[1.,1.,1.],[1.,-1.,-1.],[-1.,1.,-1.],[-1.,-1.,1.]])
    gain = np.array([[1., .2, 0.], [0., 1., .25], [.1, 0., 1.]])
    value, _, _, alternate = component_sir(base, gain)
    np.testing.assert_allclose(value, 10*np.log10([25.,16.,100.]), atol=1e-12)
    np.testing.assert_allclose(value, alternate, atol=1e-12)
    correlated = base.copy()
    correlated[:,2] = .5*base[:,1] + math.sqrt(.75)*base[:,2]
    gain2 = np.array([[1.,1.,1.],[.2,1.,.1],[.1,.2,1.]])
    correlated_value, _, _, cov_value = component_sir(correlated, gain2)
    np.testing.assert_allclose(correlated_value[0], 10*np.log10(1/3), atol=1e-12)
    np.testing.assert_allclose(correlated_value, cov_value, atol=1e-12)
    scaled = np.array([2.,-3.,.7])[:,None]*gain2
    np.testing.assert_allclose(component_sir(correlated, scaled)[0], correlated_value, atol=1e-12)
    perfect = component_sir(correlated, np.eye(3))[0]
    assert np.all(perfect > 300.)
    from scipy.optimize import linear_sum_assignment
    permuted = np.eye(3)[[2,0,1]]*np.array([-2.,3.,.5])[:,None]
    outputs = correlated @ permuted.T
    c = np.abs(outputs.T@correlated / np.sqrt(np.sum(outputs**2,0)[:,None]*np.sum(correlated**2,0)[None,:]))
    rows, cols = linear_sum_assignment(-c)
    perm = np.empty(3,dtype=int); perm[cols] = rows
    assert np.all(component_sir(correlated, permuted[perm])[0] > 299.)
    return dict(independent_known_ratio=True, correlated_interference=True,
                covariance_identity=True, row_scale_sign_invariance=True,
                exact_recovery=True, permutation_assignment=True)


def paired_summary(a, b):
    delta = np.asarray(a) - np.asarray(b)
    assert len(delta) == 20 and np.isfinite(delta).all()
    mean = float(delta.mean())
    sem = float(stats.sem(delta))
    half = float(stats.t.ppf(.975, 19))*sem
    p = float(stats.ttest_1samp(delta, 0.).pvalue) if sem else (1. if mean == 0 else 0.)
    return dict(n_paired=20, difference_mean=mean, difference_sd=float(delta.std(ddof=1)),
                CI95_pointwise_low=mean-half, CI95_pointwise_high=mean+half,
                p_raw=p, wins=int(np.sum(delta>1e-10)), losses=int(np.sum(delta < -1e-10)),
                ties=int(np.sum(np.abs(delta)<=1e-10)))


def holm(values):
    order = np.argsort(values, kind='stable')
    adjusted = np.empty(len(values), dtype=float)
    running = 0.
    for rank, index in enumerate(order):
        running = max(running, (len(values)-rank)*values[index])
        adjusted[index] = min(1., running)
    return adjusted.tolist()


def inference(individual):
    grouped = defaultdict(dict)
    for row in individual:
        cell = row['part'], row['D'], row['family'], row['level']
        grouped[cell][row['endpoint'],row['seed']] = row
    comparisons, differences = [], []
    for cell, points in sorted(grouped.items()):
        part, dim, family, level = cell
        definitions = [('strong_primary_SIR', 'DV1600', 'Keziou_matched_long')] if part == 'strong' else [
            ('fgm_primary_SIR', 'DV800', 'Keziou_fixed30'),
            ('fgm_primary_SIR', 'DV800', 'Keziou_matched_short')]
        if part == 'fgm' and level >= .9:
            definitions.append(('fgm_long_SIR','DV3200','Keziou_matched_long'))
        for label, first, second in definitions:
            a = [points[first,s]['SIR_linear_dB'] for s in range(20)]
            b = [points[second,s]['SIR_linear_dB'] for s in range(20)]
            meta = dict(part=part,D=dim,family=family,level=level,
                        tau=points[first,0]['tau'],test_family=label,first=first,second=second)
            comparisons.append({**meta, **paired_summary(a,b)})
            for seed, av, bv in zip(range(20),a,b):
                differences.append({**meta,'seed':seed,'first_SIR_dB':av,'second_SIR_dB':bv,
                                    'difference_dB':av-bv})
    for family in sorted({r['test_family'] for r in comparisons}):
        group = [r for r in comparisons if r['test_family']==family]
        for row, adjusted in zip(group, holm([r['p_raw'] for r in group])):
            row.update(p_Holm=adjusted, family_size=len(group),
                       analysis_status='retrospective additional metric')
    assert {label:sum(r['test_family']==label for r in comparisons) for label in
            ('fgm_primary_SIR','strong_primary_SIR','fgm_long_SIR')} == {
                'fgm_primary_SIR':20,'strong_primary_SIR':18,'fgm_long_SIR':5}
    return comparisons, differences


def summaries(individual):
    groups = defaultdict(list)
    for row in individual:
        groups[row['part'],row['D'],row['family'],row['level'],row['endpoint']].append(row)
    rows = []
    for key, group in sorted(groups.items()):
        assert sorted(r['seed'] for r in group)==list(range(20))
        values = np.array([r['SIR_linear_dB'] for r in group])
        rows.append(dict(part=key[0],D=key[1],family=key[2],level=key[3],endpoint=key[4],
                         tau=group[0]['tau'],n=20,SIR_mean_dB=float(values.mean()),
                         SIR_sd_dB=float(values.std(ddof=1)),SIR_median_dB=float(np.median(values)),
                         SIR_min_dB=float(values.min()),SIR_max_dB=float(values.max()),
                         worst_source_min_dB=min(r['worst_source_SIR_dB'] for r in group)))
    return rows


def write_figures(target, summary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'DV800':'#265d9b','DV1600':'#265d9b', 'Keziou_fixed30':'#d97721',
              'Keziou_matched_short':'#297e54','Keziou_matched_long':'#d97721'}
    labels = {'DV800':'Copula-DV (800 updates)','DV1600':'Copula-DV (1600 updates)',
              'Keziou_fixed30':'Keziou (30 updates)', 'Keziou_matched_short':'Keziou (matched time)',
              'Keziou_matched_long':'Keziou (matched time)'}
    fig, axes = plt.subplots(2,3,figsize=(10,6.1),sharex=True,constrained_layout=True)
    for i,d in enumerate((2,5)):
        for j,fam in enumerate(('clayton','gumbel','student_t4')):
            ax=axes[i,j]
            for endpoint in ('DV1600','Keziou_matched_long'):
                rows=sorted((r for r in summary if r['part']=='strong' and r['D']==d and r['family']==fam and r['endpoint']==endpoint), key=lambda r:r['tau'])
                ax.errorbar([r['tau'] for r in rows],[r['SIR_mean_dB'] for r in rows],
                            yerr=[r['SIR_sd_dB'] for r in rows],marker='o',capsize=3,
                            color=colors[endpoint],label=labels[endpoint])
            ax.set(title=f'{fam.replace("student_t4", "Student-t (4 df)").capitalize()}, D = {d}',
                   xlabel="Kendall's tau",ylabel='Linear SIR (dB)',xticks=[.4,.55,.7])
            ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7,loc='best')
    for ext in ('png','pdf'):fig.savefig(target/f'SIR_strong.{ext}',dpi=180)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.5,4.2),constrained_layout=True)
    for endpoint in ('DV800','Keziou_fixed30','Keziou_matched_short'):
        rows=sorted((r for r in summary if r['part']=='fgm' and r['endpoint']==endpoint),key=lambda r:r['tau'])
        ax.plot([r['tau'] for r in rows],[r['SIR_mean_dB'] for r in rows],marker='o',ms=4,
                color=colors[endpoint],label=labels[endpoint])
    ax.set(xlabel="Kendall's tau (FGM: 2 theta / 9)",ylabel='Mean linear SIR (dB)')
    ax.grid(alpha=.2);ax.legend(fontsize=8)
    for ext in ('png','pdf'):fig.savefig(target/f'SIR_FGM.{ext}',dpi=180)
    plt.close(fig)


def write_report(target, summary, tests, audit):
    index = {(r['part'],r['D'],r['family'],r['level'],r['endpoint']):r for r in summary}
    def score(part,d,fam,level,endpoint):
        r=index[part,d,fam,level,endpoint]
        return f"{r['SIR_mean_dB']:.2f} ± {r['SIR_sd_dB']:.2f}"
    lines=['# SIR — Section 3.8 / S6', '',
           'Calcul effectué exclusivement sur les données et séparateurs archivés. Aucun entraînement ni choix supplémentaire d’itéré.', '',
           '## Définition', '',
           'Après le même appariement par corrélation absolue que les scores existants, G = W A_eff. Pour la source i, le signal visé est G_ii S_i et l’interférence est la somme des G_ij S_j pour j différent de i. Les sources sont centrées. Le SIR vaut 10 log10(énergie du signal visé / énergie de cette somme d’interférences).', '',
           'Les termes de covariance entre sources interférentes sont donc conservés. Le signal visé et les interférences peuvent être corrélés : il ne s’agit pas d’une décomposition orthogonale ni d’un renommage du SNR. Cette définition correspond à SIR_linear_dB dans l’étude Exp8. Les scores de chaque cas sont moyennés en dB sur les sources, puis les moyennes et écarts-types ci-dessous sont calculés sur les 20 graines.', '',
           '## Dépendance forte — budget temporel principal', '',
           '| D | Copule | τ | Copula-DV : SIR (dB) | Keziou : SIR (dB) | Différence [IC 95 %] | p Holm | V/D/E |',
           '|---:|---|---:|---:|---:|---:|---:|---:|']
    for t in tests:
        if t['test_family']!='strong_primary_SIR':continue
        d,fam,level=t['D'],t['family'],t['level']
        lines.append(f"| {d} | {fam} | {level:.2f} | {score('strong',d,fam,level,t['first'])} | {score('strong',d,fam,level,t['second'])} | {t['difference_mean']:.2f} [{t['CI95_pointwise_low']:.2f} ; {t['CI95_pointwise_high']:.2f}] | {t['p_Holm']:.3g} | {t['wins']}/{t['losses']}/{t['ties']} |")
    lines += ['', 'Copula-DV est évaluée après 1 600 mises à jour. Keziou utilise le dernier itéré enregistré admissible dans le budget de temps correspondant. Les mêmes points que dans l’analyse publiée sont conservés.', '',
              '## Famille FGM — budget principal', '',
              '| θ | τ | Copula-DV, 800 mises à jour | Keziou, 30 mises à jour | Keziou, temps apparié |',
              '|---:|---:|---:|---:|---:|']
    for level in sorted({r['level'] for r in summary if r['part']=='fgm'}):
        lines.append(f"| {level:g} | {2*level/9:.5f} | {score('fgm',2,'fgm',level,'DV800')} | {score('fgm',2,'fgm',level,'Keziou_fixed30')} | {score('fgm',2,'fgm',level,'Keziou_matched_short')} |")
    lines += ['', '## Prolongation FGM', '',
              '| θ | Copula-DV, 3 200 mises à jour | Keziou, temps apparié | Différence [IC 95 %] | p Holm |',
              '|---:|---:|---:|---:|---:|']
    for t in tests:
        if t['test_family']!='fgm_long_SIR':continue
        level=t['level']
        lines.append(f"| {level:g} | {score('fgm',2,'fgm',level,t['first'])} | {score('fgm',2,'fgm',level,t['second'])} | {t['difference_mean']:.2f} [{t['CI95_pointwise_low']:.2f} ; {t['CI95_pointwise_high']:.2f}] | {t['p_Holm']:.3g} |")
    lines += ['', '## Portée statistique et traçabilité', '',
              'Ces analyses concernent une métrique ajoutée rétrospectivement après la campagne. Le plan SIR a été enregistré avant son calcul. Les tests sont appariés sur 20 graines, bilatéraux, avec intervalles t ponctuels à 95 %. Trois familles de Holm distinctes sont utilisées : 18 comparaisons de dépendance forte, 20 comparaisons FGM principales et cinq comparaisons FGM prolongées. Les familles SNR et Amari préexistantes ne sont pas modifiées. Les résultats ne doivent pas être présentés comme une nouvelle confirmation indépendante.', '',
              'Les 560 jeux de données et les 1 120 ajustements Copula-DV/Keziou sont inclus. Les autres points d’évaluation archivés de ces ajustements figurent dans les CSV. FastICA, les anciens réglages de Keziou et les diagnostics d’écrêtage ne sont pas inclus dans cette analyse supplémentaire.', '',
              f"Les {audit['endpoints']} points d’évaluation reproduisent les scores SNR et Amari archivés. Écart maximal de SNR : {audit['max_SNR_reproduction_error_dB']:.3g} dB. Écart maximal entre les deux calculs indépendants du SIR : {audit['max_SIR_covariance_error_dB']:.3g} dB.", '',
              f"{audit['protected_files_verified']} empreintes contrôlées après calcul, aucune modification. Aucun import de PyTorch et aucune utilisation du GPU. Temps du calcul avant rédaction du rapport : {audit['elapsed_seconds_before_report']:.1f} s.", '',
              '- `individual_sir.csv` : chaque cas, point d’évaluation, SIR moyen et pire source.',
              '- `sir_per_source.csv` : SIR et énergies de chaque source, permutation évaluée.',
              '- `summary_sir.csv` : moyenne, écart-type, médiane, minimum et maximum.',
              '- `paired_differences_sir.csv` et `paired_tests_sir.csv` : différences individuelles, intervalles, victoires et valeurs p.',
              '- `SIR_strong.png/.pdf` et `SIR_FGM.png/.pdf` : figures.',
              '- `audit.json`, `input_manifest.json` et `protocol.json` : vérifications, empreintes et définitions.', '',
              'L’article et le supplément n’ont pas été modifiés.']
    (target/'RAPPORT_SIR.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    begin=time.perf_counter()
    if os.name == 'nt':
        from ctypes import wintypes
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.GetCurrentProcess.restype=wintypes.HANDLE
        kernel.SetPriorityClass.argtypes=[wintypes.HANDLE,wintypes.DWORD]
        if not kernel.SetPriorityClass(kernel.GetCurrentProcess(),0x4000):
            raise ctypes.WinError(ctypes.get_last_error())
    checks=selfchecks()
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    target=BASE/'outputs'/stamp
    target.mkdir(parents=True,exist_ok=False)
    write_json(target/'protocol.json',PROTOCOL)
    jobs=read(CAMPAIGN/'jobs.json')
    assert len(jobs)==560 and len({j['id'] for j in jobs})==560
    protected={}
    def protect(path, expected=None):
        path=Path(path)
        key=relative(path)
        digest=sha(path)
        if expected is not None and digest!=expected:
            raise ValueError('Existing fingerprint mismatch: '+key)
        if key in protected and protected[key]!=digest:
            raise ValueError('Input changed during analysis: '+key)
        protected[key]=digest
        return digest
    for part in ('fgm','strong'):
        lockpath=SOURCE_OUT/'validation'/(part+'.lock.json')
        protect(lockpath)
        lock=read(lockpath)
        for name,digest in lock['code_hashes'].items():protect(ROOT/name,digest)
        protect(CAMPAIGN/'preparation/protected_before.json',lock['archive_manifest_sha256'])
    for name in ('DV_ICA_clean.tex','DV_ICA_clean.pdf','Supplementary_material.tex','Supplementary_material.pdf'):
        protect(ROOT/'R1/SOUMISSION_R1'/name)
    for path in (CAMPAIGN/'jobs.json',BASE/'protocol.json',BASE/'calculate_sir.py',
                 EVIDENCE/'individual.csv',EVIDENCE/'paired_tests.csv',EVIDENCE/'summary.csv'):
        protect(path)
    original={}
    for row in read_csv(EVIDENCE/'individual.csv'):
        if row['origin']=='new':
            assert (row['id'],row['endpoint']) not in original
            original[row['id'],row['endpoint']]=row
    hfgm=helper('sir_fgm_helpers',ROOT/'R1/source_snapshot/experience_2/benchmark_utils.py')
    hstrong=helper('sir_strong_helpers',ROOT/'R1/source_snapshot/experience_4/benchmark_utils.py')
    individual, per_source, numerical_checks=[],[],[]
    max_snr=max_amari=max_cov=max_mix=max_output=0.
    floors=0
    for case_index,job in enumerate(jobs):
        records={}
        for method in ('dv','keziou'):
            result_path=SOURCE_OUT/'results'/job['part']/(job['id']+'_'+method+'.json')
            protect(result_path)
            records[method]=read(result_path)
            assert records[method]['status']=='ok'
        assert records['dv']['dataset_sha256']==records['keziou']['dataset_sha256']
        dataset=ROOT/records['dv']['dataset_path']
        protect(dataset,records['dv']['dataset_sha256'])
        with np.load(dataset,allow_pickle=False) as archive:
            s=np.array(archive['S_np'],dtype=float)
            x=np.array(archive['X_np'],dtype=float)
            a=np.array(archive['A_eff_np'],dtype=float)
        assert s.shape==x.shape==(job['N'],job['D'])
        sc=s-s.mean(0);xc=x-x.mean(0)
        mixerror=float(np.max(np.abs(xc-sc@a.T)))
        max_mix=max(max_mix,mixerror)
        assert mixerror<1e-10
        for method,record in records.items():
            for label,point in record['endpoints'].items():
                if point is None:raise ValueError('Missing endpoint: '+job['id']+' '+label)
                endpoint=label if method=='dv' else 'Keziou_'+label
                ref=original[job['id'],endpoint]
                w=np.array(point['W'],dtype=float)
                y=xc@w.T
                evaluator=hfgm if job['part']=='fgm' else hstrong
                old=evaluator.evaluate_method('',y,w,s,a)
                snr_error=abs(old['SNR(dB)']-float(ref['SNR_dB']))
                amari_error=abs(old['Amari']-float(ref['Amari']))
                assert snr_error<1e-7 and amari_error<1e-10,(job['id'],endpoint,snr_error,amari_error)
                assert int(point['step'])==int(ref['iterations'])
                max_snr=max(max_snr,snr_error);max_amari=max(max_amari,amari_error)
                perm=np.array(old['perm'],dtype=int)
                gain=w[perm]@a
                output_error=float(np.max(np.abs(y[:,perm]-sc@gain.T)))
                max_output=max(max_output,output_error)
                assert output_error<1e-9
                sir,signal,interference,covariance=component_sir(sc,gain)
                assert np.isfinite(sir).all()
                covariance_error=float(np.max(np.abs(sir-covariance)))
                max_cov=max(max_cov,covariance_error)
                assert covariance_error<1e-7
                floor=PROTOCOL['metrics']['numerical_floor_energy']
                floors+=int(np.sum(signal<floor)+np.sum(interference<floor))
                common=dict(id=job['id'],seed=job['seed'],part=job['part'],D=job['D'],
                            family=job['family'],level=job.get('theta',job['tau']),tau=job['tau'],
                            method=method,endpoint=endpoint,iterations=point['step'],seconds=point['seconds'])
                individual.append({**common,'SIR_linear_dB':float(sir.mean()),
                                   'worst_source_SIR_dB':float(sir.min()),
                                   'SNR_archived_dB':float(ref['SNR_dB']),
                                   'Amari_archived':float(ref['Amari']),
                                   'permutation':json.dumps(perm.tolist()),
                                   'dataset_path':relative(dataset),
                                   'result_path':relative(SOURCE_OUT/'results'/job['part']/(job['id']+'_'+method+'.json'))})
                for i in range(job['D']):
                    per_source.append({**common,'source_index':i,'output_row':int(perm[i]),
                                       'SIR_linear_dB':float(sir[i]),'signal_energy':float(signal[i]),
                                       'interference_energy':float(interference[i])})
                numerical_checks.append({**common,'SNR_reproduction_error_dB':snr_error,
                                         'Amari_reproduction_error':amari_error,
                                         'SIR_covariance_error_dB':covariance_error,
                                         'linear_output_error_max':output_error})
        if (case_index+1)%80==0:
            print(f'Checked {case_index+1}/560 datasets; {len(individual)} endpoints',flush=True)
    assert len(individual)==len(original)==2960
    summary=summaries(individual)
    tests,differences=inference(individual)
    for name,rows in [('individual_sir',individual),('sir_per_source',per_source),
                      ('summary_sir',summary),('paired_tests_sir',tests),
                      ('paired_differences_sir',differences),('numerical_checks',numerical_checks)]:
        write_csv(target/(name+'.csv'),rows)
    write_figures(target,summary)
    for name,digest in protected.items():
        if sha(ROOT/name)!=digest:raise ValueError('Protected input changed: '+name)
    assert 'torch' not in sys.modules
    write_json(target/'input_manifest.json',protected)
    audit=dict(status='ok',cases=560,fits=1120,endpoints=len(individual),
               source_scores=len(per_source),summary_rows=len(summary),paired_tests=len(tests),
               protected_files_verified=len(protected),protected_files_changed=0,
               selfchecks=checks,max_SNR_reproduction_error_dB=max_snr,
               max_Amari_reproduction_error=max_amari,max_SIR_covariance_error_dB=max_cov,
               max_centered_mixing_error=max_mix,max_linear_output_error=max_output,
               numerical_floor_activations=floors,torch_imported=False,training_runs=0,
               elapsed_seconds_before_report=time.perf_counter()-begin,
               CPU_process_seconds=time.process_time(),
               python=sys.version,numpy=np.__version__,
               thread_environment={key:os.environ[key] for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')})
    write_json(target/'audit.json',audit)
    write_report(target,summary,tests,audit)
    print(json.dumps({'output':str(target),'audit':audit},ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
