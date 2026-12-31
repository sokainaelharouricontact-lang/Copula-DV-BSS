from pathlib import Path
import json,math,hashlib
import numpy as np
from scipy import stats

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OUT=HERE/'outputs'
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
records=[read(p) for p in sorted((OUT/'results').glob('*.json'))]
assert len(records)==40 and all(r['status']=='ok' for r in records)
rows=[{**e,'origin':r['origin']} for r in records for e in r['endpoints']]
assert len(rows)==80
index={(r['seed'],r['dtype'],r['design']):r for r in rows}
summary=[]
for cohort,seeds in [('all20',range(1830000000,1830000020)),('pilot3',range(1830000000,1830000003)),('new17',range(1830000003,1830000020))]:
    for design in ('fixed30','historical_time_budget'):
        for dtype in ('float64','float32'):
            rr=[index[s,dtype,design] for s in seeds]
            snr=np.array([r['metrics']['SNR_dB'] for r in rr])
            amari=np.array([r['metrics']['Amari'] for r in rr])
            times=np.array([r['selected_seconds'] for r in rr])
            summary.append({'cohort':cohort,'design':design,'dtype':dtype,'n':len(rr),
                'SNR_mean':float(snr.mean()),'SNR_sd':float(snr.std(ddof=1)),'SNR_median':float(np.median(snr)),'SNR_min':float(snr.min()),
                'SNR_ge30':int((snr>=30).sum()),'Amari_mean':float(amari.mean()),'Amari_sd':float(amari.std(ddof=1)),
                'Amari_median':float(np.median(amari)),'Amari_max':float(amari.max()),
                'seconds_mean':float(times.mean()),'seconds_sd':float(times.std(ddof=1)),'seconds_median':float(np.median(times)),
                'steps_mean':float(np.mean([r['step'] for r in rr])),
                'peak_allocated_MiB_max':float(max(r['diagnostic_cost']['peak_allocated_bytes'] for r in rr)/2**20)})
pairs=[]
tests=[]
for design in ('fixed30','historical_time_budget'):
    for seed in range(1830000000,1830000020):
        a=index[seed,'float32',design];b=index[seed,'float64',design]
        pairs.append({'seed':seed,'design':design,'origin':a['origin'],
            'SNR32':a['metrics']['SNR_dB'],'SNR64':b['metrics']['SNR_dB'],
            'delta_SNR':a['metrics']['SNR_dB']-b['metrics']['SNR_dB'],
            'Amari32':a['metrics']['Amari'],'Amari64':b['metrics']['Amari'],
            'delta_Amari':a['metrics']['Amari']-b['metrics']['Amari'],
            'seconds32':a['selected_seconds'],'seconds64':b['selected_seconds'],
            'steps32':a['step'],'steps64':b['step']})
    for metric in ('SNR','Amari'):
        values=np.array([r['delta_'+metric] for r in pairs if r['design']==design])
        mean=float(values.mean());se=float(stats.sem(values));q=float(stats.t.ppf(.975,len(values)-1))
        p=float(stats.ttest_1samp(values,0).pvalue) if se>0 else (1. if mean==0 else 0.)
        tests.append({'design':design,'metric':metric,'contrast':'float32 minus float64','n':len(values),
            'mean_difference':mean,'CI95_low':mean-q*se,'CI95_high':mean+q*se,'p_raw':p,
            'median_difference':float(np.median(values)),'max_abs_difference':float(np.abs(values).max()),
            'positive':int((values>1e-9).sum()),'negative':int((values< -1e-9).sum()),'ties':int((np.abs(values)<=1e-9).sum())})
running=0.
for position,i in enumerate(np.argsort([t['p_raw'] for t in tests])):
    running=max(running,min(1.,(len(tests)-position)*tests[i]['p_raw']))
    tests[i]['p_holm']=running
stability=[]
for seed in range(1830000000,1830000020):
    rr={r['dtype']:r for r in records if r['seed']==seed}
    z32=np.load(ROOT/rr['float32']['trajectory'],allow_pickle=True)
    z64=np.load(ROOT/rr['float64']['trajectory'],allow_pickle=True)
    w32,w64=z32['W'],z64['W']
    err=np.max(np.abs(w32[:31]-w64[:31]),axis=(1,2))
    stability.append({'seed':seed,'W_max_abs_difference_first30':float(err.max()),'W_max_abs_difference_at30':float(err[30]),
        'finite32':bool(np.isfinite(w32).all()),'finite64':bool(np.isfinite(w64).all()),
        'condition32_max':rr['float32']['diagnostic_cost']['max_condition'],
        'condition64_max':rr['float64']['diagnostic_cost']['max_condition']})
sessions=[read(p) for p in (OUT/'sessions').glob('*_end.json')]
from integrity import audit
integrity=audit()
manifest=read(HERE/'inputs_manifest.json')['files']
changed=integrity['scientific_changes']
report={'summary':summary,'paired_differences':pairs,'paired_tests':tests,'stability':stability,
    'completed_session_seconds':sum(s['wall_seconds'] for s in sessions),
    'incomplete_session_wall_time_unavailable':True,
    'external_editorial_audit':integrity,
    'total_fit_seconds_including_reused':sum(r['diagnostic_cost']['wall_seconds'] for r in records),
    'total_fit_seconds_new':sum(r['diagnostic_cost']['wall_seconds'] for r in records if r['origin']=='extension'),
    'new_fits':sum(r['origin']=='extension' for r in records),'reused_fits':sum(r['origin']=='reused_pilot' for r in records),
    'protected_files_checked':len(manifest),'protected_changes':changed,'failures':0}
(OUT/'analysis.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
(OUT/'individual_endpoints.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
lines=['# Keziou-bêta : sensibilité à la précision sur 20 graines', '',
    'Comparaison des mêmes 20 cas et références calibrées, avec initialisation identité et mélange historique. Float32 signifie précision mixte : séparateur et noyaux float32, référence bêta évaluée en float64. Aucun réglage ou séparateur n’est sélectionné selon les sources de test.', '',
    'L’extension a été décidée après examen du pilote de trois graines ; cette analyse est exploratoire. Les six trajectoires bêta du pilote sont réutilisées après contrôle des empreintes, données, budgets, indices temporels et métriques. Les 34 autres trajectoires sont nouvelles. Le matériel et les conventions sont identiques ; les sessions de mesure diffèrent.', '',
    '## Résultats agrégés sur les 20 graines', '',
    '| Évaluation | Précision | SNR moyen ± écart-type (dB) | SNR médian / minimum | Amari moyen | Temps moyen (s) | Mises à jour moyennes |',
    '|---|---|---:|---:|---:|---:|---:|']
for r in summary:
    if r['cohort']=='all20':
        lines.append(f"| {r['design']} | {r['dtype']} | {r['SNR_mean']:.4f} ± {r['SNR_sd']:.4f} | {r['SNR_median']:.4f} / {r['SNR_min']:.4f} | {r['Amari_mean']:.6f} | {r['seconds_mean']:.3f} | {r['steps_mean']:.1f} |")
lines+=['','## Différences appariées : float32 moins float64','','Les IC à 95 % sont ponctuels. Une famille de Holm de quatre tests couvre SNR et Amari aux deux points d’évaluation. Un écart d’Amari positif indique une dégradation, contrairement au SNR. Aucune équivalence n’est déduite d’un résultat non significatif.','','| Évaluation | Métrique | Différence moyenne | IC 95 % | p de Holm | Écart absolu maximal |','|---|---|---:|---|---:|---:|']
for r in tests:
    lines.append(f"| {r['design']} | {r['metric']} | {r['mean_difference']:+.6f} | [{r['CI95_low']:+.6f}, {r['CI95_high']:+.6f}] | {r['p_holm']:.6g} | {r['max_abs_difference']:.6f} |")
for design in ('fixed30','historical_time_budget'):
    lines+=['',f'## Résultats individuels — {design}','','| Graine | Origine | SNR64 | SNR32 | Δ SNR (dB) | Amari64 | Amari32 | Itérations 64 / 32 |','|---:|---|---:|---:|---:|---:|---:|---:|']
    for r in pairs:
        if r['design']==design:
            lines.append(f"| {r['seed']} | {r['origin']} | {r['SNR64']:.5f} | {r['SNR32']:.5f} | {r['delta_SNR']:+.5f} | {r['Amari64']:.6f} | {r['Amari32']:.6f} | {r['steps64']} / {r['steps32']} |")
lines+=['','## Séparation des cohortes','','| Cohorte | Évaluation | Précision | n | SNR moyen | Amari moyen |','|---|---|---|---:|---:|---:|']
for r in summary:
    if r['cohort']!='all20': lines.append(f"| {r['cohort']} | {r['design']} | {r['dtype']} | {r['n']} | {r['SNR_mean']:.5f} | {r['Amari_mean']:.6f} |")
lines+=['','## Coûts, portée et audit','',
    f"Session de reprise complète : {report['completed_session_seconds']:.1f} s. La durée murale exacte de la session interrompue par le contrôle éditorial n’a pas été enregistrée; elle n’est pas incluse ici. Temps cumulé des 34 nouveaux ajustements : {report['total_fit_seconds_new']:.1f} s ; total incluant les six ajustements réutilisés : {report['total_fit_seconds_including_reused']:.1f} s. Aucun échec numérique sur les 40 trajectoires.",'',
    'À 30 itérations, le nombre de mises à jour est identique. À temps égal, le nombre de mises à jour diffère ; les écarts ne mesurent alors pas uniquement l’effet de l’arrondi. Les observations de test servent uniquement à calculer les métriques après ajustement. Les seuils descriptifs et les tests ne définissent pas une règle permettant de sélectionner la meilleure précision pour chaque graine.', '',
    'Les contrôles courts précédents ont montré une parité exacte du calcul dense et du calcul par blocs à précision identique. Cette extension compare les deux précisions par blocs ; elle ne mesure pas séparément le bénéfice temporel du découpage. Elle ne valide pas une référence bêta entièrement float32 et ne constitue pas une preuve de stabilité générale ou de convergence de Keziou.', '',
    f"{integrity['scientific_and_operational_checked']} fichiers scientifiques et opérationnels vérifiés, sans modification scientifique. Les modifications éditoriales externes concomitantes sont archivées séparément; ce diagnostic ne modifie pas les documents. Le verrou initial est conservé avec un amendement du contrôle opérationnel uniquement. Méthodes originales, données, protocole scientifique, anciens résultats, seuils, erreur de validation et arrêt de la campagne des 100 compléments sont conservés.",'',
    'Fichiers : `outputs/analysis.json`, `outputs/individual_endpoints.json`, `outputs/reuse_validation.json`, `outputs/results/`, trajectoires NPZ, protocole et verrou local.']
(HERE/'rapport.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps({'summary':[r for r in summary if r['cohort']=='all20'],'paired_tests':tests,
    'completed_session_seconds':report['completed_session_seconds'],'protected':integrity['scientific_and_operational_checked'],'failures':0},indent=2))
