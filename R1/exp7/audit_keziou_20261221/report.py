from pathlib import Path
import json, csv, statistics, math
from datetime import datetime, timezone

BASE=Path(__file__).resolve().parent
OUT=BASE/'outputs'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def mean(x):return statistics.mean(x)
def sd(x):return statistics.stdev(x) if len(x)>1 else 0.
def pm(x):return f'{mean(x):.2f} ± {sd(x):.2f}'
def write_csv(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def main():
    selected=read(OUT/'selection_frozen.json')
    plan=read(BASE/'protocol.json')
    integrity=read(OUT/'integrity_final.json')
    metric_check=read(OUT/'metrics_independent_check.json')
    bandwidth_check=read(OUT/'bandwidth_derivative_check.json')['checks']
    records=[read(p) for stage in ['development','confirmation'] for p in (OUT/stage).glob('*.json')]
    endpoints=[];trajectories=[]
    for r in records:
        key=dict(stage=r['stage'],D=r['D'],family=r['family'],tau=r['tau'],seed=r['seed'],setting=r['setting']['name'])
        endpoints.append(dict(**key,updates=r['updates'],**r['final'],fit_seconds=r['fit_seconds'],
            diagnostic_seconds=r['postfit_diagnostic_seconds'],**{'objective_'+k:v for k,v in r['oracle_objectives_diagnostic_only'].items()}))
        for k,s in enumerate(r['scores_every_update']):
            trajectories.append(dict(**key,iteration=k,**s,**{f'train_{a}':b for a,b in r['trace'][k].items() if a!='iteration'}))
    write_csv(OUT/'individual_endpoints.csv',endpoints)
    write_csv(OUT/'trajectories.csv',trajectories)
    aggregates=[];pairs=[]
    for stage in ['development','confirmation']:
        rr=[r for r in records if r['stage']==stage]
        for d in plan['dimensions']:
            for fam in plan['families']:
                for setting in sorted({r['setting']['name'] for r in rr}):
                    rows=[r for r in rr if r['D']==d and r['family']==fam and r['setting']['name']==setting]
                    aggregates.append(dict(stage=stage,D=d,family=fam,setting=setting,n=len(rows),
                        SNR_mean=mean([r['final']['SNR_dB'] for r in rows]),SNR_sd=sd([r['final']['SNR_dB'] for r in rows]),
                        Amari_mean=mean([r['final']['Amari'] for r in rows]),fit_seconds_mean=mean([r['fit_seconds'] for r in rows])))
    confirm=[r for r in records if r['stage']=='confirmation']
    for d in plan['dimensions']:
        for fam in plan['families']:
            for seed in plan['confirmation_seeds']:
                a=next(r for r in confirm if r['D']==d and r['family']==fam and r['seed']==seed and r['setting']['name']=='historical')
                b=next(r for r in confirm if r['D']==d and r['family']==fam and r['seed']==seed and r['setting']['name']==selected['setting']['name'])
                pairs.append(dict(D=d,family=fam,seed=seed,historical_SNR=a['final']['SNR_dB'],selected_SNR=b['final']['SNR_dB'],
                    difference_SNR=b['final']['SNR_dB']-a['final']['SNR_dB'],historical_Amari=a['final']['Amari'],selected_Amari=b['final']['Amari'],
                    difference_Amari=b['final']['Amari']-a['final']['Amari'],historical_seconds=a['fit_seconds'],selected_seconds=b['fit_seconds']))
    write_csv(OUT/'aggregate_summary.csv',aggregates)
    write_csv(OUT/'paired_confirmation.csv',pairs)
    checks=read(OUT/'mathematical_checks.json')['checks']
    error=max(e for c in checks for k,v in c.items() if k.endswith('relative_errors') for e in v)
    cfg=selected['setting']
    text=['# Audit ciblé de Keziou — rapport', '',f'Rapport produit le {datetime.now(timezone.utc).isoformat()}.',
        '', '## Ce qui a été exécuté', '',
        '42 ajustements de développement (sept réglages × six cellules, une graine nouvelle), puis 36 ajustements de confirmation (deux réglages × six cellules × trois graines nouvelles). N = 4000, tau = 0,55, générateur historique, départ identité. Aucun entraînement Copula-DV n’a été relancé.',
        '', 'Le choix du réglage utilise l’Amari de développement. Il est figé avant les graines de confirmation. Les scores de confirmation ne choisissent ni les réglages ni les itérés. Tous les scores portent sur les réalisations ajustées ; ce n’est pas une sélection sur validation.',
        '', '## Audit du code et du papier', '',
        f'- Les différences finies du gradient à bandes passantes figées concordent : erreur relative maximale {error:.3g} sur les six contrôles. Le gradient natif de ce dossier reproduit exactement celui de la campagne sur ces contrôles.',
        '- L’équation (10) imprimée de Keziou et al. (2014) et le code historique emploient un ordre des différences qui produit une fonction de survie. Avec Clayton ou Gumbel, l’évaluer contre la copule génératrice directe n’est pas équivalent au même critère utilisant une CDF croissante. Le critère historique en B est cependant égal au critère croissant en −B : le séparateur globalement inversé reste admissible. Il ne s’agit donc pas d’une impossibilité de séparer, mais d’une convention qui affecte le départ et le parcours d’optimisation. Student-t est invariant par cette réflexion globale.',
        '- Le papier emploie un pas constant de 0,1 dans ses exemples numériques. La campagne emploie un pas 1/k^0,8. La première mise à jour est dix fois plus grande que dans le papier. Une durée supplémentaire ne corrige pas nécessairement une trajectoire initiale défavorable.',
        '- Les 360 trajectoires antérieures confirment cette limite pratique : la première mise à jour réduit le SNR dans 223 cas ; le budget long donne un SNR inférieur à celui de la 30e mise à jour dans 286 cas. Ces diagnostics ne sélectionnent aucun itéré et ne suffisent pas à attribuer toute la dégradation au seul pas.',
        '- Les bandes passantes suivent les formules de Silverman du code local. Elles sont recalculées, mais leurs dérivées ne sont pas incluses dans le gradient. L’audit ne certifie pas un gradient total avec adaptation des bandes ni la consistance statistique du critère KDE.',
        f'- Sur douze contrôles numériques à N = 96 (identité et séparateur vrai, six cellules), redifférencier aussi les bandes passantes modifie le gradient de {100*min(r["relative_difference"] for r in bandwidth_check):.1f} % à {100*max(r["relative_difference"] for r in bandwidth_check):.1f} en norme relative. Ce contrôle précise le critère différentié ; il ne quantifie pas la contribution de ce choix aux performances à N = 4000.',
        '- Les tests de densités déjà archivés comparent les densités à des expressions indépendantes et à statsmodels ; les anciens contrôles sur les configurations uniformes de 2014 sont conservés. Cela ne constitue pas une reproduction exacte de toutes les figures ni une certification par les auteurs.',
        '', 'Source primaire : `R1/references/keziou2014.pdf`, p. 321, équations (9)–(11), et exemples numériques p. 323 ; doi:10.1016/j.sigpro.2014.04.017. Audit antérieur : `R1/gumbel_comparators/outputs/keziou_audit_summary.json`.',
        '', '## Réglage figé après développement', '',
        f'Nom : **{cfg["name"]}**. CDF : {cfg["cdf"]} ; pas initial : {cfg["lr"]} ; exposant de décroissance : {cfg["power"]} ; multiplicateur h : {cfg["h"]} ; multiplicateur H : {cfg["H"]}. Développement : 30 mises à jour. Confirmation : 60 mises à jour fixes.',
        '', 'La modification de convention est explicitement séparée du choix des hyperparamètres. Une formulation équivalente conserve la convention historique et utilise −I avec le même pas. Il faut préciser cette initialisation ; on ne doit pas présenter la variante comme le protocole historique inchangé.',
        '', 'L’équivalence des trajectoires est vérifiée avec le réglage retenu : départ I et CDF croissante, ou départ −I et convention historique, donnent des matrices opposées à moins de 1e−12 sur six contrôles de dix mises à jour. Les scores après alignement des signes sont équivalents. Aucun départ FastICA n’est nécessaire. FGM et les copules gaussiennes ont aussi la symétrie par réflexion globale ; cette observation ne remet pas automatiquement en cause les comparaisons FGM des tableaux 3 et 4.',
        '', '| Variante | SNR moyen sur les six cellules de développement | Amari moyen utilisé pour le choix |', '|---|---:|---:|']
    for r in selected['all_settings']:
        text.append(f'| {r["setting"]["name"]} | {r["mean_SNR"]:.2f} | {r["mean_Amari"]:.5f} |')
    text += ['', 'Ces moyennes sont des critères de réglage exploratoires à cellules équipondérées, pas des estimations confirmatoires.', '',
        '## Confirmation sur trois graines nouvelles par cellule', '',
        '| D | Copule | Historique, SNR dB | Réglage retenu, SNR dB | Amari historique → retenu | Victoires SNR |', '|---:|---|---:|---:|---:|---:|']
    for d in plan['dimensions']:
        for fam in plan['families']:
            rows=[r for r in pairs if r['D']==d and r['family']==fam]
            text.append(f'| {d} | {fam} | {pm([r["historical_SNR"] for r in rows])} | {pm([r["selected_SNR"] for r in rows])} | {mean([r["historical_Amari"] for r in rows]):.5f} → {mean([r["selected_Amari"] for r in rows]):.5f} | {sum(r["difference_SNR"]>0 for r in rows)}/3 |')
    wins=sum(r['difference_SNR']>0 for r in pairs)
    amariwins=sum(r['difference_Amari']<0 for r in pairs)
    chosen=[r for r in confirm if r['setting']['name']==cfg['name']]
    below_truth=sum(r['oracle_objectives_diagnostic_only']['final']<r['oracle_objectives_diagnostic_only']['true_separator']-1e-8 for r in chosen)
    log_bytes=(BASE/'development.log').read_bytes()
    log_text=log_bytes.decode('utf-16' if log_bytes.startswith(b'\xff\xfe') else 'utf-8-sig')
    elapsed_start=datetime.fromisoformat(log_text.splitlines()[0].split()[0])
    elapsed_end=datetime.fromisoformat(integrity['utc'])
    wall_minutes=(elapsed_end-elapsed_start).total_seconds()/60
    text += ['',f'Bilan descriptif : {wins}/18 victoires en SNR et {amariwins}/18 en Amari. Toutes les différences individuelles figurent dans `paired_confirmation.csv`.',
        '', '## Diagnostic du critère', '',
        'Les valeurs du critère au séparateur vrai, au séparateur vrai globalement inversé, au départ et à l’itéré final sont conservées dans `individual_endpoints.csv`. Elles sont recalculées avec les bandes passantes de chaque sortie. Une valeur empirique inférieure à celle du vrai séparateur ne prouve ni une meilleure séparation ni une erreur de programmation. Elle peut révéler une limitation du critère estimé. La décomposition entre biais de lissage, erreur d’estimation et optimisation n’est pas identifiée par ce seul pilote.',
        '', f'Pour le réglage retenu, le critère empirique à l’itéré final est inférieur à sa valeur au vrai séparateur dans {below_truth}/18 confirmations. Ce diagnostic utilise les sources uniquement après l’ajustement.',
        '', '## Coûts et portée', '',
        f'Temps cumulé des ajustements instrumentés : {sum(r["fit_seconds"] for r in records)/60:.2f} min. Diagnostics après ajustement : {sum(r["postfit_diagnostic_seconds"] for r in records)/60:.2f} min. Les temps incluent les vérifications de critère internes et ne remplacent pas les temps non instrumentés de la comparaison originale.',
        '', f'Durée écoulée entre le premier essai de développement et la vérification finale : {wall_minutes:.2f} min, interruptions entre phases incluses.',
        '', 'Cette recherche bornée ne démontre pas un réglage optimal. Elle ne couvre que tau = 0,55 et trois graines de confirmation par cellule, sans test d’hypothèse confirmatoire. Un éventuel nouveau tableau comparatif demanderait un protocole figé et une campagne indépendante ; il ne faut pas remplacer seulement les lignes défavorables de l’ancienne campagne.',
        '', '## Intégrité et fichiers', '',
        f'Les 78 SNR et indices d’Amari finaux sont recomputés indépendamment depuis les séparateurs sauvegardés : écart maximal de SNR {metric_check["max_SNR_abs_error"]:.3g} dB, et d’Amari {metric_check["max_Amari_abs_error"]:.3g}. La sélection est antérieure à tous les ajustements de confirmation.',
        '',
        f'{integrity["protected_files_verified"]} fichiers sur {integrity["protected_files_total"]} ont les mêmes empreintes avant et après. Les fichiers de calcul, méthodes originales, protocoles et 720 résultats JSON antérieurs sont inchangés. Cet audit n’a écrit que dans son propre dossier.',
        '', 'Le contrôle global a interrompu la clôture automatique après le 78e ajustement : le manuscrit DV_ICA_clean.tex a changé pendant les calculs (horodatage observé : 2026-12-21 19:28:34 UTC). Aucune commande de cet audit ne l’a modifié ; l’auteur de cette modification n’est pas identifié ici. Son contenu est conservé. La vérification documentaire complète ne peut donc pas être certifiée. Le message d’erreur complet reste dans confirmation.log et les anciennes/nouvelles empreintes dans integrity_final.json.',
        '', 'L’analyse des résultats terminés a été effectuée en lecture seule après vérification séparée de tous les fichiers de calcul. Le verrou et les empreintes initiaux n’ont pas été remplacés et aucun entraînement n’a été repris.',
        '', '- `protocol.json` : plan de la recherche bornée.', '- `outputs/mathematical_checks.json` : contrôles numériques.',
        '- `outputs/selection_frozen.json` : décision et empreintes avant confirmation.',
        '- `outputs/individual_endpoints.csv`, `aggregate_summary.csv`, `paired_confirmation.csv`, `trajectories.csv` : tous les résultats.',
        '- `outputs/development/` et `outputs/confirmation/` : résultats JSON et matrices de chaque itéré.',
        '- `outputs/integrity_final.json` et `protected_before.json` : vérification des fichiers protégés.',
        '- `outputs/archive_trajectories_summary.csv` : diagnostic des 360 trajectoires antérieures, sans nouveau calcul de séparation.',
        '- `outputs/confirmation_snr.png` et `confirmation_amari.png` : trajectoires de confirmation, avec versions PDF.',
        '- `outputs/metrics_independent_check.json` : vérification indépendante des scores et SNR par source.',
        '- `outputs/bandwidth_derivative_check.json` : dérivées avec bandes figées ou redifférenciées.',
        '']
    (BASE/'RAPPORT_AUDIT_KEZIOU.md').write_text('\n'.join(text),encoding='utf-8')
    print('\n'.join(text[text.index('## Confirmation sur trois graines nouvelles par cellule'):text.index('## Diagnostic du critère')]))

if __name__=='__main__':main()
