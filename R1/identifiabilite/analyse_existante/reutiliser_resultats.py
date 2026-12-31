from __future__ import annotations

import os
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
import sys
sys.dont_write_bytecode = True
import csv
import hashlib
import html
import json
import math
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
AB = ROOT / 'R1/exp2/r41_finalisation_v2/outputs/delivery/20261209T155950_825556'
D = ROOT / 'R1/exp2/r41d_statistiques/outputs/20261209T125050_839663'
ORIGIN = ROOT / 'R1/exp2/origine_snr_signes_multistart/outputs/analysis/20261208T134017_608585'
INPUTS = {}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_csv(p):
    p = Path(p)
    INPUTS[str(p.relative_to(ROOT)).replace('\\', '/')] = sha(p)
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def load_json(p):
    p = Path(p)
    INPUTS[str(p.relative_to(ROOT)).replace('\\', '/')] = sha(p)
    return json.loads(p.read_text(encoding='utf-8-sig'))


def numeric(x):
    if x is None or x == '':
        return None
    if isinstance(x, (int, float)):
        return x
    if x in ('True', 'False'):
        return x == 'True'
    try:
        return float(x)
    except (TypeError, ValueError):
        return x


def select(rows, fields):
    return [{k: numeric(row[k]) for k in fields} for row in rows]


def describe(values):
    a = [float(x) for x in values]
    return dict(n=len(a), mean=statistics.mean(a), sample_sd=statistics.stdev(a) if len(a)>1 else 0,
                median=statistics.median(a), minimum=min(a), maximum=max(a))


def fgm_kl(theta_p, theta_q, n):
    x, w = np.polynomial.legendre.leggauss(n)
    product = x[:, None] * x[None, :]
    p = 1. + theta_p * product
    q = 1. + theta_q * product
    return float(np.sum((w[:, None] * w[None, :] / 4.) * p * np.log(p / q)))


def dump(path, obj):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def display(value):
    if value is None:
        return '—'
    if isinstance(value, bool):
        return 'oui' if value else 'non'
    if isinstance(value, float):
        if value == 0:
            return '0'
        if abs(value) < .001:
            return f'{value:.3e}'
        return f'{value:.5g}'
    return str(value)


def table(rows, fields, labels=None):
    labels = labels or fields
    header = ''.join('<th>' + html.escape(x) + '</th>' for x in labels)
    body = ''.join('<tr>' + ''.join('<td>' + html.escape(display(r.get(k))) + '</td>' for k in fields) + '</tr>' for r in rows)
    return '<div class="scroll"><table><thead><tr>' + header + '</tr></thead><tbody>' + body + '</tbody></table></div>'


def main():
    assert sys.version_info[:2] == (3, 10), 'Use the archived Python 3.10 environment.'
    started = time.perf_counter()
    out = BASE / 'outputs' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)

    ab_summary = load_csv(AB / 'summary.csv')
    primary = [r for r in ab_summary if r['criterion'] == 'KL30']
    assert len(primary) == 12 and all(int(r['n']) == 20 for r in primary)
    ab_fields = ['panel', 'label', 'n', 'SNR_dB_mean', 'SNR_dB_std', 'Amari_mean', 'SNR_dB_min',
                 'successes', 'regret_mean', 'best_SNR_selected', 'operational_seconds_median']
    primary = select(primary, ab_fields)
    individuals = [r for r in load_csv(AB/'individual_metrics.csv') if r['criterion']=='KL30']
    assert len(individuals) == 240
    individuals = [{k: numeric(v) for k,v in r.items()} for r in individuals]
    by = {(int(r['seed']), r['target'], r['strategy']): r for r in individuals}

    stats_all = load_csv(AB/'paired_tests_Holm.csv')
    stats = [r for r in stats_all if r['metric']=='SNR_dB']
    stat_fields = ['panel','contrast','role','n','mean_difference','CI95_low','CI95_high','wins_first','ties','losses_first',
                   'Holm_family','family_size','p_primary_Holm','p_Holm_all_outcomes_panel']
    stats = select(stats, stat_fields)

    basins = select(load_csv(ORIGIN/'basin_summary.csv'),
                    ['arm','angle','n','SNR_mean','SNR_std','Amari_mean','successes_SNR30','success_rate_SNR30','wilson95_low','wilson95_high'])
    ablations = [{k:numeric(v) for k,v in r.items()} for r in load_csv(ORIGIN/'ablation_summary.csv')]
    landscape = [{k:numeric(v) for k,v in r.items()} for r in load_csv(AB/'landscape_check_descriptive_CI.csv')]

    latent = [r for r in load_csv(D/'primary_summary.csv') if r['cohort']=='confirmation' and r['strategy']=='fastica' and r['criterion']=='KL30']
    latent_fields = ['algorithm','target','n','SNR_mean','SNR_std','Amari_mean','regret_mean','best_count','regret_median','regret_max','cold_total_seconds_median']
    latent = select(latent, latent_fields)
    latent_stats = [r for r in load_csv(D/'paired_tests_Holm.csv') if r['cohort']=='confirmation' and r['strategy']=='fastica' and r['metric']=='SNR_dB']
    latent_stats = select(latent_stats, ['contrast','n','mean_difference','CI95_low','CI95_high','wins_first','ties','losses_first','Holm_family_size','p_t_Holm','p_t_Holm_all_groups'])
    kendall = [{k:numeric(v) for k,v in r.items()} for r in load_csv(D/'source_Kendall_summary.csv') if r['cohort']=='confirmation']

    gradients = load_csv(ROOT/'R1/outputs/reference/summary.csv')
    grad_aggregate = []
    for batch, mode in sorted({(int(r['batch']),r['reference_mode']) for r in gradients}):
        part = [r for r in gradients if int(r['batch'])==batch and r['reference_mode']==mode]
        grad_aggregate.append(dict(batch=batch, reference_mode=mode, angle_seed_cells=len(part),
            angles=len({r['angle_degrees'] for r in part}), seeds=len({r['seed'] for r in part}),
            mean_abs_objective_bias=statistics.mean(abs(float(r['objective_bias'])) for r in part),
            mean_gradient_rmse=statistics.mean(float(r['gradient_rmse']) for r in part),
            mean_abs_gradient_bias=statistics.mean(abs(float(r['gradient_bias'])) for r in part),
            mean_gradient_sd=statistics.mean(float(r['gradient_sd']) for r in part)))
    analytic = load_json(ROOT/'R1/outputs/reference/analytic_validation.json')
    conditioning = [{k:numeric(v) for k,v in r.items()} for r in load_csv(ROOT/'R1/remaining/outputs/tables/conditioning_frequency.csv') if r['D']=='2']
    normalization = [{k:numeric(v) for k,v in r.items()} for r in load_csv(ROOT/'R1/remaining/outputs/tables/normalization_summary.csv') if r['D']=='2']

    calibration = [r for r in load_csv(AB/'calibration_candidates.csv') if r['family']=='fgm']
    assert len(calibration)==20 and len({r['seed'] for r in calibration})==20
    quality = load_csv(AB/'reference_quality_individual.csv')
    quality = {(int(r['seed']),r['target']):r for r in quality}
    bound_rows = []
    for r in calibration:
        seed, theta = int(r['seed']), float(r['parameter'])
        assert abs(theta)<1
        eps = max(abs(math.log((1+theta)/1.9)),abs(math.log((1-theta)/.1)))
        exacts = {n:fgm_kl(.9,theta,n) for n in (64,128,256)}
        reverse = fgm_kl(theta,.9,256)
        histogram_delta = float(quality[seed,'fgm_estimated']['KL30'])-float(quality[seed,'fgm_exact']['KL30'])
        assert abs(histogram_delta) <= eps + 1e-12
        assert exacts[256] >= -1e-14 and exacts[256] <= eps + 1e-12
        oracle = next(x for x in individuals if int(x['seed'])==seed and x['target']=='fgm_exact' and x['panel']=='b')
        estimated = next(x for x in individuals if int(x['seed'])==seed and x['target']=='fgm_estimated' and x['panel']=='b')
        bound_rows.append(dict(seed=seed,theta_hat=theta,theta_error=theta-.9,
            epsilon_log_density_uniform=eps,conditional_upper_bound_eta0=2*eps,
            KL_true_reference_to_estimated_reference=exacts[256],
            KL_estimated_reference_to_true_reference=reverse,
            KL_quad_error_64_128=abs(exacts[64]-exacts[128]),
            KL_quad_error_128_256=abs(exacts[128]-exacts[256]),
            heldout_histogram_KL30_change=histogram_delta,
            observed_value_bound_respected=True,
            test_SNR_estimated_minus_exact=estimated['SNR_dB']-oracle['SNR_dB'],
            test_Amari_estimated_minus_exact=estimated['Amari']-oracle['Amari'],
            optimization_eta_certified=False))
    bound_summary = {k:describe(r[k] for r in bound_rows) for k in
                     ('theta_hat','epsilon_log_density_uniform','conditional_upper_bound_eta0',
                      'KL_true_reference_to_estimated_reference','heldout_histogram_KL30_change',
                      'test_SNR_estimated_minus_exact')}
    bound_summary['maximum_quadrature_128_256_difference'] = max(r['KL_quad_error_128_256'] for r in bound_rows)
    bound_summary['interpretation'] = ('The log-density bound is exact for ideal FGM copulas; quadrature computes their KL. '
        'No optimization error eta has been certified for trained separators. The eta=0 column is a conditional scale, '
        'not an achieved recovery bound. Histogram values do not certify continuous KL or neural DV gradients.')

    links = [
        dict(claim='Identifiabilité locale du modèle Laplace/tanh à cible exacte', evidence='Hypothèses analytiques de support à vérifier dans la note théorique ; aucune estimation ne remplace cette vérification.', limitation='Une archive finie et des quantiles tronqués ne sont pas la population continue.'),
        dict(claim='Attraction de l’entraînement autour du vrai séparateur', evidence='Basins : 20 degrés, quantiles 20/20 et rangs 18/20 au seuil 30 dB ; 30 degrés, 0/20 dans les deux bras.', limitation='Directions testées seulement ; aucune garantie uniforme dans une boule ni rayon théorique.'),
        dict(claim='Robustesse à la calibration du paramètre FGM', evidence='20 paramètres individuels ; epsilon uniforme calculable et KL de référence par quadrature contrôlée.', limitation='La borne 2 epsilon + eta reste conditionnelle, eta n’étant pas certifié. Pas de conversion démontrée en SNR.'),
        dict(claim='Robustesse à une autre famille au même Kendall', evidence='20 graines, 4 références × 2 initialisations ; statistiques appariées et correction de Holm archivées.', limitation='Une famille erronée ne remplit pas l’hypothèse de cible exacte ; la perte gaussienne persiste.'),
        dict(claim='Vrai séparateur minimum local du critère empirique', evidence='Paysages KL30 et contrôle indépendant ; FGM min−vrai : IC contenant zéro.', limitation='Le diagnostic ne démontre pas la localisation du minimum de la KL continue ni celle du critère neuronal.'),
        dict(claim='Gradient DV pertinent pour la KL', evidence='Contrôle gaussien analytique, 13 angles × 3 critiques, plusieurs batches, références partagées et indépendantes.', limitation='Les sources conjointement gaussiennes sont non identifiables ; biais observés non nuls ; extrapolation au benchmark FGM non démontrée.'),
        dict(claim='Absence de dégénérescence du séparateur', evidence='Ablation D2 : zéro quasi-singularité observée sur 20 graines dans chaque condition.', limitation='Zéro observation ne prouve pas un risque nul ; borne supérieure IC95 environ 0,168 pour 0/20.'),
        dict(claim='Extension au facteur latent', evidence='Confirmation appariée, mêmes références DV/Keziou, Kendall réel, coûts, regrets et Holm disponibles.', limitation='Deux sources non bornées et copule approximée : hors résultat de bande. Paramétrique faible ; DV bêta versus Keziou bêta non significatif après Holm.')
    ]
    payload = dict(created_utc=datetime.now(timezone.utc).isoformat(), root=str(ROOT),
        no_training=True, GPU_used=False, existing_results_not_modified=True,
        primary_AB=primary, individual_AB=individuals, paired_AB=stats,
        paired_AB_all_metrics=[{k:numeric(v) for k,v in r.items()} for r in stats_all],
        basins=basins, ablations=ablations, independent_landscape_check=landscape,
        latent_confirmation=latent, latent_paired=latent_stats, source_Kendall=kendall,
        gaussian_gradient_aggregation=grad_aggregate, analytic_validation=analytic,
        conditioning_D2=conditioning, normalization_D2=normalization,
        calibration_bounds_individual=bound_rows, calibration_bounds_summary=bound_summary,
        claim_evidence_limitations=links,
        statistics_scope='Reuse existing tests unchanged. A: 69 continuous tests. B: 18 continuous tests. Latent: 22 per group, 66 sensitivity. No new significance test or pooled cross-protocol comparison.',
        independent_new_work='Numerical FGM reference KL quadrature and log-ratio bounds only; no new fit or source generation.')
    dump(out/'resultats_reutilises.json',payload)
    dump(out/'bornes_calibration_individuelles.json',bound_rows)

    title='Identifiabilité — preuves expérimentales réutilisées'
    doc=['<!doctype html><html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
         '<title>'+title+'</title><style>body{font:16px/1.5 system-ui,sans-serif;color:#172334;background:#f5f7fa;margin:0}main{max-width:1320px;margin:auto;padding:32px}h1{font-size:30px}h2{margin-top:38px;font-size:23px}.box{background:#e7effb;border-left:5px solid #315b99;padding:16px}.warn{background:#fff3da;border-left:5px solid #c38419;padding:16px}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-size:14px;background:white}th,td{padding:10px;border:1px solid #d7dfe8;text-align:left;vertical-align:top}th{background:#e7edf4}code{font-size:14px}small{color:#526276}a{color:#205b9b}</style><main>',
         '<h1>'+title+'</h1>',
         '<p class="box">Analyse autonome des archives, sans nouvel entraînement ni GPU. Les résultats défavorables sont conservés. Les seuls nouveaux calculs sont des agrégations, des bornes de rapport de densités et des intégrales FGM sur CPU.</p>',
         '<h2>Correspondance entre affirmations, preuves et limites</h2>',
         table(links,['claim','evidence','limitation'],['Affirmation','Éléments disponibles','Limite explicite']),
         '<h2>Benchmark et nouvelles confirmations : critères KL30 figés</h2>',
         '<p>A : mauvaise spécification, graines de développement. B : 20 nouvelles graines de confirmation avec calibration externe. Ne pas fusionner ces cohortes ni les confondre avec le benchmark publié.</p>',
         table(primary,ab_fields,['Partie','Configuration','n','SNR moyen','Écart-type','Amari','SNR min','Succès ≥30 dB','Regret moyen','Meilleur SNR choisi','Temps médian (s)']),
         '<h2>Différences appariées archivées</h2><p>IC ponctuels à 95 %. Les p corrigées restent celles des familles prévues dans les protocoles ; aucune correction réduite aux seules lignes affichées.</p>',
         table(stats,['panel','contrast','mean_difference','CI95_low','CI95_high','wins_first','ties','losses_first','family_size','p_primary_Holm'],['Partie','Contraste','Δ SNR','IC bas','IC haut','Victoires','Égalités','Défaites','Famille Holm','p Holm']),
         '<h2>Calibration FGM : contrôle exact de la perturbation de référence</h2>',
         '<p>Pour θ₀=0,9 et |θ̂|&lt;1, epsilon = max(|log((1+θ̂)/1,9)|, |log((1−θ̂)/0,1)|) est exactement le supremum du log-rapport des densités FGM. Chaque θ̂ provient des seules données de calibration autorisées.</p>',
         '<p class="warn">La colonne « 2 epsilon » illustre la borne conditionnelle au cas eta=0. L’erreur d’optimisation eta des séparateurs entraînés n’est pas certifiée. Ce tableau ne donne donc ni garantie de SNR, ni preuve de convergence du réseau. La KL entre deux références ne mesure pas la KL de la copule des sorties du séparateur.</p>',
         table(bound_rows,['seed','theta_hat','epsilon_log_density_uniform','conditional_upper_bound_eta0','KL_true_reference_to_estimated_reference','KL_quad_error_128_256','heldout_histogram_KL30_change','test_SNR_estimated_minus_exact'],['Graine','θ̂','epsilon','2 epsilon','KL FGM(.9)||FGM(θ̂)','Écart quadrature 128/256','Δ KL30 données indépendantes','Δ SNR estimée−exacte']),
         '<p>Écart maximal quadrature 128/256 : '+display(bound_summary['maximum_quadrature_128_256_difference'])+' nat. Les variations observées de KL30 respectent la borne de valeur pour les 20 cas, sans démontrer une borne uniforme pour le critère DV neuronal.</p>',
         '<h2>Bassin empirique et ablations historiques</h2>',
         '<p>Les angles définissent des perturbations oracle de diagnostic. Le vrai séparateur et les SNR ne servent pas à la sélection pratique. Les essais ne démontrent pas une attraction uniforme dans toute une boule.</p>',
         table(basins,['arm','angle','n','SNR_mean','SNR_std','successes_SNR30','wilson95_low','wilson95_high'],['Génération','Angle','n','SNR moyen','Écart-type','Succès ≥30 dB','Wilson bas','Wilson haut']),
         table(ablations,['test','split','n','SNR_mean','SNR_std','Amari_mean','seconds_median']),
         '<h2>Minima de paysage : contrôle indépendant</h2>',
         '<p>Critère en histogrammes KL30, pas KL exacte ni objectif neuronal DV. Le minimum retenu sur un jeu diagnostic est évalué sur un autre jeu. Pour FGM, AMH et gaussienne, l’IC du contraste minimum−vrai contient zéro.</p>',
         table(landscape,['reference','mean_check_difference_min_minus_true','pointwise_CI95_low','pointwise_CI95_high','lower_on_check','ties','higher_on_check']),
         '<h2>Objectif et gradient : diagnostic gaussien analytique existant</h2>',
         '<p>Le même critique gelé est comparé sous deux constructions de référence. Les erreurs ci-dessous agrègent les cellules angle/graine, pas une nouvelle campagne. La moyenne des RMSE n’est pas une RMSE calculée sur toutes les réalisations brutes.</p>',
         table(grad_aggregate,['batch','reference_mode','angles','seeds','mean_abs_objective_bias','mean_gradient_rmse','mean_abs_gradient_bias','mean_gradient_sd']),
         '<p>Erreur maximale gradient analytique/différences finies : '+display(analytic['analytic_gradient_vs_central_difference_max_error'])+'. Ceci vérifie la référence analytique ; les écarts non nuls du gradient appris restent visibles.</p>',
         '<h2>Normalisation et quasi-singularité, D=2</h2>',
         table(normalization,['normalize_rows','n_results','SNR(dB)_mean','SNR(dB)_sd','SNR(dB)_minimum','SNR(dB)_p10','sigma_min_B_minimum','condition_B_mean']),
         table(conditioning,['normalize_rows','n','near_singular_count','numerical_rank_loss_count','near_singular_count_rate_ci95_high']),
         '<h2>Facteur latent : limites de généralisation conservées</h2>',
         table(latent,latent_fields),
         table(kendall,['split','seeds','tau_mean','tau_std','tau_min','tau_max']),
         table(latent_stats,['contrast','mean_difference','CI95_low','CI95_high','wins_first','ties','losses_first','Holm_family_size','p_t_Holm','p_t_Holm_all_groups']),
         '<p class="warn">Le facteur latent ne satisfait pas l’hypothèse de bande. La comparaison DV bêta/Keziou bêta ne démontre pas de supériorité après correction de Holm. Le regret de sélection reste un diagnostic a posteriori, sans sélection sur le SNR de test.</p>',
         '<h2>Traçabilité</h2><p>Les chemins et empreintes de toutes les entrées figurent dans <a href="audit.json">audit.json</a>. Les valeurs individuelles et agrégées figurent dans <a href="resultats_reutilises.json">resultats_reutilises.json</a>. Les résultats sont reproduits par le script situé deux niveaux au-dessus de ce dossier.</p>',
         '</main></html>']
    with (out/'rapport_reutilisation.html').open('x',encoding='utf-8') as f:
        f.write('\n'.join(doc))

    txt = [title, 'Aucun entraînement ; aucune utilisation GPU ; fichiers sources en lecture seule.', '',
           'NOUVEAU CALCUL : BORNES DE CALIBRATION', json.dumps(bound_summary,ensure_ascii=False,indent=2), '',
           'GRADIENTS GAUSSIENS RÉAGRÉGÉS', json.dumps(grad_aggregate,ensure_ascii=False,indent=2), '',
           'CORRESPONDANCE THÉORIE / EXPÉRIENCE']
    for r in links:
        txt.extend([r['claim'],'Preuve : '+r['evidence'],'Limite : '+r['limitation'],''])
    txt += ['Les tableaux complets et valeurs individuelles sont dans resultats_reutilises.json.',
            'Le rapport HTML contient les tableaux comparatifs et les mises en garde.',
            'Aucune preuve de contrôle de eta ni de l’erreur neuronale uniforme n’est déduite des archives.']
    with (out/'rapport_reutilisation.txt').open('x',encoding='utf-8') as f:
        f.write('\n'.join(txt)+'\n')

    changes = [p for p,h in INPUTS.items() if sha(ROOT/p)!=h]
    assert not changes, 'Source hashes changed during analysis: '+str(changes)
    dump(out/'audit.json',dict(ok=True,python=sys.version,executable=sys.executable,numpy=np.__version__,
        elapsed_seconds=time.perf_counter()-started,files=INPUTS,changed_sources=changes,
        training_calls=0,GPU_used=False,quadrature_orders=[64,128,256],
        quadrature_max_abs_refinement_error=bound_summary['maximum_quadrature_128_256_difference'],
        script_sha256=sha(__file__),outputs={p.name:sha(p) for p in out.iterdir() if p.is_file()},
        caveat='Audit of these selected inputs only, not a revalidation of all historical campaign locks.'))
    print(json.dumps(dict(ok=True,output=str(out),input_count=len(INPUTS),
                          epsilon=bound_summary['epsilon_log_density_uniform'],
                          KL_reference=bound_summary['KL_true_reference_to_estimated_reference'],
                          max_quad_error=bound_summary['maximum_quadrature_128_256_difference']),ensure_ascii=False))


if __name__ == '__main__':
    main()
