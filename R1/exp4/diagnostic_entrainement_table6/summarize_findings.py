from pathlib import Path
import csv
import hashlib
import html
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE=Path(__file__).resolve().parent
OUT=BASE/'outputs'
ANALYSIS=OUT/'analysis'


def read_csv(name):
    with (ANALYSIS/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


summary=read_csv('summary.csv')
steps=read_csv('all_training_steps.csv')
checks=read_csv('all_checkpoint_evaluations.csv')
audit=json.loads((ANALYSIS/'audit_final.json').read_text(encoding='utf-8'))
assert all(hashlib.sha256((ANALYSIS/k).read_bytes()).hexdigest()==v for k,v in audit['files'].items())
assert len(steps)==4800 and len(checks)==246 and len(summary)==6
for seed in range(3):
    for target in ('FGM','Gaussian'):
        rows=[r for r in steps if int(r['seed'])==seed and r['target']==target]
        assert [int(r['epoch']) for r in rows]==list(range(1,801))
        with np.load(OUT/'runs'/f'{seed}_{target}'/'separator_history.npz') as data:
            assert np.array_equal(data['original_loss'],[float(r['DV_training_pre_update']) for r in rows])
            assert np.array_equal(data['B'][-1].astype(float),data['final_W'])
        assert all(float(r['learning_rate_used'])==(.001 if int(r['epoch'])<=300 else .0001) for r in rows)


def checkpoint(seed,target,epoch):
    return next(r for r in checks if int(r['seed'])==seed and r['target']==target and int(r['epoch'])==epoch)


def f(row,key):
    return float(row[key])


lines=[
    '# Lecture du diagnostic d’entraînement — Tableau 6',
    '',
    'Les six exécutions utilisent la fonction originale, les données et les matrices historiques, le départ identité et les budgets inchangés. Elles reproduisent les SNR archivés avec un écart maximal inférieur à 5 × 10⁻¹¹ dB. L’observateur a été vérifié sans effet sur les poids, pertes et états aléatoires dans les deux tests courts de parité.',
    '',
    '## Résultats finaux reproduits',
    '',
    '| Graine | FGM : SNR final | Gaussienne : SNR final |',
    '|---|---:|---:|']
for seed in range(3):
    a=next(r for r in summary if int(r['seed'])==seed and r['target']=='FGM')
    b=next(r for r in summary if int(r['seed'])==seed and r['target']=='Gaussian')
    lines.append(f'| {seed} | {f(a,"SNR_dB"):.2f} dB | {f(b,"SNR_dB"):.2f} dB |')
lines += [
    '', '## Une bonne séparation peut être atteinte puis dégradée', '',
    'Le checkpoint200 était prévu dans le protocole. Pour les graines1 et2 avec la gaussienne, les deux sources dépassent30dB à cette étape, puis se dégradent avant la fin. Cette observation ne provient donc pas uniquement d’un pic artificiellement élevé du SNR moyen.',
    '', '| Graine | Étape | SNR moyen | SNR de la moins bonne source | Amari |',
    '|---|---:|---:|---:|---:|']
for seed in (1,2):
    for epoch in (200,800):
        r=checkpoint(seed,'Gaussian',epoch)
        lines.append(f'| {seed} | {epoch} | {f(r,"train_SNR_dB"):.2f} | {f(r,"train_worst_source_SNR_dB"):.2f} | {f(r,"train_Amari"):.5f} |')
lines += [
    '',
    'La dégradation de ces deux trajectoires commence avant la baisse du taux d’apprentissage à300. On ne peut donc pas l’attribuer uniquement à ce changement de taux. La graine0 suit une autre trajectoire : après une dégradation initiale, le SNR s’améliore progressivement jusqu’à26,38dB. Les trois trajectoires ne doivent pas être décrites comme un mécanisme temporel identique.',
    '', '## Ce que montre le critère indépendant', '',
    'Au checkpoint200, les sorties gaussiennes des graines1 et2 ont une KL vers la référence gaussienne légèrement inférieure à celle du vrai séparateur, alors que leur KL vers la vraie copule FGM est supérieure. Le signe gaussien est négatif aux quatre résolutions10/20/30/40. Il s’agit d’un constat sur ces sorties et ces données de contrôle, sans test confirmatoire supplémentaire ni preuve de minimum de population.',
    '', '| Graine | ΔKL10 gaussienne | ΔKL20 | ΔKL30 | ΔKL40 | ΔKL30 FGM |',
    '|---|---:|---:|---:|---:|---:|']
for seed in (1,2):
    r=checkpoint(seed,'Gaussian',200)
    values=[f(r,f'excess_KL{b}_Gaussian') for b in (10,20,30,40)]
    assert all(v<0 for v in values)
    lines.append('| '+str(seed)+' | '+' | '.join(f'{v:.6f}' for v in values)+f' | {f(r,"excess_KL30_FGM"):.6f} |')
lines += [
    '',
    'Aux derniers checkpoints, cette propriété n’est pas uniforme : la graine0 reste négative aux quatre résolutions; pour les graines1 et2 le signe dépend de la résolution. L’éloignement final ne s’explique donc pas entièrement par une amélioration monotone de la KL gaussienne. La DV du critique sauvegardé devient parfois négative, ce qui reste possible pour un critique non optimal et une évaluation finie; cela ne prouve pas à lui seul un bug ni un biais particulier.',
    '', '## Vérifications et limites', '',
    f'- Les six matrices restent bien conditionnées : maximum de cond(B)={max(f(r,"maximum_condition_number") for r in summary):.4f}. Aucun effondrement vers une matrice singulière n’est observé.',
    f'- Les normes maximales de gradient sont {max(f(r,"max_gradient_raw") for r in summary):.4f} pour B et {max(f(r,"max_critic_gradient_raw") for r in summary):.4f} pour le critique, sous le seuil5 : l’écrêtage des gradients ne s’active pas dans ces six exécutions.',
    '- Aucun score négatif du batch d’entraînement enregistré n’atteint le seuil de clipping. Les évaluations indépendantes ne montrent aucun clipping des scores positifs ou négatifs. Les activations positives de chaque batch d’entraînement n’ont pas été enregistrées séparément.',
    '- FGM n’est pas parfaitement monotone non plus : les graines1 et2 perdent de la précision après certains états transitoires, tout en terminant au-dessus de la gaussienne. Ce résultat est conservé dans les figures et les trajectoires complètes.',
    '- Le SNR moyen peut avoir de très grands pics lorsqu’une composante est presque exactement récupérée. Pour la graine0, le pic initial sous gaussienne dépasse39dB mais la moins bonne source n’atteint que12,65dB. Il ne correspond pas à une bonne séparation des deux sources.',
    '- Les huit répétitions de gradient sont des batches conditionnels à un critique fixe, pas huit répétitions de l’expérience. Elles ne démontrent pas un biais par rapport au gradient de population.',
    '- Trois graines exploratoires et des comparaisons de critères discrétisés ne constituent pas une attribution causale des13,40dB sur les20 cas. Le diagnostic local précédent (20 graines) reste conservé avec son résultat non significatif pour le déplacement gaussien moyen.',
    '', '## Conclusion utilisable', '',
    'Dans ces trajectoires, une référence gaussienne à Kendall identique peut attribuer un critère favorable à des sorties qui reproduisent moins fidèlement les sources FGM. Deux trajectoires atteignent une bonne séparation puis s’en éloignent, ce qui écarte un simple échec systématique du départ identité comme explication unique. Les effets de mauvaise spécification et de l’optimisation avec un critique fini ne sont pas entièrement séparés. Il ne faut ni affirmer que tous les minima sont déplacés, ni remplacer les résultats finaux par les meilleurs SNR transitoires.',
    '',
    'Interprétation descriptive ajoutée après inspection des trajectoires. Aucun nouveau test d’hypothèse, entraînement, réglage ou changement de résultat publié.',
    '',
    f'Coût des six ajustements instrumentés : {audit["instrumented_fit_seconds"]:.1f}s. Évaluations indépendantes : {audit["independent_evaluation_seconds"]:.1f}s. Empreintes protégées : {audit["protected_count"]}, toutes concordantes.'
]
fig,axes=plt.subplots(3,2,figsize=(10,9),constrained_layout=True)
colors={'FGM':'#1769AA','Gaussian':'#CA402F'}
for i,seed in enumerate(range(3)):
    for target in ('FGM','Gaussian'):
        rr=[r for r in steps if int(r['seed'])==seed and r['target']==target]
        x=[int(r['epoch']) for r in rr]
        axes[i,0].plot(x,[f(r,'train_worst_source_SNR_dB') for r in rr],color=colors[target],label=target)
        axes[i,1].semilogy(x,[max(f(r,'train_Amari'),1e-12) for r in rr],color=colors[target],label=target)
    axes[i,0].set(ylabel=f'Seed {seed}: worst-source SNR (dB)',title='Recovery of both sources')
    axes[i,1].set(ylabel='Amari',title='Scale/permutation-invariant mixing error')
    for ax in axes[i]:
        ax.axvline(300,color='gray',linestyle=':',linewidth=1)
        ax.set_xlabel('Update')
        ax.grid(alpha=.15)
axes[0,0].legend()
fig.savefig(ANALYSIS/'both_sources_recovery.png',dpi=150)
fig.savefig(ANALYSIS/'both_sources_recovery.pdf')
plt.close(fig)
(ANALYSIS/'interpretation.md').write_text('\n'.join(lines),encoding='utf-8')
doc='<!doctype html><html lang="fr"><meta charset="utf-8"><title>Lecture du diagnostic DV</title><style>body{font:16px/1.55 system-ui;max-width:1150px;margin:30px auto;color:#1c3041}pre{white-space:pre-wrap}img{width:100%}a{color:#1261a0}</style><h1>Lecture du diagnostic DV</h1><p><a href="rapport.html">Rapport complet et toutes les trajectoires</a> · <a href="summary.csv">Résultats individuels</a></p><pre>'+html.escape('\n'.join(lines))+'</pre><img src="both_sources_recovery.png" alt="Récupération des deux sources et indice Amari"></html>'
(ANALYSIS/'interpretation.html').write_text(doc,encoding='utf-8')
verification=dict(ok=True,steps_checked=4800,checkpoints_checked=246,
    recorded_losses_equal_original_history=True,final_matrices_equal_returned_weights=True,
    original_learning_rates_verified=True,original_analysis_hashes_verified=True,
    generated_files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ANALYSIS.iterdir() if p.name.startswith(('interpretation','both_sources_recovery'))})
(ANALYSIS/'verification_complementaire.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
print('Interpretation and independent trace checks complete.')
