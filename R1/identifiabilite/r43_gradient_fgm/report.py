from pathlib import Path
import json,csv,math,html
import numpy as np
BASE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def rows(p):
    with p.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def table(rs,cols):
    def cell(x):
        try:return f'{float(x):.6g}'
        except (ValueError,TypeError):return html.escape(str(x))
    return '<div class="scroll"><table><tr>'+''.join('<th>'+html.escape(label)+'</th>' for _,label in cols)+'</tr>'+''.join('<tr>'+''.join('<td>'+cell(r.get(k,''))+'</td>' for k,_ in cols)+'</tr>' for r in rs)+'</table></div>'
def main():
    run=max(p for p in (BASE/'outputs').iterdir() if (p/'audit.json').exists() and read(p/'audit.json')['mode']=='full')
    a=read(run/'audit.json');s=rows(run/'summary.csv');steps=rows(run/'descent_checks.csv');checks=rows(run/'derivative_checks.csv')
    selected=[r for r in s if r['batch']=='4096'];g=[r for r in selected if r['reference']=='shared_rank']
    resolved=[r for r in g if r['KL_direction_resolved']=='True'];aligned=sum(float(r['cosine_with_KL'])>0 for r in resolved)
    summaries=[]
    for mode in ('shared_rank','population_reference'):
        for batch in (256,1024,4096):
            z=[r for r in s if r['reference']==mode and int(r['batch'])==batch]
            nontrue=[r for r in z if r['context']!='true']
            summaries.append(dict(reference=mode,batch=batch,n_contexts=len(z),mean_RMSE_KL=np.mean([float(r['RMSE_vs_KL']) for r in z]),mean_RMSE_KL_nonstationary=np.mean([float(r['RMSE_vs_KL']) for r in nontrue]),mean_RMSE_critic=np.mean([float(r['RMSE_vs_fixed_critic']) for r in z]),mean_bias_critic=np.mean([float(r['bias_norm_vs_fixed_critic']) for r in z])))
    directional=[]
    for mode in ('shared_rank','population_reference'):
        for h in (.001,.005):
            groups={}
            for r in steps:
                if r['reference']==mode and float(r['angular_step'])==h:groups.setdefault((r['seed'],r['context']),[]).append(float(r['difference']))
            nontrue={k:v for k,v in groups.items() if k[1]!='true'}
            directional.append(dict(reference=mode,step=h,contexts=len(groups),decrease_both_scrambles=sum(max(v)<0 for v in groups.values()),increase_both_scrambles=sum(min(v)>0 for v in groups.values()),mixed=sum(min(v)<=0<=max(v) for v in groups.values()),nonstationary_contexts=len(nontrue),nonstationary_decrease_both=sum(max(v)<0 for v in nontrue.values())))
    fd={}
    for r in checks:
        if r['kind'].startswith('rank_program'):fd.setdefault((r['seed'],r['context'],r['kind']),[]).append(float(r['error']))
    maxbest=max(min(v) for v in fd.values());implicit=max(float(r['error']) for r in checks if r['kind']=='implicit_CDF_derivative')
    conclusion=dict(contexts=a['contexts'],evaluations=a['evaluations'],seconds=a['seconds'],resolved_shared_rank_directions=len(resolved),positive_dot_product_among_resolved=aligned,negative_dot_product_among_resolved=len(resolved)-aligned,max_best_finite_difference_error=maxbest,max_implicit_CDF_residual=implicit,summary=summaries,finite_step_summary=directional)
    (run/'synthese.json').write_text(json.dumps(conclusion,indent=2),encoding='utf-8')
    response=['PROPOSED RESPONSE TO R4.3 — STATISTICAL VALIDITY OF THE DV SEPARATOR GRADIENT',
    'Separate draft. No original manuscript or reviewer response has been edited.', '',
    'We agree that piecewise differentiability of sorting does not establish the statistical validity of the separator update. We distinguish the exact population copula KL, the population objective of a frozen finite critic, and the finite-batch rank-matching objective. Their derivatives are not assumed equal. The accompanying revision materials quantify these distinctions rather than claiming an unbiased population-KL gradient.', '',
    '1. Derivation and statistical scope',
    'Both the positive law and the reference law vary with the separator. The reference keeps the current output marginals and the prescribed copula. For a fixed clipped critic, the population derivative contains a ratio of expectations; replacing it with a ratio of batch averages generally introduces finite-sample bias. The theoretical supplement gives its leading delta-method term under explicit moment/remainder conditions. It also gives the conditional quantile-velocity identity and a conditional almost-sure consistency result for independent reference samples at a fixed separator and critic. This result is not asserted for the shared-rank construction or adaptive alternating training.',
    'Away from ties, differentiation through the sorted values correctly differentiates the finite program. This observation supplies no automatic interchange between differentiation and the batch expectation, no gradient consistency theorem for ranks, and no convergence theorem for Adam.', '',
    '2. Direct FGM diagnostic without new training',
    'We reused three predetermined historical seeds (1800000000,1800000009,1800000019), with four contexts per seed: the true separator, FastICA, and the epoch400/800 states of the identity-initialized trajectory. True/FastICA use their archived fixed value-space critic, repetition0. Trajectory states use the contemporaneous archived critic weights. These finite critics have three hidden ReLU layers of width128 (33537 parameters). No critic or separator was retrained, and no context was selected using test SNR.',
    'The data law is the ideal continuous FGM(.9) Laplace/modulated-tanh benchmark. Archived mixing, preprocessing and centering are held fixed. The diagnostic measures two row-angle derivatives on normalized separators. It compares the implemented shared-rank reference with an independent reference whose marginals and quantile velocities are numerically integrated. Both positive and reference paths are differentiated. Original score clipping and epsilon are retained.',
    'At each context, batch sizes256/1024/4096 use32 paired random repetitions. These are batches conditional on a fixed critic, not32 independent training runs. The population KL is evaluated independently through source and projected marginal densities. Quadrature, sample size, finite-difference step and Sobol scramble are varied. The fixed-critic population gradient is independently approximated with larger reference samples. None of these numerical references is presented as exact or uniformly certified.', '',
    '3. Quantitative results',
    f'The completed audit contains {a["evaluations"]} minibatch evaluations and took {a["seconds"]:.2f} seconds on a single CPU thread. The fixed-critic comparison averages all 12 contexts; the primary KL comparison averages the nine nonstationary contexts because the KL finite differences at the true separator are numerically unresolved. Each mean gives equal weight to its included contexts. These are not significance tests across independent networks.',
    'Reference | batch | mean RMSE versus fixed-critic gradient (12contexts) | mean RMSE versus population KL gradient (9nonstationary contexts), nat/radian']
    for z in summaries:response.append(f'{z["reference"]} | {z["batch"]} | {z["mean_RMSE_critic"]:.6g} | {z["mean_RMSE_KL_nonstationary"]:.6g}')
    response += ['',f'At batch4096, {aligned}/{len(resolved)} shared-rank mean directions have a positive inner product with the numerically resolved KL gradient. A direction is called numerically resolved only when its norm exceeds five times the observed refinement variation; this is a descriptive screening rule, not a confidence statement. True-separator directions are excluded from this cosine interpretation.',
    'The complete per-context table retains coordinate-wise pointwise confidence intervals, numerical variations, biases and RMSEs against both references. The fixed-critic-to-KL discrepancy includes finite-critic learning and clipping; it is not interpreted solely as network-capacity error. Finite-rank and ratio effects are not claimed fully causally separated by the two reference arms.', '',
    '4. Independent finite-step checks',
    'We evaluate predetermined angular steps0.001 and0.005 along the negative normalized batch4096 mean gradient, using two integration scrambles. Counts below include all12 contexts, including the exact separator where a noisy step can increase the criterion.',
    'Reference | angular step | decreases in both scrambles | increases in both | unstable sign']
    for z in directional:response.append(f'{z["reference"]} | {z["step"]} | {z["decrease_both_scrambles"]} | {z["increase_both_scrambles"]} | {z["mixed"]}')
    response += ['IMPORTANT NUMERICAL QUALIFICATION: all nine non-true-separator contexts decrease the KL under both prescribed steps and both scrambles, for both reference arms. The exact true separator has zero population KL, so a negative estimated change there cannot be a genuine improvement. At step0.001, negative estimates down to about -1.15e-5 nat and one unstable sign occur; they are retained and classified as numerically unresolved, never as successful descent. At step0.005, all three true-separator contexts show an increase. The coarse central KL derivative at the true separator is also numerically unresolved and excluded from direction claims.',
    'These are diagnostic gradient steps, not a replay of Adam with its adaptive preconditioning. Stable signs across two scrambles do not constitute rigorous error bounds. All increases and unresolved comparisons are retained.', '',
    '5. Relation to the existing estimator and capacity experiments',
    'The previous controlled comparisons already evaluate DV, NWJ and the documented P/Q InfoNCE adaptation with the same target, at equal update counts and matched time budgets. At800 updates in D2, the five-seed SNR summaries were38.39±4.56,40.17±7.62 and39.29±5.31dB, respectively. At the common2T budget they were36.50±4.62,35.09±7.54 and36.35±4.74dB. These exploratory comparisons do not establish uniform superiority of DV or equality of the estimators\' gradients. The existing width64/128/256 and batch256/512/1024/2048 ablations are also retained, with their five-seed limitation.',
    'A moving-average denominator correction has not been newly validated here. The MINE ratio-bias discussion motivates this issue; it is not a theorem that such a correction removes the separator-gradient error when the reference and critic both change. NWJ removes the logarithmic ratio for fixed independent samples, but does not automatically remove effects from a shared empirical reference. InfoNCE has a different contrastive objective.', '',
    '6. Revised claim and remaining limitation',
    'The defensible claim is that the algorithm differentiates and optimizes a finite-batch copula-matching surrogate motivated by the population DV identity, with experimentally quantified gradient discrepancies. We do not claim that its finite-batch separator gradient is unbiased, that its rank construction has proved gradient consistency, or that the alternating optimization converges to the population minimizer. The identifiability theorem characterizes the ideal solution set and does not supply those missing guarantees.',
    'This response therefore provides the requested low-dimensional quantitative approximation study directly on FGM, supplements the earlier analytical Gaussian control, and reports where the surrogate agrees or disagrees with the intended population discrepancy.', '',
    'Evidence: protocol.json; justification_gradient.tex; outputs/'+run.name+'/summary.csv, numerical_precision.csv, derivative_checks.csv, descent_checks.csv and individual CSV files; existing R1/outputs/rapport_phase2.txt.',
    'Published context: Belghazi et al., Mutual Information Neural Estimation, ICML2018, section3.2, https://proceedings.mlr.press/v80/belghazi18a.html.',
    'The separate float32_checks folder, when present, directly compares original CPU float32 primitives with the reconstruction and records finer finite-difference steps; it is not a bitwise CUDA replay.']
    fa=None;f32=None;fd_fine_max=None
    if (BASE/'float32_checks').exists():
        completed=[p for p in (BASE/'float32_checks').iterdir() if (p/'audit.json').exists()]
        if completed:
            f32=max(completed);fa=read(f32/'audit.json');finegroups={}
            for r in rows(f32/'fine_step_FD.csv'):finegroups.setdefault((r['seed'],r['context'],r['batch'],r['coordinate']),[]).append(float(r['absolute_error']))
            fd_fine_max=max(min(v) for v in finegroups.values())
            response+=['Direct original-code check: '+str(fa['n_checks'])+' CPU float32 cases used the original negative sampler and critic primitives. Maximum gradient difference from the reconstructed expression was '+str(fa['max_original_reconstruction_gradient_error'])+'. Maximum gradient norm difference between float32 and float64 was '+str(fa['max_float32_float64_gradient_difference'])+'. The finer float64 finite-difference audit retains both steps1e-7/1e-8 and rank crossings; the maximum of the best errors per coordinate/case was '+str(fd_fine_max)+'. This verifies those frozen computations, not CUDA bitwise equivalence or the full optimizer.']
    follow=None;follow_rows=[]
    if (BASE/'precision_followup').exists():
        finished=[p for p in (BASE/'precision_followup').iterdir() if (p/'audit.json').exists()]
        if finished:
            follow=max(finished);cr=rows(follow/'critic_refinement.csv')
            for key in sorted({(r['seed'],r['context']) for r in cr}):
                fine=[r for r in cr if (r['seed'],r['context'])==key and r['n']=='131072']
                variation=math.hypot(float(fine[1]['g0'])-float(fine[0]['g0']),float(fine[1]['g1'])-float(fine[0]['g1']))
                old=next(r for r in s if (r['seed'],r['context'])==key and r['batch']=='4096' and r['reference']=='shared_rank')
                follow_rows.append(dict(seed=key[0],context=key[1],old_variation=float(old['critic_numerical_variation']),fine_variation=variation,fine_g0=float(fine[1]['g0']),fine_g1=float(fine[1]['g1']),refined_bias_rank4096=math.hypot(float(old['mean_g0'])-float(fine[1]['g0']),float(old['mean_g1'])-float(fine[1]['g1'])),refined_gap_critic_KL=math.hypot(float(old['KL_g0'])-float(fine[1]['g0']),float(old['KL_g1'])-float(fine[1]['g1']))))
            response+=['Numerical follow-up: the initial implicit-CDF finite-difference check had a residual up to0.0241 near pure projections at quadrature512 and step1e-5. Refining quadrature to4096 and using step1e-4 reduces the maximum residual to4.10e-8; the whole refinement grid is retained. This concerns verification of the quantile-velocity formula, not certification of the KL finite differences at the exact separator. Three fixed-critic contexts with initial gradient variation above0.01 were independently reevaluated with65536/131072 reference points. Their two-scramble variations at131072 are reported below. These are adaptive numerical checks selected by precision, not by favorable recovery outcomes. Original evaluations remain unchanged.']
            response.append('Seed | context | initial numerical variation | refined two-scramble variation | reevaluated rank-gradient bias at batch 4096 | reevaluated critic-to-KL gap')
            for z in follow_rows:response.append(f'{z["seed"]} | {z["context"]} | {z["old_variation"]:.6g} | {z["fine_variation"]:.6g} | {z["refined_bias_rank4096"]:.6g} | {z["refined_gap_critic_KL"]:.6g}')
    text='\n\n'.join(response)+'\n'
    for old,new in [('batch4096','batch 4096'),('all12','all 12'),('at800','at 800'),('At800','At 800'),('12contexts','12 contexts'),('9nonstationary','9 nonstationary'),('epoch400/800','epochs 400/800'),('repetition0','repetition 0'),('width128','width 128'),('sizes256','sizes 256'),('use32','use 32'),('not32','not 32'),('steps0.001 and0.005','steps 0.001 and 0.005'),('step0.001','step 0.001'),('step0.005','step 0.005'),('were38.39','were 38.39'),('were36.50','were 36.50'),('common2T','common 2T'),('width64','width 64'),('batch256','batch 256'),('ICML2018','ICML 2018'),('section3.2','section 3.2'),('steps1e-7/1e-8','steps 1e-7/1e-8'),('up to0.0241','up to 0.0241'),('quadrature512','quadrature 512'),('step1e-5','step 1e-5'),('to4096','to 4096'),('step1e-4','step 1e-4'),('to4.10e-8','to 4.10e-8'),('above0.01','above 0.01'),('with65536/131072','with 65536/131072'),('at131072','at 131072')]:text=text.replace(old,new)
    (BASE/'reponse_R4_3_proposee.txt').write_text(text,encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for mode,col in [('shared_rank','#a13c2f'),('population_reference','#176495')]:
        z=[r for r in summaries if r['reference']==mode]
        for ax,k in zip(axes,['mean_RMSE_critic','mean_RMSE_KL_nonstationary']):ax.plot([r['batch'] for r in z],[r[k] for r in z],'-o',color=col,label=mode)
    for ax,title in zip(axes,['Fixed-critic gradient: 12 contexts','KL gradient: 9 nonstationary contexts']):
        ax.set_title(title,fontsize=10);ax.set_xlabel('Batch size');ax.set_ylabel('Mean context-wise RMSE (nat/radian)');ax.set_xscale('log',base=2);ax.grid(alpha=.25)
    axes[0].legend(fontsize=8);fig.savefig(run/'gradient_errors.png',dpi=160);plt.close(fig)
    prefix=run.relative_to(BASE).as_posix()+'/'
    link=lambda name,label:'<a href="'+prefix+name+'">'+label+'</a>'
    sections=['<h1>R4.3 — Audit du gradient DV sur le benchmark FGM</h1>',
    '<p>Douze contextes fixés à l’avance : trois graines historiques × vrai séparateur, FastICA, et états 400/800 de la trajectoire initialisée à l’identité. Critiques et séparateurs archivés réutilisés ; aucun entraînement. Ce diagnostic utilise la loi continue idéale et le prétraitement archivé, avec centrage. Les états de trajectoire utilisent leurs critiques contemporains ; les vrais séparateurs et FastICA utilisent le critique fixe de répétition 0.</p>',
    f'<p>{a["evaluations"]} évaluations minibatch, {a["seconds"]:.2f} secondes CPU, un thread. Les 32 répétitions par cellule sont des batches conditionnels au critique. Les mêmes tirages sont partagés entre références et contextes : les cellules ne sont pas des réplications indépendantes.</p>',
    '<h2>Les deux questions statistiques</h2><p>Le gradient du critique gelé, calculé avec une référence indépendante de marges intégrées, fournit un premier point de comparaison. La dérivée de la KL de population, obtenue indépendamment par intégration et différences centrales, en fournit un second. Le second écart inclut l’apprentissage du critique et la stabilisation ; il ne mesure pas seulement la capacité du réseau. Les références sont numériques et leurs raffinements sont conservés.</p>',
    table(summaries,[('reference','Référence'),('batch','Batch'),('mean_RMSE_critic','RMSE critique fixe (12 contextes)'),('mean_RMSE_KL_nonstationary','RMSE KL (9 hors solution exacte)'),('mean_bias_critic','Biais critique fixe (12 contextes)')]),
    '<p>Ces moyennes descriptives donnent le même poids aux contextes de chaque colonne. La comparaison KL principale utilise les neuf contextes hors solution exacte, car les dérivées centrales près du vrai séparateur sont numériquement non résolues. Les agrégats sur les douze contextes sont également conservés dans synthese.json. Aucun test de supériorité n’est effectué. Les IC ponctuels par coordonnée et tous les résultats défavorables figurent dans '+link('summary.csv','le tableau détaillé')+'.</p>',
    '<img src="'+prefix+'gradient_errors.png" alt="Erreurs du gradient selon taille du batch">',
    '<h2>Résultats individuels au batch 4096</h2>',
    table(selected,[('seed','Graine'),('context','État'),('reference','Référence'),('bias_norm_vs_fixed_critic','Biais vers critique fixe'),('critic_gradient_gap','Écart critique–KL'),('RMSE_vs_KL','RMSE vers KL'),('cosine_with_KL','Cosinus'),('KL_direction_resolved','Direction KL résolue'),('KL_numerical_variation','Variation numérique KL'),('critic_numerical_variation','Variation numérique critique')]),
    '<p>« Direction résolue » signifie ici que la norme dépasse cinq fois la variation numérique observée ; c’est une règle descriptive, pas un certificat ou un test statistique. Au vrai séparateur, aucun cosinus n’est interprété. Un cosinus positif suggère une direction de descente infinitésimale, sans garantir une amélioration à pas fini.</p>',
    '<h2>Vérification indépendante des pas de descente</h2>',
    '<p><strong>Résultat interprétable hors solution exacte :</strong> les neuf contextes non stationnaires diminuent la KL aux deux pas fixés et sous les deux scrambles, dans les deux bras de référence. Cette observation finie ne garantit pas une convergence générale.</p>',
    table(directional,[('reference','Référence'),('step','Pas angulaire (rad)'),('nonstationary_contexts','Hors vrai séparateur'),('nonstationary_decrease_both','Baisses sur les deux scrambles'),('increase_both_scrambles','Hausses, tous contextes'),('mixed','Signes instables, tous contextes')]),
    '<p><strong>Limite numérique au vrai séparateur :</strong> sa KL exacte vaut zéro. Au pas 0,001, certaines évaluations deviennent négatives, jusqu’à environ −1,15×10⁻⁵ nat ; ce sont des erreurs numériques, pas des améliorations. Ces cas restent dans les CSV et ne sont pas comptés comme succès. Au pas 0,005, les trois vrais séparateurs ont une KL estimée plus élevée après le pas. Les dérivées centrales de KL au vrai séparateur sont également non résolues ; les cosinus y sont exclus. Les RMSE globales restent descriptives et conservent ces cas, avec cette limitation.</p>',
    '<p>Les pas sont fixés à l’avance. Une hausse près du vrai séparateur doit aussi être conservée. Les signes stables entre deux scrambles ne constituent pas des IC. Ce sont des pas de gradient normalisé dans les angles, sans état Adam ni reproduction de son préconditionnement. '+link('descent_checks.csv','Valeurs avant/après de chaque pas')+'.</p>',
    '<h2>Précision et différentiation</h2>',
    f'<p>Parmi les trois pas de différences finies, le maximum des meilleures erreurs par cas du programme de rangs est {maxbest:.4g}. Le résidu maximal du contrôle de la dérivée CDF implicite est {implicit:.4g}. Tous les pas, y compris les écarts lors de changements de rang ou de branche ReLU, sont rapportés. Une référence numérique au gradient ne devient pas exacte parce qu’un contrôle local est petit.</p>',
    '<p>'+link('numerical_precision.csv','Raffinements de la KL et du critique')+' · '+link('derivative_checks.csv','Tous les contrôles de dérivées')+' · '+link('audit.json','Empreintes et environnement')+'</p>',
    '<h2>Portée pour la réponse au reviewer</h2><p>Ces résultats évaluent directement le benchmark FGM et comblent le manque d’un contrôle spécifique à ce modèle. Ils ne prouvent pas une absence de biais, une consistance du gradient par rangs ou la convergence de l’alternance. La réponse doit quantifier les écarts et conserver les échecs directionnels. Les comparaisons antérieures DV/NWJ/InfoNCE, batch et largeur de critique restent des analyses exploratoires distinctes, avec cinq graines ; elles ne sont pas remplacées par ce contrôle.</p>',
    '<p><a href="justification_gradient.tex">Dérivations et conditions</a> · <a href="protocol.json">Protocole</a> · <a href="reponse_R4_3_proposee.txt">Réponse proposée séparée</a></p>']
    if fa:
        fprefix=f32.relative_to(BASE).as_posix()+'/'
        sections.append('<h2>Appel direct des primitives originales en float32</h2><p>'+str(fa['n_checks'])+' cas contrôlés. Écart maximal de gradient original/reconstruction : '+str(fa['max_original_reconstruction_gradient_error'])+'. Écart maximal en norme float32/float64 : '+str(fa['max_float32_float64_gradient_difference'])+'. Maximum des meilleures erreurs de différences finies aux pas 10⁻⁷/10⁻⁸ : '+str(fd_fine_max)+'. Les positions de rang modifiées sont conservées. Ce contrôle CPU ne reproduit pas bit à bit CUDA ou Adam.</p><p><a href="'+fprefix+'individual.csv">Cas float32 individuels</a> · <a href="'+fprefix+'fine_step_FD.csv">Différences finies raffinées</a> · <a href="'+fprefix+'audit.json">Audit</a></p>')
    if follow:
        fp=follow.relative_to(BASE).as_posix()+'/'
        sections.append('<h2>Raffinement ciblé des références numériques</h2><p>Le résidu CDF initial de 0,0241 près des projections pures provenait d’un contrôle insuffisamment résolu au pas 10⁻⁵ et à la quadrature 512. Avec quadrature 4096 et pas 10⁻⁴, le maximum est 4,10×10⁻⁸. Tous les ordres et pas restent disponibles. Ce résultat vérifie la vitesse des quantiles ; il ne résout pas à lui seul les différences finies de KL près du vrai séparateur.</p><p>Les trois contextes dont la variation du gradient du critique dépassait 0,01 ont été raffinés jusqu’à 131072 points. La sélection de ce suivi repose sur la précision numérique, jamais sur le SNR. Les valeurs initiales restent inchangées.</p>'+table(follow_rows,[('seed','Graine'),('context','État'),('old_variation','Variation initiale'),('fine_variation','Variation deux scrambles à 131072'),('refined_bias_rank4096','Biais rangs4096 réévalué'),('refined_gap_critic_KL','Écart critique–KL réévalué')])+'<p><a href="'+fp+'pure_projection_CDF_checks.csv">Tous les contrôles CDF</a> · <a href="'+fp+'critic_refinement.csv">Tous les raffinements du critique</a> · <a href="'+fp+'audit.json">Audit du suivi</a></p>')
    css='body{font:16px/1.55 system-ui;max-width:1250px;margin:auto;padding:30px;color:#173044}h1,h2{color:#14546c}table{border-collapse:collapse;width:100%;font-size:13px}td,th{padding:9px;border:1px solid #cdd8df;text-align:left}th{background:#e6eef4}.scroll{overflow:auto}img{max-width:100%}h2{margin-top:36px}a{color:#00618b}'
    (BASE/'rapport_R4_3_gradient_FGM.html').write_text('<!doctype html><html lang="fr"><meta charset="utf-8"><title>R4.3 Gradient FGM</title><style>'+css+'</style><body>'+''.join(sections)+'</body></html>',encoding='utf-8')
    print(json.dumps(conclusion,indent=2))
if __name__=='__main__':main()
