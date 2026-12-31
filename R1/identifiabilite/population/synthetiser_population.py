from __future__ import annotations
import os
os.environ['PYTHONDONTWRITEBYTECODE']='1'
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import sys
sys.dont_write_bytecode=True
import argparse,csv,hashlib,importlib.util,json,math,time
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from scipy.special import roots_legendre

BASE=Path(__file__).resolve().parent;ROOT=BASE.parents[2]
ARCHIVE=ROOT/'R1/exp2/r41_finalisation_v2/outputs/delivery/20261209T155950_825556/individual_metrics.csv'
TARGETS=('fgm_exact','gaussian_tau','amh_tau','independence')
SEED0=1910000000;SEED1=1910000001

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def csvread(path):
    with Path(path).open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def csvwrite(path,rows):
    if not rows:return
    with path.open('x',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def writejson(path,obj):
    with path.open('x',encoding='utf-8') as f:json.dump(obj,f,indent=2,allow_nan=False)
def normalize(B):return B/np.linalg.norm(B,axis=1,keepdims=True)

def distance(B,truth):
    B,truth=normalize(B),normalize(truth)
    candidates=[('I',truth),('P',truth[::-1]),('-I',-truth),('-P',-truth[::-1])]
    label,representative=min(candidates,key=lambda item:np.linalg.norm(B-item[1]))
    angles=np.degrees(np.arccos(np.clip(np.sum(B*representative,axis=1),-1,1)))
    return dict(normalized_Frobenius_distance=float(np.linalg.norm(B-representative)/np.linalg.norm(truth)),
        closest_FGM_symmetry=label,row_angle_mean_degrees=float(angles.mean()),row_angle_max_degrees=float(angles.max()))

def direct_references():
    spec=importlib.util.spec_from_file_location('_read_only_population_formulas',BASE/'diagnostic_population.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    rows=[]
    for order in (128,256):
        nodes,weights=roots_legendre(order);u=(nodes+1)/2;w=weights/2
        U,V=np.meshgrid(u,u,indexing='ij');W=w[:,None]*w[None,:]
        density=1+.9*(1-2*U)*(1-2*V)
        for target in TARGETS:
            value=float(np.sum(W*density*(np.log(density)-module.reference_logdensity(U,V,target))))
            rows.append(dict(target=target,quadrature_order=order,KL_FGM_to_reference=value))
    return rows

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',type=Path,required=True);args=parser.parse_args()
    if sys.version_info[:2]!=(3,10):raise RuntimeError('Python3.10 required')
    run=args.run.resolve();audit=read(run/'audit.json')
    if audit['mode']!='full':raise RuntimeError('A completed full population run is required')
    started=time.perf_counter();stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f')
    out=run/'postanalyse'/stamp;out.mkdir(parents=True,exist_ok=False)
    metrics=csvread(run/'individual_population_metrics.csv');refinements=csvread(run/'refinement_population_metrics.csv')
    grids=csvread(run/'grid_minima.csv');marginals=csvread(run/'marginal_numerical_diagnostics.csv')
    quantiles=csvread(run/'quantile_audit.csv');archive=csvread(ARCHIVE)
    files=[run/name for name in ('audit.json','individual_population_metrics.csv','refinement_population_metrics.csv',
        'grid_minima.csv','marginal_numerical_diagnostics.csv','quantile_audit.csv')]+[ARCHIVE,Path(__file__),BASE/'diagnostic_population.py']
    seeds=sorted({int(r['seed']) for r in metrics})
    states={}
    for seed in seeds:
        path=run/f'evaluated_separators_{seed}.npz';files.append(path)
        with np.load(path) as z:states[seed]={key:z[key] for key in z.files}

    def identity(r):return (int(r['seed']),r['separator'],r['target'])
    baseline={identity(r):r for r in metrics}
    base_template=metrics[0]
    for grid in grids:
        seed=int(grid['seed']);kind=grid['grid'];chosen_target=grid['target']
        path=run/f'landscape_{kind}_{seed}.npz'
        if path not in files:files.append(path)
        with np.load(path) as z:
            i=int(np.argmin(np.abs(z['angles1']-float(grid['row1_angle_degrees']))))
            j=int(np.argmin(np.abs(z['angles2']-float(grid['row2_angle_degrees']))))
            for target in TARGETS:
                row={k:base_template[k] for k in ('n','quadrature_order','law_phases','law_grid_points','sobol_seed')}
                row.update(seed=str(seed),separator=f'{kind}_grid_minimum_{chosen_target}',target=target,stage='grid_baseline',KL_estimate=float(z[target][i,j]))
                baseline[identity(row)]=row
    levels=[('baseline',baseline)]
    for label,n,q,seedq in [('ref8192',8192,256,SEED0),('ref16384',16384,512,SEED0),('independent_scramble16384',16384,512,SEED1)]:
        levels.append((label,{identity(r):r for r in refinements if int(r['n'])==n and int(r['quadrature_order'])==q and int(r['sobol_seed'])==seedq}))

    selected=[]
    for level,records in levels:
        for seed in seeds:
            truth=states[seed]['true_separator']
            for target in TARGETS:
                name='selected_'+target
                source=next(r for r in archive if r['panel']=='a' and int(r['seed'])==seed and r['target']==target and r['strategy']=='signaware' and r['criterion']=='KL30')
                J0=float(records[(seed,name,'fgm_exact')]['KL_estimate'])
                Jtarget=float(records[(seed,name,target)]['KL_estimate'])
                true0=float(records[(seed,'true_separator','fgm_exact')]['KL_estimate'])
                truetarget=float(records[(seed,'true_separator',target)]['KL_estimate'])
                item=dict(seed=seed,reference=target,numerical_level=level,selected_candidate=source['selected'],
                    J_true_FGM_at_final=J0,J_reference_at_final=Jtarget,J_reference_at_true=truetarget,
                    J_true_FGM_at_true=true0,difference_reference_final_minus_true=Jtarget-truetarget,
                    difference_true_FGM_final_minus_true=J0-true0,
                    archived_test_SNR_dB=float(source['SNR_dB']),archived_Amari=float(source['Amari']),
                    archived_SIR_dB=float(source['SIR_dB']),archived_operational_seconds=float(source['operational_seconds']),
                    SNR_alignment='archived_permutation_and_independent_component_sign_or_scale_alignment',
                    distance_alignment='FGM_preserving_class_I_P_minusI_minusP_only',
                    **distance(states[seed][name],truth))
                selected.append(item)
    csvwrite(out/'selected_reference_crosscheck_all_levels.csv',selected)
    final=[r for r in selected if r['numerical_level']=='independent_scramble16384']
    csvwrite(out/'selected_reference_crosscheck_primary.csv',final)
    summaries=[]
    for target in TARGETS:
        group=[r for r in final if r['reference']==target]
        item=dict(reference=target,n_seeds=len(group))
        for col in ('J_true_FGM_at_final','J_reference_at_final','J_reference_at_true','difference_reference_final_minus_true',
            'difference_true_FGM_final_minus_true','archived_test_SNR_dB','archived_Amari','normalized_Frobenius_distance','row_angle_max_degrees'):
            a=np.array([r[col] for r in group]);item[col+'_mean']=float(a.mean());item[col+'_min']=float(a.min());item[col+'_max']=float(a.max())
        summaries.append(item)
    csvwrite(out/'selected_reference_descriptive_summary.csv',summaries)

    precision=[]
    for key,base in baseline.items():
        rows=[records[key] for _,records in levels]
        values=[float(r['KL_estimate']) for r in rows]
        seed,name,target=key
        precision.append(dict(seed=seed,separator=name,target=target,baseline_KL=values[0],ref8192_KL=values[1],
            ref16384_KL=values[2],independent_scramble16384_KL=values[3],
            change_8192_minus_baseline=values[1]-values[0],change_16384_minus8192=values[2]-values[1],
            change_independent_minus16384=values[3]-values[2],
            first_change_interpretation='N,quadrature,table,phase_resolution_change_together',
            second_change_interpretation='N_and_quadrature_change_together',
            third_change_interpretation='Sobol_scramble_only_no_IID_CI'))
    csvwrite(out/'precision_changes.csv',precision)
    precision_summary=[]
    for kind in ('all_points','selected_finals','grid_minima','true_separator'):
        group=[r for r in precision if kind=='all_points' or (kind=='selected_finals' and r['separator'].startswith('selected_')) or (kind=='grid_minima' and 'grid_minimum' in r['separator']) or (kind=='true_separator' and r['separator']=='true_separator')]
        item=dict(point_group=kind,n_comparisons=len(group))
        for col in ('change_8192_minus_baseline','change_16384_minus8192','change_independent_minus16384'):
            a=np.abs([r[col] for r in group]);item[col+'_max_abs']=float(np.max(a));item[col+'_median_abs']=float(np.median(a))
        precision_summary.append(item)
    csvwrite(out/'precision_summary.csv',precision_summary)

    minima=[]
    for grid in grids:
        seed=int(grid['seed']);target=grid['target'];name=grid['grid']+'_grid_minimum_'+target
        for level,records in levels:
            row=records[(seed,name,target)];true=records[(seed,'true_separator',target)]
            minima.append(dict(seed=seed,grid=grid['grid'],reference=target,numerical_level=level,
                row1_angle_degrees=float(grid['row1_angle_degrees']),row2_angle_degrees=float(grid['row2_angle_degrees']),
                KL_at_fixed_grid_minimum=float(row['KL_estimate']),KL_at_true=float(true['KL_estimate']),
                difference_fixed_grid_minimum_minus_true=float(row['KL_estimate'])-float(true['KL_estimate']),
                **distance(states[seed][name],states[seed]['true_separator'])))
    csvwrite(out/'fixed_grid_minima_refinements.csv',minima)

    direct=direct_references();csvwrite(out/'direct_reference_KL_quadrature.csv',direct)
    directmap={(r['target'],r['quadrature_order']):r['KL_FGM_to_reference'] for r in direct}
    comparisons=[]
    for level,records in levels:
        for seed in seeds:
            for target in TARGETS:
                actual=float(records[(seed,'true_separator',target)]['KL_estimate'])
                comparisons.append(dict(seed=seed,target=target,numerical_level=level,KL_at_true=actual,
                    direct_KL_quad256=directmap[(target,256)],difference_to_direct256=actual-directmap[(target,256)],
                    direct_quad256_minus128=directmap[(target,256)]-directmap[(target,128)]))
    csvwrite(out/'true_separator_vs_direct_reference_KL.csv',comparisons)
    negatives=[]
    for level,records in levels:
        for (seed,name,target),r in records.items():
            if float(r['KL_estimate'])<0:negatives.append(dict(seed=seed,separator=name,target=target,numerical_level=level,KL_estimate=float(r['KL_estimate'])))
    csvwrite(out/'negative_population_estimates.csv',negatives)
    qsummary={name:max(float(r[name]) for r in quantiles) for name in ('new_absolute_error','old_absolute_error','fine_absolute_error')}
    csvwrite(out/'quantile_precision_summary.csv',[dict(approximation=name,max_absolute_quantile_error=value,n_probabilities=len(quantiles)) for name,value in qsummary.items()])
    numerical=dict(marginal_density_floor_activations=sum(int(r['density_floor_count']) for r in marginals),
        marginal_CDF_outside_unit_interval=sum(int(r['cdf_outside_count']) for r in marginals),
        gaussian_reference_CDF_clip_activations=sum(int(r['gaussian_CDF_clip_count']) for r in marginals),
        negative_named_or_grid_minimum_estimates=len(negatives),
        minimum_recorded_population_KL=min(float(r['KL_estimate']) for _,records in levels for r in records.values()),
        baseline_negative_grid_cells=sum(int(r['negative_grid_cells']) for r in grids),
        counts_interpretation='Counts over cached numerical row/sample evaluations; reused directions are not independent experiments.')
    writejson(out/'numerical_diagnostics.json',numerical)

    report=["IDENTIFIABILITE : ANALYSE DU CRITERE DE POPULATION",'',
        'Trois graines fixes du benchmark A. Aucun nouvel entrainement. Les resultats',
        'SNR sont les scores test historiques des choix KL30 deja figes. Les KL sont',
        'de nouvelles evaluations numeriques de la loi continue ideale. Elles ne',
        'sont pas les valeurs de loss du reseau, ni celles du selecteur KL30.', '',
        'La table principale utilise N16384,quadrature512,table131073/phases128,',
        'seconde graine Sobol1910000001. Les matrices ont ete fixees avant ce calcul.',
        'Distance : min sur {I,P,-I,-P} de ||B-M Btrue||F / ||Btrue||F, apres',
        'normalisation des lignes dans les coordonnees de travail. Une permutation',
        'ou un signe hors de cette classe exacte FGM n est pas librement aligne.', '',
        'Le SNR archive utilise un alignement permissif par composante. Un SNR',
        'eleve et une distance elevee a la classe FGM peuvent donc coexister :',
        'ces deux metriques ne definissent pas les memes ambiguities admissibles.', '',
        'RESULTATS DES SEPARATEURS DEJA SELECTIONNES (moyennes descriptives, n=3)']
    for r in summaries:
        report.append(f"{r['reference']}: SNR={r['archived_test_SNR_dB_mean']:.4f} dB ; J_FGM(final)={r['J_true_FGM_at_final_mean']:.8g} ; J_ref(final)={r['J_reference_at_final_mean']:.8g} ; J_ref(vrai)={r['J_reference_at_true_mean']:.8g} ; delta final-vrai={r['difference_reference_final_minus_true_mean']:.8g} ; distance={r['normalized_Frobenius_distance_mean']:.6g}.")
    report+=['','PRECISION NUMERIQUE']
    for r in precision_summary:
        report.append(f"{r['point_group']}: changements absolus maximum baseline->8192={r['change_8192_minus_baseline_max_abs']:.6g},8192->16384={r['change_16384_minus8192_max_abs']:.6g},deuxieme scramble={r['change_independent_minus16384_max_abs']:.6g} nat.")
    report+=['Le premier changement confond N,quadrature,table et phase. Le second',
        'confond N et quadrature. Le dernier change seulement le scramble Sobol.',
        'Ces ecarts ne sont pas des bornes certifiees. Les graines de melange',
        'partagent les memes points Sobol : elles ne constituent pas trois',
        'replications Monte-Carlo independantes. Aucun IC IID n est applique.', '',
        'Quantiles : max erreur nouvelle table='+str(qsummary['new_absolute_error'])+
        ',table raffinee='+str(qsummary['fine_absolute_error'])+',ancienne table='+str(qsummary['old_absolute_error'])+'.',
        'KL directe FGM vers chaque cible : quadratures128 et256 fournies.',
        'Elle controle la KL au vrai separateur, pas toute la surface.', '',
        'VALEURS DEFAVORABLES ET LIMITES',json.dumps(numerical,ensure_ascii=False),
        'Les valeurs negatives sont conservees. Un minimum de grille est ensuite',
        'reevalue AU MEME POINT sous raffinement ; aucune nouvelle minimisation',
        'continue n est affirmee. Une difference du meme ordre que le raffinement',
        'doit etre traitee comme numeriquement non resolue. Les copules estimees',
        'et le facteur latent restent hors de ce diagnostic ideal FGM.', '',
        'Les fichiers precision_changes.csv et fixed_grid_minima_refinements.csv',
        'permettent de verifier chaque comparaison, sans selection favorable.']
    (out/'rapport_population.txt').write_text('\n'.join(report)+'\n',encoding='utf-8')
    (out/'texte_propose_population.tex').write_text(r'''% Proposed standalone text, not inserted into any protected document.
\paragraph{Numerical population objective for the FGM benchmark.}
We evaluated the continuous Laplace--modulated-tanh model directly through
its joint density and one-dimensional marginal integrals. This calculation
does not use empirical ranks, a kernel density estimate or the learned
critic. Historical separators and their practical KL30 selections were kept
fixed. The three predetermined mixing seeds were evaluated against the
correct FGM reference, Gaussian and AMH references matched in Kendall's
$\tau$, and independence. Recovery scores were copied from the archived
held-out evaluations; they did not enter selection in this diagnostic.

The accompanying tables cross-reference the discrepancy to the true FGM
copula, the discrepancy to the chosen reference, the corresponding value at
the true separator, and distance to the target-preserving class
$\{I,P,-I,-P\}B_\star$ after row normalization. The archived SNR permits independent component
sign or scale alignment, whereas the reported distance uses only the exact
FGM-preserving class. Thus high aligned recovery and a large class distance
need not contradict each other. Global and local angle grids
were inspected numerically. Their selected grid points were then reevaluated
with increased marginal quadrature, quantile-table resolution and Sobol
sample size, including a second scramble. The tables retain negative
numerical KL estimates and all numerical-floor activations.

These checks connect the population model in the identification result to
the source laws and archived separators of the experiment. They do not
certify continuous global minima or validate the neural DV gradient.
The first refinement changes several numerical settings simultaneously;
the corresponding discrepancy cannot be assigned to one source of error.
Sobol points are dependent, and the mixing seeds share the integration
points, so IID Monte-Carlo confidence intervals are not inferred from them.
Differences comparable with the reported refinement variation remain
numerically unresolved.
''',encoding='utf-8')
    audit_post=dict(completed_utc=datetime.now(timezone.utc).isoformat(),input_run=str(run),n_seeds=len(seeds),new_training_fits=0,
        primary_level='independent_scramble16384',seconds=time.perf_counter()-started,
        input_files={str(path):sha(path) for path in files},numerical_diagnostics=numerical,
        selection='Read-only archived KL30 choices; no diagnostic value used to retrain/select.',
        source_script_hash=sha(__file__))
    writejson(out/'audit_postanalyse.json',audit_post)
    print(json.dumps(dict(out=str(out),seconds=audit_post['seconds'],selected_rows=len(final),precision_rows=len(precision))),flush=True)

if __name__=='__main__':main()
