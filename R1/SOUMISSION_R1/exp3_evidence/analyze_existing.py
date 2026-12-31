from pathlib import Path
import hashlib
import json
import shutil
import sys
import numpy as np
import pandas as pd
import scipy
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
INPUT = HERE / 'inputs'
MANIFEST = HERE / 'source_manifest.json'
manifest = json.loads(MANIFEST.read_text(encoding='utf-8')) if MANIFEST.exists() else {}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def archive(relative_source, name):
    source = ROOT / relative_source
    dest = INPUT / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if name in manifest:
        assert sha(dest) == manifest[name]['sha256'], name
        if source.exists():
            assert sha(source) == sha(dest), relative_source
    else:
        assert not dest.exists(), dest
        shutil.copyfile(source, dest)
        manifest[name] = {'source': relative_source, 'sha256': sha(dest)}
    return dest


def save_json(name, data):
    (HERE / name).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def holm(values):
    a = np.asarray(values, dtype=float)
    order = np.argsort(a, kind='stable')
    out = np.empty(len(a))
    out[order] = np.minimum(1., np.maximum.accumulate((len(a) - np.arange(len(a))) * a[order]))
    return out


def contrast(delta):
    delta = np.asarray(delta, dtype=float)
    assert len(delta) == 20 and np.isfinite(delta).all()
    n = len(delta)
    mu = float(delta.mean())
    se = float(delta.std(ddof=1) / np.sqrt(n))
    zero = bool(np.all(delta == 0))
    half = float(stats.t.ppf(.975, n - 1) * se)
    simultaneous = float(stats.t.ppf(1 - .05 / (2 * 3), n - 1) * se)
    return dict(n=n, mean_difference=mu, ci95_low=mu-half, ci95_high=mu+half,
                bonferroni3_ci_low=mu-simultaneous, bonferroni3_ci_high=mu+simultaneous,
                wins=int((delta > 0).sum()), losses=int((delta < 0).sum()), ties=int((delta == 0).sum()),
                p_t=1. if zero else float(stats.ttest_1samp(delta, 0.).pvalue),
                p_wilcoxon=1. if zero else float(stats.wilcoxon(delta, method='exact').pvalue),
                all_differences_zero=zero)


protocol = {
    'classification': 'Retrospective analysis of existing results; no training or selection of configurations.',
    'experimental_unit': 'Data seed, paired across variants; seeds 0 through 19.',
    'primary_family': 'Three full-minus-ablation SNR comparisons at D=2; two-sided paired t tests with Holm across three hypotheses.',
    'sensitivity_family': 'Same three SNR contrasts by exact Wilcoxon signed-rank test; Holm separately across three hypotheses.',
    'degenerate_case': 'All-zero clipping differences are reported explicitly; p=1 is assigned for multiplicity bookkeeping, not a fitted t statistic.',
    'intervals': 'Pointwise 95% t intervals for paired mean differences. Simultaneous Bonferroni intervals for three primary contrasts also archived.',
    'secondary_metrics': 'Amari, MSE and matched correlation remain descriptive in the manuscript. Nine secondary t contrasts have a separate Holm correction in the archive.',
    'secondary_normalization_family': 'Two SNR comparisons (normalization on minus off) at D=2 and D=5, Holm across dimensions.',
    'estimator_family': 'Four SNR contrasts (DV minus NWJ or InfoNCE P/Q at D=2 or D=5), as in the archived analysis.',
    'capacity_family': 'Four archived SNR contrasts, width128 minus width64 or width256 at D=2 or D=5, paired on the common seeds and Holm across four. Width64 and batch sweeps have five seeds; widths128/256 have twenty.',
    'conditioning': 'B is in whitened coordinates. Every recorded iteration 0..800 is included. Relative sigma thresholds: sqrt(eps_float32), 1e-3, 1e-2; numerical rank threshold D*eps_float32.',
    'frequency_intervals': 'Two-sided exact 95% binomial interval within each 20-seed group, no pooling across correlated groups.',
    'quantile': 'Empirical tenth percentile using linear interpolation; minima and correlations are descriptive.',
    'conditioning_association': 'Spearman association of final SNR with maximum condition number across iterations; descriptive, not causal.',
    'scope': 'Complete component ablation only in bivariate Laplace-tanh FGM. D=5 adds normalization and estimator diagnostics with pairwise FGM theta=0.09; not fixed dependence strength or a full multifactor ablation.',
    'selection': 'Archived final 800-update iterates, no selection using true-source SNR.',
    'software': {'python': sys.version.split()[0], 'numpy': np.__version__, 'pandas': pd.__version__, 'scipy': scipy.__version__, 'matplotlib': matplotlib.__version__},
}
save_json('analysis_protocol.json', protocol)

original = 'article5_2/article5_2/Exp11_ablation_study/'
ablation = pd.read_csv(archive(original+'results_exp11_ablation.csv', 'ablation_results.csv'))
archive(original+'stats_exp11_ablation.csv', 'historical_paired_statistics.csv')
archive(original+'config_exp11.py', 'config_exp11.py.txt')
archive(original+'run_exp11_ablation.py', 'run_exp11_ablation.py.txt')
assert len(ablation) == 80 and (ablation.status == 'ok').all()
assert not ablation.duplicated(['Variant','seed']).any()
assert ablation.groupby('seed').scenario_digest.nunique().eq(1).all()
assert all(set(g.seed) == set(range(20)) for _,g in ablation.groupby('Variant'))
fixed_columns = ['N','D','copula','theta','batch_size','num_epochs','learning_rate','hidden_dim','torch_seed','copula_seed']
assert all(ablation[c].nunique() == 1 for c in fixed_columns)
full = ablation[ablation.Variant == 'Full method'].set_index('seed').sort_index()
primary, secondary, differences = [], [], []
for name, group in ablation.groupby('Variant', sort=False):
    if name == 'Full method':
        continue
    g = group.set_index('seed').sort_index()
    for metric in ['snr_db','amari','mse','matched_abs_corr']:
        diff = full[metric] - g[metric]
        result = dict(variant=name, metric=metric, **contrast(diff))
        if metric == 'snr_db':
            primary.append(result)
        else:
            result['higher_is_better'] = metric == 'matched_abs_corr'
            result.pop('bonferroni3_ci_low')
            result.pop('bonferroni3_ci_high')
            if not result['higher_is_better']:
                result['wins'], result['losses'] = result['losses'], result['wins']
            secondary.append(result)
        differences.extend(dict(seed=int(seed), variant=name, metric=metric, full=float(full.loc[seed,metric]),
                                ablated=float(g.loc[seed,metric]), difference=float(diff.loc[seed])) for seed in diff.index)
primary = pd.DataFrame(primary)
historical = pd.read_csv(INPUT/'historical_paired_statistics.csv')
for _,row in primary.iterrows():
    old = historical[(historical.ablation_variant==row.variant) & (historical.metric=='snr_db') & (historical.test=='paired_t_test')].iloc[0]
    assert np.isclose(row.mean_difference,old.mean_difference_full_minus_ablation,rtol=0,atol=1e-8)
    if not row.all_differences_zero:
        assert np.isclose(row.p_t,old.p_value,rtol=1e-8,atol=1e-12)
for test in ['t','wilcoxon']:
    primary['p_'+test+'_holm3'] = holm(primary['p_'+test])
secondary = pd.DataFrame(secondary)
secondary['p_t_holm9'] = holm(secondary.p_t)
primary.to_csv(HERE/'ablation_paired.csv', index=False)
secondary.to_csv(HERE/'ablation_secondary_metrics.csv', index=False)
pd.DataFrame(differences).to_csv(HERE/'ablation_individual_differences.csv', index=False)
for metric in ['snr_db','amari','mse','matched_abs_corr']:
    off = ablation[ablation.Variant == 'without critic/gradient clipping'].set_index('seed').sort_index()[metric]
    assert np.array_equal(full[metric].to_numpy(), off.to_numpy())

evidence = 'R1/SOUMISSION_R1/exp2_evidence/'
condition_original = pd.read_csv(archive(evidence+'additional_diagnostics/conditioning_every_seed.csv', 'conditioning_archived.csv'))
for name in ['normalization_summary','normalization_paired','estimators_800_summary','estimators_800_paired']:
    archive(evidence+'additional_diagnostics/'+name+'.csv', name+'.csv')
for name in ['capacity_800_summary','capacity_800_paired']:
    archive('R1/remaining/outputs/tables/'+name+'.csv', name+'.csv')
for name in ['batch_sensitivity_800_updates','hidden_sensitivity_800_updates','critic_parameter_counts','reference_batch_errors',
             'batch_sensitivity_matched_time','hidden_sensitivity_matched_time','estimators_matched_time']:
    archive(evidence+'historical_computation/'+name+'.csv', name+'.csv')
archive('R1/remaining/protocol/core.json', 'core_protocol.json')
archive('R1/remaining/src/core_training.py', 'core_training.py.txt')
rows, traces = [], {}
for _,row in condition_original.iterrows():
    D, seed, norm = int(row.D), int(row.seed), bool(row.normalize_rows)
    kind = 'theta' if D==2 and norm else 'normalization'
    theta = '0.9' if D==2 else '0.09'
    folder = f'R1/remaining/outputs/core/{kind}_D{D}_seed{seed}_DV_theta{theta}_h128_norm{int(norm)}'
    stem = f'D{D}_norm{int(norm)}_seed{seed}'
    tr = pd.read_csv(archive(folder+'/training_trace.csv', 'trajectories/'+stem+'.csv'))
    result = json.loads(archive(folder+'/result.json', 'metadata/'+stem+'.json').read_text(encoding='utf-8'))
    assert result['status']=='ok' and result['iterations']==800 and result['sources_used_in_training'] is False
    assert tr.iteration.tolist() == list(range(801))
    assert np.isfinite(tr[['sigma_min_B','condition_B']].to_numpy()).all()
    sigma = float(tr.sigma_min_B.min()); kappa = float(tr.condition_B.max()); rel = 1./kappa
    assert np.isclose(sigma,row.minimum_sigma_B_over_training,rtol=0,atol=1e-12)
    assert np.isclose(kappa,row.maximum_condition_B_over_training,rtol=0,atol=1e-12)
    rows.append(dict(D=D, seed=seed, normalize_rows=norm, SNR=float(row['SNR(dB)']),
                     min_sigma=sigma, max_condition=kappa, min_relative_sigma=rel,
                     near_singular=rel<=np.sqrt(np.finfo(np.float32).eps), below_1e_3=rel<=1e-3,
                     below_1e_2=rel<=1e-2, numerical_rank_loss=rel<=D*np.finfo(np.float32).eps,
                     dataset_sha256=result['dataset_sha256']))
    traces[(D,norm,seed)] = tr
conditions = pd.DataFrame(rows)
assert conditions.groupby(['D','seed']).dataset_sha256.nunique().eq(1).all()
conditions.to_csv(HERE/'conditioning_individual.csv', index=False)
summary, norm_contrasts = [], []
for (D,norm),g in conditions.groupby(['D','normalize_rows']):
    assert len(g)==20 and set(g.seed)==set(range(20))
    count=int(g.near_singular.sum()); ci=stats.binomtest(count,20).proportion_ci(method='exact')
    summary.append(dict(D=int(D),normalize_rows=bool(norm),n=20,mean_SNR=float(g.SNR.mean()),sd_SNR=float(g.SNR.std(ddof=1)),
                        min_SNR=float(g.SNR.min()),p10_SNR=float(g.SNR.quantile(.1)),max_condition=float(g.max_condition.max()),
                        min_sigma=float(g.min_sigma.min()),min_relative_sigma=float(g.min_relative_sigma.min()),
                        spearman_condition_SNR=float(stats.spearmanr(g.max_condition,g.SNR).statistic),
                        near_singular_count=count,rate_ci_low=float(ci.low),rate_ci_high=float(ci.high)))
for D,g in conditions.groupby('D'):
    w=g.pivot(index='seed',columns='normalize_rows',values='SNR')
    norm_contrasts.append(dict(D=int(D),**contrast(w[True]-w[False])))
norm_contrasts=pd.DataFrame(norm_contrasts)
norm_contrasts['p_t_holm2']=holm(norm_contrasts.p_t)
norm_contrasts=norm_contrasts.drop(columns=['bonferroni3_ci_low','bonferroni3_ci_high'])
norm_contrasts.to_csv(HERE/'normalization_paired_recomputed.csv',index=False)
pd.DataFrame(summary).to_csv(HERE/'conditioning_summary_recomputed.csv',index=False)
replication = {}
for norm,name in [(True,'Full method'),(False,'without row normalization')]:
    x=ablation[ablation.Variant==name].set_index('seed').snr_db
    y=conditions[(conditions.D==2)&(conditions.normalize_rows==norm)].set_index('seed').SNR
    replication[name]=float((x-y).abs().max())
    assert replication[name]<1e-4

plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,axes=plt.subplots(2,2,figsize=(8.5,4.2),layout='constrained')
for col,D in enumerate([2,5]):
    for norm,color,label in [(True,'#0072B2','Normalized'),(False,'#D55E00','Unnormalized')]:
        stack=np.stack([traces[(D,norm,s)].condition_B.to_numpy() for s in range(20)])
        axes[0,col].plot(range(801),np.median(stack,axis=0),color=color,label=label)
        axes[0,col].fill_between(range(801),stack.min(axis=0),stack.max(axis=0),color=color,alpha=.16)
        g=conditions[(conditions.D==D)&(conditions.normalize_rows==norm)]
        axes[1,col].scatter(g.max_condition,g.SNR,color=color,label=label,s=19,marker='o' if norm else '^')
    axes[0,col].set(title=f'{D} sources',xlabel='Separator update',ylabel='Condition number of B')
    axes[1,col].set(xlabel='Maximum condition number over training',ylabel='Final SNR (dB)')
    for ax in axes[:,col]:ax.grid(alpha=.18)
axes[0,0].legend(frameon=False,fontsize=8)
fig.savefig(HERE/'conditioning_diagnostics.pdf')
plt.close(fig)

clipping=ablation[ablation.Variant.isin(['Full method','without critic/gradient clipping'])]
audit={'training_calls':0,'ablation_cases':len(ablation),'paired_scenarios_verified':20,'conditioning_runs':len(conditions),
       'trace_points_per_run':801,'all_archived_cases_retained':True,'clipping_metric_differences_exactly_zero':True,
       'instrumented_vs_original_max_SNR_error_dB':replication,
       'maximum_raw_critic_output':float(clipping.max_abs_critic_output.max()),
       'maximum_raw_critic_gradient':float(clipping.max_grad_norm_critic.max()),
       'maximum_raw_separator_gradient':float(clipping.max_grad_norm_separator.max()),
       'ablation_nonfinite_events':int(ablation.num_nonfinite_events.sum()),
       'historical_raw_paired_statistics_reproduced':True,
       'primary_family_size':3,'sensitivity_family_size':3,'secondary_metric_family_size':9,
       'retrospective_inference_not_preregistered':True,'scope':'No original methods, inputs, protocols or results edited.'}
save_json('analysis_audit.json',audit)
save_json('source_manifest.json',manifest)
print(primary[['variant','mean_difference','ci95_low','ci95_high','wins','losses','ties','p_t_holm3','p_wilcoxon_holm3']].to_string(index=False))
print(pd.DataFrame(summary).to_string(index=False))
print(norm_contrasts[['D','mean_difference','ci95_low','ci95_high','p_t_holm2']].to_string(index=False))
print(json.dumps(audit,indent=2))
