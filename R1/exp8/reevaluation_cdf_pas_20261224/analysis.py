import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import numpy as np
from scipy import stats

BASE = Path(__file__).resolve().parent


def holm(values):
    valid = np.array([v is not None and np.isfinite(v) for v in values])
    p = np.array([float(v) if flag else 1.0 for v, flag in zip(values, valid)])
    order = np.argsort(p, kind='stable')
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1., np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return [float(a) if flag else None for a, flag in zip(adjusted, valid)]


def paired_test(differences, metric, required_n=20):
    d = np.asarray(differences, dtype=float)
    tolerance = 1e-10 if metric == 'SNR_dB' else 1e-12
    direction = 1 if metric == 'SNR_dB' else -1
    row = {'n_pairs': len(d), 'mean_difference': float(np.mean(d)) if len(d) else None,
           'wins': int(np.sum(direction*d > tolerance)), 'losses': int(np.sum(direction*d < -tolerance)),
           'ties': int(np.sum(np.abs(d) <= tolerance)), 'p_raw': None,
           'ci95_low': None, 'ci95_high': None, 'inference_available': len(d) == required_n}
    if len(d) != required_n:
        return row
    sd = float(np.std(d, ddof=1))
    if sd == 0:
        row.update(p_raw=1.0 if row['mean_difference'] == 0 else 0.0,
                   ci95_low=row['mean_difference'], ci95_high=row['mean_difference'])
    else:
        sem = sd / math.sqrt(len(d))
        half = float(stats.t.ppf(.975, len(d)-1)) * sem
        row.update(p_raw=float(2 * stats.t.sf(abs(row['mean_difference']/sem), len(d)-1)),
                   ci95_low=row['mean_difference']-half, ci95_high=row['mean_difference']+half)
    return row


def contrasts_spec(config):
    for family in config['families']:
        for profile in config['profiles']:
            for budget in config['budgets_seconds']:
                group = 'primary_48' if budget == config['primary_budget_seconds'] else 'secondary_96'
                for comparator in ('Keziou_full', 'Keziou_mini'):
                    for metric in ('SNR_dB', 'Amari'):
                        yield group, family, profile, 'matched_time', budget, comparator, metric
            for metric in ('SNR_dB', 'Amari'):
                yield 'fixed_updates_24', family, profile, 'fixed_updates', None, 'Keziou_full', metric


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def analyze():
    import experiment as exp
    exp.verify()
    config = exp.cfg()
    results = []
    missing = []
    for task in exp.tasks(config):
        path = exp.folder_for(*task) / 'result.json'
        if path.exists():
            results.append(exp.read(path))
        else:
            missing.append(task)
    dest = exp.OUT / 'analysis' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f')
    dest.mkdir(parents=True)
    all_endpoints, errors, operational, numerical_changes = [], [], [], []
    lookup = {}
    for r in results:
        identity = {k: r[k] for k in ('family', 'profile', 'seed', 'method')}
        operational.append({**identity, 'status': r['status'],
            **{k: r.get(k) for k in ('iterations', 'method_seconds', 'training_wall_seconds',
                                   'total_case_wall_seconds', 'recording_overhead_seconds',
                                   'numerical_precision', 'query_block_rows',
                                   'peak_allocated_bytes', 'peak_reserved_bytes')}})
        change = r.get('historical_reproduction')
        if change:
            numerical_changes.append({**identity, 'fit_status': r['status'], **change})
        if r['status'] != 'ok':
            errors.append({**identity, 'status': r['status'], 'traceback': r.get('traceback'),
                           'historical_reproduction': json.dumps(r.get('historical_reproduction'))})
        for endpoint in r.get('endpoints', []):
            flat = {**identity, 'fit_status': r['status'], **endpoint}
            all_endpoints.append(flat)
            if r['status'] == 'ok' and endpoint['available']:
                key = (r['family'], r['profile'], r['seed'], r['method'], endpoint['kind'], endpoint['budget_seconds'])
                lookup[key] = endpoint
    write_csv(dest / 'individual_endpoints.csv', all_endpoints)
    write_csv(dest/'additional_fixed_endpoints.csv', [r for r in all_endpoints if r['kind'].startswith('diagnostic_updates_')])
    write_csv(dest / 'errors.csv', errors)
    write_csv(dest / 'operational_costs.csv', operational)
    write_csv(dest / 'precision_and_reproduction_differences.csv', numerical_changes)
    summaries = []
    for family in config['families']:
        for profile in config['profiles']:
            for method in config['methods']:
                for kind, budget in [('fixed_updates', None)] + [('matched_time', b) for b in config['budgets_seconds']]:
                    rows = [lookup[(family, profile, seed, method, kind, budget)] for seed in config['seeds']
                            if (family, profile, seed, method, kind, budget) in lookup]
                    row = {'family': family, 'profile': profile, 'method': method, 'kind': kind,
                           'budget_seconds': budget, 'n_valid': len(rows), 'n_expected': 20,
                           'n_missing_or_failed': 20-len(rows),
                           'n_SNR_at_least_30': sum(r['SNR_dB'] >= 30 for r in rows),
                           'n_alignment_preserves_copula': sum(r['alignment_preserves_copula'] for r in rows)}
                    for metric in config['metrics'] + ['actual_method_seconds', 'iteration', 'peak_allocated_bytes', 'peak_reserved_bytes']:
                        values = [r[metric] for r in rows if r.get(metric) is not None and np.isfinite(r[metric])]
                        row[metric+'_n_finite'] = len(values)
                        for name, fn in [('mean', np.mean), ('std', lambda v: np.std(v, ddof=1)),
                                         ('median', np.median), ('min', np.min), ('max', np.max)]:
                            row[metric+'_'+name] = float(fn(values)) if values and (name != 'std' or len(values)>1) else None
                    summaries.append(row)
    write_csv(dest / 'summary_by_family_profile.csv', summaries)
    pooled = []
    for family in config['families'] + ['all_families']:
        n_cells = 12 if family == 'all_families' else 4
        for method in config['methods']:
            for kind, budget in [('fixed_updates', None)] + [('matched_time', b) for b in config['budgets_seconds']]:
                rows = [value for key, value in lookup.items() if (family=='all_families' or key[0]==family)
                        and key[3]==method and key[4]==kind and key[5]==budget]
                row = {'family': family, 'method': method, 'kind': kind, 'budget_seconds': budget,
                       'n_cases_valid': len(rows), 'n_cases_expected': 20*n_cells,
                       'n_seed_groups_planned': 20, 'inference': 'descriptive only'}
                for metric in config['metrics'] + ['actual_method_seconds', 'iteration', 'peak_allocated_bytes', 'peak_reserved_bytes']:
                    values = [r[metric] for r in rows if r.get(metric) is not None and np.isfinite(r[metric])]
                    row[metric+'_mean'] = float(np.mean(values)) if values else None
                    row[metric+'_std'] = float(np.std(values, ddof=1)) if len(values)>1 else None
                    row[metric+'_median'] = float(np.median(values)) if values else None
                pooled.append(row)
    write_csv(dest / 'summary_pooled_descriptive.csv', pooled)
    paired, differences = [], []
    for group, family, profile, kind, budget, comparator, metric in contrasts_spec(config):
        d = []
        for seed in config['seeds']:
            ka = (family, profile, seed, 'CopulaDV', kind, budget)
            kb = (family, profile, seed, comparator, kind, budget)
            if ka not in lookup or kb not in lookup:
                continue
            delta = lookup[ka][metric] - lookup[kb][metric]
            if not np.isfinite(delta):
                continue
            d.append(delta)
            differences.append({'family': family, 'profile': profile, 'seed': seed, 'kind': kind,
                'budget_seconds': budget, 'comparator': comparator, 'metric': metric,
                'DV_value': lookup[ka][metric], 'comparator_value': lookup[kb][metric],
                'DV_minus_comparator': delta, 'Holm_family': group})
        paired.append({'family': family, 'profile': profile, 'kind': kind, 'budget_seconds': budget,
            'comparator': comparator, 'metric': metric, 'Holm_family': group, **paired_test(d, metric)})
    for name, size in [('primary_48', 48), ('secondary_96', 96), ('fixed_updates_24', 24)]:
        rows = [r for r in paired if r['Holm_family'] == name]
        assert len(rows) == size
        for r, p in zip(rows, holm([r['p_raw'] for r in rows])):
            r['p_Holm'] = p
            r['Holm_family_size'] = size
    write_csv(dest / 'paired_tests.csv', paired)
    write_csv(dest / 'paired_differences.csv', differences)
    grouped = []
    for kind, budget in [('fixed_updates', None)] + [('matched_time', b) for b in config['budgets_seconds']]:
        for comparator in ('Keziou_full', 'Keziou_mini'):
            if kind == 'fixed_updates' and comparator == 'Keziou_mini':
                continue
            for metric in ('SNR_dB', 'Amari'):
                for seed in config['seeds']:
                    subset = [r for r in differences if r['seed'] == seed and r['kind'] == kind
                              and r['budget_seconds'] == budget and r['comparator'] == comparator and r['metric'] == metric]
                    grouped.append({'seed': seed, 'kind': kind, 'budget_seconds': budget,
                        'comparator': comparator, 'metric': metric, 'n_cells': len(subset),
                        'mean_difference_over_12_cells': float(np.mean([r['DV_minus_comparator'] for r in subset])) if len(subset)==12 else None})
    write_csv(dest / 'seed_group_descriptive_differences.csv', grouped)
    make_figures(dest, summaries, config)
    report = ['# Exp. 8: increasing CDF, developed Keziou steps and common timing reevaluation', '',
        f'Results: {len(results)}/720; successful: {sum(r["status"]=="ok" for r in results)}; missing: {len(missing)}; unsuccessful: {len(errors)}.',
        'Partial analyses are provisional. No missing hypothesis is claimed significant.', '',
        'The main budget is 8.310782600659877 s. Primary Holm family: 48 tests. Secondary budgets: 96 tests. Fixed endpoints: 24 tests.',
        'Confidence intervals are pointwise. Positive differences favor DV for SNR; negative differences favor DV for Amari.',
        'Four profiles sharing seeds are not independent replicates. No pooled significance claim is made.',
        'All methods use the exact reference and identity starts after their recorded preprocessing.',
        'Copula-DV uses float32. Keziou uses float32 separators/kernels and float64 finite-difference target scores, cast back to float32. This is mixed precision.',
        'Keziou query blocks contain 256 rows. Full uses all 4000 references; mini uses an independently resampled subset of 1024. Blocking is not subsampling.',
        'Both Keziou variants use an increasing CDF. Full: constant step 0.1. Subsampled: step 1/k^0.8. Bandwidth formulas unchanged. Settings developed on separate Kaggle data, then locally checked before final-data fitting.',
        'This is a paired reevaluation of previously examined cases, not confirmation on previously unseen data. Local transfer checks are separate from final results.',
        'Old/new fixed-iteration differences are in precision_and_reproduction_differences.csv. Time-budget differences also reflect different numbers of completed updates.',
        'CUDA memory fields report peak allocated/reserved PyTorch tensors, not total GPU/device/Windows shared memory.',
        'Keziou_mini is a separately labelled subset variant, not a renamed full-batch result.',
        'The fixed-update analysis and matched-time analyses are distinct. MSE uses historical output-scale alignment.',
        'Source-based alignment diagnostics and SIR are evaluated after selection; they never guide fitting.',
        'Timing includes preprocessing, initialization and updates, excludes diagnostic recording, source scoring and disk I/O. Both training wall and total case costs are exported.',
        'Errors and reproduction failures are retained. Original methods/manuscript were not edited.', '',
        '## Primary paired contrasts', '',
        '| Family | Profile | Comparator | Metric | n | DV minus comparator | 95% CI | p Holm | W/L/T |',
        '|---|---|---|---|---:|---:|---|---:|---|']
    def fmt(v):
        return 'unavailable' if v is None else f'{v:.5g}'
    for r in paired:
        if r['Holm_family'] == 'primary_48':
            report.append(f'| {r["family"]} | {r["profile"]} | {r["comparator"]} | {r["metric"]} | {r["n_pairs"]} | {fmt(r["mean_difference"])} | [{fmt(r["ci95_low"])}, {fmt(r["ci95_high"])}] | {fmt(r["p_Holm"])} | {r["wins"]}/{r["losses"]}/{r["ties"]} |')
    (dest / 'report.md').write_text('\n'.join(report)+'\n', encoding='utf-8')
    exp.save(dest / 'audit.json', {'utc': exp.utc(), 'frozen_files_unchanged': exp.verify(),
        'fits_present': len(results), 'fits_expected': 720, 'missing': missing, 'unsuccessful': len(errors),
        'primary_tests': 48, 'secondary_tests': 96, 'fixed_tests': 24})
    return str(dest)


def make_figures(dest, summaries, config):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {'CopulaDV': '#245b98', 'Keziou_full': '#c45e2b', 'Keziou_mini': '#258568'}
    for metric in ('SNR_dB', 'Amari'):
        fig, axes = plt.subplots(3, 4, figsize=(14, 9), squeeze=False)
        for i, family in enumerate(config['families']):
            for j, profile in enumerate(config['profiles']):
                ax = axes[i, j]
                for method in config['methods']:
                    rows = [r for r in summaries if r['family']==family and r['profile']==profile
                            and r['method']==method and r['kind']=='matched_time' and r['n_valid']]
                    rows.sort(key=lambda r: r['budget_seconds'])
                    if rows:
                        ax.errorbar([r['budget_seconds'] for r in rows], [r[metric+'_mean'] for r in rows],
                                    yerr=[r[metric+'_std'] or 0 for r in rows], marker='o', capsize=2,
                                    color=colors[method], label=method)
                ax.set_title(f'{family} / {profile}', fontsize=9)
                ax.set_xlabel('Method time budget (s)')
                ax.set_ylabel('Mean SNR (dB)' if metric=='SNR_dB' else 'Mean Amari index')
                ax.grid(alpha=.2)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc='upper center', ncol=3)
        fig.suptitle('Mean +/- SD over available seeds; missing cases are disclosed in the tables', y=.95, fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, .92))
        fig.savefig(dest / f'budget_profiles_{metric}.pdf')
        fig.savefig(dest / f'budget_profiles_{metric}.png', dpi=150)
        plt.close(fig)
