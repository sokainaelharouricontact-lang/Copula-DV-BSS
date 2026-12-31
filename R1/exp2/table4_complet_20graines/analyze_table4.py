from __future__ import annotations
import csv
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from run_table4 import ROOT, BASE, OUT, config, verify_hashes, existing_rows, result_path, read_json, state, token


def csv_file(path, rows):
    names = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


def main():
    frozen = verify_hashes()
    p = config()
    import numpy as np
    from scipy import stats
    directory = OUT / 'analysis' / token()
    directory.mkdir(parents=True, exist_ok=False)
    rows = []
    for r in existing_rows():
        rows.append({'method': r['method'], 'seed': int(r['seed']), 'status': 'ok',
                     'SNR(dB)': float(r['SNR']), 'Amari': float(r['Amari']),
                     'source': p['existing_results'], 'origin': 'archived_table4',
                     'SNR_sign_consistent': float(r['SNR_sign_consistent']),
                     'method_call_seconds': None, 'operational_seconds': None})
    for key in p['method_order']:
        for seed in p['seeds']:
            status = state(key, seed, frozen)
            base = {'method': p['methods'][key]['label'], 'seed': seed, 'status': status,
                    'origin': 'new_extension', 'source': result_path(key, seed).relative_to(ROOT).as_posix()}
            if status == 'ok':
                r = read_json(result_path(key, seed))
                for metric in ('SNR(dB)', 'Amari', '|r|', 'MSE', 'method_call_seconds',
                               'method_internal_seconds', 'operational_seconds',
                               'condition_W_input_coordinates', 'sigma_min_W_input_coordinates',
                               'dataset_sha256', 'artifact'):
                    base[metric] = r.get(metric)
            elif status == 'error':
                r = read_json(result_path(key, seed))
                base.update(error=r.get('error'), traceback=r.get('traceback'))
            rows.append(base)
    methods = p['existing_methods'] + [p['methods'][k]['label'] for k in p['method_order']]
    assert len(methods) == 11 and len(rows) == 220
    assert len({(r['method'], r['seed']) for r in rows}) == 220
    csv_file(directory / 'individual_results.csv', rows)
    summary = []
    for method in methods:
        group = [r for r in rows if r['method'] == method]
        good = [r for r in group if r['status'] == 'ok']
        record = {'method': method, 'n_ok': len(good), 'n_error': sum(r['status']=='error' for r in group),
                  'n_pending': sum(r['status']=='pending' for r in group),
                  'success_30dB': sum(r['SNR(dB)'] >= 30 for r in good)}
        record['success_rate'] = record['success_30dB'] / 20 if len(good) == 20 else None
        for metric in ('SNR(dB)', 'Amari', 'method_call_seconds', 'operational_seconds'):
            values = np.array([r[metric] for r in good if r.get(metric) is not None], dtype=float)
            record[metric + '_n'] = len(values)
            for key in ('mean', 'std', 'median', 'min', 'max'):
                value = None
                if len(values):
                    if key == 'std':
                        value = float(np.std(values, ddof=1)) if len(values) > 1 else None
                    else:
                        value = float(getattr(np, key)(values))
                record[metric + '_' + key] = value
        summary.append(record)
    csv_file(directory / 'summary.csv', summary)
    indexed = {(r['method'], r['seed']): r for r in rows}
    reference = p['analysis']['primary_reference']
    tests, differences = [], []
    for comparator in methods:
        if comparator == reference:
            continue
        for metric in p['analysis']['primary_metrics']:
            d = []
            for seed in p['seeds']:
                a, b = indexed[reference, seed], indexed[comparator, seed]
                if a['status'] == b['status'] == 'ok':
                    delta = a[metric] - b[metric]
                    d.append(delta)
                    differences.append({'reference': reference, 'comparator': comparator,
                                        'metric': metric, 'seed': seed, 'difference_reference_minus_comparator': delta})
            test = {'reference': reference, 'comparator': comparator, 'metric': metric,
                    'n_pairs': len(d), 'family_size': 20, 'tested': len(d) == 20,
                    'CI_type': 'pointwise 95%', 'difference_direction': 'reference minus comparator'}
            if len(d) == 20:
                d = np.asarray(d)
                mean, sd = float(d.mean()), float(d.std(ddof=1))
                benefit = d if metric == 'SNR(dB)' else -d
                test.update(wins=int((benefit > 1e-12).sum()), losses=int((benefit < -1e-12).sum()),
                            ties=int((np.abs(benefit) <= 1e-12).sum()), mean_difference=mean)
                if sd == 0:
                    probability = 1.0 if mean == 0 else 0.0
                    half = 0.0
                else:
                    probability = float(stats.ttest_1samp(d, 0.0).pvalue)
                    half = float(stats.t.ppf(.975, 19) * sd / math.sqrt(20))
                test.update(CI95_low=mean-half, CI95_high=mean+half, p_raw=probability)
            else:
                test.update(p_raw=1.0, reason='Inference withheld: incomplete 20-seed pairing')
            tests.append(test)
    assert len(tests) == 20
    ordering = sorted(range(len(tests)), key=lambda i: tests[i]['p_raw'])
    running = 0.0
    for rank, index in enumerate(ordering):
        running = max(running, min(1.0, (20-rank)*tests[index]['p_raw']))
        tests[index]['p_Holm'] = running
    csv_file(directory / 'paired_differences.csv', differences)
    csv_file(directory / 'paired_tests_Holm.csv', tests)

    complete = all(r['n_ok'] == 20 for r in summary)
    caption = ('Historical FGM benchmark, 20 paired seeds per method. Mean $\\pm$ standard deviation; '
               'original method-specific training budgets. Six configurations are reused and five are newly evaluated.')
    if not complete:
        caption = 'INCOMPLETE CAMPAIGN: do not insert this table into the manuscript. ' + caption
    lines = [r'\begin{table}[htbp]', r'\centering', r'\small', r'\caption{'+caption+'}',
             r'\label{tab:exp2_dependent}', r'\begin{tabular}{lccc}', r'\toprule',
             r'Method & $n$ & SNR (dB) & Amari \\', r'\midrule']
    for r in summary:
        values = []
        for metric, digits in [('SNR(dB)', 2), ('Amari', 4)]:
            a, b = r[metric+'_mean'], r[metric+'_std']
            values.append('--' if a is None or b is None else ('$%.*f \\pm %.*f$' % (digits,a,digits,b)))
        lines.append(' & '.join([r['method'], str(r['n_ok'])] + values) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    (directory / 'table4_complete.tex').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    sessions = [read_json(f) for f in sorted((OUT/'sessions').glob('*.json'))]
    costs = {'campaign_sessions': len(sessions), 'session_wall_seconds': sum(s['wall_seconds'] for s in sessions),
             'worker_wall_including_process_seconds': sum(read_json(f)['wall_including_process_seconds']
                for f in (OUT/'timings').glob('*.json')),
             'note': 'New extension costs only; historical Table4 runtimes are not reconstructed or mixed with current timings.'}
    (directory / 'costs.json').write_text(json.dumps(costs, indent=2), encoding='utf-8')
    errors = [r for r in rows if r['status'] == 'error']
    (directory / 'errors.json').write_text(json.dumps(errors, indent=2), encoding='utf-8')
    report = ['Table 4 extension: ' + ('COMPLETE' if complete else 'INCOMPLETE'),
              '11 configurations, 20 paired scenarios; historical same-sample protocol.',
              'Six configurations reused; five evaluated with their original budgets and initialization policies.',
              'Primary Holm family: 10 comparator contrasts x 2 metrics = 20 tests.',
              'Confidence intervals are pointwise, not simultaneous. No equivalence claim is made.',
              'Errors and missing cases are retained; no paired inference without all 20 cases.',
              'Original five-seed tables are not overwritten; no manuscript or response was edited.',
              'No sign-aware initialization, new source generator, or test-score checkpoint was introduced.',
              'Matched source seeds do not imply matched computation or equally tuned critics.',
              'Run-level timing includes original diagnostic work; it is not a matched-time accuracy comparison.']
    (directory / 'README.txt').write_text('\n'.join(report)+'\n', encoding='utf-8')
    verify_hashes()
    (directory / 'audit.json').write_text(json.dumps({'fingerprint': frozen, 'complete': complete,
         'protected_hashes_unchanged': True, 'rows': len(rows), 'new_fits_expected':100,
         'new_fit_errors':len(errors), 'method_count':11, 'hypothesis_count':20}, indent=2), encoding='utf-8')
    print(directory)
    return 0 if complete else 2


if __name__ == '__main__':
    raise SystemExit(main())
