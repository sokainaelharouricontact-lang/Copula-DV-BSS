import csv
from pathlib import Path
from campaign_support import read, save_new, read_trace, at_time, first_hit, IntegrityError


def csv_file(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def holm(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    result, previous = [None]*len(values), 0.
    for rank, i in enumerate(order):
        previous = max(previous, (len(values)-rank)*values[i])
        result[i] = min(1., previous)
    return result


def paired_summary(values, expected=20, higher_better=True):
    import numpy as np
    from scipy import stats
    v = np.asarray(values, dtype=float)
    row = {'n_paired': len(v), 'n_planned': expected, 'inference_available': len(v) == expected}
    if not len(v):
        return row
    if not np.isfinite(v).all():
        raise IntegrityError('Nonfinite paired metric: not silently discarded')
    better = v if higher_better else -v
    row.update(difference_mean=float(v.mean()),
               wins=int((better > 1e-10).sum()), losses=int((better < -1e-10).sum()),
               ties=int((np.abs(better) <= 1e-10).sum()))
    if len(v) == expected:
        sem = float(stats.sem(v))
        margin = float(stats.t.ppf(.975, len(v)-1))*sem
        p = float(stats.ttest_1samp(v, 0).pvalue) if sem else (1. if v.mean() == 0 else 0.)
        row.update(CI95_pointwise_low=float(v.mean()-margin),
                   CI95_pointwise_high=float(v.mean()+margin), p_raw=p)
    return row


def correct_family(rows):
    values = [r.get('p_raw', 1.) for r in rows]
    for row, adjusted in zip(rows, holm(values)):
        row['family_size_planned'] = len(rows)
        if row['inference_available']:
            row['p_Holm'] = adjusted
    return rows


def analyze():
    import numpy as np
    from campaign import verify, cfg, sizes, ROOT, OUT, case_path, stamp, sha
    from experience_2 import benchmark_utils as bu
    verify()
    if not any((OUT/'results').glob('*.json')):
        raise RuntimeError('No campaign results. Analysis cannot invent measurements.')
    destination = OUT/'analysis'/stamp()
    destination.mkdir(parents=True)
    p = cfg()
    records, traces, points = {}, {}, {}
    individual, trajectory_rows, outcome_rows, metric_errors = [], [], [], []
    metric_names = ('SNR(dB)', 'Amari', 'MSE', '|r|')
    for n in sizes():
        for seed in p['seeds']:
            for method in ('dv', 'keziou'):
                key = (n, seed, method)
                path = case_path(*key)
                if not path.exists():
                    outcome_rows.append(dict(N=n, seed=seed, method=method, status='pending'))
                    continue
                result = read(path)
                if method == 'keziou' and result.get('budget_source'):
                    source = result['budget_source']
                    if sha(ROOT/source['path']) != source['sha256']:
                        raise IntegrityError('New paired DV budget source changed')
                records[key] = result
                outcome_rows.append({k: result.get(k) for k in
                    ('N', 'seed', 'method', 'status', 'traceback', 'trace_path', 'log_path', 'last_completed_step')})
                trace = read_trace(ROOT/result['trace_path']) if result.get('trace_path') else []
                if not trace:
                    traces[key] = []
                    continue
                dataset = OUT/'datasets'/f'N{n}_seed{seed:02d}.npz'
                if sha(dataset) != result['dataset_sha256']:
                    raise IntegrityError(f'Dataset modified: {dataset}')
                with np.load(dataset) as data:
                    x, s, ae = data['X'], data['S'], data['A_eff']
                centered = x-x.mean(0)
                scored = []
                for row in trace:
                    w = np.asarray(row['W'])
                    scores = bu.evaluate_method('', centered@w.T, w, s, ae)
                    metrics = {m: float(scores[m]) for m in metric_names}
                    if not all(np.isfinite(v) for v in metrics.values()):
                        metric_errors.append(dict(N=n, seed=seed, method=method, step=row['step'],
                                                  reason='Nonfinite metric; row unavailable'))
                        continue
                    item = {**row, 'metrics': metrics}
                    scored.append(item)
                    trajectory_rows.append(dict(N=n, seed=seed, method=method,
                        step=row['step'], method_seconds=row['seconds'], **metrics))
                traces[key] = scored
                by_step = {r['step']: r for r in scored}
                for label, endpoint in result.get('endpoints', {}).items():
                    if endpoint is None or endpoint['step'] not in by_step:
                        continue
                    row = by_step[endpoint['step']]
                    points[n, seed, method, label] = row
                    individual.append(dict(N=n, seed=seed, method=method, endpoint=label,
                        worker_status=result['status'], iterations=row['step'], method_seconds=row['seconds'],
                        dataset_sha256=result['dataset_sha256'],
                        peak_allocated_bytes=row['peak_allocated_bytes'],
                        peak_reserved_bytes=row['peak_reserved_bytes'], **row['metrics']))

    summary = []
    columns = metric_names+('method_seconds', 'peak_allocated_bytes', 'peak_reserved_bytes')
    for n in sizes():
        for method, label in (('dv', 'fixed'), ('dv', 'extended'), ('keziou', 'fixed'),
                              ('keziou', 'matched800'), ('keziou', 'matched1600')):
            group = [r for r in individual if (r['N'], r['method'], r['endpoint']) == (n, method, label)]
            row = dict(N=n, method=method, endpoint=label, n_valid=len(group), n_planned=20,
                       n_missing=20-len(group), SNR_ge_30_count=sum(r['SNR(dB)'] >= 30 for r in group))
            if group:
                for col in columns:
                    values = np.array([r[col] for r in group], dtype=float)
                    row.update({col+'_mean': float(values.mean()),
                        col+'_sd': float(values.std(ddof=1)) if len(group)>1 else None,
                        col+'_median': float(np.median(values)), col+'_min': float(values.min())})
            summary.append(row)

    tests, differences = [], []
    def contrast(family, descriptor, first, second, metric):
        values = []
        for seed in p['seeds']:
            a, b = first(seed), second(seed)
            if a is None or b is None:
                continue
            delta = a['metrics'][metric]-b['metrics'][metric]
            values.append(delta)
            differences.append(dict(family=family, **descriptor, metric=metric, seed=seed,
                                    difference=delta, first_seconds=a['seconds'], second_seconds=b['seconds']))
        return dict(family=family, **descriptor, metric=metric,
                    **paired_summary(values, higher_better=metric != 'Amari'))

    for family, dl, kl in (('fixed', 'fixed', 'fixed'), ('matched800', 'fixed', 'matched800'),
                           ('matched1600', 'extended', 'matched1600')):
        family_rows = []
        for n in sizes():
            for seed in p['seeds']:
                d, k = records.get((n, seed, 'dv')), records.get((n, seed, 'keziou'))
                if d and k and d.get('dataset_sha256') and k.get('dataset_sha256'):
                    if d['dataset_sha256'] != k['dataset_sha256']:
                        raise IntegrityError('Unpaired method datasets')
            for metric in ('SNR(dB)', 'Amari'):
                family_rows.append(contrast(family, dict(N=n, direction='DV minus Keziou'),
                    lambda seed: points.get((n, seed, 'dv', dl)),
                    lambda seed: points.get((n, seed, 'keziou', kl)), metric))
        tests.extend(correct_family(family_rows))
    family_rows = [contrast('extension', dict(N=n, direction='DV1600 minus DV800'),
        lambda seed, n=n: points.get((n, seed, 'dv', 'extended')),
        lambda seed, n=n: points.get((n, seed, 'dv', 'fixed')), 'SNR(dB)') for n in sizes()]
    tests.extend(correct_family(family_rows))
    family_rows = []
    for lo, hi in zip(sizes()[:-1], sizes()[1:]):
        for method in ('dv', 'keziou'):
            family_rows.append(contrast('adjacent_N', dict(N_from=lo, N_to=hi, method=method,
                direction='larger N minus smaller N; same seed, nonnested data'),
                lambda seed: points.get((hi, seed, method, 'fixed')),
                lambda seed: points.get((lo, seed, method, 'fixed')), 'SNR(dB)'))
    tests.extend(correct_family(family_rows))

    def within(n, seed, method, budget):
        trace = traces.get((n, seed, method), [])
        dv_extended = points.get((n, seed, 'dv', 'extended'))
        if not trace or dv_extended is None:
            return None
        horizon = min(trace[-1]['seconds'], dv_extended['seconds'])
        return at_time(trace, budget, horizon)

    family_rows = []
    for n in p['sizes_control']:
        for budget in p['curve_budgets_seconds']:
            family_rows.append(contrast('curve_common_time', dict(N=n, budget_seconds=budget,
                direction='DV minus Keziou; last recorded completed state'),
                lambda seed: within(n, seed, 'dv', budget),
                lambda seed: within(n, seed, 'keziou', budget), 'SNR(dB)'))
    tests.extend(correct_family(family_rows))

    curves, threshold_rows, threshold_summary = [], [], []
    for n in sizes():
        available = [v['seconds'] for k, v in points.items() if k[0] == n and k[2:] == ('dv', 'extended')]
        grid = sorted(set(np.linspace(0, max(available), 81).tolist()+p['curve_budgets_seconds'])) if available else []
        for method in ('dv', 'keziou'):
            for seconds in grid:
                vals = [within(n, seed, method, seconds) for seed in p['seeds']]
                vals = [v['metrics']['SNR(dB)'] for v in vals if v is not None]
                curves.append(dict(N=n, method=method, seconds=seconds, n_valid=len(vals), n_planned=20,
                    SNR_mean=float(np.mean(vals)) if vals else None,
                    SNR_sd=float(np.std(vals, ddof=1)) if len(vals)>1 else None))
            for threshold in p['accuracy_thresholds_db']:
                group = []
                for seed in p['seeds']:
                    r = records.get((n, seed, method))
                    trace = traces.get((n, seed, method), [])
                    d = points.get((n, seed, 'dv', 'extended'))
                    horizon = min(trace[-1]['seconds'], d['seconds']) if trace and d else None
                    hit = first_hit(trace, threshold, horizon)
                    state = ('hit' if hit is not None else
                             'pending' if r is None else
                             'technical_or_incomplete_horizon' if r['status'] != 'ok' or d is None else
                             'not_reached_within_horizon')
                    row = dict(N=n, seed=seed, method=method, threshold_db=threshold,
                               status=state, first_recorded_hit_seconds=hit, observed_horizon_seconds=horizon)
                    threshold_rows.append(row)
                    group.append(row)
                hit_times = [g['first_recorded_hit_seconds'] for g in group if g['status'] == 'hit']
                threshold_summary.append(dict(N=n, method=method, threshold_db=threshold, n_planned=20,
                    n_hit=len(hit_times), n_not_reached=sum(g['status']=='not_reached_within_horizon' for g in group),
                    n_technical=sum(g['status']=='technical_or_incomplete_horizon' for g in group),
                    n_pending=sum(g['status']=='pending' for g in group),
                    median_seconds_conditional_on_hit=float(np.median(hit_times)) if hit_times else None))

    for name, rows in [('individual_results', individual), ('summary', summary), ('outcomes', outcome_rows),
                       ('trajectory_metrics', trajectory_rows), ('paired_differences', differences),
                       ('paired_tests', tests), ('precision_time_coverage', curves),
                       ('time_to_accuracy_individual', threshold_rows), ('time_to_accuracy_summary', threshold_summary),
                       ('metric_errors', metric_errors)]:
        csv_file(destination/(name+'.csv'), rows)
    sessions = [read(f) for f in (OUT/'sessions').glob('*.json')]
    supervisors = [read(f) for f in (OUT/'attempts').glob('*.supervisor.json')]
    validations = [read(f) for f in (OUT/'validation').glob('*.json')]
    counts = {s: sum(r['status'] == s for r in outcome_rows)
              for s in ('ok', 'case_error', 'timeout', 'crashed', 'fatal_error', 'pending')}
    save_new(destination/'audit.json', dict(status_counts=counts, metric_errors=metric_errors,
        protected_files_verified=verify(), validation_lock_sha256=sha(OUT/'validation_lock.json'),
        total_session_seconds=sum(r['elapsed_seconds'] for r in sessions),
        total_worker_wall_seconds=sum(r['process_wall_seconds'] for r in supervisors),
        total_validation_seconds=sum(r['elapsed_seconds'] for r in validations),
        cost_scope='Session includes setup/I/O and worker execution; analysis and idle gaps excluded. Worker subset must not be added again.',
        statistics=p['statistics'], memory_scope=p['memory']))
    figures(destination, summary, curves, p)
    (destination/'README.md').write_text(
        '# Exp5 V2 analysis\n\n'+str(counts)+'\n\n'
        'Every planned case is listed in outcomes.csv. Technical failures are not low recovery scores. '
        'Partial completed endpoints remain identified by worker_status. Incomplete contrasts have no p-value or inferential CI. '
        'Each Holm family retains its prespecified size. Confidence intervals are pointwise, not simultaneous.\n\n'
        'Figure curves use the last recorded completed iterate, never a future iterate or extrapolation beyond a measured horizon. '
        'DV is recorded every 20 updates and Keziou every update; threshold times have different discretization. '
        'Only complete 20-seed curve segments appear as solid lines; partial coverage is dashed and archived in the coverage CSV. '
        'Threshold medians are conditional on observing a hit, with counts; they are not unconditional population medians.\n\n'
        'The main fixed-budget endpoints are DV800 and Keziou30. Extended DV1600 and matched-time results are separate. '
        'No converged-solution or universal memory advantage is established by these measurements. '
        'See ../../../integration_plan.md for the main section 3.6 / Supplement S5 integration map.\n', encoding='utf-8')
    print(destination)


def figures(destination, summary, curves, config):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), constrained_layout=True)
    for method, label in (('dv', 'Copula-DV, 800 updates'), ('keziou', 'Keziou, 30 updates')):
        rows = [r for r in summary if r['method']==method and r['endpoint']=='fixed' and r['n_valid']]
        for ax, col, scale in zip(axes, ('SNR(dB)_mean', 'method_seconds_median', 'peak_allocated_bytes_median'), (1, 1, 2**20)):
            ax.plot([r['N'] for r in rows], [r[col]/scale for r in rows], 'o-', label=label)
            for r in rows:
                if r['n_valid'] < 20:
                    ax.annotate(f'n={r["n_valid"]}', (r['N'], r[col]/scale), fontsize=7)
    for ax, label in zip(axes, ('Mean SNR (dB)', 'Median fitting time (s)', 'Median peak allocated GPU memory (MiB)')):
        ax.set(xscale='log', xlabel='N', ylabel=label)
        ax.grid(alpha=.2)
    axes[1].set_yscale('log')
    axes[2].set_yscale('log')
    axes[0].legend(fontsize=7)
    for suffix in ('pdf', 'png'):
        fig.savefig(destination/('scalability.'+suffix), dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for ax, method in zip(axes, ('dv', 'keziou')):
        for n in config['sizes_control']+config['sizes_new']:
            rows = [r for r in curves if r['N']==n and r['method']==method and r['n_valid']]
            if not rows:
                continue
            xs = np.array([r['seconds'] for r in rows])
            ys = np.array([r['SNR_mean'] for r in rows])
            full = np.array([r['n_valid']==20 for r in rows])
            line, = ax.plot(xs, np.where(full, ys, np.nan), label=f'N={n}')
            ax.plot(xs, np.where(~full, ys, np.nan), '--', color=line.get_color())
        ax.set(title=method, xlabel='Synchronized fitting time (s)', ylabel='Mean SNR (dB)')
        ax.grid(alpha=.2)
        ax.legend(fontsize=7)
    fig.suptitle('Solid: 20 seeds; dashed: incomplete coverage (see CSV)')
    for suffix in ('pdf', 'png'):
        fig.savefig(destination/('precision_time.'+suffix), dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    analyze()
