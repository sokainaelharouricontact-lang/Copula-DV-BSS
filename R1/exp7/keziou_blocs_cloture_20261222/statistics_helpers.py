import csv
from pathlib import Path
from support import IntegrityError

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
