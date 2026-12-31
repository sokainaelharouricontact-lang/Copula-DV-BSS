from __future__ import annotations
import os
import sys
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'
import csv
import hashlib
import importlib.util
import json
import math
import time
import traceback
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
R1 = BASE.parent
ROOT = R1.parent
OUT = HERE / 'outputs'
LOCK = OUT / 'lock.json'
STOP = HERE / 'STOP_AFTER_RUN'

_spec = importlib.util.spec_from_file_location('d3_common_generator_pilot', BASE / 'etude_D3.py')
p = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = p
_spec.loader.exec_module(p)
from targets import Target

SEEDS = list(range(1912241000, 1912241020))
N_FIT, N_TEST = 4000, 4000
DV_SETTINGS = dict(num_epochs=1600, batch_size=1024, hidden_dim=128, lr=1e-3, milestones=[300],
                   critic_steps=1, return_best=False, torch_seed=42, copula_seed=1234, verbose=False)
KEZIOU_FIXED = (30, 120)
KEZIOU_MIN = 120
KEZIOU_MAX = 100000
KEZIOU_BLOCK_ROWS = 256
BLOCKED = R1 / 'exp7' / 'keziou_blocs_cloture_20261222' / 'blocked_full.py'
GATE = dict(seed=1912171000, scenario='quadratic', snr_fitting=37.767618592385894, tol_db=0.01,
            source='R1/methodes_dependance_D3/copula_principal1600_3graines_20261224 (same data rule and settings)')


def q2(v):
    return 6 * v * v - 6 * v + 1


def iq2(v):
    return 2 * v ** 3 - 3 * v * v + v


class QuadraticTree:
    d = 3

    def __init__(self, theta=1.):
        self.theta = theta

    def sample(self, n, rng):
        z = rng.random((n, 3))
        u = z.copy()
        for j in (1, 2):
            a = self.theta * q2(u[:, j - 1])
            v = z[:, j].copy()
            for _ in range(10):
                v = np.clip(v - (v + a * iq2(v) - z[:, j]) / (1 + a * q2(v)), 0., 1.)
            if np.max(abs(v + a * iq2(v) - z[:, j])) > 1e-11:
                raise FloatingPointError('Conditional quantile inversion did not converge')
            u[:, j] = v
        return np.clip(u, 1e-14, 1 - 1e-14)

    def logpdf(self, u):
        return (np.log1p(self.theta * q2(u[:, 0]) * q2(u[:, 1]))
                + np.log1p(self.theta * q2(u[:, 1]) * q2(u[:, 2])))

    def score_survival(self, u):
        u = np.clip(np.asarray(u), 1e-8, 1 - 1e-8)
        result = np.zeros_like(u)
        for j in range(3):
            hi, lo = u.copy(), u.copy()
            hi[:, j] = np.clip(hi[:, j] + 1e-5, 1e-8, 1 - 1e-8)
            lo[:, j] = np.clip(lo[:, j] - 1e-5, 1e-8, 1 - 1e-8)
            result[:, j] = (self.logpdf(1 - hi) - self.logpdf(1 - lo)) / (hi[:, j] - lo[:, j])
        return result


SCENARIOS = {
    'quadratic': dict(make=lambda: QuadraticTree(1.), label='quadratic tree (weak, amplitude dependence)',
                      reflected_keziou=False),
    'clayton_055': dict(make=lambda: Target('B', 'clayton', 0.55), label='Clayton chain, tau 0.55 per edge',
                        reflected_keziou=True),
    'clayton_070': dict(make=lambda: Target('B', 'clayton', 0.70), label='Clayton chain, tau 0.70 per edge',
                        reflected_keziou=True),
}


def methods_of(scenario):
    m = ['dv800', 'dv', 'keziou']
    if SCENARIOS[scenario]['reflected_keziou']:
        m.append('keziou_reflected')
    return m + ['bca', 'tca', 'fastica']


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_new(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False,
                              default=lambda v: v.tolist() if isinstance(v, np.ndarray) else
                              (v.item() if hasattr(v, 'item') else str(v))), encoding='utf-8')
    if path.exists():
        raise FileExistsError(path)
    tmp.replace(path)


def code_files():
    files = [Path(__file__), HERE / 'protocol.json', BASE / 'etude_D3.py', BASE / 'targets.py',
             BASE / 'controle_commun_20261217' / 'control.py',
             p.ORIGINAL / 'methodes' / 'copula_dv_method.py', p.ORIGINAL / 'methodes' / 'keziou_method.py',
             p.ORIGINAL / 'methodes' / 'fastica_method.py', p.SNAPSHOT / 'experience_4' / 'benchmark_utils.py',
             p.THIRD / 'BCA.py', BLOCKED, R1 / 'exp2' / 'keziou_blocs_precision' / 'blocked.py']
    return {str(f.relative_to(ROOT)).replace('\\', '/'): sha(f) for f in files}


def result_path(scenario, seed, method):
    return OUT / 'results' / scenario / str(seed) / f'{method}.json'


def make_data(target, seed):
    a = p.BU.make_dense_mixing_matrix(3, np.random.default_rng([seed, 1]), cond_max=15.)
    s = np.sqrt(3) * (2 * target.sample(N_FIT, np.random.default_rng([seed, 2])) - 1)
    x = s @ a.T
    xw, _, whitener, _ = p.BU.whiten_observations_np(x, np.eye(3))
    return dict(A=a, X=x, Xw=xw, P=whitener, mean=x.mean(0), S=s)


def test_sources(target, seed):
    return np.sqrt(3) * (2 * target.sample(N_TEST, np.random.default_rng([seed, 4])) - 1)


def corner_occupancy(s):
    lo, hi = np.quantile(s, 0.1, axis=0), np.quantile(s, 0.9, axis=0)
    out = {}
    for code in range(8):
        sides = [(code >> j) & 1 for j in range(3)]
        mask = np.ones(len(s), bool)
        for j, side in enumerate(sides):
            mask &= (s[:, j] >= hi[j]) if side else (s[:, j] <= lo[j])
        out[''.join('H' if t else 'L' for t in sides)] = float(mask.mean())
    return out


def score(target, seed, z, w):
    fit = p.evaluate(z['S'], (z['X'] - z['mean']) @ w.T, w, z['A'])
    st = test_sources(target, seed)
    test = p.evaluate(st, (st @ z['A'].T - z['mean']) @ w.T, w, z['A'])
    for res, s, y in ((fit, z['S'], (z['X'] - z['mean']) @ w.T), (test, st, (st @ z['A'].T - z['mean']) @ w.T)):
        sc, yc = s - s.mean(0), (y - y.mean(0))[:, res['permutation']]
        alpha = (sc * yc).sum(0) / (sc * sc).sum(0)
        res['MSE_output_scale'] = float(np.mean((yc - sc * alpha) ** 2))
    return dict(fitting=fit, test=test)


def dv_module(target, scenario):
    module = p.private_module('copula_dv_method')

    def setup(**kwargs):
        assert kwargs['n_src'] == 3
        return dict(family='d3_' + scenario, param=1., kendall_tau=float(getattr(target, 'tau', 0.)),
                    theta_limit=None)

    def sample(n, *, n_src, family, param, rng):
        assert n_src == 3 and family == 'd3_' + scenario
        return target.sample(n, rng), {}

    module.resolve_training_copula = setup
    module.sample_copula_np = sample
    return module


def fit_dv(module, z, epochs=None):
    settings = dict(DV_SETTINGS, num_epochs=epochs or DV_SETTINGS['num_epochs'])
    p.sync()
    t0 = time.perf_counter()
    res = module.run_copula_dv(z['Xw'], S_np=None, device='cuda', **settings)
    p.sync()
    seconds = time.perf_counter() - t0
    assert not res['meta']['has_reference_sources'] and len(res['loss_hist']) == settings['num_epochs']
    b = np.asarray(res['W'], dtype=float)
    return b, seconds, np.asarray(res['loss_hist'], dtype=float)


def _blocked():
    spec = importlib.util.spec_from_file_location('d3_keziou_fully_blocked', BLOCKED)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fit_keziou(z, b0, target, cap_seconds, blocked=True, dtype='float32', min_updates=KEZIOU_MIN):
    import contextlib
    torch = p.torch_mod()
    module = p.private_module('keziou_method')
    tdtype = torch.float32 if dtype == 'float32' else torch.float64
    ctx = _blocked().fully_blocked(module, torch, rows=KEZIOU_BLOCK_ROWS) if blocked else contextlib.nullcontext()

    def reference_score(u, copula_family, copula_param, diff_eps=1e-5):
        return torch.as_tensor(target.score_survival(u.detach().cpu().numpy()), dtype=u.dtype, device=u.device)
    module._reference_log_density_score_t = reference_score
    with torch.no_grad(), ctx:
        p.sync()
        t0 = time.perf_counter()
        raw = torch.as_tensor(z['Xw'], dtype=tdtype, device='cuda')
        std = raw.std(dim=0, unbiased=False).clamp_min(1e-8)
        x = module._centreduit_t(raw)
        b = torch.as_tensor(b0, dtype=tdtype, device='cuda') * std[None, :]
        y = x @ b.T
        states, elapsed = [np.asarray(b0, float).copy()], [time.perf_counter() - t0]
        for k in range(KEZIOU_MAX):
            h = module._bandwidth_marginal_t(y)
            u = module._marginal_cdf_t(y, h)
            H = module._bandwidth_copula_t(u)
            g = module._gradient_klm_t(y, x, h, H, theta_pair=0., copula_family='gaussian', copula_param=0.)
            b = b - g / ((k + 1) ** 0.8)
            y = x @ b.T
            p.sync()
            states.append((b / std[None, :]).cpu().numpy().astype(np.float64).copy())
            elapsed.append(time.perf_counter() - t0)
            if not np.isfinite(states[-1]).all():
                raise FloatingPointError('Nonfinite Keziou iterate')
            if k + 1 >= min_updates and elapsed[-1] > cap_seconds:
                break
    return dict(states=np.asarray(states), elapsed=np.asarray(elapsed))


def last_within(elapsed, cap):
    return max([i for i, t in enumerate(elapsed) if t <= cap], default=0)


def fit_baseline(method, z, seed, folder):
    t0 = time.perf_counter()
    if method == 'fastica':
        from methodes.fastica_method import run_fastica
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            res = run_fastica(z['Xw'], random_state=seed, max_iter=2000, tol=1e-4)
        return dict(W=np.asarray(res['W']) @ z['P'], seconds=time.perf_counter() - t0,
                    warnings=[str(w.message) for w in caught])
    if method == 'bca':
        sys.path.insert(0, str(p.THIRD))
        import BCA
        BCA.tqdm = lambda values: values
        np.random.seed(42)
        model = BCA.OnlineBCA(3, 3, set_ground_truth=False)
        model.fit_batch_antisparse(z['Xw'].T, n_epochs=20, plot_in_jupyter=False)
        return dict(W=model.compute_overall_mapping(True) @ z['P'], seconds=time.perf_counter() - t0)
    if method == 'tca':
        res = p.fit_tca(z['X'] - z['mean'], folder / 'octave')
        return dict(W=res['W'], seconds=res['seconds'], process_seconds=res['process_seconds'], tree=res['tree'])
    raise ValueError(method)


def validate():
    proto = read(HERE / 'protocol.json')
    assert proto['seeds'] == SEEDS and proto['copula_dv'] == DV_SETTINGS
    used = set()
    for folder in BASE.iterdir():
        if folder.is_dir() and folder != HERE and (folder / 'protocol.json').exists():
            txt = (folder / 'protocol.json').read_text(encoding='utf-8', errors='ignore')
            used |= {s for s in SEEDS if str(s) in txt}
    if used:
        raise RuntimeError(f'Seeds already used elsewhere: {sorted(used)}')
    for name, sc in SCENARIOS.items():
        t = sc['make']()
        z = make_data(t, SEEDS[0])
        assert z['X'].shape == (N_FIT, 3) and np.linalg.cond(z['A']) < 15
        print(name, 'data OK, cond(A) =', round(float(np.linalg.cond(z['A'])), 3),
              '| corners (share of 8 extreme cells):',
              {k: round(v, 4) for k, v in corner_occupancy(z['S']).items()})
    files = code_files()
    if LOCK.exists():
        if read(LOCK)['files'] != files:
            raise RuntimeError('Lock differs from current files; do not edit after validation.')
        print('Lock already present and unchanged.')
    else:
        write_new(LOCK, dict(utc=utc(), files=files))
        print('Protocol frozen:', LOCK)
    print('VALIDATE OK (no training). Seeds are new; next: selftest.')


def check_lock():
    if not LOCK.exists() or read(LOCK)['files'] != code_files():
        raise RuntimeError("Run 'validate' first, and do not edit files after it.")


def selftest():
    check_lock()
    if (OUT / 'selftest.json').exists():
        print('Selftest already passed:', read(OUT / 'selftest.json'))
        return
    torch = p.torch_mod()
    if 'RTX 2060' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Expected the RTX 2060')
    t = QuadraticTree(1.)
    z = make_data(t, GATE['seed'])
    b, sec, _ = fit_dv(dv_module(t, 'quadratic'), z)
    snr = score(t, GATE['seed'], z, b @ z['P'])['fitting']['SNR_dB']
    diff = abs(snr - GATE['snr_fitting'])
    print(f'Gate: SNR {snr:.6f} dB vs archived {GATE["snr_fitting"]:.6f} dB (|diff| {diff:.2e}), {sec:.1f} s')
    if diff > GATE['tol_db']:
        raise RuntimeError('Copula-DV gate failed: adapter or data rule differs from the archived diagnostic')
    tc = Target('B', 'clayton', 0.55)
    zc = make_data(tc, 1912249999)
    kz = fit_keziou(zc, np.eye(3), tc, cap_seconds=0., min_updates=30)
    kd = fit_keziou(zc, np.eye(3), tc, cap_seconds=0., blocked=False, dtype='float64', min_updates=30)
    s32 = score(tc, 1912249999, zc, kz['states'][30] @ zc['P'])['fitting']
    s64 = score(tc, 1912249999, zc, kd['states'][30] @ zc['P'])['fitting']
    kdiff = abs(s32['SNR_dB'] - s64['SNR_dB'])
    print(f"Keziou check (30 updates): single-precision blocked {s32['SNR_dB']:.4f} dB vs dense double "
          f"{s64['SNR_dB']:.4f} dB (|diff| {kdiff:.2e})")
    if kdiff > 0.05:
        raise RuntimeError('Keziou single-precision blocked implementation differs from the dense reference')
    smoke = {}
    for m in ('bca', 'tca', 'fastica'):
        r = fit_baseline(m, zc, 1912249999, OUT / 'selftest_tca')
        smoke[m] = bool(np.isfinite(r['W']).all())
    out = dict(utc=utc(), gate_snr=snr, gate_abs_diff_db=diff, dv_seconds=sec,
               keziou_check_snr_float32_blocked=s32['SNR_dB'], keziou_check_snr_float64_dense=s64['SNR_dB'],
               keziou_check_abs_diff_db=kdiff,
               keziou_seconds_per_update=float(np.median(np.diff(kz['elapsed'][1:]))), baselines_finite=smoke)
    write_new(OUT / 'selftest.json', out)
    print('SELFTEST PASSED:', json.dumps(out))


def run(n_seeds=None):
    check_lock()
    if not (OUT / 'selftest.json').exists():
        raise RuntimeError("Run 'selftest' first.")
    if STOP.exists():
        raise RuntimeError('STOP_AFTER_RUN present: remove it explicitly before resuming.')
    if os.name == 'nt':
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        for scenario, sc in SCENARIOS.items():
            target = sc['make']()
            module = dv_module(target, scenario)
            for seed in (SEEDS if n_seeds is None else SEEDS[:n_seeds]):
                todo = [m for m in methods_of(scenario) if not result_path(scenario, seed, m).exists()]
                if not todo:
                    continue
                z = make_data(target, seed)
                folder = OUT / 'results' / scenario / str(seed)
                folder.mkdir(parents=True, exist_ok=True)
                for method in todo:
                    if STOP.exists():
                        print('STOP_AFTER_RUN present: clean stop.', flush=True)
                        return
                    try:
                        rec = dict(utc=utc(), scenario=scenario, seed=seed, method=method,
                                   cond_A=float(np.linalg.cond(z['A'])))
                        if method in ('dv800', 'dv'):
                            ep = 800 if method == 'dv800' else DV_SETTINGS['num_epochs']
                            b, sec, loss = fit_dv(module, z, ep)
                            np.savez_compressed(folder / f'{method}_separator.npz', B=b, loss=loss)
                            rec.update(seconds=sec, updates=ep, metrics=score(target, seed, z, b @ z['P']))
                        elif method in ('keziou', 'keziou_reflected'):
                            cap = read(result_path(scenario, seed, 'dv'))['seconds']
                            cap800 = read(result_path(scenario, seed, 'dv800'))['seconds']
                            b0 = np.eye(3) if method == 'keziou' else -np.eye(3)
                            kz = fit_keziou(z, b0, target, cap)
                            np.savez_compressed(folder / f'{method}_states.npz', states=kz['states'],
                                                elapsed=kz['elapsed'])
                            el = kz['elapsed']
                            k800, k1600 = last_within(el, cap800), last_within(el, cap)
                            rec.update(start='identity' if method == 'keziou' else 'minus_identity',
                                       implementation='float32, blocks of 256 query rows',
                                       budget_seconds_800=cap800, budget_seconds_1600=cap,
                                       updates_matched_800=int(k800), updates_matched_1600=int(k1600),
                                       seconds_30=float(el[30]), seconds_120=float(el[120]),
                                       metrics_fixed30=score(target, seed, z, kz['states'][30] @ z['P']),
                                       metrics_fixed120=score(target, seed, z, kz['states'][120] @ z['P']),
                                       metrics_matched800=score(target, seed, z, kz['states'][k800] @ z['P']),
                                       metrics=score(target, seed, z, kz['states'][k1600] @ z['P']))
                        else:
                            r = fit_baseline(method, z, seed, folder / method)
                            np.savez_compressed(folder / f'{method}_separator.npz', W=r['W'])
                            rec.update(seconds=r['seconds'], metrics=score(target, seed, z, np.asarray(r['W'])),
                                       **{k: v for k, v in r.items() if k not in ('W', 'seconds')})
                        if method == 'dv':
                            rec['corner_occupancy_true_sources'] = corner_occupancy(z['S'])
                        write_new(result_path(scenario, seed, method), rec)
                        m = rec['metrics']['fitting']
                        print(f"{utc()} {scenario:11s} {seed} {method:16s} SNR {m['SNR_dB']:6.2f} dB "
                              f"Amari {m['Amari']:.4f}", flush=True)
                    except Exception:
                        STOP.touch(exist_ok=True)
                        write_new(OUT / 'errors' / f'{scenario}_{seed}_{method}_{int(time.time())}.json',
                                  dict(utc=utc(), traceback=traceback.format_exc()))
                        raise
        print('CAMPAIGN COMPLETE. Next: analyze' if n_seeds is None else
              f'PILOT COMPLETE ({n_seeds} seed(s) per scenario). Run again without a number to continue.', flush=True)
    finally:
        if os.name == 'nt':
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


def status():
    total = done = 0
    for sc in SCENARIOS:
        for seed in SEEDS:
            for m in methods_of(sc):
                total += 1
                done += result_path(sc, seed, m).exists()
    print(f'{done}/{total} method results; STOP present: {STOP.exists()}')


def analyze():
    from scipy import stats
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
    A = OUT / 'analysis' / stamp
    A.mkdir(parents=True, exist_ok=True)
    summary, tests, lines = [], [], [f'D3 common-generator campaign - {utc()}']

    def holm(rows):
        order = sorted(range(len(rows)), key=lambda i: rows[i]['p'])
        run_max = 0.
        for rank, i in enumerate(order):
            run_max = max(run_max, min(1., (len(rows) - rank) * rows[i]['p']))
            rows[i]['p_holm'] = run_max
        return rows

    for scenario in SCENARIOS:
        complete = all(result_path(scenario, s, m).exists() for s in SEEDS for m in methods_of(scenario))
        if not complete:
            lines.append(f'{scenario}: incomplete, skipped')
            continue
        res = {m: [read(result_path(scenario, s, m)) for s in SEEDS] for m in methods_of(scenario)}
        rows = {}
        for m in methods_of(scenario):
            rows[m] = res[m]
            if m.startswith('keziou'):
                rows[m + '_30'] = [dict(metrics=r['metrics_fixed30']) for r in res[m]]
                rows[m + '_120'] = [dict(metrics=r['metrics_fixed120']) for r in res[m]]
                rows[m + '_matched800'] = [dict(metrics=r['metrics_matched800']) for r in res[m]]
        lines.append(f'\n== {scenario}: {SCENARIOS[scenario]["label"]}')
        for name, rr in rows.items():
            for split in ('fitting', 'test'):
                snr = np.array([r['metrics'][split]['SNR_dB'] for r in rr])
                am = np.array([r['metrics'][split]['Amari'] for r in rr])
                mse = np.array([r['metrics'][split]['MSE_output_scale'] for r in rr])
                refl = int(sum(r['metrics'][split]['n_reflected_outputs'] > 0 for r in rr))
                row = dict(scenario=scenario, method=name, split=split, SNR_mean=snr.mean(), SNR_sd=snr.std(ddof=1),
                           SNR_min=snr.min(), n_below_20dB=int((snr < 20).sum()), Amari_mean=am.mean(),
                           Amari_sd=am.std(ddof=1), MSE_mean=mse.mean(), runs_with_reflected_outputs=refl)
                if 'seconds' in rr[0]:
                    row['seconds_mean'] = float(np.mean([r['seconds'] for r in rr]))
                summary.append(row)
                if split == 'fitting':
                    lines.append(f"{name:20s} SNR {row['SNR_mean']:6.2f} +/- {row['SNR_sd']:5.2f} (min {row['SNR_min']:6.2f}, "
                                 f"<20 dB {row['n_below_20dB']}) | Amari {row['Amari_mean']:.4f} | MSE {row['MSE_mean']:.2e}"
                                 f" | reflected {refl}/20")
        families = {'dv': [m for m in rows if m not in ('dv', 'dv800') and not m.endswith('_matched800')],
                    'dv800': [m for m in rows if m.endswith('_matched800')] + ['bca', 'tca', 'fastica']}
        for (ref, comparators), (metric, lower) in [(f, mt) for f in families.items()
                                                     for mt in (('SNR_dB', False), ('Amari', True))]:
            fam = []
            dv = np.array([r['metrics']['fitting'][metric] for r in rows[ref]])
            for m in comparators:
                o = np.array([r['metrics']['fitting'][metric] for r in rows[m]])
                d = dv - o
                half = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d))
                fam.append(dict(scenario=scenario, reference=ref, metric=metric, comparator=m, mean=d.mean(),
                                ci95_low=d.mean() - half, ci95_high=d.mean() + half,
                                p=float(stats.ttest_rel(dv, o).pvalue),
                                dv_wins=int((d < 0).sum() if lower else (d > 0).sum())))
            holm(fam)
            tests += fam
            lines.append(f'{ref} minus comparator, {metric} (fitting, Holm over {len(fam)}):')
            for t in fam:
                lines.append(f"  {t['comparator']:20s} {t['mean']:+9.4f} [{t['ci95_low']:+.4f}, {t['ci95_high']:+.4f}] "
                             f"p_Holm {t['p_holm']:.3g} DV wins {t['dv_wins']}/20")
        corners = np.array([[v for v in r['corner_occupancy_true_sources'].values()] for r in res['dv']])
        lines.append(f'Corner occupancy of the true sources (8 cells, mean over seeds): '
                     f'min {corners.mean(0).min():.4f}, max {corners.mean(0).max():.4f}')
    for name, rows in (('summary', summary), ('paired_tests', tests)):
        if rows:
            with (A / f'{name}.csv').open('w', newline='', encoding='utf-8') as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    (A / 'report.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'status'
    if cmd == 'run':
        run(int(sys.argv[2]) if len(sys.argv) > 2 else None)
    else:
        {'validate': validate, 'selftest': selftest, 'status': status, 'analyze': analyze}[cmd]()
