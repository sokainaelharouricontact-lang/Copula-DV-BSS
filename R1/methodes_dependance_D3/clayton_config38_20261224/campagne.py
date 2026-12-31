from __future__ import annotations
import os
import sys
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'
import csv
import importlib.util
import json
import math
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
COMMON = BASE / 'generateur_commun_20261224' / 'campagne.py'
_spec = importlib.util.spec_from_file_location('d3_common_campaign_readonly', COMMON)
c = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = c
_spec.loader.exec_module(c)
p = c.p
Target = c.Target

OUT = HERE / 'outputs'
LOCK = OUT / 'lock.json'
THIRD_MANIFEST = OUT / 'third_party_manifest.json'
STOP = HERE / 'STOP_AFTER_RUN'
SEEDS = list(range(1912241000, 1912241020))
DIMS = [3, 6]
DV_STD = dict(num_epochs=1600, batch_size=1024, hidden_dim=128, lr=1e-3, milestones=[300],
              critic_steps=1, return_best=False, torch_seed=42, copula_seed=1234, verbose=False)
DV38 = dict(num_epochs=1600, batch_size=1024, hidden_dim=128, lr=1e-3, milestones=[1400],
            critic_steps=3, return_best=False, torch_seed=42, copula_seed=1234, verbose=False)
KZ_STEP, KZ_MIN, KZ_MAX, KZ_ROWS = 0.03, 60, 100000, 256
METHODS = ['dv', 'keziou', 'bca', 'tca', 'fastica', 'dv_joint']
CONFIRM_SEEDS = SEEDS[1:]
JOINT_EVERY, JOINT_KEEP = 25, 8
JOINT_DEV_SEED = 1912249100
GATE_JOINT = dict(seed=JOINT_DEV_SEED, D=3, scenario='clayton_055', snr=34.82486995620642, tol_db=0.01,
                  source='outputs/test_dv_joint/D3_clayton_055_1912249100.json')
DV_OF = {'strong': DV38, 'weak': DV_STD}
GATE = dict(seed=1912241000, scenario='clayton_055', dv_snr=41.296298040852, keziou60_snr=25.789974964066342,
            tol_db=0.01, source='generateur_commun_20261224/outputs/diagnostic_config38/clayton_055_1912241000.json')
GATE_WEAK = dict(seed=1912241000, scenario='quadratic', dv_snr=43.25825566388557, keziou30_snr=38.37790495118091,
                 tol_db=0.01, source='generateur_commun_20261224/outputs/results/quadratic/1912241000 (pilot)')


class QuadraticChain:

    def __init__(self, d, theta=1.):
        self.d, self.theta = d, theta

    def sample(self, n, rng):
        z = rng.random((n, self.d))
        u = z.copy()
        for j in range(1, self.d):
            a = self.theta * c.q2(u[:, j - 1])
            v = z[:, j].copy()
            for _ in range(10):
                v = np.clip(v - (v + a * c.iq2(v) - z[:, j]) / (1 + a * c.q2(v)), 0., 1.)
            if np.max(abs(v + a * c.iq2(v) - z[:, j])) > 1e-11:
                raise FloatingPointError('Conditional quantile inversion did not converge')
            u[:, j] = v
        return np.clip(u, 1e-14, 1 - 1e-14)

    def logpdf(self, u):
        return sum(np.log1p(self.theta * c.q2(u[:, k - 1]) * c.q2(u[:, k])) for k in range(1, self.d))

    def score_survival(self, u):
        u = np.clip(np.asarray(u), 1e-8, 1 - 1e-8)
        result = np.zeros_like(u)
        for j in range(self.d):
            hi, lo = u.copy(), u.copy()
            hi[:, j] = np.clip(hi[:, j] + 1e-5, 1e-8, 1 - 1e-8)
            lo[:, j] = np.clip(lo[:, j] - 1e-5, 1e-8, 1 - 1e-8)
            result[:, j] = (self.logpdf(1 - hi) - self.logpdf(1 - lo)) / (hi[:, j] - lo[:, j])
        return result


BASE_SCENARIOS = {
    'clayton_055': dict(make=lambda d: Target('B', 'clayton', 0.55, d), label='Clayton chain, tau 0.55 per edge',
                        regime='strong'),
    'clayton_070': dict(make=lambda d: Target('B', 'clayton', 0.70, d), label='Clayton chain, tau 0.70 per edge',
                        regime='strong'),
    'quadratic': dict(make=lambda d: QuadraticChain(d), label='quadratic tree chain (weak, amplitude dependence)',
                      regime='weak'),
}
CASES = [(d, s) for d in DIMS for s in BASE_SCENARIOS]


def utc():
    return datetime.now(timezone.utc).isoformat()


def code_files():
    files = dict(c.code_files())
    for f in (Path(__file__), HERE / 'protocol.json', COMMON):
        files[str(f.relative_to(c.ROOT)).replace('\\', '/')] = c.sha(f)
    return files


def result_path(d, scenario, seed, method):
    return OUT / 'results' / f'D{d}' / scenario / str(seed) / f'{method}.json'


def make_data(target, seed):
    d = target.d
    a = p.BU.make_dense_mixing_matrix(d, np.random.default_rng([seed, 1]), cond_max=15.)
    s = np.sqrt(3) * (2 * target.sample(c.N_FIT, np.random.default_rng([seed, 2])) - 1)
    x = s @ a.T
    xw, _, whitener, _ = p.BU.whiten_observations_np(x, np.eye(d))
    return dict(A=a, X=x, Xw=xw, P=whitener, mean=x.mean(0), S=s)


def pair_corner_occupancy(s):
    lo, hi = np.quantile(s, 0.1, axis=0), np.quantile(s, 0.9, axis=0)
    out = {}
    for i in range(s.shape[1]):
        for j in range(i + 1, s.shape[1]):
            for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)):
                mi = s[:, i] >= hi[i] if a else s[:, i] <= lo[i]
                mj = s[:, j] >= hi[j] if b else s[:, j] <= lo[j]
                out[f'{i + 1}-{j + 1}:{"LH"[a]}{"LH"[b]}'] = float((mi & mj).mean())
    return out


def dv_module(target, scenario):
    module = p.private_module('copula_dv_method')

    def setup(**kwargs):
        assert kwargs['n_src'] == target.d
        return dict(family='d3_' + scenario, param=1., kendall_tau=float(getattr(target, 'tau', 0.)),
                    theta_limit=None)

    def sample(n, *, n_src, family, param, rng):
        assert n_src == target.d and family == 'd3_' + scenario
        return target.sample(n, rng), {}

    module.resolve_training_copula = setup
    module.sample_copula_np = sample
    return module


def fit_dv(module, z, settings):
    p.sync()
    t0 = time.perf_counter()
    res = module.run_copula_dv(z['Xw'], S_np=None, device='cuda', **settings)
    p.sync()
    seconds = time.perf_counter() - t0
    assert not res['meta']['has_reference_sources'] and len(res['loss_hist']) == settings['num_epochs']
    return np.asarray(res['W'], dtype=float), seconds, np.asarray(res['loss_hist'], dtype=float)


def score_forward(target, u):
    u = np.clip(np.asarray(u, dtype=float), 1e-8, 1 - 1e-8)
    out = np.zeros_like(u)
    for j in range(u.shape[1]):
        hi, lo = u.copy(), u.copy()
        hi[:, j] = np.clip(hi[:, j] + 1e-5, 1e-8, 1 - 1e-8)
        lo[:, j] = np.clip(lo[:, j] - 1e-5, 1e-8, 1 - 1e-8)
        out[:, j] = (target.logpdf(hi) - target.logpdf(lo)) / (hi[:, j] - lo[:, j])
    return out


def fit_keziou_corrected(z, target, cap_seconds, min_updates=KZ_MIN):
    torch = p.torch_mod()
    kz = p.private_module('keziou_method')
    d = target.d
    blocked = c._blocked().fully_blocked(kz, torch, rows=KZ_ROWS)
    with torch.no_grad(), blocked:
        p.sync()
        t0 = time.perf_counter()
        raw = torch.as_tensor(z['Xw'], dtype=torch.float64, device='cuda')
        std = raw.std(dim=0, unbiased=False).clamp_min(1e-8)
        x = kz._centreduit_t(raw)
        b = torch.eye(d, dtype=torch.float64, device='cuda') * std[None, :]
        y = x @ b.T
        states, elapsed = [np.eye(d)], [time.perf_counter() - t0]
        for k in range(KZ_MAX):
            h = kz._bandwidth_marginal_t(y)
            u = kz._marginal_cdf_t(y, h)
            H = kz._bandwidth_copula_t(u)
            u = 1.0 - u
            df = -kz._dFhat_dB_t(y, x, h)
            density = kz._copula_density_t(u, H).clamp_min(kz.EPS)
            dc = kz._grad_copula_t(u, H, df)
            ref = torch.as_tensor(score_forward(target, u.cpu().numpy()), dtype=u.dtype, device=u.device)
            grad = (dc / density[:, None, None]).mean(0) - (ref[:, :, None] * df).mean(0)
            b = b - KZ_STEP * grad
            y = x @ b.T
            p.sync()
            states.append((b / std[None, :]).cpu().numpy().copy())
            elapsed.append(time.perf_counter() - t0)
            if not np.isfinite(states[-1]).all():
                raise FloatingPointError('Nonfinite Keziou iterate')
            if k + 1 >= min_updates and elapsed[-1] > cap_seconds:
                break
    return dict(states=np.asarray(states), elapsed=np.asarray(elapsed))


def fit_baseline(method, z, seed, folder, d):
    if method != 'bca':
        return c.fit_baseline(method, z, seed, folder)
    t0 = time.perf_counter()
    sys.path.insert(0, str(p.THIRD))
    import BCA
    BCA.tqdm = lambda values: values
    np.random.seed(42)
    model = BCA.OnlineBCA(d, d, set_ground_truth=False)
    model.fit_batch_antisparse(z['Xw'].T, n_epochs=20, plot_in_jupyter=False)
    return dict(W=model.compute_overall_mapping(True) @ z['P'], seconds=time.perf_counter() - t0)


def joint_estimate(scenario, y):
    from scipy.stats import kendalltau
    n, d = y.shape
    u = (np.argsort(np.argsort(y, axis=0), axis=0) + 1.) / (n + 1.)
    if scenario == 'quadratic':
        qq = [np.mean(c.q2(u[:, j - 1]) * c.q2(u[:, j])) for j in range(1, d)]
        return float(np.clip(25. * np.mean(qq), -1., 1.))
    taus = [abs(kendalltau(u[:, j - 1], u[:, j])[0]) for j in range(1, d)]
    return float(np.clip(np.mean(taus), 0.02, 0.95))


def joint_target(scenario, d, value):
    return QuadraticChain(d, value) if scenario == 'quadratic' else Target('B', 'clayton', value, d)


def joint_module(scenario, d, critic_steps):
    module = p.private_module('copula_dv_method')
    original = module.build_negative_sample_copula
    calls_per_update = critic_steps + 1
    state = dict(calls=0, value=None, target=None, buffer=[], history=[])

    def setup(**kwargs):
        assert kwargs['n_src'] == d
        return dict(family='joint_' + scenario, param=1., kendall_tau=0., theta_limit=None)

    def sample(n, *, n_src, family, param, rng):
        assert n_src == d and family == 'joint_' + scenario
        return state['target'].sample(n, rng), {}

    def builder(Yb, n_src, family, param, rng):
        y = Yb.detach().cpu().numpy().astype(np.float64)
        state['buffer'] = (state['buffer'] + [y])[-JOINT_KEEP:]
        update = state['calls'] // calls_per_update
        if state['value'] is None or (state['calls'] % (JOINT_EVERY * calls_per_update) == 0 and state['calls'] > 0):
            state['value'] = joint_estimate(scenario, np.concatenate(state['buffer']))
            state['target'] = joint_target(scenario, d, state['value'])
            state['history'].append((update, state['value']))
        state['calls'] += 1
        return original(Yb, n_src, family, param, rng)

    module.resolve_training_copula = setup
    module.sample_copula_np = sample
    module.build_negative_sample_copula = builder
    return module, state


def true_parameter(target):
    return float(getattr(target, 'tau', getattr(target, 'theta', np.nan)))


def third_party_files():
    root = p.THIRD
    files = [f for f in root.iterdir() if f.is_file() and f.suffix in ('.py', '.m')]
    for sub in ('contrasts', 'optimization', 'utilities', 'tca_octave_acceleration'):
        if (root / sub).exists():
            files += [f for f in (root / sub).rglob('*') if f.is_file() and f.suffix in ('.py', '.m', '.c', '.mex', '.oct')]
    return {str(f.relative_to(c.ROOT)).replace('\\', '/'): c.sha(f) for f in sorted(files)}


def validate():
    proto = c.read(HERE / 'protocol.json')
    assert proto['seeds'] == SEEDS and proto['scenarios'] == list(BASE_SCENARIOS) and proto['dimensions'] == DIMS
    assert proto['copula_dv_strong'] == DV38 and proto['copula_dv_weak'] == DV_STD == c.DV_SETTINGS
    for name in BASE_SCENARIOS:
        mine = make_data(BASE_SCENARIOS[name]['make'](3), SEEDS[0])
        ref = c.make_data(c.SCENARIOS[name]['make'](), SEEDS[0])
        assert all(np.array_equal(mine[k], ref[k]) for k in ('A', 'X', 'Xw', 'P', 'S')), name
    for d, name in CASES:
        z = make_data(BASE_SCENARIOS[name]['make'](d), SEEDS[0])
        assert z['X'].shape == (c.N_FIT, d) and np.linalg.cond(z['A']) < 15
        occ = pair_corner_occupancy(z['S'])
        print(f'D={d} {name:11s} data OK, cond(A) = {np.linalg.cond(z["A"]):.3f}, '
              f'pair-corner occupancy min {min(occ.values()):.4f} max {max(occ.values()):.4f} (independence 0.0100)')
    jp = proto['joint_estimation']
    assert jp['every_updates'] == JOINT_EVERY and jp['keep_batches'] == JOINT_KEEP and jp['dev_seed'] == JOINT_DEV_SEED
    assert proto['confirmation_seeds'] == CONFIRM_SEEDS and proto['methods'] == METHODS
    third = third_party_files()
    if THIRD_MANIFEST.exists():
        if c.read(THIRD_MANIFEST)['files'] != third:
            raise RuntimeError('BCA/TCA third-party files changed since their manifest.')
    else:
        c.write_new(THIRD_MANIFEST, dict(utc=utc(), n=len(third), files=third))
    print(f'BCA/TCA third-party files fingerprinted: {len(third)}')
    files = code_files()
    if LOCK.exists():
        if c.read(LOCK)['files'] != files:
            raise RuntimeError('Lock differs from current files; do not edit after validation.')
        print('Lock already present and unchanged.')
    else:
        c.write_new(LOCK, dict(utc=utc(), files=files))
        print('Protocol frozen:', LOCK)
    print('VALIDATE OK (no training). D = 3 data identical to generateur_commun_20261224. Next: selftest.')


def check_lock():
    if not THIRD_MANIFEST.exists() or c.read(THIRD_MANIFEST)["files"] != third_party_files():
        raise RuntimeError("BCA/TCA manifest missing or changed; stop before fitting.")
    if not LOCK.exists() or c.read(LOCK)['files'] != code_files():
        raise RuntimeError("Run 'validate' first, and do not edit files after it.")


def selftest():
    check_lock()
    if (OUT / 'selftest.json').exists():
        print('Selftest already passed:', c.read(OUT / 'selftest.json'))
        return
    torch = p.torch_mod()
    if 'RTX 2060' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Expected the RTX 2060')
    t = BASE_SCENARIOS['clayton_055']['make'](3)
    z = make_data(t, GATE['seed'])
    b, sec, _ = fit_dv(dv_module(t, 'clayton_055'), z, DV38)
    snr = c.score(t, GATE['seed'], z, b @ z['P'])['fitting']['SNR_dB']
    d_dv = abs(snr - GATE['dv_snr'])
    print(f'Gate Copula-DV (Clayton 0.55, Section 3.8): {snr:.6f} dB vs {GATE["dv_snr"]:.6f} dB (|diff| {d_dv:.2e}), {sec:.1f} s')
    kz = fit_keziou_corrected(z, t, cap_seconds=0.)
    ks = c.score(t, GATE['seed'], z, kz['states'][60] @ z['P'])['fitting']['SNR_dB']
    d_kz = abs(ks - GATE['keziou60_snr'])
    print(f'Gate Keziou corrected (60 updates): {ks:.6f} dB vs {GATE["keziou60_snr"]:.6f} dB (|diff| {d_kz:.2e})')
    tw = BASE_SCENARIOS['quadratic']['make'](3)
    zw = make_data(tw, GATE_WEAK['seed'])
    bw, secw, _ = fit_dv(dv_module(tw, 'quadratic'), zw, DV_STD)
    snrw = c.score(tw, GATE_WEAK['seed'], zw, bw @ zw['P'])['fitting']['SNR_dB']
    d_dvw = abs(snrw - GATE_WEAK['dv_snr'])
    print(f'Gate Copula-DV (quadratic, standard): {snrw:.6f} dB vs {GATE_WEAK["dv_snr"]:.6f} dB (|diff| {d_dvw:.2e})')
    kw = c.fit_keziou(zw, np.eye(3), tw, cap_seconds=0., min_updates=30)
    ksw = c.score(tw, GATE_WEAK['seed'], zw, kw['states'][30] @ zw['P'])['fitting']['SNR_dB']
    d_kzw = abs(ksw - GATE_WEAK['keziou30_snr'])
    print(f'Gate Keziou Exp. 1-2 (quadratic, 30 updates): {ksw:.6f} dB vs {GATE_WEAK["keziou30_snr"]:.6f} dB '
          f'(|diff| {d_kzw:.2e})')
    tj = BASE_SCENARIOS[GATE_JOINT['scenario']]['make'](GATE_JOINT['D'])
    zj = make_data(tj, GATE_JOINT['seed'])
    mj, _ = joint_module(GATE_JOINT['scenario'], GATE_JOINT['D'], DV38['critic_steps'])
    bj, secj, _ = fit_dv(mj, zj, DV38)
    snrj = c.score(tj, GATE_JOINT['seed'], zj, bj @ zj['P'])['fitting']['SNR_dB']
    d_j = abs(snrj - GATE_JOINT['snr'])
    print(f'Gate Copula-DV joint estimation (D=3 Clayton 0.55, dev seed): {snrj:.6f} dB vs test '
          f'{GATE_JOINT["snr"]:.6f} dB (|diff| {d_j:.2e})')
    if max(d_dv, d_kz, d_dvw, d_kzw, d_j) > GATE['tol_db']:
        raise RuntimeError('Gate failed: implementation differs from the diagnostic, the pilot or the joint test')
    out = dict(utc=utc(), dv_snr=snr, dv_abs_diff_db=d_dv, dv_seconds=sec, keziou60_snr=ks, keziou_abs_diff_db=d_kz,
               keziou_seconds_per_update=float(np.median(np.diff(kz['elapsed'][1:]))),
               weak_dv_snr=snrw, weak_dv_abs_diff_db=d_dvw, weak_keziou30_snr=ksw, weak_keziou_abs_diff_db=d_kzw,
               joint_snr=snrj, joint_abs_diff_db=d_j)
    c.write_new(OUT / 'selftest.json', out)
    print('SELFTEST PASSED:', json.dumps(out))


def run(n_seeds=None, only_dim=None):
    check_lock()
    if not (OUT / 'selftest.json').exists():
        raise RuntimeError("Run 'selftest' first.")
    if STOP.exists():
        raise RuntimeError('STOP_AFTER_RUN present: remove it explicitly before resuming.')
    if only_dim is not None and only_dim not in DIMS:
        raise ValueError(f'Dimension must be one of {DIMS}')
    if os.name == 'nt':
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        for d, scenario in CASES:
            if only_dim is not None and d != only_dim:
                continue
            sc = BASE_SCENARIOS[scenario]
            target = sc['make'](d)
            module = dv_module(target, scenario)
            weak = sc['regime'] == 'weak'
            dv_settings = DV_OF[sc['regime']]
            for seed in (SEEDS if n_seeds is None else SEEDS[:n_seeds]):
                todo = [m for m in METHODS if not result_path(d, scenario, seed, m).exists()]
                if not todo:
                    continue
                z = make_data(target, seed)
                folder = OUT / 'results' / f'D{d}' / scenario / str(seed)
                folder.mkdir(parents=True, exist_ok=True)
                for method in todo:
                    if STOP.exists():
                        print('STOP_AFTER_RUN present: clean stop.', flush=True)
                        return
                    try:
                        rec = dict(utc=utc(), D=d, scenario=scenario, regime=sc['regime'], seed=seed, method=method,
                                   cond_A=float(np.linalg.cond(z['A'])))
                        if method == 'dv':
                            b, sec, loss = fit_dv(module, z, dv_settings)
                            np.savez_compressed(folder / 'dv_separator.npz', B=b, loss=loss)
                            rec.update(settings=dv_settings, seconds=sec, updates=dv_settings['num_epochs'],
                                       metrics=c.score(target, seed, z, b @ z['P']),
                                       pair_corner_occupancy_true_sources=pair_corner_occupancy(z['S']))
                        elif method == 'keziou':
                            cap = c.read(result_path(d, scenario, seed, 'dv'))['seconds']
                            if weak:
                                kz = c.fit_keziou(z, np.eye(d), target, cap)
                                fixed = (30, 120)
                                setting = 'Experiments 1-2: survival CDF, step 1/(k+1)^0.8, float32, blocks of 256'
                            else:
                                kz = fit_keziou_corrected(z, target, cap)
                                fixed = (60,)
                                setting = 'forward_003, float64, blocks of 256 query rows'
                            np.savez_compressed(folder / 'keziou_states.npz', states=kz['states'], elapsed=kz['elapsed'])
                            el = kz['elapsed']
                            k = c.last_within(el, cap)
                            rec.update(setting=setting + ', identity start', budget_seconds=cap,
                                       updates_matched=int(k), seconds_matched=float(el[k]),
                                       seconds_per_update=float(np.median(np.diff(el[1:]))),
                                       fixed_endpoints={str(n): dict(seconds=float(el[n]),
                                                                     metrics=c.score(target, seed, z, kz['states'][n] @ z['P']))
                                                        for n in fixed},
                                       metrics=c.score(target, seed, z, kz['states'][k] @ z['P']))
                        elif method == 'dv_joint':
                            jm, jstate = joint_module(scenario, d, dv_settings['critic_steps'])
                            b, sec, loss = fit_dv(jm, z, dv_settings)
                            np.savez_compressed(folder / 'dv_joint_separator.npz', B=b, loss=loss)
                            rec.update(settings=dv_settings, seconds=sec, updates=dv_settings['num_epochs'],
                                       metrics=c.score(target, seed, z, b @ z['P']),
                                       joint=dict(every=JOINT_EVERY, keep=JOINT_KEEP, true_parameter=true_parameter(target),
                                                  initial_estimate=jstate['history'][0][1],
                                                  final_estimate=jstate['value'], history=jstate['history']))
                        else:
                            r = fit_baseline(method, z, seed, folder / method, d)
                            np.savez_compressed(folder / f'{method}_separator.npz', W=r['W'])
                            rec.update(seconds=r['seconds'], metrics=c.score(target, seed, z, np.asarray(r['W'])),
                                       **{k: v for k, v in r.items() if k not in ('W', 'seconds')})
                        c.write_new(result_path(d, scenario, seed, method), rec)
                        m = rec['metrics']['fitting']
                        secs = rec['seconds'] if 'seconds' in rec else rec['seconds_matched']
                        print(f"{utc()} D={d} {scenario:11s} {seed} {method:8s} SNR {m['SNR_dB']:6.2f} dB "
                              f"Amari {m['Amari']:.4f} ({secs:.1f} s)", flush=True)
                    except Exception:
                        STOP.touch(exist_ok=True)
                        c.write_new(OUT / 'errors' / f'D{d}_{scenario}_{seed}_{method}_{int(time.time())}.json',
                                    dict(utc=utc(), traceback=traceback.format_exc()))
                        raise
        if n_seeds is None and only_dim is None:
            print('CAMPAIGN COMPLETE. Next: analyze', flush=True)
        else:
            print('PILOT/PARTIAL RUN COMPLETE. Run again (without arguments) to continue.', flush=True)
    finally:
        if os.name == 'nt':
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


def status():
    for d in DIMS:
        total = len(BASE_SCENARIOS) * len(SEEDS) * len(METHODS)
        done = sum(result_path(d, s, seed, m).exists() for s in BASE_SCENARIOS for seed in SEEDS for m in METHODS)
        print(f'D={d}: {done}/{total} method results')
    print(f'STOP present: {STOP.exists()}')


def _holm(fam):
    order = sorted(range(len(fam)), key=lambda i: fam[i]['p'])
    run_max = 0.
    for rank, i in enumerate(order):
        run_max = max(run_max, min(1., (len(fam) - rank) * fam[i]['p']))
        fam[i]['p_holm'] = run_max
    return fam


def analyze():
    from scipy import stats
    complete = all(result_path(d, s, seed, m).exists() for d, s in CASES for seed in SEEDS for m in METHODS)
    if not complete:
        print('Campaign incomplete: run status.')
        return
    if THIRD_MANIFEST.exists() and c.read(THIRD_MANIFEST)['files'] != third_party_files():
        raise RuntimeError('BCA/TCA third-party files changed during the campaign.')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
    A = OUT / 'analysis' / stamp
    A.mkdir(parents=True, exist_ok=True)
    lines = [f'Comparison with BCA/TCA at D = 3 and 6, two regimes as in Section 3.8 - {utc()}',
             'PRIMARY: 19 non-pilot seeds (1912241001-019); analysis amended after 66 archived results. COMPLEMENT: all 20 seeds.',
             'Seed 1912241000 served as development/pilot seed. dv = exact parameter; dv_joint = parameter',
             'estimated jointly with the separator (family and chain structure known).',
             'BCA/TCA third-party files unchanged since validation: ' + str(THIRD_MANIFEST.exists())]
    summary, tests = [], []
    for set_name, seeds in (('confirm19', CONFIRM_SEEDS), ('all20', SEEDS)):
        lines.append(f'\n################ {set_name} ({len(seeds)} seeds) ################')
        fams = {}
        for d, scenario in CASES:
            regime = BASE_SCENARIOS[scenario]['regime']
            res = {m: [c.read(result_path(d, scenario, s, m)) for s in seeds] for m in METHODS}
            rows = dict(res)
            for n in res['keziou'][0]['fixed_endpoints']:
                rows[f'keziou_fixed{n}'] = [r['fixed_endpoints'][n] for r in res['keziou']]
            lines.append(f'\n== D={d} {scenario} ({regime} regime): {BASE_SCENARIOS[scenario]["label"]}')
            for name, rr in rows.items():
                for split in ('fitting', 'test'):
                    snr = np.array([r['metrics'][split]['SNR_dB'] for r in rr])
                    am = np.array([r['metrics'][split]['Amari'] for r in rr])
                    mse = np.array([r['metrics'][split]['MSE_output_scale'] for r in rr])
                    secs = [r['seconds'] if 'seconds' in r else r['seconds_matched'] for r in rr]
                    row = dict(seed_set=set_name, D=d, scenario=scenario, regime=regime, method=name, split=split,
                               n=len(rr), SNR_mean=snr.mean(), SNR_sd=snr.std(ddof=1), SNR_min=snr.min(),
                               SNR_median=float(np.median(snr)), n_below_20dB=int((snr < 20).sum()),
                               Amari_mean=am.mean(), Amari_sd=am.std(ddof=1), MSE_mean=mse.mean(),
                               seconds_mean=float(np.mean(secs)))
                    summary.append(row)
                    if split == 'fitting':
                        lines.append(f"{name:15s} SNR {row['SNR_mean']:6.2f} +/- {row['SNR_sd']:5.2f} (min {row['SNR_min']:6.2f}, "
                                     f"<20 dB {row['n_below_20dB']}/{len(rr)}) | Amari {row['Amari_mean']:.4f} +/- "
                                     f"{row['Amari_sd']:.4f} | MSE {row['MSE_mean']:.2e} | {row['seconds_mean']:.1f} s")
            ku = [r['updates_matched'] for r in res['keziou']]
            lines.append(f'Keziou matched updates: median {np.median(ku):.0f} (min {min(ku)}, max {max(ku)})')
            est = np.array([r['joint']['final_estimate'] for r in res['dv_joint']])
            truth = res['dv_joint'][0]['joint']['true_parameter']
            lines.append(f"Joint estimation ({'theta' if scenario == 'quadratic' else 'tau'}): true {truth:.3f}; final "
                         f"mean {est.mean():.3f} +/- {est.std(ddof=1):.3f}, min {est.min():.3f}, max {est.max():.3f}; "
                         f"mean absolute error {np.mean(abs(est - truth)):.3f}")
            occ = np.array([list(r['pair_corner_occupancy_true_sources'].values()) for r in res['dv']]).mean(0)
            keys = list(res['dv'][0]['pair_corner_occupancy_true_sources'])
            lines.append(f'Pair-corner occupancy of the true sources (mean over seeds; independence 0.0100): '
                         f'min {occ.min():.4f}, max {occ.max():.4f}; {sum(v < 0.001 for v in occ)}/{len(keys)} cells below 0.001')
            for metric, lower in (('SNR_dB', False), ('Amari', True)):
                for fam, ref, comps in (('F1', 'dv', ('keziou', 'bca', 'tca', 'fastica')),
                                        ('F2', 'dv_joint', ('keziou', 'bca', 'tca', 'fastica')),
                                        ('F3', 'dv', ('dv_joint',))):
                    key = (fam, 'all' if fam == 'F3' else regime, metric)
                    a = np.array([r['metrics']['fitting'][metric] for r in res[ref]])
                    for m in comps:
                        o = np.array([r['metrics']['fitting'][metric] for r in res[m]])
                        diff = a - o
                        half = stats.t.ppf(.975, len(diff) - 1) * diff.std(ddof=1) / math.sqrt(len(diff))
                        fams.setdefault(key, []).append(dict(
                            seed_set=set_name, family=fam, D=d, scenario=scenario, regime=regime, metric=metric,
                            reference=ref, comparator=m, n=len(diff), mean=diff.mean(), ci95_low=diff.mean() - half,
                            ci95_high=diff.mean() + half, p=float(stats.ttest_rel(a, o).pvalue),
                            ref_wins=int((diff < 0).sum() if lower else (diff > 0).sum())))
        labels = {'F1': 'Copula-DV (exact) minus comparator', 'F2': 'Copula-DV (estimated parameter) minus comparator',
                  'F3': 'Copula-DV exact minus estimated parameter'}
        for (fam, regime, metric), rows in sorted(fams.items()):
            _holm(rows)
            lines.append(f'\n[{set_name}] {fam} {labels[fam]} | {regime} | {metric} (fitting, Holm over {len(rows)}):')
            for t in rows:
                lines.append(f"  D={t['D']} {t['scenario']:11s} {t['comparator']:8s} {t['mean']:+9.4f} [{t['ci95_low']:+.4f}, "
                             f"{t['ci95_high']:+.4f}] p_Holm {t['p_holm']:.3g} reference wins {t['ref_wins']}/{t['n']}")
            tests += rows
    for name, rows in (('summary', summary), ('paired_tests', tests)):
        with (A / f'{name}.csv').open('w', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (A / 'report.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'status'
    if cmd == 'run':
        run(int(sys.argv[2]) if len(sys.argv) > 2 else None, int(sys.argv[3]) if len(sys.argv) > 3 else None)
    else:
        {'validate': validate, 'selftest': selftest, 'status': status, 'analyze': analyze}[cmd]()
