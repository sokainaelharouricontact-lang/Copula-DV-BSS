from __future__ import annotations
import os, sys
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'
sys.dont_write_bytecode = True
import argparse, ast, hashlib, importlib.util, inspect, itertools, json, subprocess, time, traceback, warnings
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parent
R1 = BASE.parent
ROOT = R1.parent
ORIGINAL = ROOT / 'article5_2' / 'article5_2'
SNAPSHOT = R1 / 'source_snapshot'
THIRD = R1 / 'remaining' / 'third_party'
OCTAVE = THIRD / 'octave/octave-11.3.0-w64/mingw64/bin/octave-cli.exe'
TCA_VALIDATION = R1 / 'remaining/outputs/tca_validation/kde_acceleration_validation.mat'
OUT = BASE / 'outputs'
sys.path.insert(0, str(ORIGINAL))
sys.path.insert(0, str(BASE))

import numpy as np
from targets import Target, pairwise_kl

PROTOCOL = json.loads((BASE / 'protocol.json').read_text(encoding='utf-8'))


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conv = lambda a: a.tolist() if isinstance(a, np.ndarray) else (a.item() if isinstance(a, np.generic) else str(a))
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=conv), encoding='utf-8')


def load_file_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def private_module(filename):
    return load_file_module('methodes._dep_d3_' + filename, ORIGINAL / 'methodes' / (filename + '.py'))


BU = load_file_module('dep_d3_benchmark_utils', SNAPSHOT / 'experience_4' / 'benchmark_utils.py')


def torch_mod():
    import torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    return torch


def sync():
    torch = torch_mod()
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def normalize_rows(b):
    return b / np.linalg.norm(b, axis=1, keepdims=True)


def canonical_signs(b):
    b = normalize_rows(np.asarray(b, dtype=float).copy())
    for i in range(len(b)):
        if b[i, np.argmax(np.abs(b[i]))] < 0:
            b[i] *= -1
    return b


def general_mixing(d, seed, cond_max):
    g = np.random.default_rng([seed, 1])
    for _ in range(10000):
        a = g.normal(size=(d, d))
        if np.linalg.cond(a) <= cond_max:
            return a
    raise RuntimeError('No eligible mixing matrix in 10000 draws')


def make_data(target: Target, seed: int):
    p = PROTOCOL['data']
    a = general_mixing(target.d, seed, p['cond_max'])

    def sources(stream, n):
        u = target.sample(n, np.random.default_rng([seed, stream]))
        return np.sqrt(3.) * (2. * u - 1.)

    s_train = sources(2, p['n_train'])
    s_val = sources(3, p['n_validation'])
    x_train, x_val = s_train @ a.T, s_val @ a.T
    mean = x_train.mean(axis=0)
    _, _, whitener, _ = BU.whiten_observations_np(x_train, np.eye(target.d))
    return dict(A=a, X_train=x_train, X_validation=x_val, mean=mean, P=whitener,
                Xw_train=(x_train - mean) @ whitener.T, Xw_validation=(x_val - mean) @ whitener.T,
                test_sources=lambda: sources(4, p['n_test']))


def evaluate(s, y, w, a):
    from scipy.optimize import linear_sum_assignment
    s, y = s - s.mean(axis=0), y - y.mean(axis=0)
    corr = (s.T @ y) / np.maximum(np.linalg.norm(s, axis=0)[:, None] * np.linalg.norm(y, axis=0)[None, :], 1e-300)
    rows, cols = linear_sum_assignment(-np.abs(corr))
    y = y[:, cols]
    alpha = (s * y).sum(axis=0) / np.maximum((s * s).sum(axis=0), 1e-300)
    snr = 10 * np.log10(((s * alpha) ** 2).mean(axis=0) + 1e-14) - 10 * np.log10(((y - s * alpha) ** 2).mean(axis=0) + 1e-14)
    gain = abs(w @ a)
    d = len(gain)
    row = (gain / np.maximum(gain.max(axis=1, keepdims=True), 1e-300)).sum() - d
    col = (gain / np.maximum(gain.max(axis=0, keepdims=True), 1e-300)).sum() - d
    sv = np.linalg.svd(w, compute_uv=False)
    signs = np.sign(corr[rows, cols])
    return {'SNR_dB': float(snr.mean()), 'SNR_per_source': snr.tolist(), 'SNR_worst_source': float(snr.min()),
            'Amari': float((row + col) / (2 * d * (d - 1))), 'cond_W': float(sv.max() / sv.min()) if sv.min() > 0 else None,
            'abs_correlation': float(abs(corr[rows, cols]).mean()), 'permutation': cols.tolist(),
            'n_reflected_outputs': int((signs < 0).sum())}


def candidates(init, structure, xw_train, seed):
    d = xw_train.shape[1]
    if init == 'identity':
        return [dict(name='identity', B0=np.eye(d))], {'seconds': 0.}
    if init == 'random':
        r = PROTOCOL['initialization']['random']
        g = np.random.default_rng([seed, r['stream']])
        out = []
        while len(out) < r['n_starts']:
            b = normalize_rows(g.normal(size=(d, d)))
            if np.linalg.cond(b) <= r['cond_max']:
                out.append(dict(name=f'random_{len(out)}', B0=b))
        return out, {'seconds': 0.}
    from methodes.fastica_method import run_fastica
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        r = run_fastica(xw_train, random_state=seed, max_iter=2000, tol=1e-4)
    base = canonical_signs(r['W'])
    info = {'seconds': time.perf_counter() - started, 'warnings': [str(w.message) for w in caught]}
    if structure == 'A':
        orders = [tuple(range(d))]
    else:
        orders = []
        for middle in range(d):
            others = [k for k in range(d) if k != middle]
            orders.append((others[0], middle, others[1]))
    out = []
    for o, order in enumerate(orders):
        for k, signs in enumerate(itertools.product((1., -1.), repeat=d)):
            out.append(dict(name=f'fastica_o{o}_s{k}', B0=np.diag(signs) @ base[list(order)],
                            order=list(order), signs=list(signs)))
    return out, info


def fit_copula_dv(xw, b0, target, seed):
    torch = torch_mod()
    module = private_module('copula_dv_method')
    tree = ast.parse(inspect.getsource(module.run_copula_dv))
    hits = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'B':
            expected = 'nn.Parameter(torch.eye(n_src, dtype=torch.float32, device=device_t))'
            if ast.dump(node.value) != ast.dump(ast.parse(expected, mode='eval').body):
                raise AssertionError('Original initialization line changed')
            node.value = ast.parse('nn.Parameter(torch.tensor(_dep_initial_B, dtype=torch.float32, device=device_t))', mode='eval').body
            hits += 1
    if hits != 1:
        raise AssertionError(f'Expected one initializer, found {hits}')
    module.__dict__['_dep_initial_B'] = np.asarray(b0, dtype=float).copy()
    exec(compile(ast.fix_missing_locations(tree), '<original run_copula_dv: initializer only>', 'exec'), module.__dict__)

    def negative(y, d, family, param, generator):
        u = torch.tensor(target.sample(len(y), generator), dtype=torch.float32, device=y.device)
        z = torch.empty_like(y)
        for j in range(d):
            z[:, j] = torch.sort(y[:, j]).values[torch.argsort(torch.argsort(u[:, j]))]
        return z
    module.build_negative_sample_copula = negative
    t = PROTOCOL['training']
    sync()
    started = time.perf_counter()
    r = module.run_copula_dv(xw, S_np=None, device='cuda', num_epochs=t['dv_epochs'], hidden_dim=t['hidden'],
                             batch_size=t['batch'], lr=t['lr'], torch_seed=seed, copula_seed=seed + 100000,
                             copula_family='gaussian', copula_param=0., return_best=False)
    sync()
    seconds = time.perf_counter() - started
    if r['meta']['has_reference_sources'] or r['mean_snr_hist']:
        raise AssertionError('Source leakage')
    if not np.isfinite(r['W']).all():
        raise FloatingPointError('Nonfinite Copula-DV separator')
    return dict(B=np.asarray(r['W'], dtype=float), seconds=seconds, iterations=t['dv_epochs'])


def fit_keziou(xw, b0, target, cap_seconds, max_iterations):
    torch = torch_mod()
    module = private_module('keziou_method')

    def reference_score(u, copula_family, copula_param, diff_eps=1e-5):
        return torch.as_tensor(target.score_survival(u.detach().cpu().numpy()), dtype=u.dtype, device=u.device)
    module._reference_log_density_score_t = reference_score
    with torch.no_grad():
        sync()
        started = time.perf_counter()
        raw = torch.as_tensor(xw, dtype=torch.float64, device='cuda')
        std = raw.std(dim=0, unbiased=False).clamp_min(1e-8)
        x = module._centreduit_t(raw)
        b = torch.as_tensor(b0, dtype=torch.float64, device='cuda') * std[None, :]
        y = x @ b.T
        states, elapsed = [np.asarray(b0, dtype=float).copy()], [time.perf_counter() - started]
        for k in range(max_iterations):
            h = module._bandwidth_marginal_t(y)
            u = module._marginal_cdf_t(y, h)
            H = module._bandwidth_copula_t(u)
            g = module._gradient_klm_t(y, x, h, H, theta_pair=0., copula_family='gaussian', copula_param=0.)
            b = b - g / ((k + 1) ** PROTOCOL['training']['keziou_power'])
            y = x @ b.T
            sync()
            states.append((b / std[None, :]).cpu().numpy().copy())
            elapsed.append(time.perf_counter() - started)
            if not np.isfinite(states[-1]).all():
                raise FloatingPointError('Nonfinite Keziou iterate')
            if elapsed[-1] > cap_seconds:
                break
    index = max(i for i, t in enumerate(elapsed) if t <= cap_seconds)
    return dict(B=states[index], iterations=index, seconds=elapsed[index], cap_seconds=cap_seconds,
                overshoot_seconds=elapsed[-1], reached_iteration_cap=len(states) - 1 >= max_iterations)


def fit_bca(x_train):
    sys.path.insert(0, str(THIRD))
    from BCA import OnlineBCA
    d = x_train.shape[1]
    started = time.perf_counter()
    xw, _, t, _ = BU.whiten_observations_np(x_train, np.eye(d))
    np.random.seed(42)
    bca = OnlineBCA(d, d, set_ground_truth=False)
    bca.fit_batch_antisparse(xw.T, plot_in_jupyter=False)
    w = bca.compute_overall_mapping(return_mapping=True) @ t
    return dict(W=w, seconds=time.perf_counter() - started)


def warm_bca():
    sys.path.insert(0, str(THIRD))
    from BCA import OnlineBCA
    w = OnlineBCA(3, 3, set_ground_truth=False)
    w.fit_batch_antisparse(np.random.default_rng(998).normal(size=(3, 128)), plot_in_jupyter=False)


def fit_tca(x_train, folder):
    from scipy.io import savemat, loadmat
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    inp, out = folder / 'octave_input.mat', folder / 'octave_output.mat'
    savemat(inp, {'x': x_train.T})
    q = lambda p: str(Path(p).resolve()).replace('\\', '/').replace("'", "''")
    validation = loadmat(TCA_VALIDATION)
    assert float(validation['maxerr'][0, 0]) == 0 and bool(validation['bitwise'][0, 0])
    calls = ["warning('off','Octave:shadowed-function');", "warning('off','Octave:language-extension');",
             "warning('off','Octave:possible-matlab-short-circuit-operator');", "warning('off','Octave:function-name-clash');",
             f"addpath('{q(THIRD)}');"]
    calls += [f"addpath('{q(THIRD / sub)}');" for sub in ('utilities', 'contrasts', 'optimization')]
    calls += [f"addpath('{q(THIRD / 'tca_octave_acceleration')}');", "rehash;",
              f"load('{q(inp)}');", "tic;", "[W,tree]=tca(x);", "elapsed=toc;", "Y=W*x;",
              f"save('-mat7-binary','{q(out)}','W','Y','tree','elapsed');"]
    script = folder / 'run_octave.m'
    script.write_text('\n'.join(calls), encoding='utf-8')
    env = os.environ.copy()
    env['PATH'] = str(OCTAVE.parent) + os.pathsep + env['PATH']
    env['OPENBLAS_NUM_THREADS'] = env['OMP_NUM_THREADS'] = '1'
    started = time.perf_counter()
    with (folder / 'octave.log').open('w', encoding='utf-8') as log:
        res = subprocess.run([str(OCTAVE), '--no-history', '--no-init-file', '--no-site-file', '--quiet', str(script)],
                             cwd=R1 / 'remaining', env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
    if res.returncode:
        raise RuntimeError(f'TCA Octave exit {res.returncode}; see {folder / "octave.log"}')
    a = loadmat(out)
    w = np.real_if_close(a['W'])
    if np.iscomplexobj(w):
        raise ValueError('Complex TCA separator')
    return dict(W=np.asarray(w, dtype=float), tree=a['tree'].tolist(), seconds=float(a['elapsed'][0, 0]),
                process_seconds=time.perf_counter() - started)


def q_pairs_cached(target, seed):
    folder = OUT / 'target_cells'
    path = folder / f"{target.structure}_{target.family}_tau{target.tau}.npz"
    sel = PROTOCOL['selection']
    if not path.exists():
        q = target.pair_cell_probabilities(bins=sel['bins'], n=sel['target_mc_draws'], seed=sel['target_mc_seed'])
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **{f'{i}_{j}': v for (i, j), v in q.items()})
    z = np.load(path)
    return {tuple(int(t) for t in k.split('_')): z[k] for k in z.files}


def select(fits, xw_val, q_pairs):
    scores = {name: pairwise_kl(xw_val @ f['B'].T, q_pairs, PROTOCOL['selection']['bins']) for name, f in fits.items()}
    return min(scores, key=scores.get), scores


def pilot(args):
    if args.seed in range(PROTOCOL['campaign_seed_base'], PROTOCOL['campaign_seed_base'] + PROTOCOL['n_campaign_seeds']):
        raise SystemExit('Pilot seed belongs to the campaign seeds: refused.')
    torch = torch_mod()
    if not torch.cuda.is_available():
        raise SystemExit('CUDA required (same device as the other R1 studies).')
    target = Target(args.structure, args.family, args.tau, PROTOCOL['data']['D'])
    tag = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{args.structure}_{args.init}_{args.family}_tau{args.tau}_seed{args.seed}"
    folder = OUT / 'pilot' / tag
    folder.mkdir(parents=True, exist_ok=True)
    print('Pilot ->', folder, flush=True)
    record = dict(utc=utc(), args=vars(args), target=target.description(), protocol_sha256=sha(BASE / 'protocol.json'),
                  code_sha256={p.name: sha(p) for p in (BASE / 'etude_D3.py', BASE / 'targets.py')},
                  device=torch.cuda.get_device_name(0), methods={}, status='running')
    try:
        d = make_data(target, args.seed)
        q = q_pairs_cached(target, args.seed)
        x_warm = np.random.default_rng(997).normal(size=(PROTOCOL['data']['n_train'], target.d))
        fit_copula_dv(x_warm, np.eye(target.d), Target('A', 'clayton', .3), 997)
        warm_bca()
        fit_keziou(x_warm, np.eye(target.d), target, 1e9, 2)

        cands, init_info = candidates(args.init, args.structure, d['Xw_train'], args.seed)
        record['initialization'] = dict(policy=args.init, n_candidates=len(cands), **init_info)
        print(f'{len(cands)} candidate(s)', flush=True)
        dv_fits, kz_fits = {}, {}
        max_it = PROTOCOL['training']['keziou_max_iterations']
        for c in cands:
            dv_fits[c['name']] = fit_copula_dv(d['Xw_train'], c['B0'], target, args.seed)
            cap = dv_fits[c['name']]['seconds']
            kz_fits[c['name']] = fit_keziou(d['Xw_train'], c['B0'], target, cap, max_it)
            print(f"  {c['name']}: DV {cap:.1f}s | Keziou {kz_fits[c['name']]['iterations']} it in cap", flush=True)
        if len(cands) > 1:
            dv_sel, dv_scores = select(dv_fits, d['Xw_validation'], q)
            kz_sel, kz_scores = select(kz_fits, d['Xw_validation'], q)
        else:
            dv_sel = kz_sel = cands[0]['name']
            dv_scores = kz_scores = {}
        bca = fit_bca(d['X_train'])
        tca = fit_tca(d['X_train'] - d['mean'], folder / 'tca')
        from methodes.fastica_method import run_fastica
        t0 = time.perf_counter()
        fi = run_fastica(d['Xw_train'], random_state=args.seed, max_iter=2000, tol=1e-4)
        fi_seconds = time.perf_counter() - t0
        dump(folder / 'selection.json', dict(utc=utc(), DV=dv_sel, Keziou=kz_sel, DV_scores=dv_scores, Keziou_scores=kz_scores,
                                              test_sources_generated=False))

        s_test = d['test_sources']()
        x_test = s_test @ d['A'].T

        def score(w_raw):
            return evaluate(s_test, (x_test - d['mean']) @ w_raw.T, w_raw, d['A'])
        total_dv = sum(f['seconds'] for f in dv_fits.values())
        total_kz = sum(f['seconds'] for f in kz_fits.values())
        record['methods'] = {
            'Copula-DV BSS': dict(**score(dv_fits[dv_sel]['B'] @ d['P']), selected=dv_sel, total_seconds=total_dv + init_info['seconds']),
            'Keziou 2014': dict(**score(kz_fits[kz_sel]['B'] @ d['P']), selected=kz_sel, iterations=kz_fits[kz_sel]['iterations'],
                                total_seconds=total_kz + init_info['seconds']),
            'OnlineBCA 2019': dict(**score(bca['W']), total_seconds=bca['seconds']),
            'TCA': dict(**score(tca['W']), total_seconds=tca['seconds'], tree=tca['tree']),
            'FastICA': dict(**score(fi['W'] @ d['P']), total_seconds=fi_seconds),
        }
        record['all_candidates_test'] = {
            'Copula-DV BSS': {n: score(f['B'] @ d['P'])['SNR_dB'] for n, f in dv_fits.items()},
            'Keziou 2014': {n: score(f['B'] @ d['P'])['SNR_dB'] for n, f in kz_fits.items()}}
        record['status'] = 'ok'
    except Exception:
        record['status'] = 'error'
        record['traceback'] = traceback.format_exc()
        print(record['traceback'], flush=True)
    dump(folder / 'result.json', record)
    if record['status'] == 'ok':
        print('\nMethod            SNR (dB)  worst src  Amari   reflected  time (s)')
        for m, r in record['methods'].items():
            print(f"{m:17s} {r['SNR_dB']:8.2f}  {r['SNR_worst_source']:8.2f}  {r['Amari']:.4f}  {r['n_reflected_outputs']:5d}     {r['total_seconds']:8.1f}")
        print('\nThis is ONE reserved seed: use it to check timing and failures, not to choose by SNR.')


def selftest(_args):
    from scipy.stats import kendalltau
    ok = True
    conds, offdiag = [], []
    for sd in range(PROTOCOL['campaign_seed_base'], PROTOCOL['campaign_seed_base'] + PROTOCOL['n_campaign_seeds']):
        a1 = general_mixing(3, sd, PROTOCOL['data']['cond_max'])
        conds.append(np.linalg.cond(a1))
        n1 = normalize_rows(a1)
        offdiag.append(float(np.mean(np.abs(n1 - np.diag(np.diag(n1))).sum(axis=1))))
    print('general mixing: max cond %.2f, mean off-diagonal row mass %.2f' % (max(conds), np.mean(offdiag)))
    ok &= max(conds) <= PROTOCOL['data']['cond_max']
    from methodes._copula_utils import sample_gumbel_copula_np
    t = Target('A', 'gumbel', .55)
    u1 = t.sample(5000, np.random.default_rng(3))
    u2 = sample_gumbel_copula_np(5000, 3, t.theta, rng=np.random.default_rng(3))[0]
    same = np.allclose(u1, u2, rtol=0, atol=1e-12)
    print('Gumbel sampler identical to original:', same)
    ok &= same
    for s in 'AB':
        for f in ('clayton', 'gumbel'):
            for tau in PROTOCOL['design']['tau']:
                tt = Target(s, f, tau)
                u = tt.sample(20000, np.random.default_rng(11))
                k = [kendalltau(u[:, i], u[:, j]).statistic for i, j in ((0, 1), (1, 2), (0, 2))]
                print(f'{s} {f:7s} tau={tau}: pair taus {np.round(k, 3)}')
                ok &= abs(k[0] - tau) < .02 and abs(k[1] - tau) < .02
    tt = Target('A', 'clayton', .55)
    u = np.random.default_rng(2).uniform(.05, .95, size=(200, 3))
    eps = 1e-6
    num = np.column_stack([(tt.logpdf(1 - (u + eps * np.eye(3)[j])) - tt.logpdf(1 - (u - eps * np.eye(3)[j]))) / (2 * eps) for j in range(3)])
    err = float(np.abs(num - tt.score_survival(u)).max())
    print('survival-score consistency error:', err)
    ok &= err < 1e-3
    for p in (OCTAVE, TCA_VALIDATION, THIRD / 'BCA.py', ORIGINAL / 'methodes' / 'copula_dv_method.py'):
        print('exists' if p.exists() else 'MISSING', p)
        ok &= p.exists()
    print('\nSELFTEST', 'PASSED' if ok else 'FAILED')


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('selftest')
    p = sub.add_parser('pilot')
    p.add_argument('--structure', choices=['A', 'B'], required=True)
    p.add_argument('--init', choices=['identity', 'signaware', 'random'], required=True)
    p.add_argument('--family', choices=['clayton', 'gumbel'], default='clayton')
    p.add_argument('--tau', type=float, default=.55)
    p.add_argument('--seed', type=int, default=PROTOCOL['pilot_seed'])
    a = ap.parse_args()
    {'selftest': selftest, 'pilot': pilot}[a.cmd](a)


if __name__ == '__main__':
    main()
