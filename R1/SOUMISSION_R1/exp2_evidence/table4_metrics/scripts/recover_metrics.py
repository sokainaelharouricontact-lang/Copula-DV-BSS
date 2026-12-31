from pathlib import Path
import csv, hashlib, importlib, json, os, platform, sys, time
sys.dont_write_bytecode = True
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS']:
    os.environ[key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
HERE = Path(__file__).resolve().parent
SUB = HERE.parents[1]
ROOT = SUB.parents[1]
OUT = HERE / 'data'
CODE = ROOT / 'article5_2/article5_2'
sys.path.insert(0, str(CODE))
import numpy as np
import scipy, sklearn
from threadpoolctl import threadpool_limits
from experience_1.benchmark_utils import evaluate_method as evaluate_original
from methodes.fastica_method import run_fastica
from methodes.jade_method import run_jade

sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
manifest = {}
def record_source(p):
    p = Path(p)
    manifest[p.relative_to(ROOT).as_posix()] = sha(p)
    return p
def load_json(p):
    return json.loads(record_source(p).read_text(encoding='utf-8-sig'))
def load_csv(p):
    with record_source(p).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))
def write_csv(path, rows):
    names = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=names); w.writeheader(); w.writerows(rows)

assert not (OUT / 'individual_metrics.csv').exists()
for p in [CODE / 'experience_1/benchmark_utils.py', CODE / 'experience_2/benchmark_utils.py',
          CODE / 'methodes/fastica_method.py', CODE / 'methodes/jade_method.py', CODE / 'methodes/_utils.py',
          ROOT / 'R1/exp2/analyze_exp2.py', ROOT / 'R1/src/training.py', ROOT / 'R1/remaining/src/core_training.py']:
    record_source(p)
old = {(r['method'], int(r['seed'])): r for r in load_csv(ROOT / 'R1/exp2/outputs/per_seed.csv')}
campaign = ROOT / 'R1/exp2/table4_complet_20graines'
protocol = load_json(campaign / 'protocol.json')
rows, checks = [], []
clock = time.perf_counter()
with threadpool_limits(limits=1):
    for seed in range(20):
        data_path = record_source(ROOT / f'R1/outputs/datasets/D2_seed{seed}.npz')
        digest = sha(data_path)
        data = np.load(data_path)
        X, S, A = data['X_np'], data['S_np'], data['A_eff_np']
        def append(name, scores, source, **extra):
            row = {'method': name, 'seed': seed, 'SNR(dB)': float(scores['SNR(dB)']),
                   '|r|': float(scores['|r|']), 'MSE': float(scores['MSE']), 'Amari': float(scores['Amari']),
                   'dataset_sha256': digest, 'metric_source': source, **extra}
            if (name, seed) in old:
                previous = old[name, seed]
                ds = abs(row['SNR(dB)'] - float(previous['SNR']))
                da = abs(row['Amari'] - float(previous['Amari']))
                assert ds < 1e-7 and da < 1e-10, (name, seed, ds, da)
                checks.append({'method': name, 'seed': seed, 'SNR_abs_difference': ds, 'Amari_abs_difference': da})
                row['SNR(dB)'] = float(previous['SNR']); row['Amari'] = float(previous['Amari'])
            rows.append(row)

        for theta, name in [('0.9', 'Copula-DV BSS (FGM target)'), ('0.0', 'Copula-DV BSS (independence target)')]:
            folder = ROOT / f'R1/remaining/outputs/core/theta_D2_seed{seed}_DV_theta{theta}_h128_norm1'
            rec = load_json(folder / 'result.json'); assert rec['dataset_sha256'] == digest and rec['status'] == 'ok'
            W = np.load(record_source(folder / 'states.npz'))['W'][-1]
            metrics = evaluate_original(name, (X-X.mean(0)) @ W.T, W, S, A)
            archived = load_csv(folder / 'evaluation.csv')[-1]
            assert abs(metrics['MSE'] - float(archived['MSE_legacy'])) < 1e-10
            assert abs(metrics['|r|'] - float(archived['|r|'])) < 1e-10
            append(name, metrics, (folder / 'states.npz').relative_to(ROOT).as_posix(),
                   call_wall_seconds=rec['wall_seconds'], update_seconds=rec['method_seconds'], device='CUDA',
                   timing_origin='archived training-call wall time', timing_source=(folder / 'result.json').relative_to(ROOT).as_posix())

        folder = ROOT / f'R1/outputs/runs/D2_seed{seed}_Keziou_full_b1024_h128_lr1.0_p0.8'
        rec = load_json(folder / 'result.json'); assert rec['dataset_sha256'] == digest and rec['status'] == 'ok'
        states = np.load(record_source(folder / 'states.npz'))['W']
        trace = load_csv(folder / 'training_trace.csv')
        evaluation = {int(float(r['iteration'])): r for r in load_csv(folder / 'evaluation.csv')}
        assert len(states) == len(trace) and rec['iterations'] == 120
        for step in [30, 60, 120]:
            assert int(float(trace[step]['iteration'])) == step
            W = states[step]; name = f'Keziou 2014 ({step} it.)'
            metrics = evaluate_original(name, (X-X.mean(0)) @ W.T, W, S, A)
            assert abs(metrics['MSE'] - float(evaluation[step]['MSE_legacy'])) < 1e-10
            assert abs(metrics['|r|'] - float(evaluation[step]['|r|'])) < 1e-10
            append(name, metrics, (folder / 'states.npz').relative_to(ROOT).as_posix(),
                   call_wall_seconds=rec['wall_seconds'] if step == 120 else None,
                   update_seconds=float(trace[step]['method_seconds']), device='CUDA',
                   timing_origin='archived call wall time at 120; cumulative timed updates at all checkpoints',
                   timing_source=(folder / 'training_trace.csv').relative_to(ROOT).as_posix())

        for name, func, kwargs in [('FastICA', run_fastica, dict(random_state=seed, max_iter=2000, tol=1e-4, whiten='unit-variance')),
                                   ('JADE', run_jade, {})]:
            started = time.perf_counter(); result = func(X, **kwargs); call_wall = time.perf_counter() - started
            Y, W = np.asarray(result['Y']), np.asarray(result['W'])
            metrics = evaluate_original(name, Y, W, S, A)
            artifact = OUT / 'classical_artifacts' / f'{name}_seed{seed:02d}.npz'
            with artifact.open('xb') as f: np.savez_compressed(f, W=W, Y=Y)
            append(name, metrics, artifact.relative_to(ROOT).as_posix(), call_wall_seconds=call_wall,
                   update_seconds=None, device='CPU', timing_origin='2026-12-14 original-call replay; one CPU thread',
                   timing_source=artifact.relative_to(ROOT).as_posix(), method_internal_seconds=float(result['elapsed']))

        for key in protocol['method_order']:
            file = campaign / f'outputs/runs/{key}/seed{seed:02d}.json'
            rec = load_json(file); assert rec['status'] == 'ok' and rec['dataset_sha256'] == digest
            append(rec['method'], rec, file.relative_to(ROOT).as_posix(), call_wall_seconds=rec['method_call_seconds'],
                   update_seconds=None, device='CPU' if key == 'radical' else 'CUDA',
                   timing_origin='2026-12-10 extension method-call wall time', timing_source=file.relative_to(ROOT).as_posix())
        print(f'Seed {seed}: archived scores verified; missing metrics recovered.', flush=True)

assert len(rows) == 240 and len(checks) == 120
write_csv(OUT / 'individual_metrics.csv', rows)
write_csv(OUT / 'reproduction_checks.csv', checks)
summary = []
for name in dict.fromkeys(r['method'] for r in rows):
    group = [r for r in rows if r['method'] == name]
    assert len(group) == 20
    r = {'method': name, 'n': len(group), 'device': group[0]['device'], 'timing_origin': group[0]['timing_origin']}
    for metric in ['SNR(dB)', '|r|', 'MSE', 'Amari', 'call_wall_seconds', 'update_seconds']:
        vals = np.array([a[metric] for a in group if a.get(metric) is not None], dtype=float)
        r[metric+'_n'] = len(vals)
        if len(vals):
            r.update({metric+'_mean': float(vals.mean()), metric+'_std': float(vals.std(ddof=1)), metric+'_median': float(np.median(vals))})
    summary.append(r)
write_csv(OUT / 'summary_metrics.csv', summary)
(OUT / 'source_hashes.json').write_text(json.dumps(manifest, indent=2))
(OUT / 'recovery_audit.json').write_text(json.dumps({
    'status': 'PASS', 'rows': len(rows), 'paired_original_cases_verified': len(checks),
    'max_SNR_reproduction_difference': max(r['SNR_abs_difference'] for r in checks),
    'max_Amari_reproduction_difference': max(r['Amari_abs_difference'] for r in checks),
    'new_neural_or_kernel_training_runs': 0, 'classical_original_calls_replayed': 40,
    'all_original_accuracy_entries_preserved': True, 'elapsed_postprocessing_seconds': time.perf_counter()-clock,
    'python': sys.version, 'numpy': np.__version__, 'scipy': scipy.__version__, 'sklearn': sklearn.__version__,
    'cpu_threads': 1, 'platform': platform.platform(),
    'MSE_convention': 'Original legacy MSE: estimate minus least-squares scaled source; output-scale dependent.',
    'main_timing_convention': 'Per-call elapsed wall time; includes internal setup/diagnostics; external evaluation, file I/O and imports excluded. External preprocessing differs by method.',
    'Keziou_sensitivity_timing': 'Cumulative archived preprocessing/initialization plus timed update segments; excludes per-step state capture and offline evaluation. Not substituted for main call wall time.',
    'Holm_family': 'Unchanged 20 hypotheses, including Keziou30 retained in supplement; no new tests.'}, indent=2))
print(json.dumps(summary, indent=2))
