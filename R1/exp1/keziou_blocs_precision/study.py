import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone

os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '6'
BASE = Path(__file__).resolve().parent
EXP = BASE.parent
ROOT = EXP.parents[1]
OUT = BASE / 'outputs'
STOP = BASE / 'STOP_AFTER_RUN'
sys.path.insert(0, str(EXP))
import exp1_lib as original
original._ensure_paths()


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(data, f, indent=2, allow_nan=False)


def sha(path):
    return original.sha256_file(Path(path))


def cfg():
    return read(BASE / 'protocol.json')


def check_original_lock():
    lock = read(EXP / 'outputs/protocol_lock.json')
    changed = [p for p, h in lock['code_sha256'].items() if sha(ROOT / p) != h]
    if sha(EXP / 'protocol.json') != lock['protocol_sha256']:
        changed.append('R1/exp1/protocol.json')
    if changed:
        raise RuntimeError(f'Original Exp1 integrity mismatch: {changed}')


def protected_files():
    files = {ROOT / p for p in read(EXP / 'outputs/protocol_lock.json')['code_sha256']}
    files.update(p for p in (EXP / 'outputs').rglob('*') if p.is_file())
    files.update(p for p in (EXP / 'templates').rglob('*') if p.is_file())
    files.update([EXP / 'README.txt', EXP / 'analyze_exp1.py'])
    files.update(BASE / n for n in ('protocol.json', 'README.md', 'blocked.py', 'study.py', 'lancer.ps1'))
    files.update(ROOT / 'R1/SOUMISSION_R1' / n for n in
                 ('DV_ICA_clean.tex', 'DV_ICA_clean.pdf', 'Supplementary_material.tex', 'Supplementary_material.pdf'))
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(files) if p.is_file()}


def verify():
    check_original_lock()
    files = read(OUT / 'lock.json')['files']
    changed = [p for p, h in files.items() if not (ROOT / p).exists() or sha(ROOT / p) != h]
    if changed:
        raise RuntimeError(f'Protected files changed: {changed}')
    return len(files)


def modules():
    import numpy as np
    import torch
    from methodes import keziou_method as kz
    torch.set_num_threads(cfg()['cpu_threads'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available() or 'RTX 2060' not in torch.cuda.get_device_name(0):
        raise RuntimeError('CUDA RTX 2060 required.')
    return np, torch, kz


def train(X, dtype_name, endpoints, block_rows=256):
    import numpy as np
    import torch
    from methodes import keziou_method as kz
    from blocked import blocked_kernels
    dtype = getattr(torch, dtype_name)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    wall = start = time.perf_counter()
    with torch.no_grad(), blocked_kernels(kz, torch, block_rows):
        tensor = torch.as_tensor(np.asarray(X, dtype=np.float64), dtype=dtype, device='cuda')
        x = kz._centreduit_t(tensor)
        B = torch.eye(x.shape[1], dtype=dtype, device='cuda')
        y = x @ B.T
        torch.cuda.synchronize()
        setup = time.perf_counter() - start
        cumulative = 0.0
        states, grads, bands, times = [B.cpu().numpy().copy()], [], [], [setup]
        snapshots = {}
        for step in range(1, max(endpoints) + 1):
            torch.cuda.synchronize()
            start = time.perf_counter()
            h = kz._bandwidth_marginal_t(y)
            u = kz._marginal_cdf_t(y, h)
            H = kz._bandwidth_copula_t(u)
            grad = kz._gradient_klm_t(y, x, h, H, theta_pair=0.0)
            B = B - (1.0 / step ** 0.8) * grad
            y = x @ B.T
            torch.cuda.synchronize()
            cumulative += time.perf_counter() - start
            if step in endpoints:
                start = time.perf_counter()
                Y = y.detach().cpu().numpy().astype(np.float64)
                W = B.detach().cpu().numpy().astype(np.float64)
                torch.cuda.synchronize()
                export = time.perf_counter() - start
                snapshots[step] = dict(Y=Y, W=W, method_seconds=setup + cumulative + export,
                    update_seconds=cumulative, setup_seconds=setup, output_seconds=export,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved())
            b = B.detach().cpu().numpy().copy()
            g = grad.detach().cpu().numpy().copy()
            if not np.isfinite(b).all() or not np.isfinite(g).all():
                raise FloatingPointError(f'{dtype_name}: nonfinite B/gradient at update {step}')
            states.append(b)
            grads.append(g)
            bands.append(np.stack((h.cpu().numpy(), H.cpu().numpy())))
            times.append(setup + cumulative)
    return snapshots, dict(B=np.stack(states), gradient=np.stack(grads), bandwidth=np.stack(bands),
                          cumulative_compute_seconds=np.asarray(times)), time.perf_counter() - wall


def validate():
    check_original_lock()
    if (OUT / 'lock.json').exists():
        print(f'Existing lock verified: {verify()} files. No relock.', flush=True)
        return
    np, torch, kz = modules()
    from blocked import blocked_kernels
    checks = []
    X = np.random.default_rng(2261222).standard_normal((257, 2))
    for name in cfg()['dtypes']:
        dtype = getattr(torch, name)
        x = torch.as_tensor(X, dtype=dtype, device='cuda')
        h = kz._bandwidth_marginal_t(x)
        u = kz._marginal_cdf_t(x, h)
        H = kz._bandwidth_copula_t(u)
        df = kz._dFhat_dB_t(x, x, h)
        dense = [kz._copula_density_t(u, H), kz._grad_copula_t(u, H, df),
                 kz._gradient_klm_t(x, x, h, H, theta_pair=0.0)]
        with blocked_kernels(kz, torch, 31):
            blocked = [kz._copula_density_t(u, H), kz._grad_copula_t(u, H, df),
                       kz._gradient_klm_t(x, x, h, H, theta_pair=0.0)]
        atol, rtol = (1e-12, 1e-11) if name == 'float64' else (2e-6, 2e-5)
        for label, a, b in zip(('density', 'density_derivative', 'gradient'), dense, blocked):
            if not bool(torch.isfinite(b).all()) or not torch.allclose(a, b, atol=atol, rtol=rtol):
                raise RuntimeError(f'Blocked/native {name} {label} parity failed')
            checks.append(dict(dtype=name, operation=label, max_abs_error=float((a-b).abs().max())))
        native_y, native_b, _ = kz._run_keziou_ica_torch(X, theta_pair=0.0, num_epochs=8,
            learning_rate=1.0, schedule_power=0.8, device='cuda', torch_dtype=name)
        snapshots, _, _ = train(X, name, [8], 31)
        b = snapshots[8]['W']
        if not np.allclose(native_b, b, atol=atol, rtol=rtol):
            raise RuntimeError(f'Blocked/native training parity failed: {name}')
        checks.append(dict(dtype=name, operation='eight_update_B', max_abs_error=float(np.max(np.abs(b-native_b)))))
    save(OUT / 'validation.json', {'utc': utc(), 'checks': checks, 'status': 'ok',
         'environment': original.environment_info('cuda')})
    save(OUT / 'lock.json', {'utc': utc(), 'files': protected_files()})
    print(json.dumps({'validation': 'ok', 'checks': checks, 'protected_files': verify()}), flush=True)


def tasks():
    plan = cfg()
    for pi, profile in enumerate(plan['profiles']):
        for seed in plan['seeds']:
            names = plan['dtypes'] if (pi * len(plan['seeds']) + seed) % 2 == 0 else plan['dtypes'][::-1]
            for name in names:
                yield profile, seed, name


def result_path(profile, seed, name):
    return OUT / 'results' / profile / f'seed{seed:02d}' / name / 'result.json'


def status():
    counts = dict(expected=cfg()['expected_trajectories'], ok=0, error=0, missing=0)
    for task in tasks():
        p = result_path(*task)
        counts['missing' if not p.exists() else ('ok' if read(p)['status']=='ok' else 'error')] += 1
    counts['stop_requested'] = STOP.exists()
    print(json.dumps(counts), flush=True)
    return counts


def run():
    verify()
    if STOP.exists():
        print('STOP_AFTER_RUN present; no fit started.', flush=True)
        return
    proc = subprocess.run(['tasklist', '/FI', 'IMAGENAME eq python.exe', '/FO', 'CSV', '/NH'],
                          capture_output=True, text=True, check=True)
    import csv
    other = [r for r in csv.reader(proc.stdout.splitlines()) if r and r[0].lower()=='python.exe' and int(r[1])!=os.getpid()]
    if other:
        raise RuntimeError(f'Other Python process active; no concurrent campaign allowed: {other}')
    np, torch, kz = modules()
    from benchmark_utils import evaluate_method
    session = OUT / 'sessions' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f')
    start = time.perf_counter()
    save(session / 'start.json', {'utc': utc(), 'pid': os.getpid(), 'environment': original.environment_info('cuda')})
    if not ctypes.windll.kernel32.SetThreadExecutionState(0x80000001):
        raise RuntimeError('Temporary sleep prevention failed')
    outcome = 'stopped'
    done = 0
    durations = []
    try:
        Xw = np.random.default_rng(2261223).standard_normal((512, 2))
        for name in cfg()['dtypes']:
            train(Xw, name, [2])
        plan = original.load_protocol()
        for profile, seed, name in tasks():
            dest = result_path(profile, seed, name)
            if dest.exists():
                if read(dest)['status'] != 'ok':
                    raise RuntimeError(f'Existing failed result: {dest}; no automatic retry')
                continue
            if STOP.exists():
                break
            row = dict(profile=profile, seed=seed, dtype=name, N=4000, D=2, started_utc=utc())
            print(f'{utc()} START {profile}/seed{seed:02d}/{name}', flush=True)
            try:
                case = original.make_scenario(plan['N'], 2, plan['profiles'][profile]['indices']['2'], seed, plan['cond_max'])
                row['data_hashes'] = {k: hashlib.sha256(np.ascontiguousarray(case[k]).tobytes()).hexdigest()
                                      for k in ('S', 'A_true', 'X_std', 'A_std')}
                snaps, trace, wall = train(case['X_std'], name, cfg()['checkpoints'], cfg()['block_rows'])
                row.update(status='ok', wall_seconds=wall, endpoints=[])
                dest.parent.mkdir(parents=True, exist_ok=True)
                with (dest.parent / 'trajectory.npz').open('xb') as f:
                    np.savez_compressed(f, **trace, A_true=case['A_true'], A_std=case['A_std'])
                for step in cfg()['checkpoints']:
                    snap = snaps[step]
                    m = evaluate_method('Keziou', snap['Y'], snap['W'], case['S'], case['A_std'])
                    old = read(original.result_path('main', 2, profile, seed, f'Keziou 2014 ({step} it.)'))
                    if old['status'] != 'ok':
                        raise RuntimeError('Archived Exp1 fit is not successful')
                    fields = ('SNR(dB)', '|r|', 'MSE', 'Amari')
                    diff = {k: float(m[k]-old[k]) for k in fields}
                    w_error = float(np.max(np.abs(snap['W']-np.asarray(old['W']))))
                    ep = dict(iterations=step, metrics={k:float(m[k]) for k in fields},
                              original_metrics={k:old[k] for k in fields}, original_differences=diff,
                              max_abs_W_difference_original=w_error, W=snap['W'].tolist(),
                              original_seconds=old['time_outer(s)'])
                    ep['metrics'].update(original.extra_metrics(snap['W'], case['A_std'], m['perm']))
                    ep.update({k:v for k,v in snap.items() if k not in ('Y', 'W')})
                    row['endpoints'].append(ep)
                    if name=='float64' and (w_error>1e-8 or abs(diff['SNR(dB)'])>1e-5):
                        raise RuntimeError(f'Float64 archive parity failed at {profile}/{seed}/{step}: W={w_error}, differences={diff}')
                save(dest, row)
                done += 1
                durations.append(wall)
                finished = sum(result_path(*t).exists() for t in tasks())
                eta = (120-finished) * sum(durations)/len(durations)
                print(f'{utc()} DONE {finished}/120 {profile}/{seed:02d}/{name}: '
                      f'30={row["endpoints"][0]["method_seconds"]:.2f}s, '
                      f'120={row["endpoints"][1]["method_seconds"]:.2f}s; ETA {eta/60:.1f} min', flush=True)
            except Exception:
                row.update(status='error', traceback=traceback.format_exc(), finished_utc=utc())
                if not dest.exists():
                    save(dest, row)
                STOP.touch(exist_ok=True)
                raise
        counts = status()
        save(session / 'integrity_final.json', {'utc':utc(), 'unchanged':verify(), 'changed':[]})
        if counts['ok']==120:
            analyze()
            outcome='complete'
    except Exception:
        outcome='error'
        save(session / 'error.json', {'utc':utc(), 'traceback':traceback.format_exc()})
        raise
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        save(session / 'end.json', {'utc':utc(), 'status':outcome, 'new_trajectories':done,
                                   'wall_seconds':time.perf_counter()-start})


def analyze():
    verify()
    import numpy as np
    import pandas as pd
    from scipy import stats
    rows = []
    trajectory_rows = []
    for task in tasks():
        path = result_path(*task)
        if not path.exists() or read(path)['status']!='ok':
            continue
        rec = read(path)
        for ep in rec['endpoints']:
            row = {k:rec[k] for k in ('profile','seed','dtype','N','D')}
            row.update({k:v for k,v in ep.items() if k not in ('metrics','original_metrics','original_differences','W')})
            row.update(ep['metrics'])
            row.update({'original_'+k:v for k,v in ep['original_metrics'].items()})
            row.update({'delta_original_'+k:v for k,v in ep['original_differences'].items()})
            rows.append(row)
    dest=OUT/'analysis'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f')
    dest.mkdir(parents=True)
    df=pd.DataFrame(rows)
    df.to_csv(dest/'individual_results.csv',index=False)
    metrics=['SNR(dB)','Amari','|r|','MSE','SIR(dB)','method_seconds','peak_allocated_bytes']
    summaries=[]
    for group in cfg()['profiles']+['pooled_descriptive']:
        sub=df if group=='pooled_descriptive' else df[df.profile==group]
        for (dtype,it),g in sub.groupby(['dtype','iterations']):
            r=dict(profile=group,dtype=dtype,iterations=int(it),n=len(g))
            for m in metrics:
                for stat,v in [('mean',g[m].mean()),('std',g[m].std()),('median',g[m].median()),('min',g[m].min()),('max',g[m].max())]:
                    r[m+'_'+stat]=float(v)
            summaries.append(r)
    summary=pd.DataFrame(summaries)
    summary.to_csv(dest/'summary.csv',index=False)
    pair=df[df.dtype=='float32'].merge(df[df.dtype=='float64'],on=['profile','seed','iterations'],suffixes=('_32','_64'),validate='one_to_one')
    paired=pair[['profile','seed','iterations']].copy()
    for m in metrics:
        paired['delta32_minus64_'+m]=pair[m+'_32']-pair[m+'_64']
    paired['time64_over32']=pair.method_seconds_64/pair.method_seconds_32
    paired.to_csv(dest/'paired_differences.csv',index=False)
    tests=[]
    for group in cfg()['profiles']+['pooled_seed_groups']:
        for it in cfg()['checkpoints']:
            sub=paired[paired.iterations==it]
            sub=sub.groupby('seed').mean(numeric_only=True) if group=='pooled_seed_groups' else sub[sub.profile==group]
            for m in ('SNR(dB)','Amari'):
                x=sub['delta32_minus64_'+m].to_numpy()
                mean=float(x.mean()); se=float(stats.sem(x))
                low,high=(mean,mean) if se==0 else stats.t.interval(.95,len(x)-1,loc=mean,scale=se)
                p=1. if np.all(x==0) else float(stats.ttest_1samp(x,0).pvalue)
                tests.append(dict(profile=group,iterations=it,metric=m,n=len(x),mean_delta=mean,
                                  ci95_low=float(low),ci95_high=float(high),p_raw=p,
                                  family='pooled_4' if group=='pooled_seed_groups' else 'profiles_12'))
    tests=pd.DataFrame(tests)
    for family,g in tests.groupby('family'):
        order=g.sort_values('p_raw').index
        adjusted=np.maximum.accumulate(tests.loc[order,'p_raw'].to_numpy()*np.arange(len(g),0,-1))
        tests.loc[order,'p_holm']=np.minimum(1,adjusted)
    tests.to_csv(dest/'paired_tests.csv',index=False)
    for profile in cfg()['profiles']:
        for seed in cfg()['seeds']:
            a=result_path(profile,seed,'float32'); b=result_path(profile,seed,'float64')
            if not a.exists() or not b.exists(): continue
            ra,rb=read(a),read(b)
            assert ra['data_hashes']==rb['data_hashes']
            with np.load(a.parent/'trajectory.npz') as ta,np.load(b.parent/'trajectory.npz') as tb:
                for step in range(len(ta['B'])):
                    trajectory_rows.append(dict(profile=profile,seed=seed,iteration=step,
                        max_abs_B_difference=float(np.max(np.abs(ta['B'][step].astype(float)-tb['B'][step])))))
    pd.DataFrame(trajectory_rows).to_csv(dest/'trajectory_precision_differences.csv',index=False)
    pooled=summary[summary.profile=='pooled_descriptive']
    lines=['# Exp1 : Keziou par blocs, float32 et float64','',
           'Trois profils × 20 graines ; 30 et 120 itérations. Chaque trajectoire utilise les mêmes observations, le même départ identité et les réglages originaux. Tous les résultats sont conservés.', '',
           '| Précision | Itérations | Cas | SNR moyen ± écart-type (dB) | Amari moyen | Temps moyen ± écart-type (s) |',
           '|---|---:|---:|---:|---:|---:|']
    for _,r in pooled.iterrows():
        lines.append(f'| {r["dtype"]} | {r.iterations} | {r.n} | {r["SNR(dB)_mean"]:.4f} ± {r["SNR(dB)_std"]:.4f} | {r["Amari_mean"]:.8f} | {r.method_seconds_mean:.3f} ± {r.method_seconds_std:.3f} |')
    fp64=df[df.dtype=='float64']
    lines += ['',f'Écart absolu maximal float64 / archive : W = {fp64.max_abs_W_difference_original.max():.3e} ; SNR = {fp64["delta_original_SNR(dB)"].abs().max():.3e} dB.',
              f'Écart absolu maximal float32 / float64 en SNR : {paired["delta32_minus64_SNR(dB)"].abs().max():.6f} dB.', '',
              'Les moyennes sur 60 cas sont descriptives. Les inférences regroupées utilisent 20 groupes de graines, chaque groupe étant la moyenne des trois profils. Les IC sont ponctuels. Holm : 12 tests par profil/budget/métrique, et une famille séparée de 4 tests regroupés. Une différence non significative ne démontre pas une équivalence.', '',
              'Les temps synchronisés comprennent préparation interne, calcul et export final, hors enregistrement diagnostique et évaluation. Les temps denses archivés proviennent d’une autre campagne : leur rapport avec les nouveaux temps ne constitue pas un benchmark dense/blocs simultané.', '',
              'Cette vérification concerne uniquement Exp1, référence indépendante, D=2, N=4000. Elle ne suffit pas à valider float32 pour les copules dépendantes ni les dimensions supérieures.', '',
              'Fichiers : individual_results.csv, summary.csv, paired_differences.csv, paired_tests.csv, trajectory_precision_differences.csv. Les trajectoires et gradients complets sont dans outputs/results/. Aucun fichier du manuscrit ni résultat original n’a été remplacé.']
    (dest/'rapport.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    save(dest/'audit.json',{'utc':utc(),'individual_rows':len(df),'paired_rows':len(paired),
                          'protected_unchanged':verify(),'protected_changed':[]})
    print('ANALYSIS: '+str(dest),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('command',choices=['validate','run','status','analyze'])
    command=parser.parse_args().command
    globals()[command]()
