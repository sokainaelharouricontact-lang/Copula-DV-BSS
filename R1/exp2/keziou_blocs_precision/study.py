import argparse
import csv
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
R1 = ROOT/'R1'
OUT = BASE/'outputs'
STOP = BASE/'STOP_AFTER_RUN'
sys.path.insert(0, str(R1/'source_snapshot'))
TABLE4 = R1/'SOUMISSION_R1/exp2_evidence/table4_metrics/individual_metrics.csv'


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def cfg():
    return read(BASE/'protocol.json')


def data_path(seed):
    return R1/f'outputs/datasets/D2_seed{seed}.npz'


def archive(seed):
    return R1/f'outputs/runs/D2_seed{seed}_Keziou_full_b1024_h128_lr1.0_p0.8'


def protected_files():
    files = set()
    previous = read(R1/'SOUMISSION_R1/revisions/exp1_keziou_float32_20261222/protected_before.json')
    for name, digest in previous.items():
        if sha(ROOT/name) != digest:
            raise RuntimeError(f'Previously protected file changed: {name}')
        files.add(ROOT/name)
    for tree in (ROOT/'article5_2/article5_2', R1/'source_snapshot', R1/'src'):
        files.update(tree.rglob('*.py'))
    for seed in cfg()['seeds']:
        files.add(data_path(seed))
        files.update(archive(seed).iterdir())
    files.add(TABLE4)
    files.update((R1/'protocol').glob('*.json'))
    files.update(BASE/name for name in ('study.py', 'blocked.py', 'protocol.json', 'README.md', 'lancer.ps1'))
    files.update(R1/'SOUMISSION_R1'/name for name in
        ('DV_ICA_clean.tex','DV_ICA_clean.pdf','Supplementary_material.tex','Supplementary_material.pdf'))
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(files) if p.is_file()}


def verify():
    files = read(OUT/'lock.json')['files']
    changed = [p for p,h in files.items() if not (ROOT/p).is_file() or sha(ROOT/p) != h]
    if changed:
        raise RuntimeError(f'Protected files changed: {changed}')
    return len(files)


def guard_processes():
    proc = subprocess.run(['powershell.exe','-NoProfile','-Command',
        "Get-Process | Where-Object { $_.ProcessName -in @('python','pythonw') } | Select-Object -ExpandProperty Id"],
        capture_output=True,text=True,check=True)
    other = [int(line.strip()) for line in proc.stdout.splitlines()
             if line.strip() and int(line.strip())!=os.getpid()]
    if other:
        raise RuntimeError(f'Other Python process active; stop before concurrent computation: {other}')
    smi = subprocess.run(['nvidia-smi'], capture_output=True, text=True, check=True)
    return smi.stdout


def modules():
    import numpy as np
    import torch
    from methodes import keziou_method as kz
    torch.set_num_threads(cfg()['cpu_threads'])
    torch.set_num_interop_threads(cfg()['interop_threads'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available() or 'RTX 2060' not in torch.cuda.get_device_name(0):
        raise RuntimeError('CUDA RTX 2060 required.')
    return np, torch, kz


def environment(torch):
    import numpy, scipy, pandas
    return dict(python=sys.version, platform=platform.platform(), torch=torch.__version__,
        numpy=numpy.__version__, scipy=scipy.__version__, pandas=pandas.__version__,
        cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
        torch_threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
        tf32=torch.backends.cuda.matmul.allow_tf32)


def train(X, name, endpoints, block_rows=256):
    import numpy as np
    import torch
    from methodes import keziou_method as kz
    from blocked import blocked_kernels
    plan = cfg()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    wall = start = time.perf_counter()
    with torch.no_grad(), blocked_kernels(kz, torch, block_rows):
        tensor = torch.as_tensor(np.asarray(X, dtype=np.float64), dtype=getattr(torch,name), device='cuda')
        scale = tensor.std(dim=0, unbiased=False).clamp_min(1e-8)
        x = kz._centreduit_t(tensor)
        transform = np.diag(1/scale.cpu().numpy())
        B = torch.eye(x.shape[1], dtype=x.dtype, device='cuda')
        y = x@B.T
        torch.cuda.synchronize()
        setup = time.perf_counter()-start
        elapsed = 0.0
        matrices, local_B, gradients, bands, times = [B.cpu().numpy().astype(float)@transform], [B.cpu().numpy().copy()], [], [], [setup]
        snapshots = {}
        for step in range(1, max(endpoints)+1):
            torch.cuda.synchronize()
            start = time.perf_counter()
            h = kz._bandwidth_marginal_t(y)
            u = kz._marginal_cdf_t(y,h)
            H = kz._bandwidth_copula_t(u)
            gradient = kz._gradient_klm_t(y,x,h,H,theta_pair=plan['theta_pair'],
                copula_family='fgm',copula_param=plan['theta_pair'])
            B = B-(plan['learning_rate']/step**plan['schedule_power'])*gradient
            y = x@B.T
            torch.cuda.synchronize()
            elapsed += time.perf_counter()-start
            if step in endpoints:
                start = time.perf_counter()
                Y = y.cpu().numpy().astype(float)
                b = B.cpu().numpy().astype(float)
                W = b@transform
                torch.cuda.synchronize()
                export = time.perf_counter()-start
                snapshots[step] = dict(Y=Y,B=b,W=W,method_seconds=setup+elapsed+export,
                    update_seconds=elapsed,setup_seconds=setup,output_seconds=export,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_reserved_bytes=torch.cuda.max_memory_reserved())
            b = B.cpu().numpy().copy()
            g = gradient.cpu().numpy().copy()
            if not np.isfinite(b).all() or not np.isfinite(g).all():
                raise FloatingPointError(f'{name}, update {step}: nonfinite separator/gradient')
            local_B.append(b)
            matrices.append(b.astype(float)@transform)
            gradients.append(g)
            bands.append(np.stack((h.cpu().numpy(),H.cpu().numpy())))
            times.append(setup+elapsed)
    return snapshots, dict(W=np.stack(matrices),B=np.stack(local_B),gradient=np.stack(gradients),
        bandwidth=np.stack(bands),cumulative_compute_seconds=np.asarray(times),transform=transform), time.perf_counter()-wall


def metrics(X,W,S,A):
    import numpy as np
    from experience_4.benchmark_utils import evaluate_method
    Y = (X-X.mean(0))@W.T
    m = evaluate_method('Keziou',Y,W,S,A)
    result = {k:float(m[k]) for k in ('SNR(dB)','Amari','MSE','|r|')}
    result['cond(W)'] = float(np.linalg.cond(W))
    return result


def validate():
    if (OUT/'lock.json').exists():
        print(f'Existing lock verified: {verify()} files. No relock.',flush=True)
        return
    gpu_before = guard_processes()
    protected = protected_files()
    np, torch, kz = modules()
    import pandas as pd
    from blocked import blocked_kernels
    checks = []
    for seed in cfg()['seeds']:
        info = read(archive(seed)/'result.json')
        assert info['status']=='ok' and info['dataset_sha256']==sha(data_path(seed))
        assert info['theta']==0.9 and info['lr_k']==1.0 and info['power_k']==0.8 and info['iterations']==120
        with np.load(data_path(seed)) as d, np.load(archive(seed)/'states.npz') as st:
            assert d['X_np'].shape==(4000,2) and float(d['theta'])==0.9
            assert st['W'].shape==(121,2,2)
            ev = pd.read_csv(archive(seed)/'evaluation.csv').set_index('iteration')
            for step in cfg()['checkpoints']:
                m = metrics(d['X_np'],st['W'][step],d['S_np'],d['A_eff_np'])
                assert abs(m['SNR(dB)']-ev.loc[step,'SNR(dB)'])<1e-9
                assert abs(m['MSE']-ev.loc[step,'MSE_legacy'])<1e-12
    X = np.random.default_rng(2261224).standard_normal((257,2))
    for name in cfg()['dtypes']:
        x = torch.as_tensor(X,dtype=getattr(torch,name),device='cuda')
        h = kz._bandwidth_marginal_t(x)
        u = kz._marginal_cdf_t(x,h)
        H = kz._bandwidth_copula_t(u)
        df = kz._dFhat_dB_t(x,x,h)
        dense = [kz._copula_density_t(u,H),kz._grad_copula_t(u,H,df),kz._gradient_klm_t(x,x,h,H,theta_pair=.9)]
        with blocked_kernels(kz,torch,31):
            blocked = [kz._copula_density_t(u,H),kz._grad_copula_t(u,H,df),kz._gradient_klm_t(x,x,h,H,theta_pair=.9)]
        atol,rtol = (1e-12,1e-11) if name=='float64' else (2e-6,2e-5)
        for label,a,b in zip(('density','density_derivative','FGM_gradient'),dense,blocked):
            if not bool(torch.isfinite(b).all()) or not torch.allclose(a,b,atol=atol,rtol=rtol):
                raise RuntimeError(f'Native/block parity failed: {name}/{label}')
            checks.append(dict(dtype=name,operation=label,max_abs_error=float((a-b).abs().max())))
        native_y,native_b,_ = kz._run_keziou_ica_torch(X,theta_pair=.9,num_epochs=8,
            learning_rate=1.,schedule_power=.8,device='cuda',torch_dtype=name)
        snaps,_,_ = train(X,name,[8],31)
        if not np.allclose(native_b,snaps[8]['B'],atol=atol,rtol=rtol):
            raise RuntimeError(f'Native/block eight-update parity failed: {name}')
        checks.append(dict(dtype=name,operation='eight_updates',max_abs_error=float(np.max(np.abs(native_b-snaps[8]['B'])))))
    assert protected==protected_files(), 'Protected input changed during validation'
    save(OUT/'validation.json',dict(utc=utc(),status='ok',checks=checks,
        archive_endpoints_verified=60,environment=environment(torch),nvidia_smi=gpu_before))
    save(OUT/'lock.json',dict(utc=utc(),files=protected))
    print(json.dumps(dict(validation='ok',checks=checks,protected_files=verify())),flush=True)


def tasks():
    for seed in cfg()['seeds']:
        for name in cfg()['dtypes'][::1 if seed%2==0 else -1]:
            yield seed,name


def result_path(seed,name):
    return OUT/f'results/seed{seed:02d}'/name/'result.json'


def status():
    counts = dict(expected=40,ok=0,error=0,missing=0,expected_endpoints=120,stop_requested=STOP.exists())
    for task in tasks():
        p = result_path(*task)
        counts['missing' if not p.exists() else ('ok' if read(p)['status']=='ok' else 'error')] += 1
    print(json.dumps(counts),flush=True)
    return counts


def run():
    verify()
    if STOP.exists():
        print('STOP_AFTER_RUN present; no trajectory started.',flush=True)
        return
    gpu_before = guard_processes()
    np,torch,kz = modules()
    import pandas as pd
    session = OUT/'sessions'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f')
    save(session/'start.json',dict(utc=utc(),pid=os.getpid(),environment=environment(torch),nvidia_smi=gpu_before))
    if not ctypes.windll.kernel32.SetThreadExecutionState(0x80000001):
        raise RuntimeError('Temporary sleep prevention failed')
    started = time.perf_counter()
    done = 0
    outcome = 'stopped'
    durations = {name:[] for name in cfg()['dtypes']}
    try:
        Xwarm = np.random.default_rng(2261225).standard_normal((512,2))
        for name in cfg()['dtypes']:
            train(Xwarm,name,[2])
        for seed,name in tasks():
            dest = result_path(seed,name)
            if dest.exists():
                r = read(dest)
                if r['status']!='ok':
                    raise RuntimeError(f'Existing failed result; no retry: {dest}')
                durations[name].append(r['wall_seconds'])
                continue
            if STOP.exists():
                break
            if dest.parent.exists() and any(dest.parent.iterdir()):
                raise RuntimeError(f'Partial trajectory files present; preserve and inspect before resume: {dest.parent}')
            row = dict(seed=seed,dtype=name,N=4000,D=2,theta=.9,started_utc=utc())
            print(f'{utc()} START seed{seed:02d}/{name}',flush=True)
            try:
                with np.load(data_path(seed)) as d:
                    X,S,A,Atrue = (d[k].copy() for k in ('X_np','S_np','A_eff_np','A_true_np'))
                row['dataset_sha256'] = sha(data_path(seed))
                snaps,trace,wall = train(X,name,cfg()['checkpoints'],cfg()['block_rows'])
                with np.load(archive(seed)/'states.npz') as st:
                    Wold = st['W'].copy()
                trajectory_error = float(np.max(np.abs(trace['W']-Wold)))
                row.update(wall_seconds=wall,max_abs_trajectory_W_difference_original=trajectory_error,endpoints=[])
                dest.parent.mkdir(parents=True,exist_ok=True)
                with (dest.parent/'trajectory.npz').open('xb') as f:
                    np.savez_compressed(f,**trace,A_eff=A,A_true=Atrue)
                ev = pd.read_csv(archive(seed)/'evaluation.csv').set_index('iteration')
                for step in cfg()['checkpoints']:
                    snap = snaps[step]
                    m = metrics(X,snap['W'],S,A)
                    old = metrics(X,Wold[step],S,A)
                    differences = {k:m[k]-old[k] for k in m}
                    ep = dict(iterations=step,metrics=m,original_metrics=old,original_differences=differences,
                        max_abs_W_difference_original=float(np.max(np.abs(snap['W']-Wold[step]))),
                        W=snap['W'].tolist(),B=snap['B'].tolist(),
                        original_seconds=float(ev.loc[step,'method_seconds']),
                        gpu_vs_reconstructed_output_max_abs=float(np.max(np.abs(snap['Y']-(X-X.mean(0))@snap['W'].T))))
                    ep.update({k:v for k,v in snap.items() if k not in ('Y','W','B')})
                    row['endpoints'].append(ep)
                    if name=='float64' and abs(differences['SNR(dB)'])>1e-5:
                        raise RuntimeError(f'Float64 endpoint/archive mismatch: seed={seed}, step={step}, differences={differences}')
                if name=='float64' and trajectory_error>1e-8:
                    raise RuntimeError(f'Float64 trajectory/archive mismatch: seed={seed}, max W error={trajectory_error}')
                row.update(status='ok',finished_utc=utc())
                save(dest,row)
                done += 1
                durations[name].append(wall)
                remaining = [t for t in tasks() if not result_path(*t).exists()]
                finished = 40-len(remaining)
                eta = sum(float(np.mean(durations[n])) if durations[n] else (23. if n=='float64' else 9.) for _,n in remaining)
                times = ', '.join(f'{e["iterations"]}={e["method_seconds"]:.2f}s' for e in row['endpoints'])
                print(f'{utc()} DONE {finished}/40 seed{seed:02d}/{name}: {times}; ETA {eta/60:.1f} min',flush=True)
            except Exception:
                row.update(status='error',finished_utc=utc(),traceback=traceback.format_exc())
                if not dest.exists():
                    save(dest,row)
                STOP.touch(exist_ok=True)
                raise
        counts = status()
        save(session/'integrity_final.json',dict(utc=utc(),unchanged=verify(),changed=[]))
        if counts['ok']==40:
            analyze()
            outcome = 'complete'
    except Exception:
        outcome = 'error'
        save(session/'error.json',dict(utc=utc(),traceback=traceback.format_exc()))
        raise
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        save(session/'end.json',dict(utc=utc(),status=outcome,new_trajectories=done,wall_seconds=time.perf_counter()-started))


def infer(values):
    import numpy as np
    from scipy import stats
    x = np.asarray(values,float)
    mean = float(x.mean())
    se = float(stats.sem(x))
    low,high = (mean,mean) if se==0 else stats.t.interval(.95,len(x)-1,loc=mean,scale=se)
    p = 1. if np.all(x==0) else (0. if se==0 else float(stats.ttest_1samp(x,0).pvalue))
    return dict(n=len(x),mean_delta=mean,ci95_low=float(low),ci95_high=float(high),p_raw=p,
        positive=int((x>0).sum()),negative=int((x<0).sum()),ties=int((x==0).sum()))


def apply_holm(frame):
    import numpy as np
    order = frame.sort_values('p_raw').index
    frame.loc[order,'p_holm'] = np.minimum(1,np.maximum.accumulate(frame.loc[order,'p_raw'].to_numpy()*np.arange(len(frame),0,-1)))
    return frame


def analyze():
    verify()
    if status()['ok']!=40:
        raise RuntimeError('Complete analysis requires 40 successful trajectories.')
    import numpy as np
    import pandas as pd
    dest = OUT/'analysis'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%f')
    dest.mkdir(parents=True)
    rows = []
    for task in tasks():
        r = read(result_path(*task))
        for e in r['endpoints']:
            row = dict(seed=r['seed'],dtype=r['dtype'],dataset_sha256=r['dataset_sha256'],
                max_abs_trajectory_W_difference_original=r['max_abs_trajectory_W_difference_original'])
            row.update({k:v for k,v in e.items() if k not in ('metrics','original_metrics','original_differences','W','B')})
            row.update(e['metrics'])
            row.update({'original_'+k:v for k,v in e['original_metrics'].items()})
            row.update({'delta_original_'+k:v for k,v in e['original_differences'].items()})
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(dest/'individual_results.csv',index=False)
    measure = ['SNR(dB)','Amari','MSE','|r|','cond(W)','method_seconds','peak_allocated_bytes']
    summaries = []
    for (dtype,it),g in df.groupby(['dtype','iterations']):
        row = dict(dtype=dtype,iterations=int(it),n=len(g))
        for m in measure:
            for s,v in [('mean',g[m].mean()),('std',g[m].std()),('median',g[m].median()),('min',g[m].min()),('max',g[m].max())]:
                row[m+'_'+s] = float(v)
        summaries.append(row)
    summary = pd.DataFrame(summaries)
    summary.to_csv(dest/'summary.csv',index=False)
    pair = df[df.dtype=='float32'].merge(df[df.dtype=='float64'],on=['seed','iterations'],suffixes=('_32','_64'),validate='one_to_one')
    assert (pair.dataset_sha256_32==pair.dataset_sha256_64).all()
    paired = pair[['seed','iterations']].copy()
    for m in measure:
        paired['delta32_minus64_'+m] = pair[m+'_32']-pair[m+'_64']
    paired['time64_over32'] = pair.method_seconds_64/pair.method_seconds_32
    paired.to_csv(dest/'paired_differences.csv',index=False)
    tests = [dict(iterations=step,metric=m,**infer(g['delta32_minus64_'+m]))
        for step,g in paired.groupby('iterations') for m in ('SNR(dB)','Amari')]
    apply_holm(pd.DataFrame(tests)).to_csv(dest/'paired_tests.csv',index=False)
    baseline = pd.read_csv(TABLE4)
    ref = 'Copula-DV BSS (FGM target)'
    for name in cfg()['dtypes']:
        table = baseline.copy()
        for _,r in df[df.dtype==name].iterrows():
            select = (table.seed==r.seed)&(table.method==f'Keziou 2014 ({int(r.iterations)} it.)')
            assert int(select.sum())==1
            for m in ('SNR(dB)','Amari','MSE','|r|'):
                table.loc[select,m] = r[m]
            table.loc[select,'blocked_method_seconds'] = r.method_seconds
            table.loc[select,'metric_source'] = str(result_path(int(r.seed),name).relative_to(ROOT))
        table.to_csv(dest/f'table4_reporting_{name}.csv',index=False)
        comparison = table[table.method!='Keziou 2014 (60 it.)']
        tests, differences = [], []
        for m in ('SNR(dB)','Amari'):
            wide = comparison.pivot(index='seed',columns='method',values=m)
            for method in wide.columns:
                if method==ref:
                    continue
                x = wide[ref]-wide[method]
                row = dict(method=method,metric=m,**infer(x))
                row['wins'] = row['positive'] if m=='SNR(dB)' else row['negative']
                row['losses'] = row['negative'] if m=='SNR(dB)' else row['positive']
                tests.append(row)
                differences.extend(dict(seed=int(seed),method=method,metric=m,difference=float(value)) for seed,value in x.items())
        assert len(tests)==20
        apply_holm(pd.DataFrame(tests)).to_csv(dest/f'table4_tests_Holm_{name}.csv',index=False)
        pd.DataFrame(differences).to_csv(dest/f'table4_individual_differences_{name}.csv',index=False)
    trajectory_rows = []
    for seed in cfg()['seeds']:
        with np.load(result_path(seed,'float32').parent/'trajectory.npz') as a, np.load(result_path(seed,'float64').parent/'trajectory.npz') as b:
            for step in range(121):
                trajectory_rows.append(dict(seed=seed,iteration=step,max_abs_W_difference=float(np.max(np.abs(a['W'][step]-b['W'][step])))))
    pd.DataFrame(trajectory_rows).to_csv(dest/'trajectory_precision_differences.csv',index=False)
    lines = ['# Exp2 : Keziou par blocs, float32 et float64','',
        '20 graines FGM originales, theta = 0,9, départ identité, trois budgets enregistrés sur les mêmes trajectoires. Aucun autre algorithme réentraîné.','',
        '| Précision | Itérations | Cas | SNR moyen ± écart-type (dB) | Amari moyen | Temps moyen ± écart-type (s) |',
        '|---|---:|---:|---:|---:|---:|']
    for _,r in summary.iterrows():
        lines.append(f'| {r["dtype"]} | {int(r.iterations)} | {int(r.n)} | {r["SNR(dB)_mean"]:.4f} ± {r["SNR(dB)_std"]:.4f} | {r.Amari_mean:.8f} | {r.method_seconds_mean:.3f} ± {r.method_seconds_std:.3f} |')
    f64 = df[df.dtype=='float64']
    lines += ['',f'Écart maximal des trajectoires float64 aux archives : {f64.max_abs_trajectory_W_difference_original.max():.3e}.',
        f'Écart SNR maximal float32 / float64 : {paired["delta32_minus64_SNR(dB)"].abs().max():.6f} dB.',
        '', 'IC ponctuels. Holm sur six tests de précision (deux métriques, trois budgets). Pour chaque précision, les fichiers table4_tests_Holm reprennent séparément la famille publiée de 20 comparaisons; les autres méthodes restent archivées. Une différence non significative ne démontre pas une équivalence.',
        '', 'Le temps mesuré inclut préparation interne, mises à jour et export final, hors diagnostics et évaluation. Les temps denses historiques proviennent d’une autre campagne. Les comparaisons à temps égal et les références du facteur latent restent à valider séparément.',
        '', 'Tous les résultats sont conservés. Aucun fichier original ni document de soumission n’a été modifié.']
    (dest/'rapport.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    save(dest/'audit.json',dict(utc=utc(),trajectories=40,endpoints=len(df),paired_rows=len(paired),
        protected_unchanged=verify(),protected_changed=[]))
    print('ANALYSIS: '+str(dest),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command',choices=['validate','run','status','analyze'])
    globals()[parser.parse_args().command]()
