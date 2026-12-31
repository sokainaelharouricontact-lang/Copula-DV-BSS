from __future__ import annotations

import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
import sys
sys.dont_write_bytecode = True
import argparse
import csv
import ctypes
import hashlib
import html
import importlib.util
import json
import math
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr, ndtri, roots_legendre, xlogy
from scipy.stats import rankdata, t as student_t

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
ORIGINAL = ROOT / 'article5_2/article5_2'
EXP = ORIGINAL / 'Exp12_bad_copula'
OUT = BASE / 'outputs'
CFG = json.loads((BASE / 'protocol.json').read_text(encoding='utf-8-sig'))
TARGETS = tuple(CFG['references'])
BINS = tuple(CFG['bins'])


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


U = module('_table6_original_utils', ORIGINAL / 'experience_2/benchmark_utils.py')
C = module('_table6_original_copulas', ORIGINAL / 'methodes/_copula_utils.py')
PARAM = {'FGM': .9, 'Gaussian': C.resolve_copula_parameter('gaussian', 2, kendall_tau=.2)[0],
         'AMH': C.resolve_copula_parameter('amh', 2, kendall_tau=.2)[0], 'Independence': 0.}


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)


def csvwrite(path, rows):
    rows = list(rows)
    if not rows:
        raise ValueError('Cannot silently write an empty result table')
    with Path(path).open('x', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str(a.shape).encode('ascii'))
        h.update(str(a.dtype).encode('ascii'))
        h.update(a.tobytes())
    return h.hexdigest()[:16]


def normrows(b):
    return b / np.linalg.norm(b, axis=1, keepdims=True)


def scenario(seed):
    rng = np.random.default_rng(seed)
    s = U.build_dependent_sources(CFG['N'], 2, rng, copula_theta=.9)
    a = U.make_dense_mixing_matrix(2, rng, cond_max=15.)
    raw = (s @ a.T).astype(np.float64)
    columns, scales = [], []
    for j in range(2):
        z, _, scale = U.standardize_with_params(raw[:, j])
        columns.append(z)
        scales.append(scale)
    standardized = np.column_stack(columns).astype(np.float64)
    effective = (np.diag([1/v for v in scales]).astype(np.float64) @ a).astype(np.float64)
    x, mixing, _, _ = U.whiten_observations_np(standardized, effective)
    original_id = digest(s, x, mixing)
    with (EXP/'results_exp12_bad_copula.csv').open(encoding='utf-8-sig', newline='') as f:
        rows = [r for r in csv.DictReader(f) if int(r['seed']) == seed]
    assert len(rows) == 3 and {r['Target'] for r in rows} == {'FGM','Gaussian','AMH'}
    assert all(r['status'] == 'ok' and r['scenario_digest'] == original_id for r in rows), (seed, original_id)
    true = normrows(np.linalg.inv(mixing))
    assert np.max(abs(x - s @ mixing.T)) < 1e-12
    assert np.linalg.cond(a) < 15
    return dict(S=s, X=x, A=a, L=mixing, true=true, scenario_digest=original_id)


def gaussian_cdf(u, v, order=64):
    u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
    result = u*v
    inside = (u>0)&(u<1)&(v>0)&(v<1)
    a, b = ndtri(u[inside]), ndtri(v[inside])
    n, w = roots_legendre(order)
    rho = PARAM['Gaussian']
    rr = .5*rho*(n+1)
    terms = np.exp(-(a[:,None]**2 - 2*rr*a[:,None]*b[:,None] + b[:,None]**2)/(2*(1-rr**2)))
    extra = (terms / (2*np.pi*np.sqrt(1-rr**2))) @ (.5*rho*w)
    result = np.array(result, copy=True)
    result[inside] += extra
    return result


def cdf(u, v, name, order=64):
    u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
    if name == 'FGM':
        return u*v*(1+.9*(1-u)*(1-v))
    if name == 'Gaussian':
        return gaussian_cdf(u, v, order)
    if name == 'AMH':
        return u*v/(1-PARAM[name]*(1-u)*(1-v))
    if name == 'Independence':
        return u*v
    raise ValueError(name)


def reference_grids(order=64):
    grids = {}
    for bins in BINS:
        edge = np.linspace(0,1,bins+1)
        u, v = np.meshgrid(edge, edge, indexing='ij')
        q = np.stack([np.diff(np.diff(cdf(u,v,k,order),axis=0),axis=1).ravel() for k in TARGETS])
        assert np.min(q)>0 and np.max(abs(q.sum(axis=1)-1))<1e-12
        for matrix in q.reshape(4,bins,bins):
            assert max(abs(matrix.sum(0)-1/bins).max(), abs(matrix.sum(1)-1/bins).max()) < 1e-12
        grids[bins] = q
    return grids


def pseudo(y):
    return (rankdata(y, axis=0, method='average')-.5)/len(y)


def scores_from_ranks(ranks, grids):
    result = {}
    for bins in BINS:
        ii = np.minimum((ranks*bins).astype(np.int32), bins-1)
        p = np.bincount(ii[:,0]*bins+ii[:,1], minlength=bins*bins)/len(ii)
        ent = float(xlogy(p,p).sum())
        j = ent - np.log(grids[bins]) @ p
        result[bins] = j
    return result


def score(x, b, grids):
    return scores_from_ranks(pseudo(x @ b.T), grids)


def angles_matrix(base, angle1, angle2):
    aa = base + np.deg2rad([angle1,angle2])
    return np.column_stack((np.cos(aa),np.sin(aa)))


def surface(x, base, angles1, angles2, grids):
    ranks = []
    for j, offsets in enumerate((angles1,angles2)):
        aa = base[j]+np.deg2rad(offsets)
        ranks.append(pseudo(x @ np.vstack((np.cos(aa),np.sin(aa)))))
    indexes = {(j,b):np.minimum((ranks[j]*b).astype(np.int32),b-1) for j in (0,1) for b in BINS}
    logs = {b:np.log(grids[b]) for b in BINS}
    rows, arrays = [], []
    for i, a1 in enumerate(angles1):
        for j, a2 in enumerate(angles2):
            if abs(np.sin(base[1]-base[0]+np.deg2rad(a2-a1))) < CFG['determinant_exclusion']:
                continue
            values = []
            for b in BINS:
                p = np.bincount(indexes[0,b][:,i]*b+indexes[1,b][:,j],minlength=b*b)/len(x)
                values.append(xlogy(p,p).sum()-logs[b]@p)
            rows.append((float(a1),float(a2)))
            arrays.append(values)
    return np.array(rows), np.array(arrays)


def select_points(x, base, grids):
    c = CFG['coarse_degrees']
    offsets = np.arange(c['min'], c['max']+c['step']/2,c['step'])
    coords, values = surface(x,base,offsets,offsets,grids)
    primary = BINS.index(CFG['primary_bins'])
    all_coords, all_values = [coords], [values]
    f = CFG['refine_degrees']
    relative = np.arange(-f['radius'],f['radius']+f['step']/2,f['step'])
    for k in range(4):
        center = coords[np.argmin(values[:,primary,k])]
        a1 = np.unique(np.clip(center[0]+relative,c['min'],c['max']))
        a2 = np.unique(np.clip(center[1]+relative,c['min'],c['max']))
        xy, z = surface(x,base,a1,a2,grids)
        all_coords.append(xy)
        all_values.append(z)
    xy, z = np.concatenate(all_coords), np.concatenate(all_values)
    unique, index = np.unique(np.round(xy,8),axis=0,return_index=True)
    z = z[index]
    choices = []
    for bindex,b in enumerate(BINS):
        for k,name in enumerate(TARGETS):
            best = int(np.argmin(z[:,bindex,k]))
            a1,a2 = unique[best]
            choices.append(dict(reference=name,selection_bins=b,point_index=best,
                                angle1=float(a1),angle2=float(a2),selection_KL=float(z[best,bindex,k]),
                                on_boundary=bool(max(abs(a1),abs(a2))>=c['max']-.0001)))
    return coords, values, unique, z, choices


def recovery(s, b, mixing):
    y = s @ mixing.T @ b.T
    m = U.evaluate_method('diagnostic',y,b,s,mixing)
    matched,_ = U.best_assignment_by_abs_corr(y,s)
    return dict(SNR_dB=float(m['SNR(dB)']),Amari=float(m['Amari']),
                worst_source_SNR_dB=min(float(U.snr_db(matched[:,j],s[:,j])) for j in (0,1)))


def mean_ci(values):
    v = np.asarray(values,float)
    n = len(v)
    m = float(v.mean())
    sd = float(v.std(ddof=1)) if n>1 else 0.
    sem = sd/math.sqrt(n)
    half = float(student_t.ppf(.975,n-1)*sem) if n>1 else 0.
    p = float(2*student_t.sf(abs(m/sem),n-1)) if sem>0 else (1. if m==0 else 0.)
    return dict(n=n,mean=m,std=sd,CI95_low=m-half,CI95_high=m+half,p_raw=p,
                lower=int(np.sum(v < -1e-12)),equal=int(np.sum(abs(v)<=1e-12)),higher=int(np.sum(v>1e-12)))


def holm(pvalues):
    p = np.asarray(pvalues,float)
    order = np.argsort(p)
    adj = np.minimum(1,np.maximum.accumulate(p[order]*(len(p)-np.arange(len(p)))))
    result = np.empty(len(p))
    result[order] = adj
    return result


def protected_paths():
    old = ROOT/'R1/SOUMISSION_R1/exp1_verification/protected_before.json'
    paths = set(read(old)) if old.exists() else set()
    paths.update(p.relative_to(ROOT).as_posix() for p in ORIGINAL.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    submission = ROOT/'R1/SOUMISSION_R1'
    paths.update(p.relative_to(ROOT).as_posix() for p in submission.glob('*.tex'))
    paths.update(p.relative_to(ROOT).as_posix() for p in submission.glob('*.pdf'))
    return sorted(p for p in paths if (ROOT/p).is_file())


def check_protected():
    before = read(BASE/'protected_before.json')
    differences = [name for name,h in before.items() if not (ROOT/name).is_file() or sha(ROOT/name)!=h]
    if differences:
        raise RuntimeError('Protected files changed: '+repr(differences))
    return len(before)


def check_lock():
    frozen = read(BASE/'lock.json')
    for name,h in frozen['code_hashes'].items():
        if sha(BASE/name)!=h:
            raise RuntimeError('Diagnostic protocol/code changed after freeze: '+name)
    return frozen


def selftest():
    started = time.perf_counter()
    ids = [dict(seed=s,digest=scenario(s)['scenario_digest']) for s in CFG['seeds']]
    q32,q64 = reference_grids(32),reference_grids(64)
    err = max(float(abs(q32[b]-q64[b]).max()) for b in BINS)
    assert err<1e-11,err
    rho = PARAM['Gaussian']
    independent_errors = []
    for u,v in ((.03,.07),(.2,.8),(.5,.5),(.9,.95)):
        expected = quad(lambda z: float(ndtr((ndtri(v)-rho*ndtri(z))/math.sqrt(1-rho*rho))),
                        0,u,epsabs=1e-11,epsrel=1e-11,limit=200)[0]
        independent_errors.append(abs(float(gaussian_cdf(u,v))-expected))
    assert max(independent_errors)<1e-9
    d = scenario(0)
    base = np.arctan2(d['true'][:,1],d['true'][:,0])
    xy,z = surface(d['X'],base,np.array([0.,1.]),np.array([0.,-1.]),q64)
    for i,(a,b) in enumerate(xy):
        direct = score(d['X'],angles_matrix(base,a,b),q64)
        assert np.max(abs(z[i]-np.array([direct[k] for k in BINS])))<1e-12
    assert recovery(d['S'],d['true'],d['L'])['Amari']<1e-12
    assert np.allclose(holm([.04,.01,.03,.2]),[.09,.04,.09,.2])
    primary = score(d['X'],d['true'],q64)
    for b in BINS:
        rr = pseudo(d['X']@d['true'].T)
        ii = np.minimum((rr*b).astype(int),b-1)
        p = np.bincount(ii[:,0]*b+ii[:,1],minlength=b*b)/len(ii)
        assert np.max(abs((primary[b]-primary[b][3])+np.log(q64[b]*b*b)@p))<1e-12
    result = dict(ok=True,utc=utc(),seconds=time.perf_counter()-started,scenarios=ids,
                  Gaussian_cell_precision=err,Gaussian_independent_CDF_error=max(independent_errors),
                  vectorized_surface_checked=True,exact_separator_checked=True,
                  criterion_decomposition_checked=True,python=sys.version,numpy=np.__version__)
    OUT.mkdir(exist_ok=True)
    write(OUT/f'selftest_{datetime.now(timezone.utc):%Y%m%dT%H%M%S}.json',result)
    print('Self-test OK. Exact historical scenario digests: 20/20.',flush=True)
    print('Gaussian cell refinement error:',err,'Independent CDF error:',max(independent_errors),flush=True)


def freeze():
    if (BASE/'lock.json').exists():
        check_lock()
        print('Existing lock OK; no relock.',flush=True)
        return
    if not list(OUT.glob('selftest_*.json')):
        raise RuntimeError('Run selftest before freeze')
    protected = {p:sha(ROOT/p) for p in protected_paths()}
    write(BASE/'protected_before.json',protected)
    files = ('diagnostic.py','protocol.json','README.md','lancer.ps1')
    write(BASE/'lock.json',dict(created_utc=utc(),code_hashes={p:sha(BASE/p) for p in files},
                               protected_count=len(protected),protected_manifest_sha256=sha(BASE/'protected_before.json')))
    print('Protocol frozen;',len(protected),'protected files.',flush=True)


def one_seed(seed, grids):
    start = time.perf_counter()
    folder = OUT/'seeds'/str(seed)
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'error.json').exists():
        raise RuntimeError('Prior error retained for this seed; inspect before any restart')
    d = scenario(seed)
    base = np.arctan2(d['true'][:,1],d['true'][:,0])
    if (folder/'selection.json').exists():
        saved = read(folder/'selection.json')
        assert saved['scenario_digest']==d['scenario_digest']
        choices = saved['choices']
    else:
        coords, coarse, union, values, choices = select_points(d['X'],base,grids)
        np.savez_compressed(folder/'landscape.npz',coarse_offsets=coords,coarse_scores=coarse,
                            union_offsets=union,union_scores=values,bins=np.array(BINS),
                            references=np.array(TARGETS),base_angles=base)
        np.savez_compressed(folder/'historical_scenario.npz',S=d['S'],X=d['X'],A=d['A'],
                            method_mixing=d['L'],true_separator=d['true'])
        write(folder/'selection.json',dict(utc=utc(),seed=seed,scenario_digest=d['scenario_digest'],
                                           choices=choices,assessment_not_yet_generated=True))
    selection_hash = sha(folder/'selection.json')
    assessment_path = folder/'independent_sources.npz'
    a = CFG['independent_assessment']
    if assessment_path.exists():
        with np.load(assessment_path) as zz:
            samples = zz['sources']
    else:
        samples = np.stack([U.build_dependent_sources(a['samples_per_block'],2,
            np.random.default_rng(np.random.SeedSequence([a['rng_entropy_prefix'],seed,a['stream'],b])),
            copula_theta=.9) for b in range(a['blocks'])])
        np.savez_compressed(assessment_path,sources=samples)
    rows, blocks = [], []
    primary_choices = [c for c in choices if c['selection_bins']==CFG['primary_bins']]
    for n in (40000,80000):
        s = samples.reshape(-1,2)[:n]
        x = s@d['L'].T
        true_scores = score(x,d['true'],grids)
        cache = {}
        for ch in choices:
            key = (ch['angle1'],ch['angle2'])
            b = angles_matrix(base,*key)
            if key not in cache:
                cache[key] = (score(x,b,grids),recovery(s,b,d['L']))
            scores,metrics = cache[key]
            k = TARGETS.index(ch['reference'])
            for bins in BINS:
                rows.append(dict(seed=seed,reference=ch['reference'],selection_bins=ch['selection_bins'],
                    evaluation_bins=bins,N_assessment=n,angle1=key[0],angle2=key[1],on_boundary=ch['on_boundary'],
                    KL_selected=float(scores[bins][k]),KL_true=float(true_scores[bins][k]),
                    delta_KL=float(scores[bins][k]-true_scores[bins][k]),
                    MI_selected=float(scores[bins][3]),MI_true=float(true_scores[bins][3]),
                    reference_term_selected=float(scores[bins][k]-scores[bins][3]),
                    reference_term_true=float(true_scores[bins][k]-true_scores[bins][3]),**metrics))
    for block,s in enumerate(samples):
        x = s@d['L'].T
        ts = score(x,d['true'],grids)
        for ch in primary_choices:
            b = angles_matrix(base,ch['angle1'],ch['angle2'])
            val = score(x,b,grids)
            k = TARGETS.index(ch['reference'])
            blocks.append(dict(seed=seed,block=block,reference=ch['reference'],
                delta_KL30=float(val[30][k]-ts[30][k]),KL30_selected=float(val[30][k]),KL30_true=float(ts[30][k])))
    baseline = []
    for name,b in (('true',d['true']),('identity',np.eye(2))):
        s = samples.reshape(-1,2)
        scores = score(s@d['L'].T,b,grids)
        metrics = recovery(s,b,d['L'])
        for bins in BINS:
            for k,ref in enumerate(TARGETS):
                baseline.append(dict(seed=seed,separator=name,reference=ref,bins=bins,
                                     KL=float(scores[bins][k]),**metrics))
    assert sha(folder/'selection.json')==selection_hash
    write(folder/'result.json',dict(seed=seed,status='ok',scenario_digest=d['scenario_digest'],
        selection_sha256=selection_hash,assessment_sha256=sha(assessment_path),
        assessment=rows,blocks=blocks,baselines=baseline,seconds=time.perf_counter()-start,finished_utc=utc()))
    print(f'Seed {seed:02d}: OK in {time.perf_counter()-start:.1f}s; digest {d["scenario_digest"]}',flush=True)


def run(max_seeds=None):
    check_lock()
    count = check_protected()
    print(utc(),'START',count,'protected files verified; no training; CPU threads=1',flush=True)
    grids = reference_grids()
    start = time.perf_counter()
    done = 0
    if os.name=='nt':
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        for seed in CFG['seeds']:
            if (BASE/'STOP_AFTER_RUN').exists():
                print('STOP_AFTER_RUN: clean stop before next seed',flush=True)
                break
            if (OUT/'seeds'/str(seed)/'result.json').exists():
                print('Reuse completed diagnostic seed',seed,flush=True)
                continue
            try:
                one_seed(seed,grids)
            except Exception:
                err = traceback.format_exc()
                write(OUT/'seeds'/str(seed)/'error.json',dict(utc=utc(),traceback=err))
                raise
            done += 1
            if max_seeds is not None and done>=max_seeds:
                break
        check_protected()
    finally:
        if os.name=='nt':
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        sessions = OUT/'sessions'
        sessions.mkdir(exist_ok=True)
        write(sessions/f'{datetime.now(timezone.utc):%Y%m%dT%H%M%S_%f}.json',
              dict(started_elapsed_seconds=time.perf_counter()-start,seeds_computed=done,ended_utc=utc()))
    status()


def status():
    good = [s for s in CFG['seeds'] if (OUT/'seeds'/str(s)/'result.json').exists()]
    errors = [s for s in CFG['seeds'] if (OUT/'seeds'/str(s)/'error.json').exists()]
    seconds = sum(read(OUT/'seeds'/str(s)/'result.json')['seconds'] for s in good)
    print(f'STATUS: {len(good)}/20 completed; errors={errors}; compute={seconds:.1f}s',flush=True)
    if good:
        print(f'Estimated remaining at observed mean: {(20-len(good))*seconds/len(good)/60:.1f} min',flush=True)


def conditional_cdf(u,v,name):
    if name=='FGM':
        return v+.9*(1-2*u)*v*(1-v)
    if name=='Gaussian':
        return ndtr((ndtri(v)-PARAM[name]*ndtri(u))/math.sqrt(1-PARAM[name]**2))
    if name=='AMH':
        p = PARAM[name]
        return v*(1-p*(1-v))/(1-p*(1-u)*(1-v))**2
    return v


def analyze():
    check_lock()
    count = check_protected()
    results = [read(OUT/'seeds'/str(s)/'result.json') for s in CFG['seeds']]
    folder = OUT/'analysis'
    if folder.exists():
        raise RuntimeError('Analysis directory already exists; never overwrite results')
    folder.mkdir()
    records = [r for d in results for r in d['assessment']]
    primary = [r for r in records if r['selection_bins']==30 and r['evaluation_bins']==30 and r['N_assessment']==80000]
    assert len(primary)==80
    tests = []
    for name in TARGETS:
        rr = [r for r in primary if r['reference']==name]
        st = mean_ci([r['delta_KL'] for r in rr])
        tests.append(dict(reference=name,**st,SNR_mean=float(np.mean([r['SNR_dB'] for r in rr])),
                          worst_source_SNR_mean=float(np.mean([r['worst_source_SNR_dB'] for r in rr])),
                          Amari_mean=float(np.mean([r['Amari'] for r in rr])),
                          boundary_count=sum(r['on_boundary'] for r in rr)))
    for row,p in zip(tests,holm([r['p_raw'] for r in tests])):
        row['p_Holm4'] = float(p)
    csvwrite(folder/'primary_individual.csv',primary)
    csvwrite(folder/'paired_tests_Holm4.csv',tests)
    csvwrite(folder/'all_resolution_individual.csv',records)
    csvwrite(folder/'independent_blocks.csv',[r for d in results for r in d['blocks']])
    csvwrite(folder/'baseline_separators.csv',[r for d in results for r in d['baselines']])
    sensitivity = []
    for name in TARGETS:
        for selected_bins in BINS:
            for evaluation_bins in BINS:
                for n in (40000,80000):
                    rr = [r for r in records if r['reference']==name and r['selection_bins']==selected_bins
                          and r['evaluation_bins']==evaluation_bins and r['N_assessment']==n]
                    sensitivity.append(dict(reference=name,selection_bins=selected_bins,evaluation_bins=evaluation_bins,
                        N_assessment=n,**mean_ci([r['delta_KL'] for r in rr])))
    csvwrite(folder/'resolution_summary.csv',sensitivity)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = ['#1261A0','#C93D32','#238550','#666666']
    fig,axes = plt.subplots(1,3,figsize=(11.5,3.5),constrained_layout=True)
    v = np.linspace(.001,.999,501)
    curves = []
    for ax,u in zip(axes,(.1,.5,.9)):
        for name,col in zip(TARGETS,colors):
            val = conditional_cdf(u,v,name)
            ax.plot(v,val,label=name,color=col)
            curves.extend(dict(reference=name,u=u,v=float(vv),conditional_CDF=float(pp)) for vv,pp in zip(v,val))
        ax.set(xlabel='v',ylabel='P(V <= v | U = u)',title=f'u = {u}',xlim=(0,1),ylim=(0,1))
        ax.grid(alpha=.15)
    axes[-1].legend(fontsize=8)
    fig.savefig(folder/'conditional_rank_distributions.png',dpi=160)
    fig.savefig(folder/'conditional_rank_distributions.pdf')
    plt.close(fig)
    csvwrite(folder/'conditional_rank_distributions.csv',curves)
    fig,axes = plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for k,(name,col,st) in enumerate(zip(TARGETS,colors,tests)):
        rr = [r for r in primary if r['reference']==name]
        axes[0].scatter(np.full(20,k)+np.linspace(-.12,.12,20),[r['delta_KL'] for r in rr],color=col,alpha=.6,s=18)
        axes[0].errorbar(k,st['mean'],yerr=[[st['mean']-st['CI95_low']],[st['CI95_high']-st['mean']]],fmt='o',color='black',capsize=4)
        axes[1].scatter([r['Amari'] for r in rr],[r['delta_KL'] for r in rr],label=name,color=col,alpha=.7)
    axes[0].set(xticks=range(4),xticklabels=TARGETS,ylabel='Independent KL30(selected) - KL30(true)',title='20 paired historical cases; pointwise 95% CI')
    axes[1].set(xlabel='Amari at diagnostic candidate',ylabel='Independent KL difference',title='Criterion and recovery')
    for ax in axes:
        ax.axhline(0,color='black',linewidth=.8)
        ax.grid(alpha=.15)
    axes[1].legend(fontsize=8)
    fig.savefig(folder/'independent_diagnostic_summary.png',dpi=160)
    fig.savefig(folder/'independent_diagnostic_summary.pdf')
    plt.close(fig)
    surfaces = []
    for s in CFG['seeds']:
        with np.load(OUT/'seeds'/str(s)/'landscape.npz') as z:
            xy = z['coarse_offsets']
            val = z['coarse_scores'][:,BINS.index(30),:]
            origin = np.flatnonzero(np.all(abs(xy)<1e-12,axis=1))[0]
            surfaces.append(val-val[origin])
    avg = np.mean(surfaces,axis=0)
    fig,axes = plt.subplots(1,4,figsize=(14,3.4),constrained_layout=True)
    size = len(np.unique(xy[:,0]))
    lim = max(abs(np.percentile(avg,[3,97])))
    for k,(name,ax) in enumerate(zip(TARGETS,axes)):
        im = ax.pcolormesh(xy[:,0].reshape(size,size),xy[:,1].reshape(size,size),avg[:,k].reshape(size,size),
                           cmap='coolwarm',vmin=-lim,vmax=lim,shading='auto')
        ax.plot(0,0,'k+',markersize=9)
        ax.set(title=name,xlabel='Row 1 offset (degrees)',ylabel='Row 2 offset (degrees)',aspect='equal')
    fig.colorbar(im,ax=axes,label='Mean original-data KL30 difference from true')
    fig.savefig(folder/'local_landscapes.png',dpi=160)
    fig.savefig(folder/'local_landscapes.pdf')
    plt.close(fig)
    seconds = sum(d['seconds'] for d in results)
    lines = ['# Diagnostic local du Tableau 6','',
        '20/20 scenarios historiques reproduits avec leur empreinte exacte. Meme generateur ET memes matrices de melange, memes sources et pretraitements. Aucun entrainement neuronal.',
        '', '## Evaluation independante des minima diagnostiques KL30', '',
        'Delta = KL30(point choisi sur les donnees originales) - KL30(vrai separateur), reevalue sur 80000 observations issues de 20 blocs independants du generateur original. Un resultat negatif favorise le point perturbe. Les unites statistiques sont les 20 graines historiques.', '',
        '| Reference | Delta KL moyen | IC95 ponctuel | p Holm (4) | Delta<0 / =0 / >0 | SNR diagnostic | Amari |',
        '|---|---:|---|---:|---|---:|---:|']
    for r in tests:
        lines.append(f'| {r["reference"]} | {r["mean"]:.6g} | [{r["CI95_low"]:.6g}, {r["CI95_high"]:.6g}] | {r["p_Holm4"]:.6g} | {r["lower"]}/{r["equal"]}/{r["higher"]} | {r["SNR_mean"]:.2f} | {r["Amari_mean"]:.5f} |')
    lines += ['', '## Portee et limites', '',
        '- Le SNR est celui de candidats diagnostiques, pas un nouveau resultat de Copula-DV BSS.',
        '- La KL discretisee est un diagnostic du critere de copule; elle ne reproduit pas la loss DV apprise. Aucun minimum global ni convergence neuronale ne sont etablis.',
        '- Le nombre de bins modifie la resolution et le biais de la KL. Consulter resolution_summary.csv et les controles 40000/80000 et par bloc4000 avant toute interpretation.',
        '- Les nouvelles observations sont des blocs du generateur historique avec standardisation par bloc et rearrangement empirique de rangs. Elles ne sont pas des tirages i.i.d. de la loi continue ideale. Aucune erreur-type i.i.d. sur les 80000 points n est utilisee.',
        '- Les separateurs finaux et critiques historiques ne sont pas sauvegardes par Exp12. Aucune matrice issue d un autre protocole ne les remplace.',
        '- Le domaine angulaire est local (+/-20 degres), avec raffinement 0.1 degre autour des minima de grille; aucune conclusion globale hors de ce domaine.',
        '- La decomposition KL_R = KL_independance - somme p log(q_R / q_independance) est conservee dans all_resolution_individual.csv. Elle distingue l information mutuelle discretisee du terme propre a la reference.',
        '- L analyse concerne un benchmark deja examine. Protocole diagnostique fige avant les nouveaux calculs, sans revendication de confirmation independante de performances.',
        '', f'Temps de calcul des20 graines: {seconds:.1f}s ({seconds/60:.2f}min). Fichiers proteges verifies: {count}.',
        '', '## Fichiers', '',
        'primary_individual.csv; paired_tests_Holm4.csv; all_resolution_individual.csv; resolution_summary.csv; independent_blocks.csv; baseline_separators.csv; conditional_rank_distributions.csv.',
        '', 'Figures: conditional_rank_distributions, local_landscapes, independent_diagnostic_summary (PNG et PDF).']
    (folder/'rapport.md').write_text('\n'.join(lines),encoding='utf-8')
    table = '<table><tr><th>Reference</th><th>Delta KL</th><th>IC95</th><th>p Holm4</th><th>SNR diagnostic</th><th>Amari</th></tr>'
    for r in tests:
        table += f'<tr><td>{r["reference"]}</td><td>{r["mean"]:.6g}</td><td>[{r["CI95_low"]:.6g}, {r["CI95_high"]:.6g}]</td><td>{r["p_Holm4"]:.6g}</td><td>{r["SNR_mean"]:.2f}</td><td>{r["Amari_mean"]:.5f}</td></tr>'
    table += '</table>'
    document = '<!doctype html><html lang="fr"><meta charset="utf-8"><title>Diagnostic local Tableau6</title><style>body{max-width:1150px;margin:30px auto;font:16px/1.5 system-ui;color:#182b3c}table{border-collapse:collapse}td,th{padding:9px;border:1px solid #bbc}img{width:100%}pre{white-space:pre-wrap}</style><h1>Diagnostic local — Tableau 6</h1>'+table
    for name in ('conditional_rank_distributions','local_landscapes','independent_diagnostic_summary'):
        document += f'<img src="{name}.png" alt="{name}">'
    document += '<pre>'+html.escape('\n'.join(lines))+'</pre></html>'
    (folder/'rapport.html').write_text(document,encoding='utf-8')
    count = check_protected()
    write(folder/'audit_final.json',dict(ok=True,finished_utc=utc(),protected_count=count,
        original_scenarios_verified=20,training_calls=0,CUDA_calls=0,
        total_seed_compute_seconds=seconds,protocol_sha256=sha(BASE/'protocol.json'),
        results_hashes={str(s):sha(OUT/'seeds'/str(s)/'result.json') for s in CFG['seeds']},
        files={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    print('ANALYSIS COMPLETE:',folder,flush=True)
    for r in tests:
        print(r['reference'],'deltaKL=',r['mean'],'CI=',(r['CI95_low'],r['CI95_high']),'pHolm=',r['p_Holm4'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command',choices=('selftest','freeze','run','status','analyze'))
    parser.add_argument('--max-seeds',type=int)
    args = parser.parse_args()
    if args.command=='run':
        run(args.max_seeds)
    else:
        globals()[args.command]()
