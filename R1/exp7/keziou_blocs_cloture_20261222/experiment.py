from contextlib import nullcontext
import importlib.util
import sys
import time
from runtime import BASE, ROOT, R1, cfg, gpu_memory, read
from support import IntegrityError, EnvironmentFailure, at_step, at_time

_LEGACY = None


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def legacy():
    global _LEGACY
    if _LEGACY is None:
        sys.path.insert(0, str(R1/'source_snapshot'))
        fgm = load('exp7_archive_fgm', R1/'exp7/sensibilite_theta_20graines/study.py')
        q3 = load('exp7_archive_q3', R1/'exp7/dependance_forte_q3/study.py')
        sys.modules['study'] = q3
        corr = load('exp7_archive_corrected', R1/'exp7/dependance_forte_q3_keziou_corrige/keziou_corrige.py')
        _LEGACY = fgm, q3, corr
    return _LEGACY


def numerical(gpu=True):
    fgm, q3, corr = legacy()
    er = q3.env()
    import numpy as np
    import torch
    from methodes import keziou_method as kz
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if gpu and (not torch.cuda.is_available() or cfg()['required_gpu'] not in torch.cuda.get_device_name(0)):
        raise EnvironmentFailure('Expected CUDA RTX 2060 unavailable')
    return np, torch, kz, er


def scenario(job):
    fgm, q3, _ = legacy()
    if job['part'] == 'fgm':
        s, x, a, ae = fgm.make_case(job['seed'], job['param'])
        return dict(S_np=s, X_np=x, A_np=a, A_eff_np=ae)
    sc, parameter = q3.make_case(job['family'], job['tau'], job['D'], job['seed'])
    if abs(parameter-job['param']) > 1e-12:
        raise IntegrityError('Regenerated copula parameter differs from jobs.json')
    return sc


def scores(job, sc, w):
    fgm, q3, _ = legacy()
    x = sc['X_np']
    if job['part'] == 'fgm':
        return fgm.scores((x-x.mean(0))@w.T, w, sc['S_np'], sc['A_eff_np'])
    return q3.score(q3.env(), sc, w)


def reference_points(job):
    p = job['sources']
    main = read(ROOT/p['main'])
    if job['part'] == 'fgm':
        points = dict(DV800=main['CopulaDV'], historical30=main['Keziou30'],
                      historical_short=main['Keziou_matched_time'])
        if 'CopulaDV_clip16' in main:
            points['DV_clip16'] = main['CopulaDV_clip16']
        if 'long' in p:
            long = read(ROOT/p['long'])
            points['DV3200'] = {**long['endpoints']['3200'], 'seconds': long['seconds']}
            points['historical_long'] = read(ROOT/p['historical_long'])['Keziou_matched_3200']
        return points
    hist = read(ROOT/p['historical'])
    return dict(DV800=main['Copula_DV']['800'], DV1600=main['Copula_DV']['1600'],
                FastICA=main['FastICA'], historical30=hist['Keziou30'],
                historical_short=hist['Keziou_matched_800'], historical_long=hist['Keziou_matched_1600'])


def data_gate(job, sc):
    import numpy as np
    with np.load(ROOT/job['sources']['states']) as archive:
        w = archive['W_dv'] if job['part'] == 'fgm' else archive['W_history'][1600]
    got = scores(job, sc, w)
    ref = reference_points(job)['DV800' if job['part'] == 'fgm' else 'DV1600']
    differences = {key: abs(float(got[key])-float(ref[key])) for key in ('SNR_dB', 'Amari', 'MSE', 'abs_r')}
    if differences['SNR_dB'] > 1e-7 or max(differences[k] for k in ('Amari', 'MSE', 'abs_r')) > 1e-8:
        raise IntegrityError('Archived DV scores not reproduced by regenerated data: '+repr(differences))
    return differences


def gradient(kz, y, xs, h, H, job):
    if job['part'] == 'fgm':
        return kz._gradient_klm_t(y, xs, h, H, theta_pair=job['param'], copula_family='fgm', copula_param=None)
    return legacy()[2].gradient_forward(y, xs, h, H, job['family'], job['param'])


def trajectory(x, job, np, torch, kz, emit, dtype=None, block=True, fixed=None):
    from blocked_full import fully_blocked
    dtype = dtype or job['dtype']
    settings = cfg()[job['part']]
    minimum = fixed if fixed is not None else job['min_updates']
    budget = 0. if fixed is not None else max(job.get('budgets', {}).values(), default=0.)
    context = fully_blocked(kz, torch, cfg()['query_block_rows']) if block else nullcontext()
    torch.cuda.synchronize()
    begin = time.perf_counter()
    elapsed = 0.
    with torch.no_grad(), context:
        X = torch.as_tensor(x, dtype=getattr(torch, dtype), device='cuda')
        xs = kz._centreduit_t(X)
        sig = X.std(dim=0, unbiased=False).clamp_min(1e-8)
        b = torch.eye(x.shape[1], dtype=X.dtype, device=X.device)
        y = xs@b.T
        for step in range(100001):
            if step:
                h = kz._bandwidth_marginal_t(y)
                u = kz._marginal_cdf_t(y, h)
                H = kz._bandwidth_copula_t(u)
                g = gradient(kz, y, xs, h, H, job)
                b = b-(settings['lr']/step**settings['power'])*g
                y = xs@b.T
            torch.cuda.synchronize()
            elapsed += time.perf_counter()-begin
            w = (b/sig[None, :]).cpu().numpy().astype(np.float64)
            if not np.isfinite(w).all():
                raise FloatingPointError(f'Nonfinite Keziou separator at update {step}')
            emit(dict(step=step, seconds=elapsed, W=w.tolist(), **gpu_memory(torch)))
            if step >= minimum and (fixed is not None or elapsed > budget):
                return
            begin = time.perf_counter()
        raise RuntimeError('100000-update resource cap reached before requested time')


def endpoints(job, trace):
    if job.get('method') == 'dv':
        from dv_trace import last_update
        result = {'DV800': at_step(trace, 800)}
        last = last_update(job)
        if last > 800:
            result['DV'+str(last)] = at_step(trace, last)
        return result
    result = {'fixed30': at_step(trace, 30)}
    if job['part'] == 'strong':
        result['fixed60'] = at_step(trace, 60)
    horizon = trace[-1]['seconds'] if trace else None
    labels = ['short'] + (['long'] if job['part']=='strong' or job.get('theta',0)>=.9 else [])
    for label in labels:
        seconds = job.get('budgets', {}).get(label)
        result['matched_'+label] = at_time(trace, seconds, horizon) if trace else None
    return result


def reference_warmup(job, np, torch):
    if job['part'] == 'strong':
        u = torch.full((3, job['D']), .5, dtype=torch.float64, device='cuda')
        legacy()[1].reference_score(u, job['family'], job['param'])
        torch.cuda.synchronize()


def criterion_diagnostics(job, sc, ends, np, torch, kz):
    if job['part'] != 'strong' or ends.get('matched_long') is None:
        return {}
    from blocked_full import fully_blocked
    corr = legacy()[2]
    with torch.no_grad(), fully_blocked(kz, torch, cfg()['query_block_rows']):
        X = torch.as_tensor(sc['X_np'], dtype=torch.float64, device='cuda')
        xs = kz._centreduit_t(X)
        sig = X.std(dim=0, unbiased=False).clamp_min(1e-8)
        wt = np.linalg.inv(sc['A_eff_np'])
        matrices = {'true_separator': wt, 'negative_true_separator': -wt,
                    'initial': np.eye(job['D'])/sig.cpu().numpy()[None, :],
                    'matched_long': np.asarray(ends['matched_long']['W'])}
        values = {}
        for label, w in matrices.items():
            b = torch.as_tensor(w, dtype=torch.float64, device='cuda')*sig[None, :]
            values[label] = corr.objective_forward(b, xs, job['family'], job['param'])
        return values
