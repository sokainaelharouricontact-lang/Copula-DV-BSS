from pathlib import Path
import time
import traceback
from runtime import ROOT, R1, cfg
from experiment import numerical, scenario, trajectory, gradient, legacy, scores


def validate_part(part, jobs):
    from blocked_full import fully_blocked
    np, torch, kz, er = numerical()
    evidence = []
    if part == 'fgm':
        cases = [j for j in jobs if j['part']=='fgm' and j['pilot']]
    else:
        cases = [j for j in jobs if j['part']=='strong' and j['seed']==0]
    for job in cases:
        sc = scenario(job)
        for dtype in ('float64', 'float32'):
            xt = torch.as_tensor(sc['X_np'][:257], dtype=getattr(torch, dtype), device='cuda')
            with torch.no_grad():
                y = kz._centreduit_t(xt)
                h = kz._bandwidth_marginal_t(y)
                u = kz._marginal_cdf_t(y, h)
                H = kz._bandwidth_copula_t(u)
                df = kz._dFhat_dB_t(y, y, h)
                reference = [u, df, kz._copula_density_t(u, H), kz._grad_copula_t(u, H, df),
                             gradient(kz, y, y, h, H, job)]
                with fully_blocked(kz, torch, cfg()['query_block_rows']):
                    got = [kz._marginal_cdf_t(y, h), kz._dFhat_dB_t(y, y, h), kz._copula_density_t(u, H),
                           kz._grad_copula_t(u, H, df), gradient(kz, y, y, h, H, job)]
                rtol, atol = (1e-8, 1e-9) if dtype=='float64' else (5e-5, 5e-6)
                for label, a, b in zip(('cdf', 'dF', 'density', 'density_gradient', 'criterion_gradient'), reference, got):
                    finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
                    ok = finite and bool(torch.allclose(a, b, rtol=rtol, atol=atol))
                    error = float((a-b).abs().max()) if finite else None
                    evidence.append(dict(case=job['id'], dtype=dtype, check=label, finite=finite,
                                         passed=ok, max_abs=error, mandatory=(part=='fgm' or dtype=='float64')))
                    if not ok and (part=='fgm' or dtype=='float64'):
                        raise AssertionError(f'{job["id"]} {dtype} {label}: numerical gate failed, max_abs={error}')
    if part == 'fgm':
        for job in cases:
            sc = scenario(job)
            states64, states32 = [], []
            trajectory(sc['X_np'], job, np, torch, kz, states64.append, dtype='float64', fixed=30)
            with np.load(ROOT/job['sources']['states']) as archive:
                old = archive['keziou_states'][:31]
            w64 = np.asarray([r['W'] for r in states64])
            err = float(np.max(np.abs(w64-old)))
            if err > 1e-7:
                raise AssertionError(f'FGM archived dense64 parity failed: {job["id"]}, {err}')
            trajectory(sc['X_np'], job, np, torch, kz, states32.append, dtype='float32', fixed=30)
            s64, s32 = scores(job, sc, w64[-1]), scores(job, sc, np.asarray(states32[-1]['W']))
            ds, da = s32['SNR_dB']-s64['SNR_dB'], s32['Amari']-s64['Amari']
            evidence.append(dict(case=job['id'], check='30-update archived/precision gate',
                                 states64_max_abs=err, SNR32_minus64=ds, Amari32_minus64=da))
            if abs(ds)>.05 or abs(da)>1e-5:
                raise AssertionError(f'FGM float32/64 tolerance exceeded: {job["id"]}, {ds}dB, {da} Amari')
    else:
        q3, corr = legacy()[1:]
        for job0 in [j for j in cases if j['tau']==.55]:
            job = {**job0, 'seed': 221200711}
            sc = scenario(job)
            states64 = []
            trajectory(sc['X_np'], job, np, torch, kz, states64.append, fixed=60)
            path = R1/'exp7/audit_keziou_20261221/outputs/confirmation'/f'D{job["D"]}_{job["family"]}_seed221200711_forward_003.npz'
            with np.load(path) as archive:
                original = archive['states']
            w = np.asarray([r['W'] for r in states64])
            if w.shape != original.shape:
                raise AssertionError(f'Audit shape mismatch: {path}')
            err = float(np.max(np.abs(w-original)))
            evidence.append(dict(case=job0['id'], check='audit64 60 updates', seed=job['seed'], max_abs=err))
            if err > 1e-7:
                raise AssertionError(f'Independent audit not reproduced by blocks: {path}, {err}')
            if (job['D'], job['family']) in ((2, 'clayton'), (5, 'gumbel'), (5, 'student_t4')):
                diagnostic = dict(case=job0['id'], seed=job['seed'], check='float32 diagnostic ONLY', production_dtype='float64')
                try:
                    state32 = []
                    trajectory(sc['X_np'], job, np, torch, kz, state32.append, dtype='float32', fixed=60)
                    m32, m64 = scores(job, sc, np.asarray(state32[-1]['W'])), scores(job, sc, w[-1])
                    diagnostic.update(finite=True, SNR32=m32['SNR_dB'], SNR64=m64['SNR_dB'],
                        SNR32_minus64=m32['SNR_dB']-m64['SNR_dB'], Amari32_minus64=m32['Amari']-m64['Amari'])
                except (RuntimeError, FloatingPointError) as exc:
                    diagnostic.update(finite=False, error=str(exc))
                    torch.cuda.empty_cache()
                evidence.append(diagnostic)
        rng = np.random.default_rng(0)
        for d, family in ((2, 'gumbel'), (5, 'clayton'), (5, 'student_t4')):
            job = next(j for j in cases if j['D']==d and j['family']==family and j['tau']==.55)
            sc = scenario(job)
            x = torch.as_tensor(sc['X_np'][:257], dtype=torch.float64, device='cuda')
            xs = kz._centreduit_t(x)
            for name, bn in [('identity', np.eye(d)), ('perturbed', np.eye(d)+.15*rng.standard_normal((d,d)))]:
                with torch.no_grad(), fully_blocked(kz, torch, cfg()['query_block_rows']):
                    b = torch.as_tensor(bn, dtype=torch.float64, device='cuda')
                    y = xs@b.T
                    h = kz._bandwidth_marginal_t(y)
                    H = kz._bandwidth_copula_t(kz._marginal_cdf_t(y,h))
                    hist = q3.gradient_ext(y,xs,h,H,family,job['param'])
                    yn = -y
                    hn,Hn = corr.bandwidths(yn)
                    forward = corr.gradient_forward(yn,xs,hn,Hn,family,job['param'])
                    relative = float((hist+forward).abs().max()/hist.abs().max().clamp_min(1e-30))
                evidence.append(dict(case=job['id'], check='reflection '+name, relative=relative))
                if relative > 1e-8:
                    raise AssertionError(f'Reflection gate failed: {job["id"]}, {relative}')
    return evidence


def validate_dv(part, jobs):
    from dv_trace import fit
    from support import at_step
    np, torch, _, _ = numerical()
    evidence = []
    for job in [j for j in jobs if j['pilot']]:
        sc = scenario(job)
        records = []
        losses = fit(sc['X_np'], job, np, torch, records.append)
        errors = []
        with np.load(ROOT/job['sources']['states']) as archive:
            if part == 'fgm':
                errors.append(float(np.max(np.abs(np.asarray(at_step(records,800)['W'])-archive['W_dv']))))
                loss_error = float(np.max(np.abs(np.asarray(losses[:800])-archive['dv_objective'])))
            else:
                errors.extend(float(np.max(np.abs(np.asarray(r['W'])-archive['W_history'][r['step']]))) for r in records)
                loss_error = max(abs(r['objective']-float(archive['objective'][r['step']]))
                                 for r in records if r['step'])
        if part == 'fgm' and 'long_states' in job['sources']:
            with np.load(ROOT/job['sources']['long_states']) as archive:
                errors.append(float(np.max(np.abs(np.asarray(at_step(records,3200)['W'])-archive['W_final']))))
                loss_error = max(loss_error,float(np.max(np.abs(np.asarray(losses)-archive['objective']))))
        error = max(errors)
        evidence.append(dict(check='DV fixed-schedule archived parity',case=job['id'],W_max_abs=error,
                             loss_max_abs=loss_error,updates=len(losses)))
        if error > 1e-5 or loss_error > 1e-4:
            raise AssertionError(f'DV instrumentation/archive mismatch: {job["id"]}: W={error}, loss={loss_error}')
    return evidence
