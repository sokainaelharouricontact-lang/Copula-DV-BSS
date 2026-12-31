import time
import json
from contextlib import nullcontext
import numpy as np


def last_before(times, budget):
    indices = np.flatnonzero(np.asarray(times) <= budget)
    return int(indices[-1]) if len(indices) else None


def train(observations, family, parameter, method, cfg, helpers, device='cuda',
          min_updates=None, target_seconds=None, hidden=None, batch=None,
          dtype=None, use_blocks=True, trace_stream=None):
    import torch
    from methodes import keziou_method as kz
    from numerics import reference_precision
    from blocked_full import fully_blocked
    dtype = dtype or cfg['methods_detail'][method].get('dtype', 'float32')
    is_kz = method != 'CopulaDV'
    blocks = fully_blocked(kz, torch, cfg['numerics']['query_block_rows']) if is_kz and use_blocks else nullcontext()
    reference = reference_precision(kz, torch) if is_kz else nullcontext()
    from forward_cdf import increasing_cdf
    orientation = increasing_cdf(kz) if is_kz else nullcontext()
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    with blocks, orientation, reference:
        return _train(observations, family, parameter, method, cfg, helpers, device,
                      min_updates, target_seconds, hidden, batch, dtype, trace_stream)


def _train(observations, family, parameter, method, cfg, helpers, device='cuda',
           min_updates=None, target_seconds=None, hidden=None, batch=None,
           dtype='float32', trace_stream=None):
    import torch
    from methodes import copula_dv_method as dv
    from methodes import keziou_method as kz
    settings = cfg['methods_detail'][method]
    minimum = settings.get('minimum_saved_updates', settings['fixed_updates']) if min_updates is None else min_updates
    target = max(cfg['budgets_seconds']) if target_seconds is None else target_seconds
    is_dv = method == 'CopulaDV'
    batch = int(batch or settings['batch_size'])
    width = int(hidden or cfg['methods_detail']['CopulaDV']['hidden_dim'])
    dev = torch.device(device)

    def sync():
        if dev.type == 'cuda':
            torch.cuda.synchronize(dev)

    sync()
    wall_start = segment = time.perf_counter()
    n, d = observations.shape
    xw, _, whitener, _ = helpers.whiten_observations_np(observations, np.eye(d))
    if is_dv:
        torch.manual_seed(settings['torch_seed'])
        if dev.type == 'cuda':
            torch.cuda.manual_seed_all(settings['torch_seed'])
        x = torch.tensor(xw.astype(np.float32), dtype=torch.float32, device=dev)
        rng = np.random.default_rng(settings['copula_seed'])
        critic = dv.DVTestFunction(d, width).to(dev)
        B = torch.nn.Parameter(torch.eye(d, dtype=torch.float32, device=dev))
        optT = torch.optim.Adam(critic.parameters(), lr=settings['lr'])
        optB = torch.optim.Adam([B], lr=settings['lr'])
        schT = torch.optim.lr_scheduler.MultiStepLR(optT, milestones=settings['milestones'], gamma=settings['gamma'])
        schB = torch.optim.lr_scheduler.MultiStepLR(optB, milestones=settings['milestones'], gamma=settings['gamma'])
        transform = whitener
    else:
        tensor = torch.as_tensor(xw, dtype=getattr(torch, dtype), device=dev)
        scale = tensor.std(dim=0, unbiased=False).clamp_min(1e-8)
        x = kz._centreduit_t(tensor)
        transform = np.diag(1.0 / scale.cpu().numpy()) @ whitener
        B = torch.eye(d, dtype=getattr(torch, dtype), device=dev)
        y = x @ B.T
        rng = torch.Generator(device=dev)
        rng.manual_seed(42)
    sync()
    elapsed = time.perf_counter() - segment
    times, states, objectives = [], [], []
    bandwidths = []
    memory = []

    def record(value=None, h=None, H=None):
        times.append(elapsed)
        states.append(B.detach().cpu().numpy().astype(np.float64))
        objectives.append(np.nan if value is None else float(value))
        bandwidths.append(np.full((2, d), np.nan) if h is None else np.stack((h.cpu().numpy(), H.cpu().numpy())))
        memory.append([int(torch.cuda.max_memory_allocated()), int(torch.cuda.max_memory_reserved())]
                      if dev.type == 'cuda' else [0, 0])
        if trace_stream is not None and np.isfinite(states[-1]).all():
            trace_stream.write(json.dumps({'step': len(times)-1, 'seconds': elapsed,
                'B': states[-1].tolist(), 'transform': transform.tolist(),
                'peak_allocated_bytes': memory[-1][0], 'peak_reserved_bytes': memory[-1][1]},
                allow_nan=False) + '\n')
            trace_stream.flush()

    record()
    finite = True
    step = 0
    for step in range(1, 100001):
        segment = time.perf_counter()
        if is_dv:
            xb = dv.sample_batch_torch(x, batch)
            yb = (xb @ B.T).detach()
            neg = dv.build_negative_sample_copula(yb, d, family, parameter, rng)
            tj = torch.clamp(critic(yb), -settings['clip'], settings['clip']).mean()
            tq = torch.clamp(critic(neg), -settings['clip'], settings['clip'])
            value = tj - torch.log(dv.clamp_exp_torch(tq).mean() + dv.EPS)
            optT.zero_grad(set_to_none=True)
            (-value).backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), settings['gradient_clip'])
            optT.step()
            for p in critic.parameters():
                p.requires_grad_(False)
            xb = dv.sample_batch_torch(x, batch)
            yb = xb @ B.T
            neg = dv.build_negative_sample_copula(yb, d, family, parameter, rng)
            tj = torch.clamp(critic(yb), -settings['clip'], settings['clip']).mean()
            tq = torch.clamp(critic(neg), -settings['clip'], settings['clip'])
            value = tj - torch.log(dv.clamp_exp_torch(tq).mean() + dv.EPS)
            optB.zero_grad(set_to_none=True)
            value.backward()
            torch.nn.utils.clip_grad_norm_([B], settings['gradient_clip'])
            optB.step()
            with torch.no_grad():
                B.div_(torch.linalg.norm(B, dim=1, keepdim=True).clamp_min(1e-6))
            for p in critic.parameters():
                p.requires_grad_(True)
            schT.step()
            schB.step()
            h = H = None
        else:
            with torch.no_grad():
                if method == 'Keziou_mini' and batch < n:
                    indices = torch.randperm(n, device=dev, generator=rng)[:batch]
                    xb = x.index_select(0, indices)
                    yb = xb @ B.T
                else:
                    xb, yb = x, y
                h = kz._bandwidth_marginal_t(yb)
                u = kz._marginal_cdf_t(yb, h)
                H = kz._bandwidth_copula_t(u)
                gradient = kz._gradient_klm_t(yb, xb, h, H, theta_pair=parameter,
                                             copula_family=family, copula_param=parameter)
                B = B - settings['lr'] / step ** settings['schedule_power'] * gradient
                y = x @ B.T
                value = None
        sync()
        elapsed += time.perf_counter() - segment
        finite = bool(torch.isfinite(B).all().item())
        record(value, h, H)
        if not finite or (step >= minimum and elapsed >= target):
            break
    sync()
    return {'B': np.stack(states), 'times': np.asarray(times), 'objective': np.asarray(objectives),
            'bandwidths': np.stack(bandwidths), 'transform': transform, 'finite': finite,
            'complete': finite and step >= minimum and elapsed >= target,
            'iterations': step, 'method_seconds': elapsed, 'memory': np.asarray(memory),
            'numerical_precision': 'float32' if is_dv else dtype + '_kernel_float64_reference',
            'query_block_rows': cfg['numerics']['query_block_rows'] if not is_dv else None,
            'wall_seconds': time.perf_counter() - wall_start}


def metrics(out, index, scenario, helpers, family):
    b = out['B'][index]
    w = b @ out['transform']
    x, s, a = scenario['X_np'], scenario['S_np'], scenario['A_eff_np']
    y = (x - x.mean(0)) @ w.T
    old = helpers.evaluate_method('', y, w, s, a)
    perm = np.asarray(old['perm'], dtype=int)
    gain = w[perm] @ a
    centered = s - s.mean(0)
    target = centered * np.diag(gain)
    interference = centered @ gain.T - target
    sir = np.mean(10 * np.log10(np.maximum(np.sum(target**2, axis=0), 1e-30) /
                                np.maximum(np.sum(interference**2, axis=0), 1e-30)))
    yp = y[:, perm] - y[:, perm].mean(0)
    signs = np.sign(np.sum(yp * centered, axis=0))
    preserves = bool(np.all(signs == signs[0])) if family == 'gaussian' else bool(np.all(signs > 0))
    singular = np.linalg.svd(b, compute_uv=False)
    return {'SNR_dB': float(old['SNR(dB)']), 'Amari': float(old['Amari']),
            'abs_r': float(old['|r|']), 'MSE_legacy': float(old['MSE']),
            'SIR_linear_dB': float(sir), 'sigma_min_B': float(singular[-1]),
            'condition_B': float(np.linalg.cond(b)), 'condition_W': float(np.linalg.cond(w)),
            'alignment_preserves_copula': preserves, 'permutation': perm.tolist(),
            'alignment_signs': signs.tolist(),
            'SNR_per_source_dB': [float(helpers.snr_db(y[:, perm[i]], s[:, i])) for i in range(s.shape[1])],
            'SIR_per_source_dB': (10*np.log10(np.maximum(np.sum(target**2, axis=0),1e-30)/np.maximum(np.sum(interference**2,axis=0),1e-30))).tolist()}


