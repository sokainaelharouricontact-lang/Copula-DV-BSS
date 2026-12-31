import time
from runtime import cfg, gpu_memory


def settings(job):
    return cfg()['dv'][job['part']]


def last_update(job):
    if job['part'] == 'strong':
        return 1600
    return 3200 if job['theta'] >= .9 else 800


def fit(x, job, np, torch, emit):
    from experiment import legacy
    legacy()[1].env()
    from methodes import copula_dv_method as dv
    from experience_2 import benchmark_utils as bu
    from extended_training import contrast
    from copulas_remaining import negative
    d, config = job['D'], settings(job)
    torch.cuda.synchronize()
    begin = time.perf_counter()
    xw, _, transform, _ = bu.whiten_observations_np(x, np.eye(d))
    torch.manual_seed(config['torch_seed'])
    torch.cuda.manual_seed_all(config['torch_seed'])
    X = torch.tensor(xw.astype(np.float32), dtype=torch.float32, device='cuda')
    rng = np.random.default_rng(config['copula_seed'])
    critic = dv.DVTestFunction(d, config['hidden']).to('cuda')
    B = torch.nn.Parameter(torch.eye(d, dtype=torch.float32, device='cuda'))
    opt_t = torch.optim.Adam(critic.parameters(), lr=config['lr'])
    opt_b = torch.optim.Adam([B], lr=config['lr'])
    sch_t = torch.optim.lr_scheduler.MultiStepLR(opt_t, milestones=config['milestones'], gamma=.1)
    sch_b = torch.optim.lr_scheduler.MultiStepLR(opt_b, milestones=config['milestones'], gamma=.1)
    if job['part'] == 'fgm':
        resolved = dv.resolve_training_copula(d, None, None, 'fgm', job['param'], None)
        def sample(y):
            return dv.build_negative_sample_copula(y, d, str(resolved['family']), float(resolved['param']), rng)
        def objective(y, ref):
            tj = torch.clamp(critic(y), min=-8., max=8.).mean()
            ti = torch.clamp(critic(ref), min=-8., max=8.)
            return tj-torch.log(dv.clamp_exp_torch(ti).mean()+dv.EPS)
    else:
        def sample(y):
            return negative(y, d, job['family'], job['param'], rng)
        def objective(y, ref):
            return contrast(critic(y), critic(ref), 'DV')
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-begin
    def record(step, value=None):
        w = B.detach().cpu().numpy().astype(np.float64) @ transform
        if not np.isfinite(w).all():
            raise FloatingPointError(f'Nonfinite DV separator at update {step}')
        emit(dict(step=step, seconds=elapsed, W=w.tolist(), objective=value, **gpu_memory(torch)))
    record(0)
    losses = []
    begin = time.perf_counter()
    for step in range(1, last_update(job)+1):
        for _ in range(config['critic_steps']):
            xb = dv.sample_batch_torch(X, config['batch'])
            y = (xb @ B.T).detach()
            obj = objective(y, sample(y))
            opt_t.zero_grad(set_to_none=True)
            (-obj).backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 5.)
            opt_t.step()
        for p in critic.parameters():
            p.requires_grad_(False)
        xb = dv.sample_batch_torch(X, config['batch'])
        y = xb @ B.T
        obj = objective(y, sample(y))
        opt_b.zero_grad(set_to_none=True)
        obj.backward()
        torch.nn.utils.clip_grad_norm_([B], 5.)
        opt_b.step()
        with torch.no_grad():
            B.div_(torch.linalg.norm(B, dim=1, keepdim=True).clamp_min(1e-6))
        for p in critic.parameters():
            p.requires_grad_(True)
        sch_t.step()
        sch_b.step()
        value = float(obj.item())
        if not np.isfinite(value):
            raise FloatingPointError(f'Nonfinite DV objective at update {step}')
        losses.append(value)
        if step % config['record_every'] == 0 or step in (800, last_update(job)):
            torch.cuda.synchronize()
            elapsed += time.perf_counter()-begin
            record(step, value)
            begin = time.perf_counter()
    return losses
