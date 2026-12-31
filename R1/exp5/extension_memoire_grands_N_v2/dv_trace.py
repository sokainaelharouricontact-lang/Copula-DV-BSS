import time


def fit(xw, q, dv, np, torch, config, emit, memory, preprocessing_seconds):
    from torch import nn, optim
    d = config['dv']
    torch.cuda.synchronize()
    begin = time.perf_counter()
    setup = dv.resolve_training_copula(2, None, None, 'fgm', config['theta'], None)
    lr_t, lr_b = dv.resolve_learning_rates(d['lr'], None, None, None)
    torch.manual_seed(d['torch_seed'])
    torch.cuda.manual_seed_all(d['torch_seed'])
    X = torch.tensor(xw.astype(np.float32), dtype=torch.float32, device='cuda')
    rng = np.random.default_rng(d['copula_seed'])
    critic = dv.DVTestFunction(input_dim=2, hidden_dim=d['hidden']).to('cuda')
    B = nn.Parameter(torch.eye(2, dtype=torch.float32, device='cuda'))
    opt_t = optim.Adam(critic.parameters(), lr=lr_t)
    opt_b = optim.Adam([B], lr=lr_b)
    milestones = dv.build_training_milestones(d['updates_extended'], [d['milestone']])
    sch_t = optim.lr_scheduler.MultiStepLR(opt_t, milestones=list(milestones), gamma=0.1)
    sch_b = optim.lr_scheduler.MultiStepLR(opt_b, milestones=list(milestones), gamma=0.1)
    torch.cuda.synchronize()
    elapsed = preprocessing_seconds + time.perf_counter()-begin
    losses = []
    def record(step, objective=None):
        w = B.detach().cpu().numpy().astype(np.float64) @ q
        if not np.isfinite(w).all():
            raise FloatingPointError(f'Non-finite DV separator at update {step}')
        emit({'step': step, 'seconds': elapsed, 'W': w.tolist(),
              'objective': objective, **memory(torch)})
    record(0)
    begin = time.perf_counter()
    for epoch in range(d['updates_extended']):
        for _ in range(d['critic_steps']):
            xb = dv.sample_batch_torch(X, d['batch'])
            y = (xb @ B.T).detach()
            negative = dv.build_negative_sample_copula(y, 2, str(setup['family']), float(setup['param']), rng)
            tj = torch.clamp(critic(y), min=-8., max=8.).mean()
            ti = torch.clamp(critic(negative), min=-8., max=8.)
            obj = tj - torch.log(dv.clamp_exp_torch(ti).mean()+dv.EPS)
            opt_t.zero_grad(set_to_none=True)
            (-obj).backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 5.)
            opt_t.step()
        for p in critic.parameters():
            p.requires_grad_(False)
        xb = dv.sample_batch_torch(X, d['batch'])
        y = xb @ B.T
        negative = dv.build_negative_sample_copula(y, 2, str(setup['family']), float(setup['param']), rng)
        tj = torch.clamp(critic(y), min=-8., max=8.).mean()
        ti = torch.clamp(critic(negative), min=-8., max=8.)
        obj = tj - torch.log(dv.clamp_exp_torch(ti).mean()+dv.EPS)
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
            raise FloatingPointError(f'Non-finite DV objective at update {epoch+1}')
        losses.append(value)
        if (epoch+1) % d['record_every'] == 0 or epoch+1 in (d['updates_fixed'], d['updates_extended']):
            torch.cuda.synchronize()
            elapsed += time.perf_counter()-begin
            record(epoch+1, value)
            begin = time.perf_counter()
    return losses
