from pathlib import Path
import sys, time
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / 'remaining/src'))
from environment_remaining import np, pd, torch, dv, sync, whiten_observations_np
from extended_training import contrast
from copulas_remaining import negative


def train(X, *, family, param, critic_updates=1, milestones=(300,), min_steps=6400,
          target_seconds=0., max_steps=12800, device='cuda', heartbeat=None):
    if critic_updates not in (1, 3): raise ValueError('Unsupported critic count')
    if list(milestones) != sorted(set(milestones)) or any(k <= 0 for k in milestones):
        raise ValueError('Milestones must be sorted positive unique integers')
    sync(device); wall_start = time.perf_counter(); segment = wall_start
    n, d = X.shape
    xwhite, _, transform, _ = whiten_observations_np(X, np.eye(d))
    torch.manual_seed(42)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(42)
    x = torch.tensor(xwhite.astype(np.float32), dtype=torch.float32, device=device)
    copula_rng = np.random.default_rng(1234)
    critic = dv.DVTestFunction(d, 128).to(device)
    B = torch.nn.Parameter(torch.eye(d, dtype=torch.float32, device=device))
    optT = torch.optim.Adam(critic.parameters(), lr=.001)
    optB = torch.optim.Adam([B], lr=.001)
    schT = torch.optim.lr_scheduler.MultiStepLR(optT, milestones=list(milestones), gamma=.1)
    schB = torch.optim.lr_scheduler.MultiStepLR(optB, milestones=list(milestones), gamma=.1)
    sync(device); elapsed = time.perf_counter() - segment
    records, matrices = [], []

    def record(step, objective=None, grad=None):
        b = B.detach().cpu().numpy().astype(np.float64)
        singular = np.linalg.svd(b, compute_uv=False)
        records.append({'iteration': step, 'critic_updates_done': step * critic_updates,
                        'method_seconds': elapsed, 'objective': objective,
                        'gradient_norm': grad, 'sigma_min_B': float(singular[-1]),
                        'condition_B': float(singular[0] / max(singular[-1], 1e-300)),
                        'next_lr_critic': optT.param_groups[0]['lr'],
                        'next_lr_separator': optB.param_groups[0]['lr']})
        matrices.append(b @ transform)
        if heartbeat is not None and step % 200 == 0:
            heartbeat(step, elapsed)

    record(0); finite = True
    for step in range(1, max_steps + 1):
        segment = time.perf_counter()
        for _ in range(critic_updates):
            xb = dv.sample_batch_torch(x, 1024); yb = (xb @ B.T).detach()
            neg = negative(yb, d, family, param, copula_rng)
            value = contrast(critic(yb), critic(neg), 'DV')
            optT.zero_grad(set_to_none=True); (-value).backward()
            torch.nn.utils.clip_grad_norm_(critic.parameters(), 5.); optT.step()
        for p_ in critic.parameters(): p_.requires_grad_(False)
        xb = dv.sample_batch_torch(x, 1024); yb = xb @ B.T
        neg = negative(yb, d, family, param, copula_rng)
        value = contrast(critic(yb), critic(neg), 'DV')
        optB.zero_grad(set_to_none=True); value.backward()
        gradient = B.grad.detach().clone()
        torch.nn.utils.clip_grad_norm_([B], 5.); optB.step()
        with torch.no_grad(): B.div_(torch.linalg.norm(B, dim=1, keepdim=True).clamp_min(1e-6))
        for p_ in critic.parameters(): p_.requires_grad_(True)
        schT.step(); schB.step()
        sync(device); elapsed += time.perf_counter() - segment
        finite = bool(torch.isfinite(B).all())
        if not finite: break
        record(step, float(value.item()), float(torch.linalg.norm(gradient)))
        if step >= min_steps and elapsed >= target_seconds: break
    sync(device)
    return {'trace': pd.DataFrame(records), 'W_history': np.stack(matrices),
            'wall_seconds': time.perf_counter() - wall_start, 'method_seconds': elapsed,
            'finite': finite, 'completed': finite and step >= min_steps and elapsed >= target_seconds,
            'critic_parameters': sum(p.numel() for p in critic.parameters()),
            'preprocess': transform, 'B_final': B.detach().cpu().numpy()}
