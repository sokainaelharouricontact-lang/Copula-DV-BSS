import importlib.util
import os
import sys
import time
from contextlib import nullcontext
from common_diag import ROOT, config

sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
sys.path.insert(0, str(ROOT / 'R1/remaining/src'))
sys.path.insert(0, str(ROOT / 'R1/exp7/dependance_forte_q3'))
import environment_remaining as er
import study as q3
from copulas_remaining import direct_sources
import densites_copules as densities
from methodes import keziou_method as kz
import numpy as np
import torch

torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
_spec = importlib.util.spec_from_file_location('dimension_block_adapter',
    ROOT / 'R1/exp7/keziou_blocs_cloture_20261222/blocked_full.py')
_blocked = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_blocked)


def context(block=True):
    return _blocked.fully_blocked(kz, torch, config()['implementation']['query_block_rows']) if block else nullcontext()


def make_case(family, d, seed, n=None):
    n = n or config()['N']
    if family == 'fgm':
        parameter = 0.9 / (d * (d - 1) / 2)
        sc = er.make_dependent_scenario_nd(n, d, seed, 15., parameter)
    elif family == 'gumbel':
        sc, parameter = direct_sources(n, d, seed, 'gumbel', .5, 'laplace_tanh')
    else:
        raise ValueError(family)
    return sc, float(parameter)


def bandwidths(y, setting):
    h = kz._bandwidth_marginal_t(y) * setting['h']
    u = kz._marginal_cdf_t(y, h)
    return h, kz._bandwidth_copula_t(u) * setting['H']


def log_reference(u, family, parameter):
    if family == 'fgm':
        return kz._fgm_reference_density_t(u, parameter).clamp_min(kz.EPS).log()
    a = np.clip(u.detach().cpu().numpy(), 1e-8, 1 - 1e-8)
    result = np.maximum(np.nan_to_num(densities.logpdf(family, a, parameter),
        nan=q3.LOG_EPS, neginf=q3.LOG_EPS), q3.LOG_EPS)
    return torch.as_tensor(result, dtype=u.dtype, device=u.device)


def components(y, x, h, H, family, parameter, forward=True):
    u = kz._marginal_cdf_t(y, h)
    df = kz._dFhat_dB_t(y, x, h)
    if forward:
        u, df = 1 - u, -df
    density = kz._copula_density_t(u, H).clamp_min(kz.EPS)
    dc = kz._grad_copula_t(u, H, df)
    entropy = (dc / density[:, None, None]).mean(0)
    if family == 'fgm':
        cref = kz._fgm_reference_density_t(u, parameter).clamp_min(kz.EPS)
        reference = (kz._grad_reference_copula_fgm_t(u, df, parameter) / cref[:, None, None]).mean(0)
    else:
        reference = (q3.reference_score(u, family, parameter)[:, :, None] * df).mean(0)
    return entropy - reference, (u, density, entropy, reference)


def objective_fixed(b, x, h, H, family, parameter):
    u = 1 - kz._marginal_cdf_t(x @ b.T, h)
    return float((kz._copula_density_t(u, H).clamp_min(kz.EPS).log() - log_reference(u, family, parameter)).mean())


def score(sc, w):
    y = (sc['X_np'] - sc['X_np'].mean(0)) @ w.T
    m = er.metrics(y, w, sc['S_np'], sc['A_eff_np'])
    return dict(SNR_dB=float(m['SNR(dB)']), SNR_source_aligned_dB=float(m['SNR_source_aligned_dB']),
                Amari=float(m['Amari']), abs_r=float(m['|r|']), MSE=float(m['MSE_source_aligned']),
                MSE_legacy=float(m['MSE_legacy']), sigma_min_W=float(m['sigma_min_W']),
                condition_W=float(m['condition_W']))


def train(x_np, family, parameter, setting, updates, emit, block=True, device='cuda'):
    def sync():
        if device == 'cuda':
            torch.cuda.synchronize()
    sync()
    wall = begin = time.perf_counter()
    xraw = torch.as_tensor(x_np, dtype=torch.float64, device=device)
    x = kz._centreduit_t(xraw)
    scale = xraw.std(0, unbiased=False).clamp_min(1e-8)
    b = torch.eye(x.shape[1], dtype=x.dtype, device=device)
    sync()
    elapsed = time.perf_counter() - begin
    with torch.no_grad(), context(block):
        for step in range(updates + 1):
            detail = {}
            if step:
                sync()
                begin = time.perf_counter()
                y = x @ b.T
                h, H = bandwidths(y, setting)
                gradient, aux = components(y, x, h, H, family, parameter)
                b = b - (setting['lr'] / step ** setting['power']) * gradient
                sync()
                elapsed += time.perf_counter() - begin
                if not bool(torch.isfinite(b).all()):
                    raise FloatingPointError(f'Nonfinite separator at update {step}')
                u, density, entropy, reference = aux
                detail = dict(gradient_norm=float(gradient.norm()),
                    entropy_gradient_norm=float(entropy.norm()), reference_gradient_norm=float(reference.norm()),
                    h=h.cpu().tolist(), H=H.cpu().tolist(), density_floor_count=int((density <= kz.EPS).sum()))
                if step == 1 or step % 10 == 0:
                    detail.update(objective_pre_update=float((density.log() - log_reference(u, family, parameter)).mean()))
            w = (b / scale[None, :]).cpu().numpy().astype(np.float64)
            sv = np.linalg.svd(b.cpu().numpy(), compute_uv=False)
            row = dict(step=step, seconds=elapsed, W=w.tolist(),
                       sigma_min_B=float(sv[-1]), condition_B=float(sv[0] / max(sv[-1], 1e-300)), **detail)
            emit(row)
    sync()
    return dict(fit_seconds=elapsed, instrumented_wall_seconds=time.perf_counter() - wall)


def criterion_diagnostics(sc, family, parameter, setting, w):
    xraw = torch.as_tensor(sc['X_np'], dtype=torch.float64, device='cuda')
    x = kz._centreduit_t(xraw)
    scale = xraw.std(0, unbiased=False).clamp_min(1e-8)
    true_w = np.linalg.inv(sc['A_eff_np'])
    values = {}
    with torch.no_grad(), context():
        for name, mat in [('initial', np.diag(1 / scale.cpu().numpy())), ('final', w), ('true_separator', true_w)]:
            b = torch.as_tensor(mat, dtype=x.dtype, device=x.device) * scale[None, :]
            h, H = bandwidths(x @ b.T, setting)
            values[name] = objective_fixed(b, x, h, H, family, parameter)
    return values
