from contextlib import contextmanager, nullcontext
from pathlib import Path
import sys
import os
import time
sys.path.insert(0, str(Path(__file__).parent / 'vendor'))
import torch
from methodes import keziou_method as kz
import benchmark_utils as helpers
from blocked_full import fully_blocked
from numerics import reference_precision
from training_original import _train, metrics


@contextmanager
def kernels(orientation='forward', blocked=True, rows=256):
    with (fully_blocked(kz, torch, rows) if blocked else nullcontext()), reference_precision(kz, torch):
        cdf, df = kz._marginal_cdf_t, kz._dFhat_dB_t
        if orientation == 'forward':
            kz._marginal_cdf_t = lambda y, h: 1 - cdf(y, h)
            kz._dFhat_dB_t = lambda y, x, h: -df(y, x, h)
        elif orientation != 'survival':
            raise ValueError(orientation)
        try:
            yield
        finally:
            kz._marginal_cdf_t, kz._dFhat_dB_t = cdf, df


def fit(x, family, parameter, method, rule, protocol, *, dtype='float32',
        blocked=True, orientation='forward', updates=30, seconds=0., device='cuda'):
    import copy
    cfg = copy.deepcopy(protocol['training_config'])
    cfg['methods_detail'][method].update(lr=rule['lr'], schedule_power=rule['power'])
    if device == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    trace_root = Path(os.environ['EXP8_TRACE_DIR'])
    trace_root.mkdir(parents=True, exist_ok=True)
    trace_path = trace_root / f'{time.time_ns()}_{family}_{method}_{orientation}_{dtype}_{blocked}.jsonl'
    with trace_path.open('x', encoding='utf-8') as stream:
        with kernels(orientation, blocked, protocol['block_rows']):
            out = _train(x, family, parameter, method, cfg, helpers, device=device,
                         min_updates=updates, target_seconds=seconds, dtype=dtype, trace_stream=stream)
    if not out['complete'] or not out['finite']:
        import numpy as np
        with trace_path.with_suffix('.npz').open('xb') as f:
            np.savez_compressed(f, B=out['B'], times=out['times'], transform=out['transform'])
        raise FloatingPointError('Nonfinite or incomplete fit. No retry or automatic fallback.')
    return out
