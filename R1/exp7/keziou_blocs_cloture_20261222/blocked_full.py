from contextlib import contextmanager
import importlib.util
from pathlib import Path

PARTIAL = Path(__file__).resolve().parents[2] / "exp2/keziou_blocs_precision/blocked.py"


@contextmanager
def fully_blocked(kz, torch, rows=256):
    if rows < 1:
        raise ValueError("rows must be positive")
    spec = importlib.util.spec_from_file_location("exp2_partial_blocking", PARTIAL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original_cdf, original_df = kz._marginal_cdf_t, kz._dFhat_dB_t

    def cdf(y, h):
        n, d = y.shape
        out = torch.empty_like(y)
        for start in range(0, n, rows):
            stop = min(start + rows, n)
            for j in range(d):
                diff = y[:, j].unsqueeze(0) - y[start:stop, j].unsqueeze(1)
                out[start:stop, j] = torch.mean(kz._K_t(diff / h[j]), dim=1)
        return out

    def derivative(y, x, h):
        n, d = y.shape
        out = torch.zeros((n, d, d), dtype=y.dtype, device=y.device)
        for start in range(0, n, rows):
            stop = min(start + rows, n)
            for i in range(d):
                dy = y[:, i].unsqueeze(0) - y[start:stop, i].unsqueeze(1)
                kernels = kz._k_t(dy / h[i])
                for j in range(d):
                    dx = x[:, j].unsqueeze(0) - x[start:stop, j].unsqueeze(1)
                    out[start:stop, i, j] = torch.mean(kernels * dx, dim=1) / h[i]
        return out

    with module.blocked_kernels(kz, torch, rows=rows):
        kz._marginal_cdf_t, kz._dFhat_dB_t = cdf, derivative
        try:
            yield
        finally:
            kz._marginal_cdf_t, kz._dFhat_dB_t = original_cdf, original_df
