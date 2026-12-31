from contextlib import contextmanager


@contextmanager
def blocked_kernels(kz, torch, rows=256):
    original_density, original_gradient = kz._copula_density_t, kz._grad_copula_t

    def density(u, H):
        n = len(u)
        out = torch.empty(n, dtype=u.dtype, device=u.device)
        for start in range(0, n, rows):
            stop = min(start + rows, n)
            diff = u.unsqueeze(0) - u[start:stop].unsqueeze(1)
            kernels = kz._k_t(diff / H.reshape(1, 1, -1))
            out[start:stop] = torch.sum(torch.prod(kernels, dim=2), dim=1) / (float(n) * torch.prod(H))
        return out

    def gradient(u, H, dF):
        n, d = u.shape
        out = torch.zeros((n, d, d), dtype=u.dtype, device=u.device)
        normalising = float(n) * torch.prod(H)
        for start in range(0, n, rows):
            stop = min(start + rows, n)
            diff = u.unsqueeze(0) - u[start:stop].unsqueeze(1)
            kernels = kz._k_t(diff / H.reshape(1, 1, -1))
            products = torch.prod(kernels, dim=2)
            for i in range(d):
                ki = kernels[:, :, i]
                selected = ki > 1e-300
                safe_denominator = torch.where(selected, ki, torch.ones_like(ki))
                except_i = torch.where(selected, products / safe_denominator, torch.zeros_like(products))
                kp = kz._k_prime_t(diff[:, :, i] / H[i]) / H[i]
                factor = except_i * kp
                for j in range(d):
                    df_diff = dF[:, i, j].unsqueeze(0) - dF[start:stop, i, j].unsqueeze(1)
                    out[start:stop, i, j] = torch.sum(factor * df_diff, dim=1) / normalising
        return out

    kz._copula_density_t, kz._grad_copula_t = density, gradient
    try:
        yield
    finally:
        kz._copula_density_t, kz._grad_copula_t = original_density, original_gradient
