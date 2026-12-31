from contextlib import contextmanager


@contextmanager
def reference_precision(kz, torch):
    original = kz._reference_log_density_score_t

    def score(u, family, parameter, diff_eps=1e-5):
        value = original(u.to(torch.float64), family, parameter, diff_eps)
        if not torch.isfinite(value).all():
            raise FloatingPointError('Non-finite target score in float64')
        result = value.to(u.dtype)
        if not torch.isfinite(result).all():
            raise FloatingPointError('Non-finite target score after conversion')
        return result

    kz._reference_log_density_score_t = score
    try:
        yield
    finally:
        kz._reference_log_density_score_t = original
