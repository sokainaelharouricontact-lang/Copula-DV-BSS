from contextlib import contextmanager


@contextmanager
def increasing_cdf(kz):
    cdf, derivative = kz._marginal_cdf_t, kz._dFhat_dB_t
    kz._marginal_cdf_t = lambda y, h: 1 - cdf(y, h)
    kz._dFhat_dB_t = lambda y, x, h: -derivative(y, x, h)
    try:
        yield
    finally:
        kz._marginal_cdf_t, kz._dFhat_dB_t = cdf, derivative
