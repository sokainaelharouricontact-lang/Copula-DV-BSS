import math

import numpy as np
from scipy import stats

CLIP = 1e-12
_PSI_CACHE = {}


def kendall_to_param(family, tau):
    if family == "clayton":
        return 2.0 * tau / (1.0 - tau)
    if family == "gumbel":
        return 1.0 / (1.0 - tau)
    if family == "student_t4":
        return float(np.sin(np.pi * tau / 2.0))
    raise ValueError(family)


def clayton_logpdf(u, theta):
    u = np.clip(np.asarray(u, dtype=np.float64), CLIP, 1.0 - CLIP)
    d = u.shape[1]
    s = np.sum(u ** (-theta), axis=1) - d + 1.0
    return (float(np.sum(np.log1p(np.arange(d) * theta))) - (1.0 + theta) * np.sum(np.log(u), axis=1)
            - (d + 1.0 / theta) * np.log(s))


def student_t4_logpdf(u, rho, df=4):
    u = np.clip(np.asarray(u, dtype=np.float64), CLIP, 1.0 - CLIP)
    d = u.shape[1]
    corr = np.full((d, d), float(rho))
    np.fill_diagonal(corr, 1.0)
    z = stats.t.ppf(u, df)
    joint = stats.multivariate_t(loc=np.zeros(d), shape=corr, df=df).logpdf(z)
    return np.atleast_1d(joint) - np.sum(stats.t.logpdf(z, df), axis=1)


def _archimedean_factor(name, d):
    key = (name, d)
    if key not in _PSI_CACHE:
        import sympy as sp
        t, a = sp.symbols("t a", positive=True)
        if name == "gumbel":
            psi = sp.exp(-t ** a)
        elif name == "clayton":
            psi = (1 + t) ** (-1 / a)
        else:
            raise ValueError(name)
        deriv = sp.diff(psi, t, d) * (-1) ** d
        factor = sp.simplify(sp.expand(deriv / psi))
        _PSI_CACHE[key] = (sp.lambdify((t, a), factor, "numpy"), sp.lambdify((t, a), sp.log(psi), "numpy"))
    return _PSI_CACHE[key]


def gumbel_logpdf(u, theta):
    u = np.clip(np.asarray(u, dtype=np.float64), CLIP, 1.0 - CLIP)
    d = u.shape[1]
    f, logpsi = _archimedean_factor("gumbel", d)
    L = -np.log(u)
    s = np.sum(L ** theta, axis=1)
    a = 1.0 / theta
    log_deriv = np.log(np.maximum(f(s, a), 1e-300)) + logpsi(s, a)
    log_phi_prime = math.log(theta) + (theta - 1.0) * np.log(L) - np.log(u)
    return log_deriv + np.sum(log_phi_prime, axis=1)


def clayton_logpdf_archimedean(u, theta):
    u = np.clip(np.asarray(u, dtype=np.float64), CLIP, 1.0 - CLIP)
    d = u.shape[1]
    f, logpsi = _archimedean_factor("clayton", d)
    s = np.sum(u ** (-theta) - 1.0, axis=1)
    log_deriv = np.log(np.maximum(f(s, theta), 1e-300)) + logpsi(s, theta)
    return log_deriv + np.sum(math.log(theta) - (theta + 1.0) * np.log(u), axis=1)


def logpdf(family, u, param):
    if family == "clayton":
        return clayton_logpdf(u, param)
    if family == "gumbel":
        return gumbel_logpdf(u, param)
    if family == "student_t4":
        return student_t4_logpdf(u, param)
    raise ValueError(family)


def _gumbel_cdf(u, theta):
    return np.exp(-np.sum((-np.log(u)) ** theta, axis=-1) ** (1.0 / theta))


def validate_densities():
    import itertools
    rng = np.random.default_rng(20261220)
    out = {}
    pts = {d: np.clip(rng.uniform(0.05, 0.95, size=(400, d)), CLIP, 1 - CLIP) for d in (2, 5)}
    for d in (2, 5):
        for tau in (0.4, 0.55, 0.7):
            th = kendall_to_param("clayton", tau)
            diff = float(np.max(np.abs(clayton_logpdf_archimedean(pts[d], th) - clayton_logpdf(pts[d], th))))
            out[f"clayton_archimedean_vs_closed_D{d}_tau{tau}"] = diff
            if diff > 1e-8:
                raise RuntimeError(f"Archimedean machinery differs from closed-form Clayton (D={d}, tau={tau}): {diff:.3e}")
    from statsmodels.distributions.copula.api import ClaytonCopula, GumbelCopula, StudentTCopula
    for d in (2, 5):
        for tau in (0.4, 0.55, 0.7):
            th = kendall_to_param("clayton", tau)
            ref = ClaytonCopula(theta=th, k_dim=d).logpdf(pts[d])
            diff = float(np.max(np.abs(clayton_logpdf(pts[d], th) - ref)))
            out[f"clayton_vs_statsmodels_D{d}_tau{tau}"] = diff
            rho = kendall_to_param("student_t4", tau)
            corr = np.full((d, d), rho)
            np.fill_diagonal(corr, 1.0)
            ref = StudentTCopula(corr=corr, df=4, k_dim=d).logpdf(pts[d])
            diff2 = float(np.max(np.abs(student_t4_logpdf(pts[d], rho) - ref)))
            out[f"student_t4_vs_statsmodels_D{d}_tau{tau}"] = diff2
            if diff > 1e-6 or diff2 > 1e-6:
                raise RuntimeError(f"Density differs from statsmodels (D={d}, tau={tau}): {diff:.3e}, {diff2:.3e}")
    for tau in (0.4, 0.55, 0.7):
        th = kendall_to_param("gumbel", tau)
        ref = GumbelCopula(theta=th, k_dim=2).logpdf(pts[2])
        diff = float(np.max(np.abs(gumbel_logpdf(pts[2], th) - ref)))
        out[f"gumbel_vs_statsmodels_D2_tau{tau}"] = diff
        if diff > 1e-6:
            raise RuntimeError(f"Gumbel D=2 differs from statsmodels (tau={tau}): {diff:.3e}")
    h = 2e-3
    signs = list(itertools.product((-1.0, 1.0), repeat=5))
    rel = []
    for tau in (0.4, 0.55, 0.7):
        th = kendall_to_param("gumbel", tau)
        for p in np.clip(rng.uniform(0.2, 0.8, size=(6, 5)), CLIP, 1 - CLIP):
            num = sum(np.prod(s) * _gumbel_cdf(p + h * np.array(s), th) for s in signs) / (2 * h) ** 5
            ana = float(np.exp(gumbel_logpdf(p[None, :], th))[0])
            rel.append(abs(num - ana) / ana)
    out["gumbel_D5_finite_difference_max_relative_error"] = float(max(rel))
    if max(rel) > 0.02:
        raise RuntimeError(f"Gumbel D=5 density differs from the CDF mixed derivative: {max(rel):.3e}")
    g = (np.arange(800) + 0.5) / 800
    uu = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
    for fam in ("clayton", "gumbel", "student_t4"):
        for tau in (0.4, 0.7):
            mass = float(np.mean(np.exp(logpdf(fam, uu, kendall_to_param(fam, tau)))))
            out[f"mass_D2_{fam}_tau{tau}"] = mass
            if abs(mass - 1) > 0.02:
                raise RuntimeError(f"{fam} density mass {mass:.4f} at tau={tau}")
    return out
