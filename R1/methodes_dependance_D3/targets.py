from __future__ import annotations
import math
from dataclasses import dataclass
import numpy as np

EPS = 1e-14


def theta_from_tau(family: str, tau: float) -> float:
    if not 0. < tau < 1.:
        raise ValueError('tau must be in (0,1)')
    if family == 'clayton':
        return 2. * tau / (1. - tau)
    if family == 'gumbel':
        return 1. / (1. - tau)
    raise ValueError(family)


def positive_stable(alpha: float, size: int, rng: np.random.Generator) -> np.ndarray:
    if abs(alpha - 1.) < 1e-12:
        return np.ones(int(size))
    u = rng.uniform(0., math.pi, size=int(size))
    w = rng.exponential(scale=1., size=int(size))
    t1 = np.sin(alpha * u) / np.power(np.sin(u), 1. / alpha)
    t2 = np.power(np.sin((1. - alpha) * u) / w, (1. - alpha) / alpha)
    return np.clip(t1 * t2, EPS, np.inf)


def sample_exchangeable(family, theta, n, d, rng):
    if family == 'clayton':
        frailty = rng.gamma(shape=1. / theta, size=n)
        e = rng.exponential(size=(n, d))
        return np.clip((1. + e / frailty[:, None]) ** (-1. / theta), EPS, 1 - EPS)
    if family == 'gumbel':
        alpha = 1. / theta
        frailty = positive_stable(alpha, n, rng)
        e = rng.exponential(scale=1., size=(n, d))
        return np.clip(np.exp(-np.power(e / frailty[:, None], alpha)), EPS, 1 - EPS)
    raise ValueError(family)


def h_clayton(v, u, theta):
    return u ** (-theta - 1.) * (u ** -theta + v ** -theta - 1.) ** (-1. / theta - 1.)


def hinv_clayton(w, u, theta):
    return ((w ** (-theta / (1. + theta)) - 1.) * u ** (-theta) + 1.) ** (-1. / theta)


def h_gumbel(v, u, theta):
    x, y = -np.log(u), -np.log(v)
    a = x ** theta + y ** theta
    return np.exp(-a ** (1. / theta)) * a ** (1. / theta - 1.) * x ** (theta - 1.) / u


def hinv_gumbel(w, u, theta, iterations=100):
    lo = np.full_like(w, 1e-15)
    hi = np.full_like(w, 1. - 1e-15)
    for _ in range(iterations):
        mid = .5 * (lo + hi)
        below = h_gumbel(mid, u, theta) < w
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return .5 * (lo + hi)


def sample_chain(family, theta, n, d, rng):
    w = rng.uniform(size=(n, d))
    u = np.empty((n, d))
    u[:, 0] = w[:, 0]
    hinv = hinv_clayton if family == 'clayton' else hinv_gumbel
    for k in range(1, d):
        u[:, k] = hinv(np.clip(w[:, k], 1e-12, 1 - 1e-12), np.clip(u[:, k - 1], 1e-12, 1 - 1e-12), theta)
    return np.clip(u, EPS, 1 - EPS)


def logpdf_clayton(u, theta):
    d = u.shape[1]
    total = np.sum(u ** (-theta), axis=1) - d + 1.
    return (np.log1p(theta * np.arange(1, d)).sum() - (1. + theta) * np.log(u).sum(axis=1)
            - (d + 1. / theta) * np.log(total))


def logpdf_gumbel(u, theta):
    d = u.shape[1]
    alpha = 1. / theta
    coefs = [1.]
    for order in range(d):
        nxt = [0.] * (len(coefs) + 1)
        for k, c in enumerate(coefs):
            nxt[k] += (order - alpha * k) * c
            nxt[k + 1] += alpha * c
        coefs = nxt
    logs = -np.log(u)
    log_s = np.logaddexp.reduce(theta * np.log(logs), axis=1)
    log_z = alpha * log_s
    z = np.exp(log_z)
    terms = np.stack([math.log(c) + k * log_z for k, c in enumerate(coefs) if c > 0])
    poly = np.logaddexp.reduce(terms, axis=0)
    return -z - d * log_s + poly + (math.log(theta) + (theta - 1.) * np.log(logs) - np.log(u)).sum(axis=1)


def logpdf_exchangeable(family, theta, u):
    return logpdf_clayton(u, theta) if family == 'clayton' else logpdf_gumbel(u, theta)


def logpdf_chain(family, theta, u):
    out = np.zeros(len(u))
    for k in range(1, u.shape[1]):
        out += logpdf_exchangeable(family, theta, u[:, [k - 1, k]])
    return out


@dataclass
class Target:
    structure: str
    family: str
    tau: float
    d: int = 3

    @property
    def theta(self):
        return theta_from_tau(self.family, self.tau)

    def sample(self, n, rng):
        if self.structure == 'A':
            return sample_exchangeable(self.family, self.theta, n, self.d, rng)
        if self.structure == 'B':
            return sample_chain(self.family, self.theta, n, self.d, rng)
        raise ValueError(self.structure)

    def logpdf(self, u):
        u = np.clip(np.asarray(u, dtype=float), 1e-8, 1 - 1e-8)
        if self.structure == 'A':
            return logpdf_exchangeable(self.family, self.theta, u)
        return logpdf_chain(self.family, self.theta, u)

    def score_survival(self, u):
        u = np.clip(np.asarray(u, dtype=float), 1e-8, 1 - 1e-8)
        out = np.zeros_like(u)
        for j in range(u.shape[1]):
            plus, minus = u.copy(), u.copy()
            plus[:, j] = np.clip(plus[:, j] + 1e-5, 1e-8, 1 - 1e-8)
            minus[:, j] = np.clip(minus[:, j] - 1e-5, 1e-8, 1 - 1e-8)
            out[:, j] = (self.logpdf(1 - plus) - self.logpdf(1 - minus)) / (plus[:, j] - minus[:, j])
        return out

    def symmetries(self):
        if self.structure == 'A':
            return 'all permutations; no sign change (Clayton/Gumbel are not radially symmetric)'
        return 'identity and reversal (S1,S2,S3)->(S3,S2,S1); no sign change'

    def pair_cell_probabilities(self, bins=30, n=2_000_000, seed=0):
        u = self.sample(n, np.random.default_rng([seed, 991]))
        edges = np.linspace(0., 1., bins + 1)
        out = {}
        for i in range(self.d):
            for j in range(i + 1, self.d):
                out[(i, j)] = np.histogram2d(u[:, i], u[:, j], bins=[edges, edges])[0] / n
        return out

    def description(self):
        return dict(structure=self.structure, family=self.family, tau=self.tau,
                    theta=self.theta, d=self.d, symmetries=self.symmetries())


def pseudo(y):
    from scipy.stats import rankdata
    return rankdata(y, axis=0, method='ordinal') / (len(y) + 1.)


def pairwise_kl(y_validation, q_pairs, bins=30):
    u = pseudo(y_validation)
    edges = np.linspace(0., 1., bins + 1)
    total = 0.
    for (i, j), q in q_pairs.items():
        p = np.histogram2d(u[:, i], u[:, j], bins=[edges, edges])[0] / len(u)
        m = p > 0
        total += float((p[m] * np.log(p[m] / np.maximum(q[m], 1e-15))).sum())
    return total
