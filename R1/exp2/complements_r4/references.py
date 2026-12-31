from __future__ import annotations
import time
from dataclasses import dataclass
from common import np, rng
from scipy.optimize import minimize_scalar
from scipy.special import gammaln
from scipy.stats import norm, t, rankdata
from methodes._copula_utils import copula_density_np, sample_copula_np

def ranks(x):
    return rankdata(x, axis=0, method='ordinal').astype(np.int64)

def pseudo(x):
    return ranks(x) / (len(x) + 1.)

def correlation(d, p):
    return (1-p) * np.eye(d) + p * np.ones((d, d))

def logpdf(u, family, p):
    u = np.clip(np.asarray(u, dtype=float), 1e-8, 1-1e-8)
    n, d = u.shape
    if family == 'independence': return np.zeros(n)
    if family in ('fgm', 'amh', 'gumbel'):
        return np.log(np.maximum(copula_density_np(u, family, p), 1e-300))
    if family in ('gaussian', 'student_t4'):
        R = correlation(d, p)
        inv = np.linalg.inv(R)
        logdet = np.linalg.slogdet(R)[1]
        if family == 'gaussian':
            z = norm.ppf(u)
            return -.5*logdet - .5*np.einsum('ni,ij,nj->n', z, inv-np.eye(d), z)
        nu = 4.
        z = t.ppf(u, nu)
        q = np.einsum('ni,ij,nj->n', z, inv, z)
        joint = gammaln((nu+d)/2)-gammaln(nu/2)-d/2*np.log(nu*np.pi)-.5*logdet
        return joint - (nu+d)/2*np.log1p(q/nu) - t.logpdf(z, nu).sum(axis=1)
    if family == 'clayton':
        total = np.sum(u**(-p), axis=1) - d + 1
        return np.log1p(p*np.arange(1, d)).sum()-(1+p)*np.log(u).sum(axis=1)-(d+1/p)*np.log(total)
    raise ValueError(family)

def score(u, family, p, reflect=False):
    u = np.clip(np.asarray(u, dtype=float), 1e-8, 1-1e-8)
    out = np.zeros_like(u)
    for j in range(u.shape[1]):
        plus, minus = u.copy(), u.copy()
        plus[:, j] = np.clip(plus[:, j]+1e-5, 1e-8, 1-1e-8)
        minus[:, j] = np.clip(minus[:, j]-1e-5, 1e-8, 1-1e-8)
        a, b = (1-plus, 1-minus) if reflect else (plus, minus)
        out[:, j] = (logpdf(a, family, p)-logpdf(b, family, p))/(plus[:, j]-minus[:, j])
    return out

@dataclass
class Target:
    family: str
    param: float
    d: int
    beta_ranks: np.ndarray | None = None

    def sample(self, n, generator):
        if self.family == 'beta':
            a = self.beta_ranks[generator.integers(0, len(self.beta_ranks), size=n)]
            return generator.beta(a, len(self.beta_ranks)+1-a)
        if self.family == 'independence': return generator.random((n, self.d))
        if self.family == 'student_t4':
            z = generator.multivariate_normal(np.zeros(self.d), correlation(self.d, self.param), size=n)
            z /= np.sqrt(generator.chisquare(4, size=n)/4)[:, None]
            return t.cdf(z, 4)
        if self.family == 'clayton':
            frailty = generator.gamma(shape=1/self.param, size=n)
            e = generator.exponential(size=(n, self.d))
            return (1+e/frailty[:, None])**(-1/self.param)
        return sample_copula_np(n, n_src=self.d, family=self.family, param=self.param, rng=generator)[0]

    def description(self):
        return {'family': self.family, 'parameter': self.param, 'dimension': self.d,
                'n_beta_rows': None if self.beta_ranks is None else len(self.beta_ranks)}

def bounds(family, d):
    if family == 'fgm': return (-.999/(d*(d-1)/2), .999/(d*(d-1)/2))
    if family in ('gaussian', 'student_t4'): return (-1/(d-1)+.01, .95)
    return {'clayton': (.01, 10.), 'amh': (-.95, .95), 'gumbel': (1., 8.)}[family]

def calibrate(fit, validation, families):
    t0 = time.perf_counter()
    u, v = pseudo(fit), pseudo(validation)
    rows = []
    d = fit.shape[1]
    for family in families:
        started = time.perf_counter()
        if family == 'independence': p, k = 0., 0
        else:
            a, b = bounds(family, d)
            objective = lambda p: -float(logpdf(u, family, p).sum())
            opt = minimize_scalar(objective, bounds=(a, b), method='bounded', options={'xatol': 1e-5})
            if not opt.success or not np.isfinite(opt.fun): raise RuntimeError(f'Calibration failed: {family}: {opt.message}')
            p = float(min((a, float(opt.x), b), key=objective))
            k = 1
        train_ll = float(logpdf(u, family, p).sum())
        val_ll = float(logpdf(v, family, p).mean())
        if not np.isfinite(train_ll+val_ll): raise FloatingPointError('Nonfinite calibration density')
        rows.append({'family': family, 'parameter': p, 'parameters': k, 'fit_loglik': train_ll,
                     'AIC': 2*k-2*train_ll, 'validation_mean_logpdf': val_ll,
                     'seconds': time.perf_counter()-started})
    selected = max(rows, key=lambda r: r['validation_mean_logpdf'])
    aic = min(rows, key=lambda r: r['AIC'])
    return {'candidates': rows, 'selected': selected, 'aic_selected': aic,
            'seconds_parametric': time.perf_counter()-t0}

def cdf_discrepancy(x, target, seed):
    u = pseudo(x)
    generator = rng(seed, 71)
    v = target.sample(len(x), generator)
    points = rng(seed, 72).uniform(.05, .95, size=(128, x.shape[1]))
    a = np.array([np.mean(np.all(u <= p, axis=1)) for p in points])
    b = np.array([np.mean(np.all(v <= p, axis=1)) for p in points])
    return float(np.sqrt(np.mean((a-b)**2)))
