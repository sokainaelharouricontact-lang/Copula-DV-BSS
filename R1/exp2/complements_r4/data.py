from __future__ import annotations
from common import np, rng, protocol
from scipy.stats import laplace, kendalltau
from references import Target

def innovation(generator, n, j):
    if j == 0: return generator.laplace(scale=1/np.sqrt(2), size=n)
    if j == 1: return generator.uniform(-np.sqrt(3), np.sqrt(3), size=n)
    if j == 2: return generator.standard_t(5, size=n)*np.sqrt(3/5)
    if j == 3: return generator.exponential(size=n)-1
    if j == 4: return generator.logistic(size=n)*np.sqrt(3)/np.pi
    raise ValueError(j)

def sources(mechanism, d, n, seed, stream, strength=1.):
    if mechanism == 'fgm_control':
        assert d == 2 and strength == 1
        u = Target('fgm', .9, 2).sample(n, rng(seed, stream))
        return np.column_stack((laplace.ppf(u[:, 0], scale=1/np.sqrt(2)), np.sqrt(12)*(u[:, 1]-.5)))
    latent_rng = rng(seed, stream, 0)
    if mechanism == 'factor':
        z = latent_rng.laplace(scale=1/np.sqrt(2), size=n)
        loads = strength*np.array([.6, .9, .7, 1., .8])
        return np.column_stack([loads[j]*z + innovation(rng(seed, stream, j+1), n, j) for j in range(d)])
    if mechanism == 'amplitude':
        z = latent_rng.normal(size=n)
        loads = strength*np.array([.4, .6, .5, .7, .45])
        return np.column_stack([np.exp(loads[j]*z-loads[j]**2)*innovation(rng(seed, stream, j+1), n, j) for j in range(d)])
    raise ValueError(mechanism)

def mixing(d, seed):
    generator = rng(seed, 10)
    for _ in range(10000):
        a = generator.normal(size=(d, d))
        if np.linalg.cond(a) <= 15: return a
    raise RuntimeError('No eligible mixing matrix in 10000 draws')

def dataset(mechanism, d, seed, p=None):
    p = p or protocol()
    s_train = sources(mechanism, d, p['n_train'], seed, 20)
    s_test = sources(mechanism, d, p['n_test'], seed, 21)
    a = mixing(d, seed)
    x_train, x_test = s_train@a.T, s_test@a.T
    mean, std = x_train.mean(axis=0), x_train.std(axis=0)
    std = np.maximum(std, 1e-8)
    z_train, z_test = (x_train-mean)/std, (x_test-mean)/std
    eig, vec = np.linalg.eigh(z_train.T@z_train/len(z_train))
    if eig.min() <= 1e-12: raise FloatingPointError('Singular training covariance')
    q = (vec / np.sqrt(eig))@vec.T
    return dict(S_train=s_train, S_test=s_test, A=a, mean=mean, std=std,
                Z_train=z_train, Z_test=z_test, Q=q,
                X_train=z_train@q.T, X_test=z_test@q.T)

def calibration_data(mechanism, d, seed, regime, p=None):
    p = p or protocol()
    strength = 1.2 if regime == 'shift' else 1.
    fit = sources(mechanism, d, p['n_calibration_fit'], seed, 30, strength)
    if regime == 'small': fit = fit[:p['n_calibration_small']]
    val = sources(mechanism, d, p['n_calibration_validation'], seed, 31, strength)
    return fit, val

def dependence(x):
    return [{'i': i, 'j': j, 'kendall_tau': float(kendalltau(x[:, i], x[:, j]).statistic),
             'absolute_kendall_tau': float(kendalltau(abs(x[:, i]), abs(x[:, j])).statistic)}
            for i in range(x.shape[1]) for j in range(i+1, x.shape[1])]

def cells(p=None):
    p = p or protocol()
    out = []
    for regime in ('nominal', 'small', 'shift'):
        for mechanism in ('fgm_control', 'factor', 'amplitude'):
            if mechanism == 'fgm_control' and regime != 'nominal': continue
            for d in ([2] if mechanism == 'fgm_control' else p['dimensions']):
                for repetition in range(p['seeds']):
                    seed = p['seed_base'] + {'fgm_control': 0, 'factor': 1000, 'amplitude': 2000}[mechanism] + repetition
                    methods = list(p['methods_main'] if regime == 'nominal' else p['methods_robustness'])
                    if mechanism == 'fgm_control': methods += p['methods_fgm_extra']
                    k = repetition % len(methods)
                    methods = methods[k:]+methods[:k]
                    out.append(dict(mechanism=mechanism, d=d, regime=regime, seed=seed, repetition=repetition, methods=methods))
    return out

def cell_id(cell):
    return f"{cell['mechanism']}/D{cell['d']}/seed{cell['seed']}/{cell['regime']}"
