from __future__ import annotations
import importlib.util
import time
from common import ORIGINAL, np, torch, sync, protocol
from references import score, Target
from methodes.fastica_method import run_fastica
from methodes.jade_method import run_jade
from methodes.standard_dv_method import build_negative_sample_independent, build_training_milestones

def private_module(filename):
    spec = importlib.util.spec_from_file_location('methodes._exp2_r4_' + filename, ORIGINAL / 'methodes' / (filename + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def dv_fit(x, target, seed, epochs, device='cuda', hidden=128, batch=1024, independent=False):
    module = private_module('copula_dv_method')
    def negative(y, d, family, param, generator):
        if independent: return build_negative_sample_independent(y, d)
        u = torch.tensor(target.sample(len(y), generator), dtype=torch.float32, device=y.device)
        negative_y = torch.empty_like(y)
        for j in range(d):
            order = torch.argsort(torch.argsort(u[:, j]))
            negative_y[:, j] = torch.sort(y[:, j]).values[order]
        return negative_y
    module.build_negative_sample_copula = negative
    kw = {'milestones': build_training_milestones(epochs)} if independent else {}
    result = module.run_copula_dv(x, S_np=None, device=device, num_epochs=epochs, hidden_dim=hidden,
                                 batch_size=batch, lr=1e-3, torch_seed=seed, copula_seed=seed+100000,
                                 copula_family='gaussian', copula_param=0., return_best=False, **kw)
    assert not result['meta']['has_reference_sources'] and not result['mean_snr_hist']
    result['meta'] = {'target': {'family': 'product_of_marginals'} if independent else target.description(),
                      'epochs': epochs, 'seed': seed, 'source_arrays_received': False,
                      'milestones': result['meta']['milestones']}
    return result

def keziou_module(target):
    module = private_module('keziou_method')
    def reference_score(u, copula_family, copula_param, diff_eps=1e-5):
        values = score(u.detach().cpu().numpy(), target.family, target.param, reflect=True)
        return torch.as_tensor(values, dtype=u.dtype, device=u.device)
    module._reference_log_density_score_t = reference_score
    return module

def keziou_fit(x, target, epochs, device='cuda'):
    module = keziou_module(target)
    y, b, elapsed = module._run_keziou_ica_torch(x, theta_pair=0., copula_family='gaussian', copula_param=0.,
                                               num_epochs=epochs, learning_rate=1., schedule_power=.8,
                                               device=device, torch_dtype=torch.float64)
    std = np.maximum(x.std(axis=0), 1e-8)
    return dict(Y=y, W=b/std[None, :], elapsed=elapsed,
                meta={'target': target.description(), 'epochs': epochs, 'reference_coordinates': 'c_lower(1-u_survival)',
                      'source_arrays_received': False})

def fit_method(method, train, target, seed, p=None, epochs_override=None, device='cuda'):
    p = p or protocol()
    config = p['training']
    sync()
    started = time.perf_counter()
    if method.startswith('DV'):
        independent = method == 'DVICA8000'
        epochs = config['dvica_epochs'] if independent else config['dv_epochs']
        result = dv_fit(train, target, seed, epochs_override or epochs, device,
                        config['hidden_dim'], config['batch_size'], independent)
    elif method == 'Keziou_param120':
        result = keziou_fit(train, target, epochs_override or config['keziou_epochs'], device)
    elif method == 'FastICA':
        result = run_fastica(train, random_state=seed, max_iter=2000, tol=1e-4, whiten='unit-variance')
    elif method == 'JADE': result = run_jade(train)
    else: raise ValueError(method)
    sync()
    result['time_outer_s'] = time.perf_counter()-started
    if not np.isfinite(result['W']).all() or not np.isfinite(result['Y']).all():
        raise FloatingPointError('Nonfinite fitted separator or output')
    return result
