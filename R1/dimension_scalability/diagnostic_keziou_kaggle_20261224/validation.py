import ast
import subprocess
import sys
from common_diag import BASE, OUT, config, sha, utc, verify_preparation, save_new


def run():
    checked = verify_preparation()
    for path in BASE.glob('*.py'):
        ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
    subprocess.run([sys.executable, '-B', str(BASE / 'test_plan.py')], check=True)
    from backend import np, torch, kz, densities, er, make_case, score, components, bandwidths, context, train, objective_fixed
    from scipy.special import kve
    cfg = config()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    tol = cfg['validation_tolerances']
    checks = []
    anchor = cfg['settings'][0]
    for d in (2, 5, 10):
        rng = np.random.default_rng(2312230900 + d)
        u = rng.uniform(.15, .85, size=(19, d))
        s = np.sum((-np.log(u)) ** 2, axis=1)
        z, nu = np.sqrt(s), d - .5
        expected = -.5 * np.log(np.pi) - .5 * nu * np.log(4 * s) + np.log(kve(nu, z)) - z
        expected += np.sum(np.log(2.) + np.log(-np.log(u)) - np.log(u), axis=1)
        actual = densities.gumbel_logpdf(u, 2.)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=tol['gumbel_bessel_logdensity_atol'])
        checks.append(dict(check='gumbel_density_bessel', D=d, max_error=float(np.max(np.abs(actual - expected)))))
        for family in cfg['families']:
            sc, param = make_case(family, d, 2312230800 + d, n=64)
            replay, replay_param = make_case(family, d, 2312230800 + d, n=64)
            if replay_param != param:
                raise AssertionError('Generator parameter changed')
            for name in ('S_np', 'X_np', 'A_eff_np'):
                np.testing.assert_array_equal(sc[name], replay[name])
            oracle = score(sc, np.linalg.inv(sc['A_eff_np']))
            if oracle['Amari'] > tol['generating_identity_metric_amari']:
                raise AssertionError('True-separator coordinate/score check failed')
            x = torch.as_tensor(sc['X_np'], dtype=torch.float64, device='cuda')
            x = kz._centreduit_t(x)
            b = torch.eye(d, dtype=x.dtype, device=x.device) + .02 * torch.as_tensor(rng.normal(size=(d, d)), device=x.device)
            y = x @ b.T
            for setting in (anchor, cfg['settings'][4], cfg['settings'][6]):
                h, H = bandwidths(y, setting)
                dense, _ = components(y, x, h, H, family, param)
                with context():
                    blocked, _ = components(y, x, h, H, family, param)
                np.testing.assert_allclose(blocked.cpu(), dense.cpu(),
                    atol=tol['blocked_gradient_atol'], rtol=tol['blocked_gradient_rtol'])
                if family == 'fgm':
                    native = kz._gradient_klm_t(y, x, h, H, theta_pair=param, copula_family='fgm')
                    np.testing.assert_allclose(dense.cpu(), native.cpu(), rtol=tol['blocked_gradient_rtol'], atol=tol['fgm_native_gradient_atol'])
                fd_errors = []
                for _ in range(3):
                    direction = torch.as_tensor(rng.normal(size=(d, d)), device=x.device)
                    direction = direction / direction.norm()
                    analytical = float((dense * direction).sum())
                    eps = 1e-6
                    fd = (objective_fixed(b + eps * direction, x, h, H, family, param)
                          - objective_fixed(b - eps * direction, x, h, H, family, param)) / (2 * eps)
                    error = abs(fd - analytical) / max(1., abs(fd), abs(analytical))
                    fd_errors.append(error)
                    if error > tol['frozen_bandwidth_fd_relative']:
                        raise AssertionError(f'Frozen-bandwidth derivative mismatch: {family}, D{d}, {setting}, {error}')
                checks.append(dict(check='gradient', D=d, family=family, setting=setting['name'],
                    block_max_error=float((dense - blocked).abs().max()), directional_fd_errors=fd_errors))
            a, btrace = [], []
            train(sc['X_np'], family, param, anchor, 4, a.append, block=False)
            train(sc['X_np'], family, param, anchor, 4, btrace.append, block=True)
            np.testing.assert_allclose(np.array([r['W'] for r in a]), np.array([r['W'] for r in btrace]),
                atol=tol['short_trajectory_atol'], rtol=tol['short_trajectory_rtol'])
            checks.append(dict(check='short_dense_block_trajectory', D=d, family=family, updates=4))
    verify_preparation()
    save_new(OUT / 'validation.lock.json', dict(utc=utc(), passed=True, files_checked=checked, gpu=torch.cuda.get_device_name(0),
        manifest_sha256=sha(BASE / 'preparation_manifest.json'), checks=checks,
        scope='Functional parity and frozen-bandwidth derivatives, not consistency, optimization convergence or new tuning results.'))
    print('Validation OK. No development or confirmation fit was used for these checks.', flush=True)


if __name__ == '__main__':
    raise SystemExit('Use campaign.py validate: concurrency and integrity guards are mandatory.')
