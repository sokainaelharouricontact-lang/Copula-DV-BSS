from __future__ import annotations
import numpy as np
from benchmark_utils import build_dependent_sources, make_dense_mixing_matrix, standardize_with_params
DEFAULT_N_SAMPLES=4000
DEFAULT_SOURCE_PROFILES=('laplace_tanh','student_bpsk','uniform_saw','logistic_bimodal')
DEFAULT_N_SRC=2
DEFAULT_COND_MAX=15.0
DEFAULT_COPULA_FAMILIES=('gaussian','amh','gumbel')
DEFAULT_COPULA_KENDALL_TAU=.30

def make_multi_copula_scenario_d2(
    n_samples: int = DEFAULT_N_SAMPLES,
    source_profile: str = DEFAULT_SOURCE_PROFILES[0],
    seed: int = 0,
    cond_max: float = DEFAULT_COND_MAX,
    copula_family: str = DEFAULT_COPULA_FAMILIES[0],
    copula_param: float | None = None,
    copula_kendall_tau: float = DEFAULT_COPULA_KENDALL_TAU,
) -> dict[str, object]:
    if int(DEFAULT_N_SRC) != 2:
        raise RuntimeError("Experiment 6 is designed for D=2.")

    rng = np.random.default_rng(seed)
    s_np, copula_meta = build_dependent_sources(
        n_samples=int(n_samples),
        source_profile=source_profile,
        rng=rng,
        copula_family=copula_family,
        copula_param=copula_param,
        copula_kendall_tau=float(copula_kendall_tau),
    )
    a_true_np = make_dense_mixing_matrix(DEFAULT_N_SRC, rng, cond_max=cond_max)
    x_raw = (s_np @ a_true_np.T).astype(np.float64)

    x_cols = []
    sds = []
    mus = []
    for j in range(DEFAULT_N_SRC):
        xj, muj, sdj = standardize_with_params(x_raw[:, j])
        x_cols.append(xj)
        mus.append(muj)
        sds.append(sdj)

    x_np = np.column_stack(x_cols).astype(np.float64)
    d_mat = np.diag([1.0 / sd for sd in sds]).astype(np.float64)
    a_eff_np = (d_mat @ a_true_np).astype(np.float64)

    return {
        "S_np": s_np,
        "X_np": x_np,
        "A_true_np": a_true_np,
        "A_eff_np": a_eff_np,
        "mus": np.array(mus, dtype=np.float64),
        "sds": np.array(sds, dtype=np.float64),
        "copula_meta": copula_meta,
    }
