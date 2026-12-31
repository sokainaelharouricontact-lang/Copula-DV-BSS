from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
R1_DIR = EXP_DIR.parent
PROJECT_ROOT = R1_DIR.parent
CODE_DIR = PROJECT_ROOT / "article5_2" / "article5_2"
EXP1_CODE_DIR = CODE_DIR / "experience_1"
METHODS_DIR = CODE_DIR / "methodes"

PROTOCOL_PATH = EXP_DIR / "protocol.json"
LOCK_PATH = EXP_DIR / "outputs" / "protocol_lock.json"
RUNS_DIR = EXP_DIR / "outputs" / "runs"
STOP_FILE = EXP_DIR / "STOP_AFTER_RUN"

ORIGINAL_RESULTS = EXP1_CODE_DIR / "outputs" / "exp1_independent_runs.csv"
ORIGINAL_DV8000_SUMMARY = EXP1_CODE_DIR / "outputs" / "exp1_standard_dv_8000_summary.csv"


def load_protocol() -> dict:
    with PROTOCOL_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def set_cpu_threads(n_threads: int) -> None:
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(var, str(int(n_threads)))


def _ensure_paths() -> None:
    for p in (str(CODE_DIR), str(EXP1_CODE_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_fingerprints() -> dict[str, str]:
    files = sorted(METHODS_DIR.glob("*.py")) + [EXP1_CODE_DIR / "benchmark_utils.py"]
    files += [EXP_DIR / "exp1_lib.py", EXP_DIR / "run_exp1.py", EXP_DIR / "gbica_port.py", PROTOCOL_PATH]
    out = {}
    for f in files:
        if f.exists():
            out[str(f.relative_to(PROJECT_ROOT)).replace("\\", "/")] = sha256_file(f)
    return out


def make_scenario(n_samples: int, n_src: int, profile_indices: list[int], seed: int, cond_max: float) -> dict:
    _ensure_paths()
    import numpy as np
    from benchmark_utils import (
        generate_source_by_index,
        make_dense_mixing_matrix,
        standardize_with_params,
        whiten_observations_np,
    )

    if len(profile_indices) != n_src:
        raise ValueError("profile size does not match the number of sources")
    rng = np.random.default_rng(int(seed))
    t_axis = np.arange(n_samples, dtype=np.float64)
    S_np = np.column_stack(
        [generate_source_by_index(int(i), n_samples, t_axis, rng) for i in profile_indices]
    ).astype(np.float64)
    A_true = make_dense_mixing_matrix(n_src, rng, cond_max=cond_max)
    X_raw = (S_np @ A_true.T).astype(np.float64)

    cols, sds = [], []
    for j in range(n_src):
        xj, _, sdj = standardize_with_params(X_raw[:, j])
        cols.append(xj)
        sds.append(sdj)
    X_std = np.column_stack(cols).astype(np.float64)
    A_eff = (np.diag([1.0 / s for s in sds]) @ A_true).astype(np.float64)
    X_white, A_white, _, _ = whiten_observations_np(X_std, A_eff)

    return {
        "S": S_np,
        "A_true": A_true,
        "X_std": X_std,
        "A_std": A_eff,
        "X_white": X_white,
        "A_white": A_white,
        "cond_A": float(np.linalg.cond(A_true)),
    }


FASTICA_CONFIG = {"max_iter": 2000, "tol": 1e-4, "whiten": "unit-variance"}
RADICAL_CONFIG = {"K": 40, "reps": 6, "stdev": 0.175}
KEZIOU_CONFIG = {"theta_pair": 0.0, "learning_rate": 1.0, "schedule_power": 0.8}
DV_ICA_CONFIG = {"num_epochs": 8000, "lr": 1e-3, "batch_size": 1024, "hidden_dim": 128,
                 "log_every": 2000, "verbose": False}
COPULA_DV_CONFIG = {"num_epochs": 800, "lr": 1e-3, "batch_size": 1024, "hidden_dim": 128,
                    "theta_pair": 0.0, "copula_theta_pair": 0.0, "log_every": 200, "verbose": False}
ANICA_CONFIG = {"num_epochs": 8000, "batch_size": 2048, "lr": 5e-4, "disc_updates": 5,
                "rec_scaling": 1.0, "ind_scaling": 0.1, "log_every": 1000, "task": "linear",
                "hidden_dim": 64, "return_best": False, "verbose": False}
DDICA_CONFIG = {"num_epochs": 1200, "batch_size": 256, "lr": 2e-3, "weight_decay": 1e-5,
                "sigma": 0.7, "alpha": 1.01, "log_every": 100, "whiten_reg": 1e-4, "verbose": False}
GB_ICA_CONFIG = {"num_epochs": 1000, "batch_size": 1024, "mine_steps_per_E": 7, "lr_encoder": 5e-4,
                 "lr_mine": 5e-4, "hidden_dim": 64, "mine_layers": 7, "max_exp_val": 10.0,
                 "reg_whiten": 1e-4, "log_every": 200, "return_best": False, "verbose": False}

GB_ICA_PORT_STEPS = 7000

METHOD_SLUGS = {
    "FastICA": "fastica",
    "JADE": "jade",
    "RADICAL": "radical",
    "Keziou 2014 (30 it.)": "keziou30",
    "Keziou 2014 (120 it.)": "keziou120",
    "DV-ICA": "dvica",
    "ANICA-linear": "anica",
    "DDICA": "ddica",
    "GB-ICA": "gbica",
    "Copula-DV BSS (theta=0)": "copdv",
}

METHOD_INPUT = {
    "FastICA": "std", "JADE": "std", "RADICAL": "std",
    "Keziou 2014 (30 it.)": "std", "Keziou 2014 (120 it.)": "std",
    "DV-ICA": "white", "ANICA-linear": "white", "DDICA": "white", "GB-ICA": "white",
    "Copula-DV BSS (theta=0)": "white",
}
CPU_ONLY = {"FastICA", "JADE", "RADICAL"}


def _call_method(name: str, X, S, seed: int, device: str, torch_seed_policy: str) -> dict:
    _ensure_paths()
    from methodes.fastica_method import run_fastica
    from methodes.jade_method import run_jade
    from methodes.radical_method import run_radical
    from methodes.keziou_method import run_keziou
    from methodes.standard_dv_method import run_standard_dv
    from methodes.anica_method import run_anica
    from methodes.ddica_method import run_ddica
    from methodes.gb_ica_method import run_gb_ica
    from methodes.copula_dv_method import run_copula_dv

    per_seed = torch_seed_policy == "per_seed"
    if name == "FastICA":
        return run_fastica(X, random_state=seed, **FASTICA_CONFIG)
    if name == "JADE":
        return run_jade(X)
    if name == "RADICAL":
        return run_radical(X, seed=seed, **RADICAL_CONFIG)
    if name == "Keziou 2014 (30 it.)":
        return run_keziou(X, num_epochs=30, device=device, **KEZIOU_CONFIG)
    if name == "Keziou 2014 (120 it.)":
        return run_keziou(X, num_epochs=120, device=device, **KEZIOU_CONFIG)
    if name == "DV-ICA":
        kw = dict(DV_ICA_CONFIG)
        if per_seed:
            kw["torch_seed"] = int(seed)
        return run_standard_dv(X, S, device=device, **kw)
    if name == "ANICA-linear":
        return run_anica(X, S, device=device, torch_seed=int(seed), **ANICA_CONFIG)
    if name == "DDICA":
        return run_ddica(X, S, device=device, torch_seed=int(seed), **DDICA_CONFIG)
    if name == "GB-ICA":
        if X.shape[1] == 2:
            return run_gb_ica(X, S, device=device, torch_seed=int(seed), **GB_ICA_CONFIG)
        if str(EXP_DIR) not in sys.path:
            sys.path.insert(0, str(EXP_DIR))
        from gbica_port import run_gb_ica_multivariate
        return run_gb_ica_multivariate(X, device=device, max_estimator_steps=GB_ICA_PORT_STEPS, seed=int(seed))
    if name == "Copula-DV BSS (theta=0)":
        kw = dict(COPULA_DV_CONFIG)
        if per_seed:
            kw["torch_seed"] = int(seed)
        return run_copula_dv(X, S, device=device, **kw)
    raise KeyError(name)


def _sync(device: str) -> None:
    if device == "cuda":
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()


def warm_up(device: str) -> None:
    import numpy as np
    rng = np.random.default_rng(999)
    X = rng.standard_normal((1024, 2))
    S = rng.standard_normal((1024, 2))
    _ensure_paths()
    from methodes.copula_dv_method import run_copula_dv
    from methodes.standard_dv_method import run_standard_dv
    from methodes.keziou_method import run_keziou
    run_copula_dv(X, S, device=device, num_epochs=20, batch_size=256, hidden_dim=32, theta_pair=0.0,
                  copula_theta_pair=0.0, verbose=False)
    run_standard_dv(X, S, device=device, num_epochs=20, batch_size=256, hidden_dim=32, verbose=False)
    run_keziou(X[:256], num_epochs=2, device=device, **KEZIOU_CONFIG)
    _sync(device)


def extra_metrics(W, A_in, perm) -> dict:
    import numpy as np
    W = np.asarray(W, dtype=np.float64)
    sv = np.linalg.svd(W, compute_uv=False)
    Wn = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-14)
    svn = np.linalg.svd(Wn, compute_uv=False)
    G = W @ np.asarray(A_in, dtype=np.float64)
    perm = np.asarray(perm, dtype=int)
    G = G[perm, :]
    sirs = []
    for i in range(G.shape[0]):
        p = G[i] ** 2
        sirs.append(10.0 * np.log10((p[i] + 1e-30) / (p.sum() - p[i] + 1e-30)))
    return {
        "SIR(dB)": float(np.mean(sirs)),
        "SIR_min(dB)": float(np.min(sirs)),
        "cond(W)": float(sv[0] / max(sv[-1], 1e-300)),
        "sigma_min(W_rownorm)": float(svn[-1]),
        "cond(W_rownorm)": float(svn[0] / max(svn[-1], 1e-300)),
        "cond(G)": float(np.linalg.cond(G)),
    }


def keziou_bandwidths(Y) -> dict:
    _ensure_paths()
    import numpy as np
    from methodes import keziou_method as km
    Y = np.asarray(Y, dtype=np.float64)
    Yc = (Y - Y.mean(axis=0)) / (Y.std(axis=0) + 1e-14)
    h = km._bandwidth_marginal(Yc)
    U = km._marginal_cdf(Yc, h)
    H = km._bandwidth_copula(U)
    return {"h_marginal": [float(v) for v in h], "H_copula": [float(v) for v in H]}


def result_path(block: str, D: int, profile: str, seed: int, method: str) -> Path:
    return RUNS_DIR / block / f"D{D}" / profile / f"seed{seed:02d}" / f"{METHOD_SLUGS[method]}.json"


def environment_info(device: str) -> dict:
    info = {"python": sys.version.split()[0], "platform": platform.platform(),
            "processor": platform.processor(), "requested_device": device,
            "omp_threads": os.environ.get("OMP_NUM_THREADS")}
    try:
        import numpy, torch, scipy, sklearn
        info.update(numpy=numpy.__version__, torch=torch.__version__, scipy=scipy.__version__,
                    sklearn=sklearn.__version__, torch_threads=torch.get_num_threads(),
                    cuda_available=bool(torch.cuda.is_available()))
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["cuda"] = torch.version.cuda
    except Exception as exc:
        info["version_error"] = repr(exc)
    return info


def _jsonable(v):
    import numpy as np
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    return v


def run_one(block: str, D: int, profile: str, seed: int, method: str, scenario: dict,
            block_cfg: dict, protocol: dict) -> dict:
    _ensure_paths()
    import numpy as np
    from benchmark_utils import evaluate_method

    device = "cpu" if method in CPU_ONLY else block_cfg["device"]
    X = scenario["X_std"] if METHOD_INPUT[method] == "std" else scenario["X_white"]
    A_in = scenario["A_std"] if METHOD_INPUT[method] == "std" else scenario["A_white"]
    S = scenario["S"]

    rec = {
        "block": block, "D": int(D), "profile": profile, "seed": int(seed), "method": method,
        "device": device, "input": METHOD_INPUT[method], "torch_seed_policy": block_cfg["torch_seed_policy"],
        "profile_indices": protocol["profiles"][profile]["indices"][str(D)], "cond_A": scenario["cond_A"],
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    try:
        _sync(device)
        t0 = time.perf_counter()
        out = _call_method(method, X, S, seed, device, block_cfg["torch_seed_policy"])
        _sync(device)
        t_outer = time.perf_counter() - t0
        Y, W = np.asarray(out["Y"]), np.asarray(out["W"])
        if not (np.all(np.isfinite(Y)) and np.all(np.isfinite(W))):
            raise FloatingPointError("non-finite output")
        m = evaluate_method(method, Y, W, S, A_in)
        rec.update({k: m[k] for k in ("SNR(dB)", "|r|", "MSE", "Amari")})
        rec["perm"] = list(m["perm"])
        rec.update(extra_metrics(W, A_in, m["perm"]))
        rec["time_outer(s)"] = float(t_outer)
        rec["time_internal(s)"] = float(out.get("elapsed", float("nan")))
        rec["W"] = W.tolist()
        rec["meta"] = _jsonable(out.get("meta", {}))
        if method.startswith("Keziou"):
            rec["bandwidths"] = keziou_bandwidths(Y)
        rec["status"] = "ok"
    except Exception as exc:
        rec["status"] = "error"
        rec["error"] = repr(exc)
        rec["traceback"] = traceback.format_exc()
    rec["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return rec
