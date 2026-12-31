import csv
import hashlib
import json
import math
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
BASE = Path(__file__).resolve().parent
R1 = BASE.parents[1]
OUT = BASE / "outputs"
LOCK = OUT / "lock.json"
STOP = BASE / "STOP_AFTER_RUN"
sys.path.insert(0, str(R1 / "source_snapshot"))

SEEDS = list(range(20))
SIZES = [1000, 2000, 5000, 7000]
THETA = 0.9
KEZIOU_ORIGINAL_ITERS = 30
KEZIOU_MAX_ITERS = 3000


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_new(p, obj):
    import numpy as np
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False,
                  default=lambda v: v.tolist() if isinstance(v, np.ndarray) else (v.item() if hasattr(v, "item") else str(v)))


def code_files():
    files = [Path(__file__), BASE / "protocol.json", R1 / "source_snapshot/experience_2/benchmark_utils.py",
             R1 / "source_snapshot/methodes/copula_dv_method.py", R1 / "source_snapshot/methodes/keziou_method.py"]
    return {str(p.relative_to(R1)).replace("\\", "/"): sha(p) for p in files}


def make_case(seed, n):
    import numpy as np
    from experience_2 import benchmark_utils as bu
    g = np.random.default_rng(seed)
    s = bu.build_dependent_sources(n, 2, g, copula_theta=THETA)
    a = bu.make_dense_mixing_matrix(2, g, cond_max=15.0)
    raw = s @ a.T
    sc = [bu.standardize_with_params(raw[:, j]) for j in range(2)]
    x = np.column_stack([v[0] for v in sc])
    sd = np.array([v[2] for v in sc])
    return s, x, a, a / sd[:, None]


def fit_dv(x, a_eff):
    import torch
    from experience_2 import benchmark_utils as bu
    from methodes import copula_dv_method as dv
    xw, _, q, _ = bu.whiten_observations_np(x, a_eff)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    r = dv.run_copula_dv(xw, S_np=None, device="cuda", num_epochs=800, batch_size=1024, hidden_dim=128, lr=0.001,
                         milestones=[300], torch_seed=42, copula_seed=1234, copula_family="fgm",
                         copula_param=THETA, return_best=False)
    torch.cuda.synchronize()
    return r["W"] @ q, time.perf_counter() - t0


def keziou_trajectory(x, budget_seconds):
    import numpy as np
    import torch
    from methodes import keziou_method as kz
    dev = torch.device("cuda")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        X = torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=torch.float64, device=dev)
        xs = kz._centreduit_t(X)
        sig = torch.clamp(torch.std(X, dim=0, unbiased=False), min=1e-8)
        B = torch.eye(2, dtype=torch.float64, device=dev)
        y = xs @ B.T
        torch.cuda.synchronize()
        states, elapsed = [np.eye(2)], [time.perf_counter() - t0]
        for epoch in range(KEZIOU_MAX_ITERS):
            mu = 1.0 / ((epoch + 1) ** 0.8)
            h = kz._bandwidth_marginal_t(y)
            u = kz._marginal_cdf_t(y, h)
            H = kz._bandwidth_copula_t(u)
            grad = kz._gradient_klm_t(y, xs, h, H, theta_pair=THETA, copula_family="fgm", copula_param=None)
            B = B - mu * grad
            y = xs @ B.T
            torch.cuda.synchronize()
            states.append((B / sig[None, :]).cpu().numpy())
            elapsed.append(time.perf_counter() - t0)
            if not np.isfinite(states[-1]).all():
                raise FloatingPointError("Non-finite Keziou iterate")
            if epoch + 1 >= KEZIOU_ORIGINAL_ITERS and elapsed[-1] > budget_seconds:
                break
    return np.asarray(states), np.asarray(elapsed)


def check_keziou_loop():
    import numpy as np
    from methodes import keziou_method as kz
    _, x, _, _ = make_case(0, 1000)
    yo, bo, _ = kz._run_keziou_ica_torch(x, THETA, copula_family="fgm", num_epochs=30, learning_rate=1.0,
                                         schedule_power=0.8, device="cuda", torch_dtype="float64")
    states, _ = keziou_trajectory(x, budget_seconds=0.0)
    xc = x - x.mean(0)
    y_new = (xc / np.std(x, axis=0)) @ (states[30] * np.std(x, axis=0)[None, :]).T
    diff = float(np.max(np.abs(y_new - yo)))
    if diff > 1e-8:
        raise RuntimeError(f"Instrumented Keziou loop differs from the original: {diff:.3e}")
    return diff


def scores(y, w, s, a_eff):
    from experience_2 import benchmark_utils as bu
    m = bu.evaluate_method("", y, w, s, a_eff)
    return {"SNR_dB": m["SNR(dB)"], "Amari": m["Amari"], "abs_r": m["|r|"]}


def result_path(seed, n):
    return OUT / "results" / f"N{n}" / f"seed{seed:02d}.json"


def validate():
    import numpy as np
    rows = []
    for n in SIZES:
        for seed in SEEDS:
            s, x, a, _ = make_case(seed, n)
            rows.append(dict(N=n, seed=seed, cond_A=float(np.linalg.cond(a))))
    for seed in SEEDS:
        s, x, a, _ = make_case(seed, 4000)
        with np.load(R1 / f"outputs/datasets/D2_seed{seed}.npz") as d:
            if not (np.allclose(s, d["S_np"], atol=1e-12, rtol=0) and np.allclose(x, d["X_np"], atol=1e-12, rtol=0)):
                raise RuntimeError(f"Generator does not reproduce Table 4 at seed {seed}.")
    files = code_files()
    if LOCK.exists():
        if read(LOCK)["files"] != files:
            raise RuntimeError("Lock differs from current files; do not edit after validation.")
        print("Lock already present and unchanged.")
    else:
        write_new(LOCK, dict(utc=utc(), files=files, cases=rows))
        print("Protocol frozen:", LOCK)
    print("Generator reproduces Table 4 at N = 4000 for all 20 seeds.")
    print("VALIDATE OK - no training performed.")


def run():
    import numpy as np
    import torch
    if not LOCK.exists() or read(LOCK)["files"] != code_files():
        raise RuntimeError("Run 'validate' first, and do not edit files after it.")
    if "RTX 2060" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Expected the RTX 2060.")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    gate = OUT / "keziou_loop_check.json"
    if not gate.exists():
        write_new(gate, dict(utc=utc(), max_output_difference=check_keziou_loop()))
        print("Keziou loop identical to the original function.", flush=True)
    for seed in SEEDS:
        for n in SIZES:
            rp = result_path(seed, n)
            if rp.exists():
                continue
            if STOP.exists():
                print("STOP_AFTER_RUN present: stopping.")
                return
            try:
                s, x, a, a_eff = make_case(seed, n)
                xc = x - x.mean(0)
                w_dv, t_dv = fit_dv(x, a_eff)
                dv = dict(scores(xc @ w_dv.T, w_dv, s, a_eff), seconds=t_dv)
                states, elapsed = keziou_trajectory(x, budget_seconds=t_dv)
                within = [i for i, t in enumerate(elapsed) if t <= t_dv]
                k_match = max(within)
                w30, wm = states[KEZIOU_ORIGINAL_ITERS], states[k_match]
                kz30 = dict(scores(xc @ w30.T, w30, s, a_eff), seconds=float(elapsed[KEZIOU_ORIGINAL_ITERS]),
                            iterations=KEZIOU_ORIGINAL_ITERS)
                kzm = dict(scores(xc @ wm.T, wm, s, a_eff), seconds=float(elapsed[k_match]), iterations=int(k_match))
                np.savez_compressed(_mk(OUT / "results" / f"N{n}") / f"seed{seed:02d}_keziou_states.npz",
                                    states=states, elapsed=elapsed, W_dv=w_dv)
                write_new(rp, dict(utc=utc(), seed=seed, N=n, status="ok", CopulaDV=dv, Keziou30=kz30,
                                   Keziou_matched_time=kzm, keziou_total_iterations=int(len(states) - 1)))
                print(f"{utc()} seed {seed:2d} N {n:5d} | DV {dv['SNR_dB']:6.2f} dB {t_dv:6.2f} s | "
                      f"Keziou30 {kz30['SNR_dB']:6.2f} dB {kz30['seconds']:6.2f} s | "
                      f"Keziou@{t_dv:.1f}s {kzm['SNR_dB']:6.2f} dB ({k_match} it.)", flush=True)
            except Exception:
                STOP.touch(exist_ok=True)
                write_new(OUT / "errors" / f"N{n}_seed{seed:02d}.json", dict(utc=utc(), traceback=traceback.format_exc()))
                raise
    print("RUN COMPLETE. Next: analyze")


def _mk(p):
    p.mkdir(parents=True, exist_ok=True)
    return p


def analyze():
    import numpy as np
    from scipy import stats
    R = {(n, s): read(result_path(s, n)) for n in SIZES for s in SEEDS}
    A = _mk(OUT / "analysis")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")

    def v(n, method, key="SNR_dB"):
        return np.array([R[(n, s)][method][key] for s in SEEDS], dtype=float)

    def paired(d):
        se = d.std(ddof=1) / math.sqrt(len(d))
        q = stats.t.ppf(0.975, len(d) - 1)
        return d.mean(), d.mean() - q * se, d.mean() + q * se, float(stats.ttest_1samp(d, 0).pvalue)

    def holm(rows):
        order = np.argsort([r["p_t"] for r in rows])
        run = 0.0
        for i, idx in enumerate(order):
            run = max(run, min(1.0, (len(rows) - i) * rows[idx]["p_t"]))
            rows[idx]["p_holm"] = run

    summary = []
    for n in SIZES:
        for m in ("CopulaDV", "Keziou30", "Keziou_matched_time"):
            snr = v(n, m)
            summary.append(dict(N=n, method=m, SNR_mean=snr.mean(), SNR_sd=snr.std(ddof=1), SNR_min=snr.min(),
                                below_30dB=int((snr < 30).sum()), Amari_mean=v(n, m, "Amari").mean(),
                                seconds_median=float(np.median(v(n, m, "seconds"))),
                                iterations_median=float(np.median(v(n, m, "iterations"))) if m != "CopulaDV" else 800.0))
    comps = []
    for n in SIZES:
        for m in ("Keziou30", "Keziou_matched_time"):
            d = v(n, "CopulaDV") - v(n, m)
            mean, lo, hi, p = paired(d)
            comps.append(dict(N=n, contrast=f"CopulaDV - {m}", mean=mean, ci95_low=lo, ci95_high=hi, p_t=p,
                              wins=int((d > 0).sum())))
    holm(comps)
    trend = []
    for m in ("CopulaDV", "Keziou30"):
        for n0, n1 in zip(SIZES[:-1], SIZES[1:]):
            d = v(n1, m) - v(n0, m)
            mean, lo, hi, p = paired(d)
            trend.append(dict(method=m, contrast=f"N{n1} - N{n0}", mean=mean, ci95_low=lo, ci95_high=hi, p_t=p,
                              wins=int((d > 0).sum())))
    holm(trend)
    for name, rows in (("summary", summary), ("method_contrasts", comps), ("sample_size_trend", trend)):
        with (A / f"{name}_{stamp}.csv").open("x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    lines = [f"Exp. 5, 20 seeds, D = 2 - {utc()}", ""]
    for r in summary:
        lines.append(f"N {r['N']:5d} {r['method']:20s} SNR {r['SNR_mean']:6.2f} +/- {r['SNR_sd']:5.2f} (min {r['SNR_min']:6.2f}, "
                     f"<30 dB: {r['below_30dB']:2d}) | Amari {r['Amari_mean']:.4f} | {r['seconds_median']:7.2f} s | "
                     f"{r['iterations_median']:.0f} it.")
    lines.append("")
    for r in comps:
        lines.append(f"N {r['N']:5d} {r['contrast']:32s} {r['mean']:+6.2f} [{r['ci95_low']:+.2f}, {r['ci95_high']:+.2f}] "
                     f"p Holm {r['p_holm']:.3g} wins {r['wins']}/20")
    lines.append("")
    for r in trend:
        lines.append(f"{r['method']:10s} {r['contrast']:14s} {r['mean']:+6.2f} [{r['ci95_low']:+.2f}, {r['ci95_high']:+.2f}] "
                     f"p Holm {r['p_holm']:.3g}")
    (A / f"report_{stamp}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    {"validate": validate, "run": run, "analyze": analyze}[sys.argv[1] if len(sys.argv) > 1 else "validate"]()
