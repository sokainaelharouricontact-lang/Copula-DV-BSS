from __future__ import annotations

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
ROOT = BASE.parents[2]
R1 = ROOT / "R1"
OUT = BASE / "outputs"
PROTOCOL = BASE / "protocol.json"
LOCK = OUT / "lock.json"
STOP = BASE / "STOP_AFTER_RUN"
sys.path.insert(0, str(R1 / "source_snapshot"))

import numpy as np

N = 4000
THETA = 0.9
FREQ_TANH = 0.004 + 0.0015 * 2
ARMS = ("rank", "quantile")
METHODS = ("CopulaDV", "Keziou30", "FastICA")
TABLE4_LABEL = {"CopulaDV": "Copula-DV BSS (FGM target)", "Keziou30": "Keziou 2014 (30 it.)", "FastICA": "FastICA"}


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_new(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False,
                  default=lambda v: v.tolist() if isinstance(v, np.ndarray) else (v.item() if hasattr(v, "item") else str(v)))


def protocol():
    return read(PROTOCOL)


def code_files():
    files = [Path(__file__), PROTOCOL, R1 / "source_snapshot/experience_2/benchmark_utils.py"]
    files += sorted((R1 / "source_snapshot/methodes").glob("*.py"))
    files += [R1 / f"outputs/datasets/D2_seed{s}.npz" for s in protocol()["seeds"]]
    return {str(p.relative_to(ROOT)).replace("\\", "/"): sha(p) for p in files}


def check_lock():
    if not LOCK.exists():
        raise RuntimeError("Run 'validate' first (no lock).")
    if read(LOCK)["files"] != code_files():
        raise RuntimeError("Code, protocol or archived data changed since validate. Stop.")


def laplace_ppf(u):
    c = u - 0.5
    return -np.sign(c) * np.log1p(-2.0 * np.abs(c))


def tanh_marginal_ppf(u, phase):
    from scipy.special import ndtr
    t = np.arange(N, dtype=np.float64)
    m = 0.4 * np.sin(2.0 * np.pi * FREQ_TANH * t + phase)
    grid = np.linspace(-6.5, 6.5, 26001)
    cdf = np.empty_like(grid)
    for i in range(0, grid.size, 1000):
        g = grid[i:i + 1000, None]
        cdf[i:i + 1000] = ndtr((g - m[None, :]) / 0.8).mean(axis=1)
    y = np.interp(np.clip(u, cdf[0], cdf[-1]), cdf, grid)
    return np.tanh(y)


def make_pair(seed):
    from experience_2 import benchmark_utils as bu
    rng = np.random.default_rng(seed)
    t = np.arange(N, dtype=np.float64)
    rng.uniform(0.0, 2.0 * np.pi)
    lap = rng.laplace(0.0, 1.0, N)
    phase1 = rng.uniform(0.0, 2.0 * np.pi)
    z = rng.standard_normal(N)
    base = np.column_stack([bu.standardize(lap),
                            bu.standardize(np.tanh(0.8 * z + 0.4 * np.sin(2.0 * np.pi * FREQ_TANH * t + phase1)))])
    U, _ = bu.sample_fgm_copula_np(N, 2, THETA, rng)
    A = bu.make_dense_mixing_matrix(2, rng, cond_max=15.0)
    rank = np.zeros_like(base)
    for j in range(2):
        r = np.argsort(np.argsort(U[:, j], kind="mergesort"), kind="mergesort")
        rank[:, j] = np.sort(base[:, j])[r]
    g2 = np.random.default_rng(seed)
    s_hist = bu.build_dependent_sources(N, 2, g2, copula_theta=THETA)
    a_hist = bu.make_dense_mixing_matrix(2, g2, cond_max=15.0)
    with np.load(R1 / f"outputs/datasets/D2_seed{seed}.npz") as d:
        if not (np.array_equal(rank, s_hist) and np.array_equal(A, a_hist)
                and np.allclose(rank, d["S_np"], rtol=0.0, atol=1e-12)
                and np.allclose(A, d["A_true_np"], rtol=0.0, atol=1e-12)):
            raise RuntimeError(f"Seed {seed}: rank arm is not the archived Table 4 dataset.")
    quant = np.column_stack([bu.standardize(laplace_ppf(U[:, 0])),
                             bu.standardize(tanh_marginal_ppf(U[:, 1], phase1))])
    return {"rank": rank, "quantile": quant}, A, U


def observations(S, A):
    from experience_2 import benchmark_utils as bu
    raw = S @ A.T
    sc = [bu.standardize_with_params(raw[:, j]) for j in range(2)]
    X = np.column_stack([v[0] for v in sc])
    sd = np.array([v[2] for v in sc])
    return X, A / sd[:, None]


def data_diagnostics(S):
    from scipy import stats
    return {"kendall_tau": float(stats.kendalltau(S[:, 0], S[:, 1])[0]),
            "pearson": float(np.corrcoef(S.T)[0, 1])}


def fit(method, X, A_eff, S, seed):
    import torch
    from experience_2 import benchmark_utils as bu
    t0 = time.perf_counter()
    if method == "CopulaDV":
        from methodes import copula_dv_method as dv
        xw, _, q, _ = bu.whiten_observations_np(X, A_eff)
        torch.cuda.synchronize()
        res = dv.run_copula_dv(xw, S_np=None, device="cuda", num_epochs=800, batch_size=1024, hidden_dim=128,
                               lr=0.001, milestones=[300], torch_seed=42, copula_seed=1234,
                               copula_family="fgm", copula_param=THETA, return_best=False)
        torch.cuda.synchronize()
        W = res["W"] @ q
        Y = (X - X.mean(0)) @ W.T
    elif method == "Keziou30":
        from methodes import keziou_method as kz
        torch.cuda.synchronize()
        Y, _, _ = kz._run_keziou_ica_torch(X, THETA, copula_family="fgm", num_epochs=30, learning_rate=1.0,
                                           schedule_power=0.8, device="cuda", torch_dtype="float64")
        torch.cuda.synchronize()
        Xc = X - X.mean(0)
        W = np.linalg.lstsq(Xc, Y - Y.mean(0), rcond=None)[0].T
    elif method == "FastICA":
        from methodes.fastica_method import run_fastica
        res = run_fastica(X, random_state=seed, max_iter=2000, tol=1e-4, whiten="unit-variance")
        Y, W = np.asarray(res["Y"]), np.asarray(res["W"])
    else:
        raise ValueError(method)
    seconds = time.perf_counter() - t0
    sc = bu.evaluate_method(method, np.asarray(Y), np.asarray(W), S, A_eff)
    return {"SNR_dB": sc["SNR(dB)"], "Amari": sc["Amari"], "abs_r": sc["|r|"], "MSE": sc["MSE"],
            "perm": list(sc["perm"]), "seconds": seconds, "W": np.asarray(W)}


def archived_table4():
    vals = {}
    with (R1 / "exp2/outputs/per_seed.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for m, lab in TABLE4_LABEL.items():
                if r["method"] == lab:
                    vals[(m, int(r["seed"]))] = float(r["SNR"])
    for s in protocol()["seeds"]:
        core = R1 / f"remaining/outputs/core/theta_D2_seed{s}_DV_theta0.9_h128_norm1/result.json"
        vals[("CopulaDV", s)] = float(read(core)["final_SNR_dB"])
    return vals


def result_path(arm, method, seed):
    return OUT / "results" / arm / method / f"seed{seed:02d}.json"


def validate():
    p = protocol()
    rows = []
    for seed in p["seeds"]:
        arms, A, U = make_pair(seed)
        d = {a: data_diagnostics(arms[a]) for a in ARMS}
        gap = float(np.max(np.abs(np.sort(arms["rank"], 0) - np.sort(arms["quantile"], 0))))
        rows.append({"seed": seed, "cond_A": float(np.linalg.cond(A)),
                     "tau_rank": d["rank"]["kendall_tau"], "tau_quantile": d["quantile"]["kendall_tau"],
                     "max_sorted_marginal_gap": gap})
        print(f"seed {seed:2d}: rank arm = archived dataset OK | tau rank {d['rank']['kendall_tau']:.4f} "
              f"quantile {d['quantile']['kendall_tau']:.4f} | cond(A) {np.linalg.cond(A):.2f}", flush=True)
    files = code_files()
    if LOCK.exists():
        if read(LOCK)["files"] != files:
            raise RuntimeError("Existing lock differs from current files. Do not edit after validation.")
        print("Lock already present and unchanged.")
    else:
        write_new(LOCK, {"utc": utc(), "files": files, "data_checks": rows})
        print("Protocol frozen:", LOCK)
    print("VALIDATE OK - no training performed.")


def run():
    import torch
    check_lock()
    if sys.version_info[:2] != (3, 10) or not torch.cuda.is_available():
        raise RuntimeError("Python 3.10 with CUDA required.")
    if "RTX 2060" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Expected the RTX 2060 used for Table 4.")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    p, ref = protocol(), archived_table4()
    tol = p["reproduction_gate_dB"]
    for seed in p["seeds"]:
        arms, A, _ = make_pair(seed)
        for arm in ARMS:
            S = arms[arm]
            X, A_eff = observations(S, A)
            for method in METHODS:
                if STOP.exists():
                    print("STOP_AFTER_RUN present: stopping.")
                    return
                rp = result_path(arm, method, seed)
                if rp.exists():
                    if read(rp)["status"] != "ok":
                        raise RuntimeError(f"Existing failure {rp}; no automatic retry.")
                    continue
                rec = {"seed": seed, "arm": arm, "method": method, "started_utc": utc(),
                       "true_sources_used_for_fitting": False}
                try:
                    rec.update(fit(method, X, A_eff, S, seed))
                    rec["status"] = "ok"
                    if arm == "rank":
                        rec["table4_SNR_dB"] = ref[(method, seed)]
                        rec["table4_difference_dB"] = rec["SNR_dB"] - ref[(method, seed)]
                except Exception:
                    rec.update(status="error", traceback=traceback.format_exc())
                rec["finished_utc"] = utc()
                write_new(rp, rec)
                if rec["status"] != "ok":
                    STOP.touch(exist_ok=True)
                    raise RuntimeError(rec["traceback"])
                msg = f"{utc()} seed {seed:2d} {arm:8s} {method:8s} SNR {rec['SNR_dB']:6.2f} dB  {rec['seconds']:6.2f} s"
                if arm == "rank":
                    msg += f"  (Table 4: {ref[(method, seed)]:.2f}, diff {rec['table4_difference_dB']:+.3f})"
                print(msg, flush=True)
                if arm == "rank" and method == "CopulaDV" and abs(rec["table4_difference_dB"]) > tol:
                    STOP.touch(exist_ok=True)
                    raise RuntimeError(f"Reproduction gate failed for Copula-DV seed {seed}: "
                                       f"{rec['table4_difference_dB']:+.4f} dB. Stop; do not tune.")
    print("RUN COMPLETE. Next: analyze")


def status():
    p = protocol()
    for arm in ARMS:
        for m in METHODS:
            n = sum(result_path(arm, m, s).exists() for s in p["seeds"])
            print(f"{arm:8s} {m:8s} {n}/{len(p['seeds'])}")


def analyze():
    from scipy import stats
    p = protocol()
    seeds = p["seeds"]
    R = {}
    for arm in ARMS:
        for m in METHODS:
            for s in seeds:
                rp = result_path(arm, m, s)
                if not rp.exists() or read(rp)["status"] != "ok":
                    raise RuntimeError(f"Missing result {rp}")
                R[(arm, m, s)] = read(rp)
    A = OUT / "analysis"
    A.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    lines = [f"Generation control on the Table 4 configuration - analysis {utc()}", ""]

    def vec(arm, m, key="SNR_dB"):
        return np.array([R[(arm, m, s)][key] for s in seeds])

    def tci(d, level=0.95):
        n = d.size
        se = d.std(ddof=1) / math.sqrt(n)
        q = stats.t.ppf(0.5 + level / 2, n - 1)
        return d.mean() - q * se, d.mean() + q * se

    summary = []
    for m in METHODS:
        for arm in ARMS:
            v, a = vec(arm, m), vec(arm, m, "Amari")
            summary.append({"method": m, "arm": arm, "n": len(seeds), "SNR_mean": v.mean(), "SNR_sd": v.std(ddof=1),
                            "Amari_mean": a.mean(), "Amari_sd": a.std(ddof=1),
                            "seconds_median": float(np.median(vec(arm, m, "seconds")))})
    gate = {m: float(np.max(np.abs([R[("rank", m, s)]["table4_difference_dB"] for s in seeds]))) for m in METHODS}
    margin = p.get("equivalence_margin_dB", 1.0)
    paired, pvals = [], []
    for m in METHODS:
        d = vec("quantile", m) - vec("rank", m)
        lo, hi = tci(d)
        lo90, hi90 = tci(d, 0.90)
        pt = float(stats.ttest_1samp(d, 0.0).pvalue)
        pw = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
        p_low = float(stats.ttest_1samp(d, -margin, alternative="greater").pvalue)
        p_up = float(stats.ttest_1samp(d, margin, alternative="less").pvalue)
        paired.append({"contrast": f"{m}: quantile - rank", "mean": d.mean(), "sd": d.std(ddof=1), "ci95_low": lo,
                       "ci95_high": hi, "ci90_low": lo90, "ci90_high": hi90, "p_t": pt, "p_wilcoxon": pw,
                       "p_TOST": max(p_low, p_up), "equivalent_within_margin": bool(lo90 > -margin and hi90 < margin)})
        pvals.append(pt)
    order = np.argsort(pvals)
    adj, running = [0.0] * len(pvals), 0.0
    for rank_i, idx in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank_i) * pvals[idx]))
        adj[idx] = running
    for row, a in zip(paired, adj):
        row["p_t_holm"] = a
    inter = []
    for base in ("Keziou30", "FastICA"):
        gq = vec("quantile", "CopulaDV") - vec("quantile", base)
        gr = vec("rank", "CopulaDV") - vec("rank", base)
        d = gq - gr
        lo, hi = tci(d)
        inter.append({"contrast": f"(CopulaDV - {base}) quantile minus rank", "gain_rank": gr.mean(),
                      "gain_quantile": gq.mean(), "wins_quantile": int((gq > 0).sum()), "difference": d.mean(),
                      "ci95_low": lo, "ci95_high": hi, "p_t": float(stats.ttest_1samp(d, 0.0).pvalue)})
    for name, rows in (("summary", summary), ("paired_quantile_minus_rank", paired), ("gain_interaction", inter)):
        with (A / f"{name}_{stamp}.csv").open("x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    lines.append("Reproduction of Table 4 (rank arm), max |difference| in dB: " +
                 ", ".join(f"{m} {gate[m]:.4f}" for m in METHODS))
    lines.append("")
    for r in summary:
        lines.append(f"{r['method']:8s} {r['arm']:8s} SNR {r['SNR_mean']:6.2f} +/- {r['SNR_sd']:5.2f} dB | "
                     f"Amari {r['Amari_mean']:.4f} | median {r['seconds_median']:.2f} s")
    lines.append("")
    for r in paired:
        lines.append(f"{r['contrast']:28s} {r['mean']:+.3f} dB  95% CI [{r['ci95_low']:+.3f}, {r['ci95_high']:+.3f}]  "
                     f"p Holm {r['p_t_holm']:.3g}  TOST(+/-{margin} dB) p {r['p_TOST']:.3g}  "
                     f"equivalent: {r['equivalent_within_margin']}")
    lines.append("")
    for r in inter:
        lines.append(f"{r['contrast']}: rank gain {r['gain_rank']:+.2f} dB, quantile gain {r['gain_quantile']:+.2f} dB "
                     f"(wins {r['wins_quantile']}/20), difference {r['difference']:+.3f} "
                     f"[{r['ci95_low']:+.3f}, {r['ci95_high']:+.3f}]")
    tex = ["% Table S5 replacement (generated, do not edit numbers by hand)",
           r"\begin{tabular}{lccccc}", r"\toprule",
           r"Method & Rank & Quantile & $\Delta$ & 95\% CI & $p$ (Holm) \\", r"\midrule"]
    lab = {"CopulaDV": "Copula-DV BSS", "Keziou30": "Keziou 2014 (30 it.)", "FastICA": "FastICA"}
    for m, r in zip(METHODS, paired):
        sr = next(x for x in summary if x["method"] == m and x["arm"] == "rank")
        sq = next(x for x in summary if x["method"] == m and x["arm"] == "quantile")
        tex.append(f"{lab[m]} & \\ms{{{sr['SNR_mean']:.2f}}}{{{sr['SNR_sd']:.2f}}} & "
                   f"\\ms{{{sq['SNR_mean']:.2f}}}{{{sq['SNR_sd']:.2f}}} & {r['mean']:.2f} & "
                   f"[{r['ci95_low']:.2f}, {r['ci95_high']:.2f}] & {r['p_t_holm']:.3f} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (A / f"table_S5_{stamp}.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    (A / f"report_{stamp}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("\nWritten to", A)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    {"validate": validate, "run": run, "status": status, "analyze": analyze}[cmd]()
