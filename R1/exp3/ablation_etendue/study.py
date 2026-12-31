from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import traceback
import types
from pathlib import Path

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True
BASE = Path(__file__).resolve().parent
R1 = BASE.parent.parent
SNAP = R1 / "source_snapshot"
OUT = BASE / "outputs"
FITS = OUT / "fits"
LOCK = OUT / "protocol_lock.json"
STOP = BASE / "STOP_AFTER_RUN"
for p in (str(SNAP),):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np

CFG = json.loads((BASE / "protocol.json").read_text(encoding="utf-8"))
GATE_SNR = 37.98238110323
GATE_TOL = 0.05
INIT_LINE = "    B = nn.Parameter(torch.eye(n_src, dtype=torch.float32, device=device_t))\n"
INIT_PATCH = ("    B = nn.Parameter(torch.eye(n_src, dtype=torch.float32, device=device_t) if _R1_B_INIT is None "
              "else torch.as_tensor(np.asarray(_R1_B_INIT), dtype=torch.float32, device=device_t).clone())\n")
TRAIN = dict(num_epochs=800, batch_size=1024, lr=1e-3, hidden_dim=128, torch_seed=42, copula_seed=1234,
             log_every=200, verbose=False)


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprints() -> dict:
    files = [BASE / "study.py", BASE / "protocol.json", SNAP / "methodes" / "copula_dv_method.py",
             SNAP / "methodes" / "_copula_utils.py", SNAP / "methodes" / "fastica_method.py",
             SNAP / "experience_4" / "benchmark_utils.py", SNAP / "experience_4" / "run_exp4_dimensionality.py"]
    return {str(f.relative_to(R1)).replace("\\", "/"): sha(f) for f in files}


_PATCHED = None


def patched_runner():
    global _PATCHED
    if _PATCHED is None:
        import methodes
        path = SNAP / "methodes" / "copula_dv_method.py"
        src = path.read_text(encoding="utf-8")
        if src.count(INIT_LINE) != 1:
            raise RuntimeError("identity-initialization line not found exactly once")
        mod = types.ModuleType("methodes.copula_dv_method_r1init")
        mod.__package__ = "methodes"
        mod.__file__ = str(path)
        mod._R1_B_INIT = None
        exec(compile(src.replace(INIT_LINE, INIT_PATCH), str(path) + " [R1 init patch]", "exec"), mod.__dict__)
        _PATCHED = mod
    return _PATCHED


def fit(x_white, theta, det_reg, b_init=None, device=None, **override):
    mod = patched_runner()
    mod._R1_B_INIT = None if b_init is None else np.asarray(b_init, dtype=np.float64)
    kw = dict(TRAIN)
    kw.update(override)
    try:
        out = mod.run_copula_dv(x_white, None, theta_pair=theta, copula_theta_pair=theta, copula_family="fgm",
                                det_reg=float(det_reg), device=device, **kw)
    finally:
        mod._R1_B_INIT = None
    return np.asarray(out["W"], dtype=np.float64), float(out["elapsed"])


def theta_for(D):
    return 0.9 / (D * (D - 1) / 2)


def dense_normal(seed, D):
    g = np.random.default_rng([int(seed), 61])
    for _ in range(10000):
        a = g.normal(size=(D, D))
        if np.isfinite(np.linalg.cond(a)) and np.linalg.cond(a) < 15.0:
            return a
    raise RuntimeError("no dense normal mixing with cond<15")


def scenario(D, seed, mixing, N=4000):
    from experience_4.run_exp4_dimensionality import make_dependent_scenario_nd
    from experience_4.benchmark_utils import build_dependent_sources, whiten_observations_np
    th = theta_for(D)
    sc = make_dependent_scenario_nd(N, D, int(seed), 15.0, th)
    S = sc["S_np"]
    A = sc["A_true_np"] if mixing == "original" else dense_normal(seed, D)
    raw = S @ A.T
    mu, sd = raw.mean(0), raw.std(0) + 1e-14
    X = (raw - mu) / sd
    if mixing == "original" and not np.allclose(X, sc["X_np"], atol=1e-12):
        raise RuntimeError("original-mixing scenario differs from the Exp. 2 generator")
    A_eff = A / sd[:, None]
    Xw, Aw, Wh, _ = whiten_observations_np(X, A_eff)
    center = X.mean(0)
    out = {"S": S, "A": A, "Xw": Xw, "Aw": Aw, "cond_A": float(np.linalg.cond(A)), "theta": th}
    for name, stream in (("val", 9101), ("test", 9102)):
        Sx = build_dependent_sources(N, D, np.random.default_rng([int(seed), stream]), copula_theta=th)
        Xx = ((Sx @ A.T - mu) / sd - center) @ Wh.T
        out["S_" + name], out["Xw_" + name] = Sx, Xx
    return out


def ranks(y):
    from scipy.stats import rankdata
    return rankdata(y, axis=0) / (len(y) + 1)


def kl10(u, theta=0.9):
    edges = np.linspace(0, 1, 11)
    d = (edges[1:] - edges[1:] ** 2) - (edges[:-1] - edges[:-1] ** 2)
    q = np.full((10, 10), 0.01) + theta * np.outer(d, d)
    prob = np.histogram2d(u[:, 0], u[:, 1], bins=[edges, edges])[0] / len(u)
    m = prob > 0
    return float(np.sum(prob[m] * np.log(prob[m] / q[m])))


def orient(b, x):
    from scipy.stats import kendalltau
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    if b[0, np.argmax(np.abs(b[0]))] < 0:
        b[0] = -b[0]
    y = x @ b.T
    if kendalltau(y[:, 0], y[:, 1])[0] < 0:
        b[1] = -b[1]
    return b


def metrics(B, X, S, A):
    from experience_4.benchmark_utils import evaluate_method
    from scipy.stats import kendalltau
    Y = X @ B.T
    m = evaluate_method("x", Y, B, S, A)
    perm = np.asarray(m["perm"], dtype=int)
    Yp = Y[:, perm] - Y[:, perm].mean(0)
    Sc = S - S.mean(0)
    alpha = np.sum(Yp * Sc, 0) / np.sum(Sc * Sc, 0)
    sv = np.linalg.svd(B, compute_uv=False)
    res = {"SNR": float(m["SNR(dB)"]), "Amari": float(m["Amari"]), "abs_r": float(m["|r|"]),
           "signs_consistent": bool(np.all(np.sign(alpha) == np.sign(alpha[0]))),
           "sigma_min": float(sv[-1]), "cond": float(sv[0] / max(sv[-1], 1e-300)),
           "logabsdet": float(np.linalg.slogdet(B)[1])}
    if B.shape[0] == 2:
        res["tau_outputs"] = float(kendalltau(Yp[:, 0], Yp[:, 1])[0])
    return res


def run_variant(D, mixing, seed, variant, sc, device=None, **override):
    det = {"l0": 0.0, "l1e-3": 1e-3, "l1e-2": 1e-2, "l1e-1": 1e-1}[variant.split("_")[1]]
    rec = {"D": D, "mixing": mixing, "seed": int(seed), "variant": variant, "det_reg": det,
           "cond_A": sc["cond_A"], "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    t0 = time.perf_counter()
    if variant.startswith("identity"):
        B, sec = fit(sc["Xw"], sc["theta"], det, None, device, **override)
        rec["fit_seconds"] = sec
        chosen = B
    else:
        from methodes.fastica_method import run_fastica
        b0 = orient(np.asarray(run_fastica(sc["Xw"], random_state=int(seed), max_iter=2000, tol=1e-4)["W"]), sc["Xw"])
        cands, kls, secs = [], [], []
        for name, bi in (("native", b0), ("flipped", np.diag([-1.0, 1.0]) @ b0)):
            B, sec = fit(sc["Xw"], sc["theta"], det, bi, device, **override)
            cands.append((name, B))
            secs.append(sec)
            kls.append(kl10(ranks(sc["Xw_val"] @ B.T), sc["theta"]))
        idx = int(kls[1] < kls[0])
        chosen = cands[idx][1]
        rec.update(selected_class=cands[idx][0], validation_KL10=kls, fit_seconds=float(sum(secs)))
        rec["candidates"] = {name: {"train": metrics(B, sc["Xw"], sc["S"], sc["Aw"]),
                                    "test": metrics(B, sc["Xw_test"], sc["S_test"], sc["Aw"]), "W": B.tolist()}
                             for name, B in cands}
    rec["total_seconds"] = time.perf_counter() - t0
    rec["train"] = metrics(chosen, sc["Xw"], sc["S"], sc["Aw"])
    rec["test"] = metrics(chosen, sc["Xw_test"], sc["S_test"], sc["Aw"])
    rec["W"] = chosen.tolist()
    rec["status"] = "ok"
    return rec


def result_path(D, mixing, seed, variant):
    return FITS / f"D{D}" / mixing / f"seed{int(seed):02d}" / f"{variant}.json"


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    tmp.replace(path)


def all_units():
    for cell in CFG["cells"]:
        for seed in CFG["data"]["seeds"]:
            for v in cell["variants"]:
                yield cell["D"], cell["mixing"], seed, v


def cmd_smoke(_):
    from methodes.copula_dv_method import run_copula_dv
    sc = scenario(2, 3, "original")
    kw = dict(TRAIN, num_epochs=30, device="cpu")
    ref = run_copula_dv(sc["Xw"], None, theta_pair=0.9, copula_theta_pair=0.9, copula_family="fgm", **kw)["W"]
    mine, _ = fit(sc["Xw"], 0.9, 0.0, None, "cpu", num_epochs=30)
    if not np.array_equal(np.asarray(ref), mine):
        print("FAIL: patched runner differs from the original when no initial B is given")
        return 1
    print("identity equivalence: bit-identical")
    for D, mixing in ((2, "original"), (2, "dense_normal"), (5, "original")):
        sc = scenario(D, 3, mixing)
        for cell in CFG["cells"]:
            if cell["D"] == D and cell["mixing"] == mixing:
                for v in cell["variants"]:
                    r = run_variant(D, mixing, 3, v, sc, "cpu", num_epochs=30)
                    print(f"D{D} {mixing:12s} {v:16s} SNR={r['train']['SNR']:6.2f} sigma_min={r['train']['sigma_min']:.3f}"
                          + (f" class={r['selected_class']}" if "selected_class" in r else ""))
    print("Smoke test OK.")
    return 0


def cmd_validate(args):
    problems = []
    for D, mixing in ((2, "original"), (2, "dense_normal"), (5, "original")):
        for seed in CFG["data"]["seeds"]:
            try:
                scenario(D, seed, mixing)
            except Exception as exc:
                problems.append(f"D{D} {mixing} seed {seed}: {exc!r}")
    patched_runner()
    lock = {"files": fingerprints(), "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "n_units": sum(1 for _ in all_units())}
    if LOCK.exists():
        old = json.loads(LOCK.read_text(encoding="utf-8"))
        if old["files"] != lock["files"]:
            problems.append("code or protocol changed since protocol_lock.json")
    else:
        LOCK.parent.mkdir(parents=True, exist_ok=True)
        LOCK.write_text(json.dumps(lock, indent=1), encoding="utf-8")
    print("units:", lock["n_units"], "(fits: 400)")
    if problems:
        print("VALIDATION FAILED:\n  " + "\n  ".join(problems))
        return 1
    print("Validation OK.")
    return 0


def cmd_run(_):
    import torch
    if not LOCK.exists() or json.loads(LOCK.read_text(encoding="utf-8"))["files"] != fingerprints():
        raise SystemExit("Run validate first, or code/protocol changed after the lock.")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available.")
    torch.set_num_threads(1)
    gate = OUT / "reproduction_gate.json"
    if not gate.exists():
        sc = scenario(2, 0, "original")
        r = run_variant(2, "original", 0, "identity_l0", sc, "cuda")
        ok = abs(r["train"]["SNR"] - GATE_SNR) < GATE_TOL
        write_json(gate, {"expected": GATE_SNR, "obtained": r["train"]["SNR"], "passed": ok})
        print(f"Reproduction gate: {r['train']['SNR']:.4f} dB (expected {GATE_SNR:.4f}) -> {'OK' if ok else 'FAILED'}")
        if not ok:
            return 1
    elif not json.loads(gate.read_text(encoding="utf-8"))["passed"]:
        raise SystemExit("Reproduction gate failed earlier; inspect outputs/reproduction_gate.json.")
    cache = {}
    for D, mixing, seed, v in all_units():
        path = result_path(D, mixing, seed, v)
        if path.exists():
            continue
        key = (D, mixing, seed)
        if key not in cache:
            cache.clear()
            cache[key] = scenario(D, seed, mixing)
        print(f"{time.strftime('%H:%M:%S')} D{D} {mixing:12s} seed{seed:02d} {v:16s} ...", end=" ", flush=True)
        try:
            rec = run_variant(D, mixing, seed, v, cache[key], "cuda")
            print(f"SNR={rec['train']['SNR']:.2f} test={rec['test']['SNR']:.2f} sigma_min={rec['train']['sigma_min']:.3f}"
                  + (f" class={rec['selected_class']}" if "selected_class" in rec else ""), flush=True)
        except Exception as exc:
            rec = {"D": D, "mixing": mixing, "seed": seed, "variant": v, "status": "error", "error": repr(exc),
                   "traceback": traceback.format_exc()}
            print("ERROR", repr(exc), flush=True)
        write_json(path, rec)
        if rec["status"] != "ok":
            return 1
        if STOP.exists():
            print("STOP_AFTER_RUN found: stopping.")
            return 0
    print("Campaign complete.")
    return cmd_analyze(None)


def cmd_status(_):
    tot = ok = err = 0
    for D, mixing, seed, v in all_units():
        tot += 1
        p = result_path(D, mixing, seed, v)
        if p.exists():
            s = json.loads(p.read_text(encoding="utf-8")).get("status")
            ok += s == "ok"
            err += s != "ok"
    print(f"{ok}/{tot} ok, {err} errors")
    return 0


def cmd_analyze(_):
    import pandas as pd
    from scipy import stats
    rows = []
    for D, mixing, seed, v in all_units():
        p = result_path(D, mixing, seed, v)
        if not p.exists():
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        if r.get("status") != "ok":
            continue
        row = {"D": D, "mixing": mixing, "seed": seed, "variant": v, "seconds": r["total_seconds"],
               "selected_class": r.get("selected_class", "")}
        for split in ("train", "test"):
            for k, x in r[split].items():
                row[f"{split}_{k}"] = x
        if "candidates" in r:
            best = max(r["candidates"], key=lambda n: r["candidates"][n]["test"]["SNR"])
            row["selection_correct_aposteriori"] = best == r["selected_class"]
        rows.append(row)
    if not rows:
        print("no results")
        return 0
    df = pd.DataFrame(rows)
    an = OUT / "analysis"
    an.mkdir(parents=True, exist_ok=True)
    df.to_csv(an / "all_results.csv", index=False)

    def wilson(k, n):
        z = 1.959964
        if n == 0:
            return (float("nan"), float("nan"))
        p = k / n
        den = 1 + z * z / n
        c = (p + z * z / (2 * n)) / den
        h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
        return (c - h, c + h)

    summ = []
    for (D, mixing, v), g in df.groupby(["D", "mixing", "variant"]):
        k = int((g.train_SNR >= 30).sum())
        lo, hi = wilson(k, len(g))
        summ.append({"D": D, "mixing": mixing, "variant": v, "n": len(g),
                     "SNR_train_mean": g.train_SNR.mean(), "SNR_train_sd": g.train_SNR.std(),
                     "SNR_train_min": g.train_SNR.min(), "SNR_train_median": g.train_SNR.median(),
                     "SNR_test_mean": g.test_SNR.mean(), "Amari_train_mean": g.train_Amari.mean(),
                     "success30": k, "success30_wilson_low": lo, "success30_wilson_high": hi,
                     "signs_consistent": int(g.train_signs_consistent.sum()),
                     "sigma_min_min": g.train_sigma_min.min(), "cond_max": g.train_cond.max(),
                     "logabsdet_mean": g.train_logabsdet.mean(), "seconds_median": g.seconds.median(),
                     "selection_correct": (int(g.selection_correct_aposteriori.sum())
                                           if "selection_correct_aposteriori" in g and g.selection_correct_aposteriori.notna().any()
                                           else None)})
    summ = pd.DataFrame(summ)
    summ.to_csv(an / "summary.csv", index=False)

    pr = []
    for (D, mixing), g in df.groupby(["D", "mixing"]):
        base = g[g.variant == "identity_l0"].set_index("seed")
        block = []
        for v in sorted(set(g.variant) - {"identity_l0"}):
            o = g[g.variant == v].set_index("seed")
            j = pd.concat([o.train_SNR.rename("v"), base.train_SNR.rename("b")], axis=1).dropna()
            d = (j.v - j.b).to_numpy()
            n = len(d)
            if n < 3:
                continue
            se = d.std(ddof=1) / math.sqrt(n)
            tq = stats.t.ppf(0.975, n - 1)
            block.append({"D": D, "mixing": mixing, "variant": v, "n": n, "mean_diff_vs_identity_l0": d.mean(),
                          "ci95_low": d.mean() - tq * se, "ci95_high": d.mean() + tq * se,
                          "p_t": stats.ttest_rel(j.v, j.b).pvalue if d.std() > 0 else float("nan"),
                          "p_w": stats.wilcoxon(j.v, j.b).pvalue if np.any(d != 0) else float("nan"),
                          "wins": int((d > 0).sum())})
        for key in ("p_t", "p_w"):
            ps = np.array([b[key] for b in block], dtype=float)
            order = np.argsort(ps)
            run = 0.0
            adj = np.full(len(ps), np.nan)
            for rank, i in enumerate(order):
                if np.isfinite(ps[i]):
                    run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
                    adj[i] = run
            for b, a in zip(block, adj):
                b[key + "_holm"] = a
        pr += block
    pd.DataFrame(pr).to_csv(an / "paired_vs_identity_l0.csv", index=False)
    txt = ["SUMMARY", summ.round(4).to_string(index=False), "", "PAIRED vs identity_l0 (train SNR, Holm within cell)",
           pd.DataFrame(pr).round(4).to_string(index=False)]
    (an / "report.txt").write_text("\n".join(txt), encoding="utf-8")
    print("\n".join(txt))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["smoke", "validate", "run", "status", "analyze"])
    a = ap.parse_args()
    return {"smoke": cmd_smoke, "validate": cmd_validate, "run": cmd_run, "status": cmd_status,
            "analyze": cmd_analyze}[a.command](a)


if __name__ == "__main__":
    raise SystemExit(main())
