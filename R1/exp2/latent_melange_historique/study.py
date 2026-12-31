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
BASE = Path(__file__).resolve().parent
EXP2 = BASE.parent
R1 = EXP2.parent
OUT = BASE / "outputs"
LOCK = OUT / "lock.json"
STOP = BASE / "STOP_AFTER_RUN"
ARCHIVE = EXP2 / "equite_reference_selection/outputs/factorial/confirmation/data"
SEEDS = list(range(1830000000, 1830000020))
LABELS = ("DV_beta", "DV_parametric", "Keziou_beta", "Keziou_parametric", "FastICA")


def _imports():
    sys.path.insert(0, str(EXP2 / "equite_reference_selection"))
    import infra
    from infra import previous, ref, ld, lm
    lc = previous.lc
    from beta_adapter import fit as keziou_fit
    sys.path.insert(0, str(R1 / "source_snapshot"))
    from experience_2 import benchmark_utils as bu
    return previous, ref, ld, lm, lc, keziou_fit, bu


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
    files = [Path(__file__), BASE / "protocol.json",
             EXP2 / "equite_reference_selection/beta_adapter.py", EXP2 / "equite_reference_selection/infra.py",
             EXP2 / "signes_latent_familles/shared.py", R1 / "source_snapshot/experience_2/benchmark_utils.py"]
    files += sorted((EXP2 / "complements_r4").glob("*.py"))
    for s in SEEDS:
        files += [ARCHIVE / str(s) / "calibration.json", ARCHIVE / str(s) / "calibration.npz",
                  ARCHIVE / str(s) / "heldout_test.npz"]
    return {str(p.relative_to(R1)).replace("\\", "/"): sha(p) for p in files}


def prepare(seed, modules):
    import numpy as np
    previous, ref, ld, lm, lc, _, bu = modules
    a = bu.make_dense_mixing_matrix(2, lc.rng(seed, 10), cond_max=15.0)
    s = ld.sources("factor", 2, 4000, seed, 20)
    raw = s @ a.T
    center = raw.mean(0)
    std = np.maximum(raw.std(0), 1e-8)
    z = (raw - center) / std
    eig, vec = np.linalg.eigh(z.T @ z / len(z))
    assert eig.min() > 1e-12
    q = (vec / np.sqrt(eig)) @ vec.T
    x = z @ q.T
    test = ld.sources("factor", 2, 4000, seed, 21)
    archived = np.load(ARCHIVE / str(seed) / "heldout_test.npz")["S_test"]
    if not np.allclose(test, archived, rtol=0.0, atol=1e-12):
        raise RuntimeError(f"Seed {seed}: test sources differ from the archived confirmation.")
    return dict(A=a, X_train=x, center=center, P=q / std[None, :], S_test=test)


def references(seed, modules):
    import numpy as np
    _, ref, *_ = modules
    folder = ARCHIVE / str(seed)
    r = read(folder / "calibration.json")
    if r["calibration_sha256"] != sha(folder / "calibration.npz"):
        raise RuntimeError(f"Seed {seed}: archived calibration changed.")
    ranks = np.load(folder / "calibration.npz")["ranks"]
    return {"beta": ref.Target("beta", 0.0, 2, ranks),
            "parametric": ref.Target(r["selected"]["family"], r["selected"]["parameter"], 2)}, r


def result_path(label, seed):
    return OUT / "results" / label / f"{seed}.json"


def validate():
    import numpy as np
    modules = _imports()
    rows = []
    for seed in SEEDS:
        d = prepare(seed, modules)
        _, r = references(seed, modules)
        rows.append(dict(seed=seed, cond_A=float(np.linalg.cond(d["A"])),
                         parametric_family=r["selected"]["family"], parametric_parameter=r["selected"]["parameter"]))
        print(f"seed {seed}: cond(A) {np.linalg.cond(d['A']):.2f} | test sources match archive | "
              f"parametric {r['selected']['family']} {r['selected']['parameter']:.4f}", flush=True)
    files = code_files()
    if LOCK.exists():
        if read(LOCK)["files"] != files:
            raise RuntimeError("Lock differs from current files; do not edit after validation.")
        print("Lock already present and unchanged.")
    else:
        write_new(LOCK, dict(utc=utc(), files=files, checks=rows))
        print("Protocol frozen:", LOCK)
    print("VALIDATE OK - no training performed.")


def run():
    import numpy as np
    import torch
    if not LOCK.exists() or read(LOCK)["files"] != code_files():
        raise RuntimeError("Run 'validate' first, and do not edit files after it.")
    if "RTX 2060" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Expected the RTX 2060.")
    modules = _imports()
    previous, ref, ld, lm, lc, keziou_fit, bu = modules
    from evaluate import evaluate
    for seed in SEEDS:
        if all(result_path(l, seed).exists() for l in LABELS):
            continue
        if STOP.exists():
            print("STOP_AFTER_RUN present: stopping.")
            return
        d = prepare(seed, modules)
        refs, _ = references(seed, modules)
        raw_test = d["S_test"] @ d["A"].T
        b0 = np.eye(2)
        states, seconds = {}, {}
        try:
            for kind in ("beta", "parametric"):
                r = previous.fit_dv(d["X_train"], b0, refs[kind], seed)
                states["DV_" + kind], seconds["DV_" + kind] = r["B"], r["seconds"]
            budget = max(seconds["DV_beta"], seconds["DV_parametric"])
            for kind in ("beta", "parametric"):
                r = keziou_fit(d["X_train"], b0, refs[kind], epochs=1000, budget_seconds=budget)
                if not r["elapsed"][-1] > budget:
                    raise RuntimeError("Keziou iteration cap reached before the time budget.")
                states["Keziou_" + kind], seconds["Keziou_" + kind] = r["B"], float(r["selected_seconds"])
            t0 = time.perf_counter()
            f = lm.run_fastica(d["X_train"], random_state=seed, max_iter=2000, tol=1e-4)
            states["FastICA"], seconds["FastICA"] = np.asarray(f["W"]), time.perf_counter() - t0
        except Exception:
            STOP.touch(exist_ok=True)
            write_new(OUT / "errors" / f"{seed}.json", dict(utc=utc(), traceback=traceback.format_exc()))
            raise
        for label in LABELS:
            w = states[label] @ d["P"]
            m = evaluate(d["S_test"], (raw_test - d["center"]) @ w.T, w, d["A"])
            write_new(result_path(label, seed), dict(utc=utc(), seed=seed, label=label, status="ok",
                      start="identity" if label != "FastICA" else "native", mixing="historical_table4",
                      seconds=seconds[label], B=states[label], true_sources_used_for_fitting=False, **m))
        print(utc(), "seed", seed, " ".join(f"{l} {read(result_path(l, seed))['SNR_dB']:.2f}" for l in LABELS), flush=True)
    print("RUN COMPLETE. Next: analyze")


def analyze():
    import numpy as np
    from scipy import stats
    R = {(l, s): read(result_path(l, s)) for l in LABELS for s in SEEDS}
    A = OUT / "analysis"
    A.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")

    def v(label, key="SNR_dB"):
        return np.array([R[(label, s)][key] for s in SEEDS])

    summary = [dict(label=l, n=len(SEEDS), SNR_mean=v(l).mean(), SNR_sd=v(l).std(ddof=1),
                    Amari_mean=v(l, "Amari").mean(), Amari_sd=v(l, "Amari").std(ddof=1),
                    successes_SNR30=int((v(l) >= 30).sum()), seconds_median=float(np.median(v(l, "seconds"))))
               for l in LABELS]
    pairs = [("DV_beta", "DV_parametric"), ("DV_beta", "Keziou_beta"), ("DV_parametric", "Keziou_parametric"),
             ("DV_beta", "FastICA"), ("DV_parametric", "FastICA")]
    contrasts = []
    for a, b in pairs:
        dlt = v(a) - v(b)
        se = dlt.std(ddof=1) / math.sqrt(len(dlt))
        q = stats.t.ppf(0.975, len(dlt) - 1)
        contrasts.append(dict(contrast=f"{a} - {b}", mean=dlt.mean(), ci95_low=dlt.mean() - q * se,
                              ci95_high=dlt.mean() + q * se, p_t=float(stats.ttest_1samp(dlt, 0).pvalue),
                              wins=int((dlt > 0).sum()), losses=int((dlt < 0).sum())))
    order = np.argsort([c["p_t"] for c in contrasts])
    running = 0.0
    for i, idx in enumerate(order):
        running = max(running, min(1.0, (len(contrasts) - i) * contrasts[idx]["p_t"]))
        contrasts[idx]["p_holm"] = running
    for name, rows in (("summary", summary), ("contrasts", contrasts)):
        with (A / f"{name}_{stamp}.csv").open("x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    lines = [f"Shared-factor study, Table 4 mixing, identity start - {utc()}", ""]
    for r in summary:
        lines.append(f"{r['label']:18s} SNR {r['SNR_mean']:6.2f} +/- {r['SNR_sd']:5.2f} dB | Amari {r['Amari_mean']:.3f} "
                     f"| SNR>=30: {r['successes_SNR30']}/20 | median {r['seconds_median']:.2f} s")
    lines.append("")
    for c in contrasts:
        lines.append(f"{c['contrast']:36s} {c['mean']:+6.2f} dB [{c['ci95_low']:+.2f}, {c['ci95_high']:+.2f}] "
                     f"p Holm {c['p_holm']:.3g}  W/L {c['wins']}/{c['losses']}")
    (A / f"report_{stamp}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    {"validate": validate, "run": run, "analyze": analyze}[sys.argv[1] if len(sys.argv) > 1 else "validate"]()
