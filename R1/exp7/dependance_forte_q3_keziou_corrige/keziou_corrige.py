import csv
import hashlib
import json
import math
import os
import subprocess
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
EXP7 = BASE.parent
R1 = EXP7.parent
Q3 = EXP7 / "dependance_forte_q3"
AUDIT = EXP7 / "audit_keziou_20261221"
sys.path.insert(0, str(Q3))
import study

OUT = BASE / "outputs"
LOCK = OUT / "lock.json"
STOP = BASE / "STOP_AFTER_RUN"

SETTING = dict(name="forward_003", cdf="forward", lr=0.03, power=0.0, h=1.0, H=1.0)
MIN_ITERS = 60
MAX_ITERS = 100000
FIXED = (30, 60)
DIMS, FAMILIES, TAUS, SEEDS = study.DIMS, study.FAMILIES, study.TAUS, study.SEEDS
GATE_CASES = [("clayton", 2, 221200711), ("gumbel", 5, 221200711), ("student_t4", 5, 221200711)]
GATE_TOL = 1e-7
REFLECT_TOL = 1e-8
utc, read, sha, write_new, _mk = study.utc, study.read, study.sha, study.write_new, study._mk


def code_files():
    files = [Path(__file__), BASE / "protocol.json", Q3 / "study.py", Q3 / "densites_copules.py",
             AUDIT / "audit.py", AUDIT / "outputs/selection_frozen.json",
             R1 / "source_snapshot/methodes/keziou_method.py",
             R1 / "remaining/src/copulas_remaining.py", R1 / "remaining/src/environment_remaining.py"]
    return {str(p.relative_to(R1)).replace("\\", "/"): sha(p) for p in files}


def e3_path(fam, tau, d, seed):
    return OUT / "e3_keziou_corrige" / f"D{d}" / fam / f"{study.case_name(fam, tau, d, seed)}.json"


def gradient_forward(y, x, h, H, fam, param):
    from methodes import keziou_method as kz
    u = 1.0 - kz._marginal_cdf_t(y, h)
    df = -kz._dFhat_dB_t(y, x, h)
    density = kz._copula_density_t(u, H).clamp_min(kz.EPS)
    dc = kz._grad_copula_t(u, H, df)
    entropy = (dc / density[:, None, None]).mean(0)
    ref = (study.reference_score(u, fam, param)[:, :, None] * df).mean(0)
    return entropy - ref


def bandwidths(y):
    from methodes import keziou_method as kz
    h = kz._bandwidth_marginal_t(y) * SETTING["h"]
    u = kz._marginal_cdf_t(y, h)
    return h, kz._bandwidth_copula_t(u) * SETTING["H"]


def objective_forward(b, x, fam, param):
    import numpy as np
    import densites_copules as dc
    from methodes import keziou_method as kz
    y = x @ b.T
    h, H = bandwidths(y)
    u = 1.0 - kz._marginal_cdf_t(y, h)
    a = np.clip(u.detach().cpu().numpy(), 1e-8, 1 - 1e-8)
    ref = np.maximum(np.nan_to_num(dc.logpdf(fam, a, param), nan=study.LOG_EPS, neginf=study.LOG_EPS), study.LOG_EPS)
    return float(kz._copula_density_t(u, H).clamp_min(kz.EPS).log().mean()) - float(ref.mean())


def trajectory(x, fam, param, budget_seconds, min_iters=MIN_ITERS):
    import numpy as np
    import torch
    study.env()
    from methodes import keziou_method as kz
    dev = torch.device("cuda")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        X = torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=torch.float64, device=dev)
        xs = kz._centreduit_t(X)
        sig = torch.clamp(torch.std(X, dim=0, unbiased=False), min=1e-8)
        B = torch.eye(X.shape[1], dtype=torch.float64, device=dev)
        y = xs @ B.T
        torch.cuda.synchronize()
        states, elapsed = [(B / sig[None, :]).cpu().numpy()], [time.perf_counter() - t0]
        for k in range(MAX_ITERS):
            h, H = bandwidths(y)
            grad = gradient_forward(y, xs, h, H, fam, float(param))
            B = B - (SETTING["lr"] / (k + 1) ** SETTING["power"]) * grad
            y = xs @ B.T
            torch.cuda.synchronize()
            states.append((B / sig[None, :]).cpu().numpy())
            elapsed.append(time.perf_counter() - t0)
            if not np.isfinite(states[-1]).all():
                raise FloatingPointError("Non-finite Keziou iterate")
            if k + 1 >= min_iters and elapsed[-1] > budget_seconds:
                break
    return np.asarray(states), np.asarray(elapsed), sig.cpu().numpy()


def validate():
    sel = read(AUDIT / "outputs/selection_frozen.json")["setting"]
    if sel != SETTING:
        raise RuntimeError(f"Frozen audit setting differs: {sel}")
    miss1 = [1 for d in DIMS for f in FAMILIES for t in TAUS for s in SEEDS if not study.e1_path(f, t, d, s).exists()]
    miss2 = [1 for d in DIMS for f in FAMILIES for t in TAUS for s in SEEDS if not study.e2_path(f, t, d, s).exists()]
    if miss1 or miss2:
        raise RuntimeError(f"E1 missing {len(miss1)}, E2 missing {len(miss2)}.")
    for fam, d, seed in GATE_CASES:
        p = AUDIT / "outputs/confirmation" / f"D{d}_{fam}_seed{seed}_forward_003.npz"
        if not p.exists():
            raise RuntimeError(f"Audit gate file missing: {p}")
    if set(SEEDS) & {221200701, 221200711, 221200712, 221200713}:
        raise RuntimeError("Campaign seeds overlap audit seeds.")
    files = code_files()
    if LOCK.exists():
        if read(LOCK)["files"] != files:
            raise RuntimeError("Lock differs from current files; do not edit after validation.")
        print("Lock already present and unchanged.")
    else:
        write_new(LOCK, dict(utc=utc(), files=files, setting=SETTING))
        print("Protocol frozen:", LOCK)
    print("VALIDATE OK: 360 E1 and 360 E2 results found, audit setting forward_003 frozen, "
          "3 gate files found, no seed overlap. No training performed.")


def estimate():
    total, n = 0.0, 0
    for d in DIMS:
        for f in FAMILIES:
            for t in TAUS:
                for s in SEEDS:
                    e2 = read(study.e2_path(f, t, d, s))
                    spu = e2["budget_1600_seconds"] / max(e2["total_updates"], 1)
                    total += max(e2["budget_1600_seconds"], MIN_ITERS * spu) + 3.0
                    n += 1
    print(f"{n} cases; estimated duration {total / 3600:.1f} h (from E2 per-update times; "
          "the corrected step does not change the cost of an update).")


def check_lock():
    if not LOCK.exists() or read(LOCK)["files"] != code_files():
        raise RuntimeError("Run 'validate' first, and do not edit files after it.")
    if STOP.exists():
        raise RuntimeError("STOP_AFTER_RUN present: remove it explicitly before resuming.")


def spawn(args):
    r = subprocess.run([sys.executable, "-B", "-u", str(Path(__file__))] + [str(a) for a in args])
    if r.returncode != 0 or STOP.exists():
        raise RuntimeError(f"Worker {args} stopped. See outputs/errors.")


def checks():
    import numpy as np
    import torch
    study.env()
    from methodes import keziou_method as kz
    if "RTX 2060" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Expected the RTX 2060.")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    out = {}
    for fam, d, seed in GATE_CASES:
        sc, p = study.make_case(fam, 0.55, d, seed)
        states, _, _ = trajectory(sc["X_np"], fam, p, budget_seconds=0.0, min_iters=60)
        ref = np.load(AUDIT / "outputs/confirmation" / f"D{d}_{fam}_seed{seed}_forward_003.npz")["states"]
        diff = float(np.max(np.abs(states - ref))) if states.shape == ref.shape else float("inf")
        out[f"gate_audit_reproduction_D{d}_{fam}"] = diff
        if diff > GATE_TOL:
            raise RuntimeError(f"Audit run not reproduced (D{d} {fam}): {diff:.3e}")
    rng = np.random.default_rng(0)
    for fam, d in (("gumbel", 2), ("clayton", 5), ("student_t4", 5)):
        sc, p = study.make_case(fam, 0.55, d, 0)
        X = torch.as_tensor(sc["X_np"], dtype=torch.float64, device="cuda")
        xs = kz._centreduit_t(X)
        for name, Bn in (("identity", np.eye(d)), ("perturbed", np.eye(d) + 0.15 * rng.standard_normal((d, d)))):
            B = torch.as_tensor(Bn, dtype=torch.float64, device="cuda")
            with torch.no_grad():
                y = xs @ B.T
                h = kz._bandwidth_marginal_t(y)
                H = kz._bandwidth_copula_t(kz._marginal_cdf_t(y, h))
                g_hist = study.gradient_ext(y, xs, h, H, fam, float(p))
                y2 = xs @ (-B).T
                h2, H2 = bandwidths(y2)
                g_fwd = gradient_forward(y2, xs, h2, H2, fam, float(p))
            rel = float(torch.max(torch.abs(g_fwd + g_hist)) / torch.max(torch.abs(g_hist)))
            out[f"gate_reflection_D{d}_{fam}_{name}"] = rel
            if rel > REFLECT_TOL:
                raise RuntimeError(f"Reflection identity failed (D{d} {fam} {name}): {rel:.3e}")
    for d in (2, 5):
        for fam in FAMILIES:
            sc, p = study.make_case(fam, 0.55, d, 0)
            _, el, _ = trajectory(sc["X_np"], fam, p, budget_seconds=0.0, min_iters=30)
            out[f"seconds_per_update_D{d}_{fam}"] = float(np.median(np.diff(el[1:])))
    write_new(OUT / "e3_checks.json", dict(utc=utc(), setting=SETTING, **out))
    print("E3 checks passed:", json.dumps(out, indent=1), flush=True)


def worker(d, fam):
    import numpy as np
    import torch
    er = study.env()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    for tau in TAUS:
        for seed in SEEDS:
            rp = e3_path(fam, tau, d, seed)
            if rp.exists():
                continue
            if STOP.exists():
                print("STOP_AFTER_RUN present: stopping.", flush=True)
                return
            try:
                torch.cuda.empty_cache()
                dvr = read(study.e1_path(fam, tau, d, seed))
                b800, b1600 = dvr["Copula_DV"]["800"]["seconds"], dvr["Copula_DV"]["1600"]["seconds"]
                sc, p = study.make_case(fam, tau, d, seed)
                states, elapsed, sig = trajectory(sc["X_np"], fam, p, budget_seconds=b1600)
                every = [study.score(er, sc, w) for w in states]
                snr = [e["SNR_dB"] for e in every]

                def at(k):
                    return dict(every[k], seconds=float(elapsed[k]), iterations=int(k))

                k800 = max(i for i, t in enumerate(elapsed) if t <= b800)
                k1600 = max(i for i, t in enumerate(elapsed) if t <= b1600)
                kbest = int(np.argmax(snr))
                with torch.no_grad():
                    X = torch.as_tensor(sc["X_np"], dtype=torch.float64, device="cuda")
                    xs = kz_centre(X)
                    s = sig[None, :]
                    w_true = np.linalg.inv(sc["A_eff_np"])
                    diag = {}
                    for label, wr in (("true_separator", w_true), ("negative_true_separator", -w_true),
                                      ("initial", states[0]), ("matched_1600", states[k1600])):
                        b = torch.as_tensor(wr * s, dtype=torch.float64, device="cuda")
                        diag[label] = objective_forward(b, xs, fam, float(p))
                rec = dict(utc=utc(), family=fam, tau=tau, D=d, seed=seed, param=p, setting=SETTING,
                           budget_800_seconds=b800, budget_1600_seconds=b1600,
                           Keziou30=at(30), Keziou60=at(60),
                           Keziou_matched_800=at(k800), Keziou_matched_1600=at(k1600),
                           Keziou_best_iterate_oracle=at(kbest),
                           criterion_diagnostic_only=diag,
                           criterion_final_below_true=bool(diag["matched_1600"] < diag["true_separator"]),
                           snr_every_update=snr, total_updates=int(len(states) - 1))
                np.savez_compressed(_mk(rp.parent) / f"{study.case_name(fam, tau, d, seed)}_states.npz",
                                    states=states, elapsed=elapsed)
                write_new(rp, rec)
                e2 = read(study.e2_path(fam, tau, d, seed))
                print(f"{utc()} E3 D{d} {fam:10s} tau {tau:.2f} seed {seed:2d} | Kz60 {snr[60]:5.1f} | "
                      f"@800 {snr[k800]:5.1f} ({k800} it.) | @1600 {snr[k1600]:5.1f} ({k1600} it., {b1600:.1f} s) | "
                      f"old Kz {e2['Keziou_matched_1600']['SNR_dB']:5.1f} | DV1600 {dvr['Copula_DV']['1600']['SNR_dB']:5.1f}",
                      flush=True)
            except Exception:
                STOP.touch(exist_ok=True)
                pe = OUT / "errors" / f"e3_{study.case_name(fam, tau, d, seed)}.json"
                if not pe.exists():
                    write_new(pe, dict(utc=utc(), traceback=traceback.format_exc()))
                raise


def kz_centre(X):
    from methodes import keziou_method as kz
    return kz._centreduit_t(X)


def run():
    check_lock()
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        if not (OUT / "e3_checks.json").exists():
            print("--- E3 checks (fresh process)", flush=True)
            spawn(["checks"])
        for d in DIMS:
            for fam in FAMILIES:
                if all(e3_path(fam, t, d, s).exists() for t in TAUS for s in SEEDS):
                    continue
                print(f"--- E3 D = {d}, {fam} (fresh process)", flush=True)
                spawn(["worker", d, fam])
        print("E3 COMPLETE. Next: analyze")
    finally:
        if os.name == "nt":
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


def analyze():
    import numpy as np
    from scipy import stats
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    A = _mk(OUT / "analysis")
    cells = [(d, f, t) for d in DIMS for f in FAMILIES for t in TAUS]
    done = [c for c in cells if all(e3_path(c[1], c[2], c[0], s).exists() for s in SEEDS)]
    complete = len(done) == len(cells)

    def get(d, f, t):
        e1 = [read(study.e1_path(f, t, d, s)) for s in SEEDS]
        e2 = [read(study.e2_path(f, t, d, s)) for s in SEEDS]
        e3 = [read(e3_path(f, t, d, s)) for s in SEEDS]
        return e1, e2, e3

    def paired(x, y, label, cell, lower_better=False):
        dlt = np.asarray(x, float) - np.asarray(y, float)
        n = len(dlt)
        m, sd = float(dlt.mean()), float(dlt.std(ddof=1))
        half = float(stats.t.ppf(0.975, n - 1) * sd / math.sqrt(n)) if sd > 0 else 0.0
        p = float(stats.ttest_rel(x, y).pvalue) if sd > 0 else 1.0
        wins = int((dlt < 0).sum() if lower_better else (dlt > 0).sum())
        return dict(D=cell[0], family=cell[1], tau=cell[2], contrast=label, mean=m, ci95_low=m - half,
                    ci95_high=m + half, p=p, wins=wins, n=n)

    def holm(rows):
        order = sorted(range(len(rows)), key=lambda i: rows[i]["p"])
        m, run_max = len(rows), 0.0
        for rank, i in enumerate(order):
            run_max = max(run_max, min(1.0, (m - rank) * rows[i]["p"]))
            rows[i]["p_holm"] = run_max
        return rows

    summary, groups = [], {k: [] for k in ("dv1600_vs_kzc1600_SNR", "dv1600_vs_kzc1600_Amari", "dv800_vs_kzc800_SNR",
                                           "kzc1600_vs_kzhist1600_SNR", "kzc1600_vs_kzhist1600_Amari")}
    extra = []
    for c in done:
        d, f, t = c
        e1, e2, e3 = get(d, f, t)
        dv16 = [r["Copula_DV"]["1600"] for r in e1]
        dv8 = [r["Copula_DV"]["800"] for r in e1]
        cols = {"Copula-DV 1600": dv16, "Keziou historical @1600 time": [r["Keziou_matched_1600"] for r in e2]}
        for key, lab in (("Keziou30", "Keziou corrected 30"), ("Keziou60", "Keziou corrected 60"),
                         ("Keziou_matched_800", "Keziou corrected @800 time"),
                         ("Keziou_matched_1600", "Keziou corrected @1600 time"),
                         ("Keziou_best_iterate_oracle", "Keziou corrected best iterate (oracle bound)")):
            cols[lab] = [r[key] for r in e3]
        for lab, rows in cols.items():
            snr = np.array([r["SNR_dB"] for r in rows])
            am = np.array([r["Amari"] for r in rows])
            summary.append(dict(D=d, family=f, tau=t, method=lab, SNR_mean=float(snr.mean()),
                                SNR_sd=float(snr.std(ddof=1)), SNR_min=float(snr.min()),
                                n_below_10dB=int((snr < 10).sum()), Amari_mean=float(am.mean()),
                                Amari_sd=float(am.std(ddof=1)),
                                iterations_median=float(np.median([r.get("iterations", np.nan) for r in rows]))
                                if "iterations" in rows[0] else None))
        kc16 = [r["Keziou_matched_1600"] for r in e3]
        kc8 = [r["Keziou_matched_800"] for r in e3]
        kh16 = [r["Keziou_matched_1600"] for r in e2]
        groups["dv1600_vs_kzc1600_SNR"].append(paired([r["SNR_dB"] for r in dv16], [r["SNR_dB"] for r in kc16],
                                                      "CopulaDV(1600) - KeziouCorrected(@1600 time), SNR", c))
        groups["dv1600_vs_kzc1600_Amari"].append(paired([r["Amari"] for r in dv16], [r["Amari"] for r in kc16],
                                                        "CopulaDV(1600) - KeziouCorrected(@1600 time), Amari", c, True))
        groups["dv800_vs_kzc800_SNR"].append(paired([r["SNR_dB"] for r in dv8], [r["SNR_dB"] for r in kc8],
                                                    "CopulaDV(800) - KeziouCorrected(@800 time), SNR", c))
        groups["kzc1600_vs_kzhist1600_SNR"].append(paired([r["SNR_dB"] for r in kc16], [r["SNR_dB"] for r in kh16],
                                                          "KeziouCorrected - KeziouHistorical (@1600 time), SNR", c))
        groups["kzc1600_vs_kzhist1600_Amari"].append(paired([r["Amari"] for r in kc16], [r["Amari"] for r in kh16],
                                                            "KeziouCorrected - KeziouHistorical (@1600 time), Amari", c, True))
        extra.append(dict(D=d, family=f, tau=t,
                          criterion_final_below_true=int(sum(r["criterion_final_below_true"] for r in e3)),
                          gain_1600_vs_60_mean=float(np.mean([r["Keziou_matched_1600"]["SNR_dB"] - r["Keziou60"]["SNR_dB"]
                                                              for r in e3])),
                          iterations_1600_median=float(np.median([r["Keziou_matched_1600"]["iterations"] for r in e3]))))
    for rows in groups.values():
        if rows:
            holm(rows)
    tag = stamp if complete else stamp + "_INCOMPLETE"
    for name, rows in [("summary", summary), ("diagnostics", extra)] + list(groups.items()):
        if rows:
            with (A / f"{name}_{tag}.csv").open("w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    L = [f"Exp. 7 part 2 - E3 Keziou corrected (forward CDF, step 0.03) - {utc()}",
         f"Cells complete: {len(done)}/{len(cells)}" + ("" if complete else "  (INCOMPLETE: provisional)"), ""]
    for r in summary:
        L.append(f"D{r['D']} {r['family']:10s} tau {r['tau']:.2f} {r['method']:46s} SNR {r['SNR_mean']:6.2f} +/- "
                 f"{r['SNR_sd']:5.2f} (min {r['SNR_min']:6.2f}, <10 dB: {r['n_below_10dB']}) | Amari {r['Amari_mean']:.4f}")
    for name, rows in groups.items():
        L += ["", f"{name} (Holm over {len(rows)}):"]
        for r in rows:
            L.append(f"D{r['D']} {r['family']:10s} tau {r['tau']:.2f} {r['mean']:+8.3f} [{r['ci95_low']:+.3f}, "
                     f"{r['ci95_high']:+.3f}] p Holm {r['p_holm']:.3g} wins {r['wins']}/20")
    L += ["", "Diagnostics (criterion at the matched iterate below its value at the true separator; gain 1600 vs 60):"]
    for r in extra:
        L.append(f"D{r['D']} {r['family']:10s} tau {r['tau']:.2f} below-true {r['criterion_final_below_true']}/20 | "
                 f"gain {r['gain_1600_vs_60_mean']:+.2f} dB | median it. {r['iterations_1600_median']:.0f}")
    (A / f"report_{tag}.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "validate"
    if cmd == "worker":
        worker(int(sys.argv[2]), sys.argv[3])
    else:
        {"validate": validate, "estimate": estimate, "checks": checks, "run": run, "analyze": analyze}[cmd]()
