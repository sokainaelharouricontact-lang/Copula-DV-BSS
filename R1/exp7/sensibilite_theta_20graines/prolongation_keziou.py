import csv
import math
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import study as st
import prolongation as pr

OUTK = BASE / "outputs" / "prolongation_keziou"
LOCKK = OUTK / "lock.json"
THETAS = pr.THETAS
GATE_DB = 0.01


def files():
    return {**pr.files(), "R1/exp7/sensibilite_theta_20graines/prolongation_keziou.py": st.sha(Path(__file__))}


def kpath(theta, seed):
    return OUTK / "results" / st.tag(theta) / f"seed{seed:02d}.json"


def validate():
    missing = [(t, s) for t in THETAS for s in st.SEEDS if not pr.rpath(t, s).exists()]
    if missing:
        raise RuntimeError(f"Copula-DV prolongation incomplete ({len(missing)} results missing).")
    budgets = {f"{t}_{s}": st.read(pr.rpath(t, s))["seconds"] for t in THETAS for s in st.SEEDS}
    low = [dict(theta=t, seed=s, SNR_30=st.read(st.result_path(t, s))["Keziou30"]["SNR_dB"])
           for t in THETAS for s in st.SEEDS if st.read(st.result_path(t, s))["Keziou30"]["SNR_dB"] < pr.FAIL_DB]
    f = files()
    if LOCKK.exists():
        if st.read(LOCKK)["files"] != f:
            raise RuntimeError("Lock differs from current files; do not edit after validation.")
        print("Lock already present and unchanged.")
    else:
        st.write_new(LOCKK, dict(utc=st.utc(), files=f, budgets_seconds=budgets, keziou_below_25dB_at_30=low))
        print("Protocol frozen:", LOCKK)
    b = list(budgets.values())
    print(f"Budgets (Copula-DV 3200-update times): {min(b):.1f}-{max(b):.1f} s, total {sum(b)/60:.0f} min")
    print(f"Keziou runs below 25 dB at 30 updates (A3 set): {len(low)}")
    for r in low:
        print(f"  theta {r['theta']} seed {r['seed']:2d}: {r['SNR_30']:.2f} dB")
    print("VALIDATE OK - no training performed.")


def worker(theta):
    import numpy as np
    import torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    if "RTX 2060" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Expected the RTX 2060.")
    budgets = st.read(LOCKK)["budgets_seconds"]
    st.KEZIOU_MAX_ITERS = 100000
    for seed in st.SEEDS:
        rp = kpath(theta, seed)
        if rp.exists():
            continue
        if st.STOP.exists():
            print("STOP_AFTER_RUN present: stopping.", flush=True)
            return
        try:
            torch.cuda.empty_cache()
            main = st.read(st.result_path(theta, seed))
            b_long = float(budgets[f"{theta}_{seed}"])
            b_short = float(main["CopulaDV"]["seconds"])
            s, x, a, a_eff = st.make_case(seed, theta)
            xc = x - x.mean(0)
            states, elapsed = st.keziou_trajectory(x, theta, budget_seconds=b_long)

            def sc(k):
                w = states[k]
                return dict(st.scores(xc @ w.T, w, s, a_eff), seconds=float(elapsed[k]), iterations=int(k))

            k_short = max(i for i, t in enumerate(elapsed) if t <= b_short)
            k_long = max(i for i, t in enumerate(elapsed) if t <= b_long)
            every = [st.scores(xc @ states[k].T, states[k], s, a_eff)["SNR_dB"] for k in range(len(states))]
            k_best = int(np.argmax(every))
            rec = dict(utc=st.utc(), theta=theta, seed=seed, budget_long_seconds=b_long, budget_short_seconds=b_short,
                       Keziou30=sc(30), Keziou_matched_800=sc(k_short),
                       Keziou120=sc(120) if len(states) > 120 else None,
                       Keziou_matched_3200=sc(k_long), Keziou_best_iterate_oracle=sc(k_best),
                       snr_every_update=every, total_updates=int(len(states) - 1))
            gate = rec["Keziou30"]["SNR_dB"] - main["Keziou30"]["SNR_dB"]
            rec["gate_difference_at_30_dB"] = gate
            if abs(gate) > GATE_DB:
                st.STOP.touch(exist_ok=True)
                st.write_new(OUTK / "errors" / f"gate_{st.tag(theta)}_seed{seed:02d}.json", rec)
                raise RuntimeError(f"Update 30 does not reproduce the main run (seed {seed}): {gate:+.4f} dB")
            np.savez_compressed(st._mk(rp.parent) / f"seed{seed:02d}_states.npz", states=states, elapsed=elapsed)
            st.write_new(rp, rec)
            print(f"{st.utc()} theta {theta:.3f} seed {seed:2d} | Kz30 {rec['Keziou30']['SNR_dB']:5.1f} | "
                  f"@800-time {rec['Keziou_matched_800']['SNR_dB']:5.1f} ({k_short} it.) | "
                  f"@3200-time {rec['Keziou_matched_3200']['SNR_dB']:5.1f} ({k_long} it., {b_long:.1f} s) | "
                  f"best {rec['Keziou_best_iterate_oracle']['SNR_dB']:5.1f} @{k_best} | check {gate:+.4f}", flush=True)
        except Exception:
            st.STOP.touch(exist_ok=True)
            p = OUTK / "errors" / f"{st.tag(theta)}_seed{seed:02d}.json"
            if not p.exists():
                st.write_new(p, dict(utc=st.utc(), traceback=traceback.format_exc()))
            raise


def run():
    if not LOCKK.exists() or st.read(LOCKK)["files"] != files():
        raise RuntimeError("Run 'validate' first, and do not edit files after it.")
    if st.STOP.exists():
        raise RuntimeError("STOP_AFTER_RUN present: remove it explicitly before resuming.")
    for theta in THETAS:
        if all(kpath(theta, s).exists() for s in st.SEEDS):
            continue
        print(f"--- theta/theta_max = {theta} (fresh process)", flush=True)
        r = subprocess.run([sys.executable, "-B", "-u", str(Path(__file__)), "worker", repr(theta)])
        if r.returncode != 0 or st.STOP.exists():
            raise RuntimeError(f"Worker for theta = {theta} stopped. See outputs/prolongation_keziou/errors.")
    print("KEZIOU PROLONGATION COMPLETE. Next: analyze")


def analyze():
    import numpy as np
    from scipy import stats
    K = {(t, s): st.read(kpath(t, s)) for t in THETAS for s in st.SEEDS}
    D = {(t, s): st.read(pr.rpath(t, s)) for t in THETAS for s in st.SEEDS}
    A = st._mk(OUTK / "analysis")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")

    def kz(t, key, f="SNR_dB"):
        return np.array([K[(t, s)][key][f] for s in st.SEEDS], dtype=float)

    def dv(t, u, f="SNR_dB"):
        return np.array([D[(t, s)]["endpoints"][str(u)][f] for s in st.SEEDS], dtype=float)

    def paired(d):
        se = d.std(ddof=1) / math.sqrt(len(d))
        q = stats.t.ppf(0.975, len(d) - 1)
        return d.mean(), d.mean() - q * se, d.mean() + q * se, float(stats.ttest_1samp(d, 0).pvalue)

    def holm(rows):
        order = np.argsort([r["p"] for r in rows])
        m = 0.0
        for i, idx in enumerate(order):
            m = max(m, min(1.0, (len(rows) - i) * rows[idx]["p"]))
            rows[idx]["p_holm"] = m

    keys = ("Keziou30", "Keziou_matched_800", "Keziou120", "Keziou_matched_3200", "Keziou_best_iterate_oracle")
    summary = []
    for t in THETAS:
        for u in (800, 3200):
            v = dv(t, u)
            summary.append(dict(theta=t, method=f"CopulaDV_{u}", SNR_mean=v.mean(), SNR_sd=v.std(ddof=1), SNR_min=v.min(),
                                below_25dB=int((v < pr.FAIL_DB).sum()), Amari_mean=dv(t, u, "Amari").mean(),
                                updates_median=u))
        for k in keys:
            if any(K[(t, s)][k] is None for s in st.SEEDS):
                continue
            v = kz(t, k)
            summary.append(dict(theta=t, method=k, SNR_mean=v.mean(), SNR_sd=v.std(ddof=1), SNR_min=v.min(),
                                below_25dB=int((v < pr.FAIL_DB).sum()), Amari_mean=kz(t, k, "Amari").mean(),
                                updates_median=float(np.median(kz(t, k, "iterations")))))
    a1, a2, a4 = [], [], []
    for t in THETAS:
        mean, lo, hi, p = paired(dv(t, 3200) - kz(t, "Keziou_matched_3200"))
        a1.append(dict(theta=t, contrast="CopulaDV(3200) - Keziou(matched 3200 time)", mean=mean, ci95_low=lo,
                       ci95_high=hi, p=p, wins=int((dv(t, 3200) > kz(t, "Keziou_matched_3200")).sum())))
        d = kz(t, "Keziou_matched_3200") - kz(t, "Keziou30")
        mean, lo, hi, p = paired(d)
        a2.append(dict(theta=t, contrast="Keziou(long) - Keziou(30)", mean=mean, ci95_low=lo, ci95_high=hi, p=p,
                       improved=int((d > 0).sum())))
        d = dv(t, 3200) - kz(t, "Keziou_best_iterate_oracle")
        a4.append(dict(theta=t, contrast="CopulaDV(3200) - Keziou best iterate (oracle bound)", mean=d.mean(),
                       wins=int((d > 0).sum())))
    holm(a1)
    holm(a2)
    low = st.read(LOCKK)["keziou_below_25dB_at_30"]
    a3 = [dict(theta=r["theta"], seed=r["seed"], SNR_30=K[(r["theta"], r["seed"])]["Keziou30"]["SNR_dB"],
               SNR_matched_800=K[(r["theta"], r["seed"])]["Keziou_matched_800"]["SNR_dB"],
               SNR_long=K[(r["theta"], r["seed"])]["Keziou_matched_3200"]["SNR_dB"],
               updates_long=K[(r["theta"], r["seed"])]["Keziou_matched_3200"]["iterations"],
               best=K[(r["theta"], r["seed"])]["Keziou_best_iterate_oracle"]["SNR_dB"],
               best_at=K[(r["theta"], r["seed"])]["Keziou_best_iterate_oracle"]["iterations"]) for r in low]
    for name, rows in (("summary", summary), ("A1_dv3200_vs_keziou_long", a1), ("A2_keziou_gain", a2),
                       ("A3_keziou_low_runs", a3), ("A4_oracle_bound", a4)):
        if rows:
            with (A / f"{name}_{stamp}.csv").open("x", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    L = [f"Exp. 7, Keziou with the Copula-DV 3200-update time budget - {st.utc()}",
         f"Check: update 30 reproduces the main campaign, max |difference| "
         f"{max(abs(K[k]['gate_difference_at_30_dB']) for k in K):.4f} dB", ""]
    for r in summary:
        L.append(f"theta {r['theta']:.3f} {r['method']:28s} SNR {r['SNR_mean']:6.2f} +/- {r['SNR_sd']:5.2f} "
                 f"(min {r['SNR_min']:6.2f}, <25 dB {r['below_25dB']:2d}) | Amari {r['Amari_mean']:.4f} | "
                 f"{r['updates_median']:.0f} upd.")
    L += ["", "A1 Copula-DV(3200) - Keziou(matched to the 3200-update time), Holm over 5:"]
    for r in a1:
        L.append(f"theta {r['theta']:.3f} {r['mean']:+6.2f} [{r['ci95_low']:+.2f}, {r['ci95_high']:+.2f}] "
                 f"p Holm {r['p_holm']:.3g} wins {r['wins']}/20")
    L += ["", "A2 Keziou(long) - Keziou(30), Holm over 5:"]
    for r in a2:
        L.append(f"theta {r['theta']:.3f} {r['mean']:+6.2f} [{r['ci95_low']:+.2f}, {r['ci95_high']:+.2f}] "
                 f"p Holm {r['p_holm']:.3g} improved {r['improved']}/20")
    L += ["", "A3 Keziou runs below 25 dB at 30 updates:"]
    for r in a3:
        L.append(f"theta {r['theta']:.3f} seed {r['seed']:2d} | 30: {r['SNR_30']:5.1f} | @800-time "
                 f"{r['SNR_matched_800']:5.1f} | long {r['SNR_long']:5.1f} ({r['updates_long']} it.) | "
                 f"best {r['best']:5.1f} @{r['best_at']}")
    L += ["", "A4 Copula-DV(3200) - Keziou best iterate chosen with the true sources (optimistic bound):"]
    for r in a4:
        L.append(f"theta {r['theta']:.3f} {r['mean']:+6.2f} dB, Copula-DV higher on {r['wins']}/20")
    (A / f"report_{stamp}.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "validate"
    if cmd == "worker":
        worker(float(sys.argv[2]))
    else:
        {"validate": validate, "run": run, "analyze": analyze}[cmd]()
