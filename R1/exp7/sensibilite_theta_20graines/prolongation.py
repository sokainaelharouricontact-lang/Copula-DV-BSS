import csv
import math
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import study as st

OUTP = BASE / "outputs" / "prolongation"
LOCKP = OUTP / "lock.json"
THETAS = [0.9, 0.95, 0.99, 0.995, 0.999]
UPDATES = 3200
ENDPOINTS = [800, 1600, 2400, 3200]
GATE_DB = 0.01
FAIL_DB = 25.0
OK_DB = 30.0


def files():
    return {**st.code_files(), "R1/exp7/sensibilite_theta_20graines/prolongation.py": st.sha(Path(__file__))}


def rpath(theta, seed):
    return OUTP / "results" / st.tag(theta) / f"seed{seed:02d}.json"


def validate():
    missing = [(t, s) for t in THETAS for s in st.SEEDS if not st.result_path(t, s).exists()]
    if missing:
        raise RuntimeError(f"Main campaign incomplete ({len(missing)} results missing).")
    low = [dict(theta=t, seed=s, SNR_800=st.read(st.result_path(t, s))["CopulaDV"]["SNR_dB"])
           for t in THETAS for s in st.SEEDS if st.read(st.result_path(t, s))["CopulaDV"]["SNR_dB"] < FAIL_DB]
    f = files()
    if LOCKP.exists():
        if st.read(LOCKP)["files"] != f:
            raise RuntimeError("Lock differs from current files; do not edit after validation.")
        print("Lock already present and unchanged.")
    else:
        st.write_new(LOCKP, dict(utc=st.utc(), files=f, runs_below_25dB_at_800=low))
        print("Protocol frozen:", LOCKP)
    print(f"Runs below 25 dB at 800 updates (the P1/P2 set): {len(low)}")
    for r in low:
        print(f"  theta {r['theta']} seed {r['seed']:2d}: {r['SNR_800']:.2f} dB")
    print("VALIDATE OK - no training performed.")


def worker(theta):
    import numpy as np
    import torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    if "RTX 2060" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Expected the RTX 2060.")
    st.DV_UPDATES = UPDATES
    for seed in st.SEEDS:
        rp = rpath(theta, seed)
        if rp.exists():
            continue
        if st.STOP.exists():
            print("STOP_AFTER_RUN present: stopping.", flush=True)
            return
        try:
            torch.cuda.empty_cache()
            main = st.read(st.result_path(theta, seed))
            s, x, a, a_eff = st.make_case(seed, theta)
            xc = x - x.mean(0)
            w, secs, diag, snaps, loss = st.fit_dv(x, a_eff, theta, st.CLIP)
            traj = [dict(update=st.LOG_EVERY * k, **st.scores(xc @ snaps[k].T, snaps[k], s, a_eff))
                    for k in range(len(snaps))]
            at = {u: traj[u // st.LOG_EVERY] for u in ENDPOINTS}
            gate = at[800]["SNR_dB"] - main["CopulaDV"]["SNR_dB"]
            rec = dict(utc=st.utc(), theta=theta, seed=seed, updates=UPDATES, seconds=secs,
                       start_SNR_dB=traj[0]["SNR_dB"], endpoints={str(u): at[u] for u in ENDPOINTS},
                       gate_difference_at_800_dB=gate, trajectory=traj,
                       diagnostics=dict(columns=st.DIAG_COLS, every=st.LOG_EVERY, values=diag))
            if abs(gate) > GATE_DB:
                st.STOP.touch(exist_ok=True)
                st.write_new(OUTP / "errors" / f"gate_{st.tag(theta)}_seed{seed:02d}.json", rec)
                raise RuntimeError(f"Update 800 does not reproduce the main run (seed {seed}): {gate:+.4f} dB")
            np.savez_compressed(st._mk(rp.parent) / f"seed{seed:02d}_W.npz", W_final=w, snapshots=snaps, objective=loss)
            st.write_new(rp, rec)
            print(f"{st.utc()} theta {theta:.3f} seed {seed:2d} | start {traj[0]['SNR_dB']:5.1f} | "
                  + " | ".join(f"{u}: {at[u]['SNR_dB']:5.1f}" for u in ENDPOINTS)
                  + f" dB | {secs:5.1f} s | check 800 {gate:+.4f}", flush=True)
        except Exception:
            st.STOP.touch(exist_ok=True)
            p = OUTP / "errors" / f"{st.tag(theta)}_seed{seed:02d}.json"
            if not p.exists():
                st.write_new(p, dict(utc=st.utc(), traceback=traceback.format_exc()))
            raise


def run():
    if not LOCKP.exists() or st.read(LOCKP)["files"] != files():
        raise RuntimeError("Run 'validate' first, and do not edit files after it.")
    if st.STOP.exists():
        raise RuntimeError("STOP_AFTER_RUN present: remove it explicitly before resuming.")
    for theta in THETAS:
        if all(rpath(theta, s).exists() for s in st.SEEDS):
            continue
        print(f"--- theta/theta_max = {theta} (fresh process)", flush=True)
        r = subprocess.run([sys.executable, "-B", "-u", str(Path(__file__)), "worker", repr(theta)])
        if r.returncode != 0 or st.STOP.exists():
            raise RuntimeError(f"Worker for theta = {theta} stopped. See outputs/prolongation/errors.")
    print("PROLONGATION COMPLETE. Next: analyze")


def analyze():
    import numpy as np
    from scipy import stats
    R = {(t, s): st.read(rpath(t, s)) for t in THETAS for s in st.SEEDS}
    A = st._mk(OUTP / "analysis")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")

    def snr(t, u):
        return np.array([R[(t, s)]["endpoints"][str(u)]["SNR_dB"] for s in st.SEEDS])

    def amari(t, u):
        return np.array([R[(t, s)]["endpoints"][str(u)]["Amari"] for s in st.SEEDS])

    def holm(rows):
        order = np.argsort([r["p"] for r in rows])
        m = 0.0
        for i, idx in enumerate(order):
            m = max(m, min(1.0, (len(rows) - i) * rows[idx]["p"]))
            rows[idx]["p_holm"] = m

    summary = []
    for t in THETAS:
        for u in ENDPOINTS:
            v = snr(t, u)
            summary.append(dict(theta=t, updates=u, SNR_mean=v.mean(), SNR_sd=v.std(ddof=1), SNR_min=v.min(),
                                below_25dB=int((v < FAIL_DB).sum()), Amari_mean=amari(t, u).mean(),
                                seconds_mean=np.mean([R[(t, s)]["seconds"] for s in st.SEEDS]) * u / UPDATES))
    gains = []
    for t in THETAS:
        d = snr(t, 3200) - snr(t, 800)
        se = d.std(ddof=1) / math.sqrt(len(d))
        q = stats.t.ppf(0.975, len(d) - 1)
        gains.append(dict(theta=t, contrast="SNR(3200) - SNR(800)", mean=d.mean(), ci95_low=d.mean() - q * se,
                          ci95_high=d.mean() + q * se, p=float(stats.ttest_1samp(d, 0).pvalue),
                          improved=int((d > 0).sum()),
                          good_at_800_lost_3dB=int(((snr(t, 800) >= OK_DB) & (d < -3)).sum())))
    holm(gains)
    low = st.read(LOCKP)["runs_below_25dB_at_800"]
    lowrows = [dict(theta=r["theta"], seed=r["seed"], start=R[(r["theta"], r["seed"])]["start_SNR_dB"],
                    **{f"SNR_{u}": R[(r["theta"], r["seed"])]["endpoints"][str(u)]["SNR_dB"] for u in ENDPOINTS})
               for r in low]
    n_ok = sum(r["SNR_3200"] > OK_DB for r in lowrows)
    gain_low = float(np.mean([r["SNR_3200"] - r["SNR_800"] for r in lowrows])) if lowrows else float("nan")
    p1, p2 = n_ok >= 6, gain_low >= 5.0
    boundary = {}
    for u in (800, 3200):
        a, b = snr(0.999, u), snr(0.9, u)
        boundary[u] = (a.mean() - b.mean(), float(stats.ttest_ind(a, b, equal_var=False).pvalue))
    p3 = abs(boundary[3200][0]) < abs(boundary[800][0])
    for name, rows in (("summary", summary), ("gain_3200_vs_800", gains), ("low_runs", lowrows)):
        if rows:
            with (A / f"{name}_{stamp}.csv").open("x", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    L = [f"Exp. 7 prolongation to {UPDATES} updates (milestone 300 kept) - {st.utc()}",
         "Check: update 800 reproduces the main campaign, max |difference| "
         f"{max(abs(R[k]['gate_difference_at_800_dB']) for k in R):.4f} dB", ""]
    for r in summary:
        L.append(f"theta {r['theta']:.3f} {r['updates']:5d} upd. SNR {r['SNR_mean']:6.2f} +/- {r['SNR_sd']:5.2f} "
                 f"(min {r['SNR_min']:6.2f}, <25 dB {r['below_25dB']:2d}) | Amari {r['Amari_mean']:.4f} | "
                 f"~{r['seconds_mean']:5.1f} s")
    L += ["", "Gain from 800 to 3200 updates (paired, Holm over 5):"]
    for r in gains:
        L.append(f"theta {r['theta']:.3f} {r['mean']:+6.2f} [{r['ci95_low']:+.2f}, {r['ci95_high']:+.2f}] p Holm "
                 f"{r['p_holm']:.3g} improved {r['improved']}/20, good runs losing >3 dB: {r['good_at_800_lost_3dB']}")
    L += ["", "Runs below 25 dB at 800 updates:"]
    for r in lowrows:
        L.append(f"theta {r['theta']:.3f} seed {r['seed']:2d} start {r['start']:5.1f} | "
                 + " | ".join(f"{u}: {r[f'SNR_{u}']:5.1f}" for u in ENDPOINTS))
    L += ["", f"theta 0.999 - theta 0.9 (Welch): at 800 {boundary[800][0]:+.2f} dB (p {boundary[800][1]:.3g}); "
              f"at 3200 {boundary[3200][0]:+.2f} dB (p {boundary[3200][1]:.3g})",
          f"P1 (>= 6 of {len(lowrows)} low runs above 30 dB at 3200): {n_ok} -> {'holds' if p1 else 'fails'}",
          f"P2 (mean gain of low runs >= 5 dB): {gain_low:+.2f} dB -> {'holds' if p2 else 'fails'}",
          f"P3 (boundary gap smaller at 3200): {'holds' if p3 else 'fails'}",
          "Slow-convergence explanation: " + ("SUPPORTED (P1 and P2)" if p1 and p2 else "NOT SUPPORTED")]
    (A / f"report_{stamp}.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "validate"
    if cmd == "worker":
        worker(float(sys.argv[2]))
    else:
        {"validate": validate, "run": run, "analyze": analyze}[cmd]()
