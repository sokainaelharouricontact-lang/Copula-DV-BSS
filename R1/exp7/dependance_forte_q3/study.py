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
R1 = BASE.parents[1]
REMAIN = R1 / "remaining"
OUT = BASE / "outputs"
LOCK = OUT / "lock.json"
STOP = BASE / "STOP_AFTER_RUN"
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(REMAIN / "src"))

DIMS = [5, 2]
FAMILIES = ["clayton", "gumbel", "student_t4"]
TAUS = [0.4, 0.55, 0.7]
ARCHIVED_TAUS = [0.4, 0.7]
SEEDS = list(range(20))
N = 4000
PROFILE = "laplace_tanh"
UPDATES = 1600
ENDPOINTS = [400, 800, 1200, 1600]
CRITIC_UPDATES = 3
MILESTONES = [1400]
GATE_ARCHIVE = R1 / "dv_multidimension_validation/outputs"
TRAJ_EVERY = 20
GATE_DB = 0.01
KEZIOU_MIN_ITERS = 30
KEZIOU_MAX_ITERS = 100000
LOG_EPS = math.log(1e-14)


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _mk(p):
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_new(p, obj):
    import numpy as np
    p = Path(p)
    _mk(p.parent)
    with p.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False,
                  default=lambda v: v.tolist() if isinstance(v, np.ndarray) else (v.item() if hasattr(v, "item") else str(v)))


def code_files():
    files = [Path(__file__), BASE / "densites_copules.py", BASE / "entrainement_q3.py", BASE / "protocol.json",
             R1 / "dv_schedule_search_D10/training_search.py",
             REMAIN / "src/extended_training.py", REMAIN / "src/copulas_remaining.py",
             REMAIN / "src/baselines_remaining.py", REMAIN / "src/environment_remaining.py", R1 / "src/common.py",
             R1 / "source_snapshot/methodes/keziou_method.py", R1 / "source_snapshot/methodes/copula_dv_method.py"]
    return {str(p.relative_to(R1)).replace("\\", "/"): sha(p) for p in files}


def case_name(fam, tau, d, seed):
    return f"{fam}_tau{tau}_D{d}_seed{seed}"


def e1_path(fam, tau, d, seed):
    return OUT / "e1_copula_dv" / f"D{d}" / fam / f"{case_name(fam, tau, d, seed)}.json"


def e2_path(fam, tau, d, seed):
    return OUT / "e2_keziou" / f"D{d}" / fam / f"{case_name(fam, tau, d, seed)}.json"


def archived(fam, tau, d, seed, method):
    return REMAIN / "outputs/strong" / case_name(fam, tau, d, seed) / method / "result.json"


def env():
    import environment_remaining as er
    return er


def make_case(fam, tau, d, seed):
    from copulas_remaining import direct_sources
    return direct_sources(N, d, seed, fam, tau, PROFILE)


def score(er, sc, w, y=None):
    x = sc["X_np"]
    y = (x - x.mean(0)) @ w.T if y is None else y
    m = er.metrics(y, w, sc["S_np"], sc["A_eff_np"])
    return {"SNR_dB": float(m["SNR(dB)"]), "Amari": float(m["Amari"]), "abs_r": float(m["|r|"]),
            "MSE": float(m["MSE_source_aligned"]), "condition_W": float(m["condition_W"])}


def validate():
    import numpy as np
    import densites_copules as dc
    from copulas_remaining import parameter
    checks = dc.validate_densities()
    for fam in FAMILIES:
        for tau in TAUS:
            if abs(parameter(fam, tau) - dc.kendall_to_param(fam, tau)) > 1e-12:
                raise RuntimeError(f"Parameter mapping differs from the generator for {fam}, tau {tau}.")
    missing, mismatch = [], []
    for d in DIMS:
        for fam in FAMILIES:
            for tau in ARCHIVED_TAUS:
                for seed in SEEDS:
                    for m in ("DV", "FastICA"):
                        p = archived(fam, tau, d, seed, m)
                        if not p.exists():
                            missing.append(str(p))
                            continue
                        if abs(read(p)["config"]["param"] - parameter(fam, tau)) > 1e-12:
                            mismatch.append(str(p))
    if missing or mismatch:
        raise RuntimeError(f"Archived strong-block results: {len(missing)} missing, {len(mismatch)} parameter mismatches.")
    sc, p = make_case("gumbel", 0.55, 5, 0)
    files = code_files()
    if LOCK.exists():
        if read(LOCK)["files"] != files:
            raise RuntimeError("Lock differs from current files; do not edit after validation.")
        print("Lock already present and unchanged.")
    else:
        write_new(LOCK, dict(utc=utc(), files=files, density_checks=checks))
        print("Protocol frozen:", LOCK)
    print("Reference densities validated (Clayton, Student-t vs statsmodels; Gumbel D = 5 vs CDF derivative "
          f"{checks['gumbel_D5_finite_difference_max_relative_error']:.2e}).")
    print(f"Archived DV and FastICA results found for tau 0.4 / 0.7 ({len(DIMS) * len(FAMILIES) * 2 * len(SEEDS)} cases).")
    print(f"Generator works for new tau = 0.55 (D = 5 Gumbel seed 0: X {sc['X_np'].shape}).")
    print("E1: 360 Copula-DV runs (3 critic updates, decay at 1400, 1600 updates); E2: 360 Keziou runs. "
          "VALIDATE OK - no training performed.")


def check_lock():
    if not LOCK.exists() or read(LOCK)["files"] != code_files():
        raise RuntimeError("Run 'validate' first, and do not edit files after it.")
    if STOP.exists():
        raise RuntimeError("STOP_AFTER_RUN present: remove it explicitly before resuming.")


def spawn(args):
    r = subprocess.run([sys.executable, "-B", "-u", str(Path(__file__))] + [str(a) for a in args])
    if r.returncode != 0 or STOP.exists():
        raise RuntimeError(f"Worker {args} stopped. See outputs/errors.")


def e1_worker(d, fam):
    import numpy as np
    import torch
    er = env()
    from entrainement_q3 import train
    from baselines_remaining import classical
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    if "RTX 2060" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Expected the RTX 2060.")
    for tau in TAUS:
        for seed in SEEDS:
            rp = e1_path(fam, tau, d, seed)
            if rp.exists():
                continue
            if STOP.exists():
                print("STOP_AFTER_RUN present: stopping.", flush=True)
                return
            try:
                torch.cuda.empty_cache()
                sc, p = make_case(fam, tau, d, seed)
                out = train(sc["X_np"], family=fam, param=p, critic_updates=CRITIC_UPDATES, milestones=MILESTONES,
                            min_steps=UPDATES, max_steps=UPDATES)
                if not out["finite"] or len(out["W_history"]) != UPDATES + 1:
                    raise FloatingPointError("Copula-DV run did not complete 1600 finite updates.")
                states, trace = out["W_history"], out["trace"]
                ends = {str(u): dict(score(er, sc, states[u]), seconds=float(trace.method_seconds.iloc[u]))
                        for u in ENDPOINTS}
                traj = [dict(update=u, **score(er, sc, states[u])) for u in range(0, UPDATES + 1, TRAJ_EVERY)]
                fres, fsec = classical(sc["X_np"], "FastICA", seed=seed)
                fast = dict(score(er, sc, np.asarray(fres["W"]), y=np.asarray(fres["Y"])), seconds=float(fsec))
                rec = dict(utc=utc(), family=fam, tau=tau, D=d, seed=seed, param=p, Copula_DV=ends,
                           Copula_DV_trajectory=traj, condition_B_final=float(trace.condition_B.iloc[-1]),
                           condition_B_max=float(trace.condition_B.max()), FastICA=fast)
                if tau in ARCHIVED_TAUS:
                    a_dv = read(archived(fam, tau, d, seed, "DV"))
                    a_fi = read(archived(fam, tau, d, seed, "FastICA"))
                    g3 = fast["SNR_dB"] - a_fi["final_SNR_dB"]
                    rec["gate"] = dict(FastICA_SNR_difference_dB=g3)
                    rec["article_schedule_800_updates"] = dict(SNR_dB=a_dv["final_SNR_dB"], Amari=a_dv["final_Amari"],
                                                               seconds=a_dv["method_seconds"])
                    if abs(g3) > GATE_DB:
                        STOP.touch(exist_ok=True)
                        write_new(OUT / "errors" / f"gate_e1_{case_name(fam, tau, d, seed)}.json", rec)
                        raise RuntimeError(f"Archived FastICA result not reproduced (same data?): {g3:+.4f} dB")
                np.savez_compressed(_mk(rp.parent) / f"{case_name(fam, tau, d, seed)}_states.npz",
                                    W_history=states, method_seconds=trace.method_seconds.to_numpy(),
                                    objective=trace.objective.to_numpy(dtype=float),
                                    condition_B=trace.condition_B.to_numpy())
                write_new(rp, rec)
                msg = (f"{utc()} E1 D{d} {fam:10s} tau {tau:.2f} seed {seed:2d} | DV "
                       + " ".join(f"{u}:{ends[str(u)]['SNR_dB']:5.1f}" for u in ENDPOINTS)
                       + f" dB ({ends['1600']['seconds']:.1f} s) | FastICA {fast['SNR_dB']:5.1f} dB")
                if "gate" in rec:
                    msg += (f" | article schedule (800) {rec['article_schedule_800_updates']['SNR_dB']:5.1f} dB"
                            f" | data check {rec['gate']['FastICA_SNR_difference_dB']:+.4f}")
                print(msg, flush=True)
            except Exception:
                STOP.touch(exist_ok=True)
                pe = OUT / "errors" / f"e1_{case_name(fam, tau, d, seed)}.json"
                if not pe.exists():
                    write_new(pe, dict(utc=utc(), traceback=traceback.format_exc()))
                raise


def checks_e1():
    import numpy as np
    import torch
    from entrainement_q3 import train
    if "RTX 2060" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Expected the RTX 2060.")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    z = np.load(GATE_ARCHIVE / "datasets/D5_seed500000.npz")
    raw = z["S_train"] @ z["A"].T
    x = (raw - raw.mean(0)) / raw.std(0)
    out = train(x, family="gumbel", param=2.0, critic_updates=CRITIC_UPDATES, milestones=MILESTONES,
                min_steps=UPDATES, max_steps=UPDATES)
    ref = np.load(GATE_ARCHIVE / "runs/D5/seed500000/DV_selected/states.npz")["W"]
    diff = float(np.max(np.abs(out["W_history"] - ref)))
    lr = out["trace"].next_lr_separator.to_numpy()
    rec = dict(utc=utc(), archived_run="dv_multidimension_validation D5 seed500000 DV_selected",
               max_separator_difference=diff, lr_before_1400=float(lr[1399]), lr_from_1400=float(lr[1400]),
               critic_updates_done=int(out["trace"].critic_updates_done.iloc[-1]), seconds=out["method_seconds"])
    if diff > 1e-5 or lr[1399] != 1e-3 or lr[1400] != 1e-4:
        raise RuntimeError(f"Selected schedule not reproduced: {json.dumps(rec)}")
    write_new(OUT / "e1_checks.json", rec)
    print("E1 check passed:", json.dumps(rec), flush=True)


def run_e1():
    check_lock()
    if not (OUT / "e1_checks.json").exists():
        print("--- E1 check (fresh process)", flush=True)
        spawn(["checks_e1"])
    for d in DIMS:
        for fam in FAMILIES:
            if all(e1_path(fam, t, d, s).exists() for t in TAUS for s in SEEDS):
                continue
            print(f"--- E1 D = {d}, {fam} (fresh process)", flush=True)
            spawn(["e1_worker", d, fam])
    print("E1 COMPLETE. Next: run_e2")


def uses_original(fam, d):
    return fam == "gumbel" and d == 2


def reference_score(U, fam, param):
    import numpy as np
    import torch
    import densites_copules as dc
    u = np.clip(U.detach().cpu().numpy(), 1e-8, 1.0 - 1e-8)
    score_np = np.zeros_like(u)
    for col in range(u.shape[1]):
        up, um = u.copy(), u.copy()
        up[:, col] = np.clip(up[:, col] + 1e-5, 1e-8, 1.0 - 1e-8)
        um[:, col] = np.clip(um[:, col] - 1e-5, 1e-8, 1.0 - 1e-8)
        den = np.maximum(up[:, col] - um[:, col], 1e-14)
        lp = np.maximum(np.nan_to_num(dc.logpdf(fam, up, param), nan=LOG_EPS, neginf=LOG_EPS), LOG_EPS)
        lm = np.maximum(np.nan_to_num(dc.logpdf(fam, um, param), nan=LOG_EPS, neginf=LOG_EPS), LOG_EPS)
        score_np[:, col] = (lp - lm) / den
    return torch.as_tensor(score_np, dtype=U.dtype, device=U.device)


def gradient_ext(y, x, h, H, fam, param):
    import torch
    from methodes import keziou_method as kz
    U = kz._marginal_cdf_t(y, h)
    c_hat = torch.clamp(kz._copula_density_t(U, H), min=kz.EPS)
    dF = kz._dFhat_dB_t(y, x, h)
    dc = kz._grad_copula_t(U, H, dF)
    grad = torch.mean(dc / c_hat.reshape(-1, 1, 1), dim=0)
    grad -= torch.mean(reference_score(U, fam, param).unsqueeze(2) * dF, dim=0)
    return grad


def keziou_trajectory(x, fam, param, budget_seconds, original=None):
    import numpy as np
    import torch
    env()
    from methodes import keziou_method as kz
    original = uses_original(fam, x.shape[1]) if original is None else original
    dev = torch.device("cuda")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        X = torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=torch.float64, device=dev)
        xs = kz._centreduit_t(X)
        sig = torch.clamp(torch.std(X, dim=0, unbiased=False), min=1e-8)
        d = X.shape[1]
        B = torch.eye(d, dtype=torch.float64, device=dev)
        y = xs @ B.T
        torch.cuda.synchronize()
        states, elapsed = [(B / sig[None, :]).cpu().numpy()], [time.perf_counter() - t0]
        for epoch in range(KEZIOU_MAX_ITERS):
            mu = 1.0 / ((epoch + 1) ** 0.8)
            h = kz._bandwidth_marginal_t(y)
            u = kz._marginal_cdf_t(y, h)
            H = kz._bandwidth_copula_t(u)
            if original:
                grad = kz._gradient_klm_t(y, xs, h, H, theta_pair=float(param), copula_family=fam,
                                          copula_param=float(param))
            else:
                grad = gradient_ext(y, xs, h, H, fam, float(param))
            B = B - mu * grad
            y = xs @ B.T
            torch.cuda.synchronize()
            states.append((B / sig[None, :]).cpu().numpy())
            elapsed.append(time.perf_counter() - t0)
            if not np.isfinite(states[-1]).all():
                raise FloatingPointError("Non-finite Keziou iterate")
            if epoch + 1 >= KEZIOU_MIN_ITERS and elapsed[-1] > budget_seconds:
                break
    return np.asarray(states), np.asarray(elapsed)


def checks_e2():
    import numpy as np
    import torch
    env()
    from methodes import keziou_method as kz
    if "RTX 2060" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Expected the RTX 2060.")
    torch.set_num_threads(1)
    out = {}
    sc, p = make_case("gumbel", 0.55, 2, 0)
    X = torch.as_tensor(sc["X_np"], dtype=torch.float64, device="cuda")
    xs = kz._centreduit_t(X)
    for name, B in (("identity", torch.eye(2, dtype=torch.float64, device="cuda")),
                    ("rotated", torch.tensor([[0.9, 0.3], [-0.2, 1.1]], dtype=torch.float64, device="cuda"))):
        y = xs @ B.T
        h = kz._bandwidth_marginal_t(y)
        H = kz._bandwidth_copula_t(kz._marginal_cdf_t(y, h))
        g0 = kz._gradient_klm_t(y, xs, h, H, theta_pair=p, copula_family="gumbel", copula_param=p)
        g1 = gradient_ext(y, xs, h, H, "gumbel", p)
        rel = float(torch.max(torch.abs(g1 - g0)) / torch.max(torch.abs(g0)))
        out[f"gumbel_D2_gradient_relative_difference_{name}"] = rel
        if rel > 1e-5:
            raise RuntimeError(f"Supplied-density gradient differs from the original Gumbel gradient ({name}): {rel:.3e}")
    yo, _, _ = kz._run_keziou_ica_torch(sc["X_np"], p, copula_family="gumbel", copula_param=p, num_epochs=30,
                                        learning_rate=1.0, schedule_power=0.8, device="cuda", torch_dtype="float64")
    states, _ = keziou_trajectory(sc["X_np"], "gumbel", p, budget_seconds=0.0, original=True)
    x = sc["X_np"]
    sd = np.std(x, axis=0)
    y_new = ((x - x.mean(0)) / sd) @ (states[30] * sd[None, :]).T
    diff = float(np.max(np.abs(y_new - yo)))
    out["gumbel_D2_loop_vs_original_30_updates"] = diff
    if diff > 1e-8:
        raise RuntimeError(f"Instrumented Keziou loop differs from the original: {diff:.3e}")
    states, _ = keziou_trajectory(sc["X_np"], "gumbel", p, budget_seconds=0.0, original=False)
    y_ext = ((x - x.mean(0)) / sd) @ (states[30] * sd[None, :]).T
    out["gumbel_D2_supplied_density_vs_original_30_updates"] = float(np.max(np.abs(y_ext - yo)))
    for d in (2, 5):
        for fam in FAMILIES:
            scx, px = make_case(fam, 0.55, d, 0)
            st_, el = keziou_trajectory(scx["X_np"], fam, px, budget_seconds=0.0)
            out[f"seconds_per_update_D{d}_{fam}"] = float(np.median(np.diff(el[1:])))
    write_new(OUT / "e2_checks.json", dict(utc=utc(), **out))
    print("E2 checks passed:", json.dumps(out, indent=1), flush=True)


def e2_worker(d, fam):
    import numpy as np
    import torch
    er = env()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    for tau in TAUS:
        for seed in SEEDS:
            rp = e2_path(fam, tau, d, seed)
            if rp.exists():
                continue
            if STOP.exists():
                print("STOP_AFTER_RUN present: stopping.", flush=True)
                return
            try:
                torch.cuda.empty_cache()
                dvr = read(e1_path(fam, tau, d, seed))
                b800, b3200 = dvr["Copula_DV"]["800"]["seconds"], dvr["Copula_DV"]["1600"]["seconds"]
                sc, p = make_case(fam, tau, d, seed)
                states, elapsed = keziou_trajectory(sc["X_np"], fam, p, budget_seconds=b3200)
                every = [score(er, sc, w) for w in states]
                snr = [e["SNR_dB"] for e in every]

                def at(k):
                    return dict(every[k], seconds=float(elapsed[k]), iterations=int(k))

                k800 = max(i for i, t in enumerate(elapsed) if t <= b800)
                k3200 = max(i for i, t in enumerate(elapsed) if t <= b3200)
                kbest = int(np.argmax(snr))
                rec = dict(utc=utc(), family=fam, tau=tau, D=d, seed=seed, param=p,
                           code_path="original" if uses_original(fam, d) else "supplied reference density",
                           budget_800_seconds=b800, budget_1600_seconds=b3200,
                           Keziou30=at(KEZIOU_MIN_ITERS), Keziou_matched_800=at(k800),
                           Keziou_matched_1600=at(k3200), Keziou_best_iterate_oracle=at(kbest),
                           snr_every_update=snr, total_updates=int(len(states) - 1))
                np.savez_compressed(_mk(rp.parent) / f"{case_name(fam, tau, d, seed)}_states.npz",
                                    states=states, elapsed=elapsed)
                write_new(rp, rec)
                print(f"{utc()} E2 D{d} {fam:10s} tau {tau:.2f} seed {seed:2d} | Kz30 {snr[KEZIOU_MIN_ITERS]:5.1f} | "
                      f"@800 {snr[k800]:5.1f} ({k800} it.) | @1600 {snr[k3200]:5.1f} ({k3200} it., {b3200:.1f} s) | "
                      f"DV1600 {dvr['Copula_DV']['1600']['SNR_dB']:5.1f}", flush=True)
            except Exception:
                STOP.touch(exist_ok=True)
                pe = OUT / "errors" / f"e2_{case_name(fam, tau, d, seed)}.json"
                if not pe.exists():
                    write_new(pe, dict(utc=utc(), traceback=traceback.format_exc()))
                raise


def run_e2():
    check_lock()
    missing = [(d, f, t, s) for d in DIMS for f in FAMILIES for t in TAUS for s in SEEDS if not e1_path(f, t, d, s).exists()]
    if missing:
        raise RuntimeError(f"E1 incomplete ({len(missing)} cases missing). Run run_e1 first.")
    if not (OUT / "e2_checks.json").exists():
        print("--- E2 checks (fresh process)", flush=True)
        spawn(["checks_e2"])
    for d in DIMS:
        for fam in FAMILIES:
            if all(e2_path(fam, t, d, s).exists() for t in TAUS for s in SEEDS):
                continue
            print(f"--- E2 D = {d}, {fam} (fresh process)", flush=True)
            spawn(["e2_worker", d, fam])
    print("E2 COMPLETE. Next: analyze")


def analyze():
    import numpy as np
    from scipy import stats
    A = _mk(OUT / "analysis")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    cells = [(d, f, t) for d in DIMS for f in FAMILIES for t in TAUS]
    E1 = {(d, f, t, s): read(e1_path(f, t, d, s)) for d, f, t in cells for s in SEEDS}
    have_e2 = all(e2_path(f, t, d, s).exists() for d, f, t in cells for s in SEEDS)
    E2 = {(d, f, t, s): read(e2_path(f, t, d, s)) for d, f, t in cells for s in SEEDS} if have_e2 else {}

    def dv(c, u, k="SNR_dB"):
        return np.array([E1[c + (s,)]["Copula_DV"][str(u)][k] for s in SEEDS])

    def fi(c, k="SNR_dB"):
        return np.array([E1[c + (s,)]["FastICA"][k] for s in SEEDS])

    def kz(c, key, k="SNR_dB"):
        return np.array([E2[c + (s,)][key][k] for s in SEEDS])

    def paired(dlt, label, c):
        se = dlt.std(ddof=1) / math.sqrt(len(dlt))
        q = stats.t.ppf(0.975, len(dlt) - 1)
        return dict(D=c[0], family=c[1], tau=c[2], contrast=label, mean=dlt.mean(), ci95_low=dlt.mean() - q * se,
                    ci95_high=dlt.mean() + q * se, p=float(stats.ttest_1samp(dlt, 0).pvalue), wins=int((dlt > 0).sum()))

    def holm(rows):
        order = np.argsort([r["p"] for r in rows])
        m = 0.0
        for i, idx in enumerate(order):
            m = max(m, min(1.0, (len(rows) - i) * rows[idx]["p"]))
            rows[idx]["p_holm"] = m
        return rows

    gates = [E1[k]["gate"] for k in E1 if "gate" in E1[k]]
    summary = []
    for c in cells:
        rows = [("Copula-DV 800", dv(c, 800), dv(c, 800, "Amari"), dv(c, 800, "seconds")),
                ("Copula-DV 1600", dv(c, 1600), dv(c, 1600, "Amari"), dv(c, 1600, "seconds")),
                ("FastICA", fi(c), fi(c, "Amari"), fi(c, "seconds"))]
        if have_e2:
            for key, lab in (("Keziou30", "Keziou 30"), ("Keziou_matched_800", "Keziou @800 time"),
                             ("Keziou_matched_1600", "Keziou @1600 time"),
                             ("Keziou_best_iterate_oracle", "Keziou best iterate (oracle bound)")):
                rows.append((lab, kz(c, key), kz(c, key, "Amari"), kz(c, key, "seconds")))
        for lab, s_, a_, t_ in rows:
            summary.append(dict(D=c[0], family=c[1], tau=c[2], method=lab, SNR_mean=s_.mean(), SNR_sd=s_.std(ddof=1),
                                SNR_min=s_.min(), Amari_mean=a_.mean(), Amari_sd=a_.std(ddof=1), seconds_mean=t_.mean()))
    groups = {
        "dv1600_vs_fastica_SNR": [paired(dv(c, 1600) - fi(c), "CopulaDV(1600) - FastICA, SNR", c) for c in cells],
        "dv1600_vs_fastica_Amari": [paired(fi(c, "Amari") - dv(c, 1600, "Amari"), "FastICA - CopulaDV(1600), Amari", c)
                                    for c in cells],
        "dv_gain_1600_vs_800": [dict(paired(dv(c, 1600) - dv(c, 800), "CopulaDV 1600 - 800, SNR", c),
                                     lost_3dB=int((dv(c, 1600) - dv(c, 800) < -3).sum())) for c in cells],
    }
    if have_e2:
        groups["dv800_vs_keziou800"] = [paired(dv(c, 800) - kz(c, "Keziou_matched_800"),
                                               "CopulaDV(800) - Keziou(@800 time), SNR", c) for c in cells]
        groups["dv1600_vs_keziou1600_SNR"] = [paired(dv(c, 1600) - kz(c, "Keziou_matched_1600"),
                                                     "CopulaDV(1600) - Keziou(@1600 time), SNR", c) for c in cells]
        groups["dv1600_vs_keziou1600_Amari"] = [paired(kz(c, "Keziou_matched_1600", "Amari") - dv(c, 1600, "Amari"),
                                                       "Keziou(@1600 time) - CopulaDV(1600), Amari", c) for c in cells]
        groups["keziou_gain_long_vs_30"] = [paired(kz(c, "Keziou_matched_1600") - kz(c, "Keziou30"),
                                                   "Keziou(@1600 time) - Keziou(30), SNR", c) for c in cells]
    for rows in groups.values():
        holm(rows)
    for name, rows in [("summary", summary)] + list(groups.items()):
        with (A / f"{name}_{stamp}.csv").open("x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    L = [f"Exp. 7 part 2, strong dependence - {utc()}",
         f"Data check against the archived strong block (tau 0.4/0.7, n = {len(gates)}): max |FastICA diff| "
         f"{max(abs(g['FastICA_SNR_difference_dB']) for g in gates):.4f} dB", ""]
    for r in summary:
        L.append(f"D{r['D']} {r['family']:10s} tau {r['tau']:.2f} {r['method']:36s} SNR {r['SNR_mean']:6.2f} +/- "
                 f"{r['SNR_sd']:5.2f} (min {r['SNR_min']:6.2f}) | Amari {r['Amari_mean']:.4f} | {r['seconds_mean']:6.2f} s")
    for name, rows in groups.items():
        L += ["", f"{name} (Holm over {len(rows)}):"]
        for r in rows:
            L.append(f"D{r['D']} {r['family']:10s} tau {r['tau']:.2f} {r['mean']:+7.3f} [{r['ci95_low']:+.3f}, "
                     f"{r['ci95_high']:+.3f}] p Holm {r['p_holm']:.3g} wins {r['wins']}/20"
                     + (f" lost>3dB {r['lost_3dB']}" if "lost_3dB" in r else ""))
    if not have_e2:
        L += ["", "E2 (Keziou) not finished: Keziou comparisons omitted."]
    (A / f"report_{stamp}.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "validate"
    if cmd == "e1_worker":
        e1_worker(int(sys.argv[2]), sys.argv[3])
    elif cmd == "e2_worker":
        e2_worker(int(sys.argv[2]), sys.argv[3])
    else:
        {"validate": validate, "run_e1": run_e1, "run_e2": run_e2, "checks_e1": checks_e1, "checks_e2": checks_e2,
         "analyze": analyze}[cmd]()
