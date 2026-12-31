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
OUT = BASE / "outputs"
LOCK = OUT / "lock.json"
STOP = BASE / "STOP_AFTER_RUN"
sys.path.insert(0, str(R1 / "source_snapshot"))

SEEDS = list(range(20))
THETAS = [0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.99, 0.995, 0.999]
RUN_ORDER = [0.9] + [t for t in THETAS if t != 0.9]
INTERVENTION_THETAS = [0.9, 0.99, 0.995, 0.999]
N = 4000
CLIP = 8.0
CLIP_INTERVENTION = 16.0
DV_UPDATES = 800
LOG_EVERY = 10
KEZIOU_ORIGINAL_ITERS = 30
KEZIOU_MAX_ITERS = 3000
GATE_TOL_DB = 0.05
FAIL_DB = 25.0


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
    files = [Path(__file__), BASE / "protocol.json", R1 / "source_snapshot/experience_2/benchmark_utils.py",
             R1 / "source_snapshot/methodes/copula_dv_method.py", R1 / "source_snapshot/methodes/_copula_utils.py",
             R1 / "source_snapshot/methodes/keziou_method.py"]
    return {str(p.relative_to(R1)).replace("\\", "/"): sha(p) for p in files}


def tag(theta):
    return f"theta{theta:.3f}"


def result_path(theta, seed):
    return OUT / "results" / tag(theta) / f"seed{seed:02d}.json"


def make_case(seed, theta):
    import numpy as np
    from experience_2 import benchmark_utils as bu
    g = np.random.default_rng(seed)
    s = bu.build_dependent_sources(N, 2, g, copula_theta=theta)
    a = bu.make_dense_mixing_matrix(2, g, cond_max=15.0)
    raw = s @ a.T
    sc = [bu.standardize_with_params(raw[:, j]) for j in range(2)]
    x = np.column_stack([v[0] for v in sc])
    sd = np.array([v[2] for v in sc])
    return s, x, a, a / sd[:, None]


def scores(y, w, s, a_eff):
    from experience_2 import benchmark_utils as bu
    m = bu.evaluate_method("", y, w, s, a_eff)
    return {"SNR_dB": m["SNR(dB)"], "Amari": m["Amari"], "abs_r": m["|r|"], "MSE": m["MSE"]}


def dv_loop(xw, theta, clip):
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from methodes import copula_dv_method as dv
    setup = dv.resolve_training_copula(n_src=2, theta_pair=None, copula_theta_pair=None, copula_family="fgm",
                                       copula_param=float(theta), copula_kendall_tau=None)
    device = dv.resolve_device("cuda")
    lr_t, lr_b = dv.resolve_learning_rates(0.001, None, None, None)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    X = torch.tensor(xw.astype(np.float32), dtype=torch.float32, device=device)
    copula_rng = np.random.default_rng(1234)
    net = dv.DVTestFunction(input_dim=2, hidden_dim=128).to(device)
    B = nn.Parameter(torch.eye(2, dtype=torch.float32, device=device))
    opt_T = optim.Adam(net.parameters(), lr=lr_t)
    opt_B = optim.Adam([B], lr=lr_b)
    ms = dv.build_training_milestones(DV_UPDATES, [300])
    sch_T = optim.lr_scheduler.MultiStepLR(opt_T, milestones=list(ms), gamma=0.1)
    sch_B = optim.lr_scheduler.MultiStepLR(opt_B, milestones=list(ms), gamma=0.1)
    fam, par = str(setup["family"]), float(setup["param"])
    n_log = DV_UPDATES // LOG_EVERY
    diag = torch.zeros((n_log, 8), dtype=torch.float32, device=device)
    snaps = torch.zeros((n_log + 1, 2, 2), dtype=torch.float32, device=device)
    snaps[0] = B.detach()
    loss_hist = []
    for epoch in range(DV_UPDATES):
        Xb = dv.sample_batch_torch(X, 1024)
        Yb = (Xb @ B.T).detach()
        Yneg = dv.build_negative_sample_copula(Yb, 2, fam, par, copula_rng)
        Tj = torch.clamp(net(Yb), min=-clip, max=clip).mean()
        Ti = torch.clamp(net(Yneg), min=-clip, max=clip)
        term = dv.clamp_exp_torch(Ti).mean() + dv.EPS
        obj = Tj - torch.log(term)
        opt_T.zero_grad(set_to_none=True)
        (-obj).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt_T.step()
        for p in net.parameters():
            p.requires_grad_(False)
        Xb = dv.sample_batch_torch(X, 1024)
        Yb = Xb @ B.T
        Yneg = dv.build_negative_sample_copula(Yb, 2, fam, par, copula_rng)
        raw_j = net(Yb)
        raw_i = net(Yneg)
        Tj = torch.clamp(raw_j, min=-clip, max=clip).mean()
        Ti = torch.clamp(raw_i, min=-clip, max=clip)
        ex = dv.clamp_exp_torch(Ti)
        term = ex.mean() + dv.EPS
        obj = Tj - torch.log(term)
        opt_B.zero_grad(set_to_none=True)
        obj.backward()
        gnorm = torch.nn.utils.clip_grad_norm_([B], 5.0)
        opt_B.step()
        with torch.no_grad():
            B.div_(torch.linalg.norm(B, dim=1, keepdim=True).clamp_min(1e-6))
        for p in net.parameters():
            p.requires_grad_(True)
        sch_T.step()
        sch_B.step()
        loss_hist.append(float(obj.item()))
        if (epoch + 1) % LOG_EVERY == 0:
            k = (epoch + 1) // LOG_EVERY - 1
            with torch.no_grad():
                diag[k] = torch.stack([(raw_j >= clip).float().mean(), (raw_j <= -clip).float().mean(),
                                       (raw_i >= clip).float().mean(), (raw_i <= -clip).float().mean(),
                                       raw_j.max(), ex.var(), obj.detach(), gnorm.detach().float()])
                snaps[k + 1] = B.detach()
    return (B.detach().cpu().numpy().astype(np.float64), diag.cpu().numpy().astype(np.float64),
            snaps.cpu().numpy().astype(np.float64), np.asarray(loss_hist))


DIAG_COLS = ["pos_at_upper_clip", "pos_at_lower_clip", "ref_at_upper_clip", "ref_at_lower_clip",
             "pos_raw_max", "ref_exp_term_var", "dv_objective", "separator_grad_norm"]


def fit_dv(x, a_eff, theta, clip):
    import torch
    from experience_2 import benchmark_utils as bu
    xw, _, q, _ = bu.whiten_observations_np(x, a_eff)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    b, diag, snaps, loss = dv_loop(xw, theta, clip)
    torch.cuda.synchronize()
    return b @ q, time.perf_counter() - t0, diag, snaps @ q[None, :, :], loss


def check_dv_loop():
    import numpy as np
    from experience_2 import benchmark_utils as bu
    from methodes import copula_dv_method as dv
    out = {}
    for theta in (0.9, 0.999):
        _, x, _, a_eff = make_case(0, theta)
        xw, _, q, _ = bu.whiten_observations_np(x, a_eff)
        r = dv.run_copula_dv(xw, S_np=None, device="cuda", num_epochs=DV_UPDATES, batch_size=1024, hidden_dim=128,
                             lr=0.001, milestones=[300], torch_seed=42, copula_seed=1234, copula_family="fgm",
                             copula_param=theta, return_best=False)
        b, _, _, loss = dv_loop(xw, theta, CLIP)
        d_w = float(np.max(np.abs(np.asarray(r["W"]) - b)))
        d_l = float(np.max(np.abs(np.asarray(r["loss_hist"]) - loss)))
        if d_w > 1e-5 or d_l > 1e-4:
            raise RuntimeError(f"Instrumented Copula-DV loop differs from run_copula_dv (theta {theta}): "
                               f"W {d_w:.3e}, objective {d_l:.3e}")
        out[tag(theta)] = dict(max_W_difference=d_w, max_objective_difference=d_l)
    return out


def keziou_trajectory(x, theta, budget_seconds):
    import numpy as np
    import torch
    from methodes import keziou_method as kz
    dev = torch.device("cuda")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        Xt = torch.as_tensor(np.asarray(x, dtype=np.float64), dtype=torch.float64, device=dev)
        xs = kz._centreduit_t(Xt)
        sig = torch.clamp(torch.std(Xt, dim=0, unbiased=False), min=1e-8)
        B = torch.eye(2, dtype=torch.float64, device=dev)
        y = xs @ B.T
        torch.cuda.synchronize()
        states, elapsed = [np.eye(2) / sig.cpu().numpy()[None, :]], [time.perf_counter() - t0]
        for epoch in range(KEZIOU_MAX_ITERS):
            mu = 1.0 / ((epoch + 1) ** 0.8)
            h = kz._bandwidth_marginal_t(y)
            u = kz._marginal_cdf_t(y, h)
            H = kz._bandwidth_copula_t(u)
            grad = kz._gradient_klm_t(y, xs, h, H, theta_pair=float(theta), copula_family="fgm", copula_param=None)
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
    out = {}
    for theta in (0.9, 0.999):
        _, x, _, _ = make_case(0, theta)
        yo, _, _ = kz._run_keziou_ica_torch(x, theta, copula_family="fgm", num_epochs=30, learning_rate=1.0,
                                            schedule_power=0.8, device="cuda", torch_dtype="float64")
        states, _ = keziou_trajectory(x, theta, budget_seconds=0.0)
        xc = x - x.mean(0)
        y_new = (xc / np.std(x, axis=0)) @ (states[30] * np.std(x, axis=0)[None, :]).T
        diff = float(np.max(np.abs(y_new - yo)))
        if diff > 1e-8:
            raise RuntimeError(f"Instrumented Keziou loop differs from the original (theta {theta}): {diff:.3e}")
        out[tag(theta)] = diff
    return out


def archived_table4():
    vals = {}
    with (R1 / "exp2/outputs/per_seed.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["method"] == "Keziou 2014 (30 it.)":
                vals[("Keziou30", int(r["seed"]))] = float(r["SNR"])
    for s in SEEDS:
        core = R1 / f"remaining/outputs/core/theta_D2_seed{s}_DV_theta0.9_h128_norm1/result.json"
        vals[("CopulaDV", s)] = float(read(core)["final_SNR_dB"])
    return vals


def validate():
    import numpy as np
    rows = []
    mixing = {}
    for theta in THETAS:
        for seed in SEEDS:
            s, x, a, _ = make_case(seed, theta)
            tau_s = float(sum(np.sign(np.subtract.outer(s[:400, 0], s[:400, 0])).ravel()
                              * np.sign(np.subtract.outer(s[:400, 1], s[:400, 1])).ravel()) / (400 * 399))
            rows.append(dict(theta=theta, seed=seed, cond_A=float(np.linalg.cond(a)), sample_kendall_tau_400=tau_s))
            mixing[(theta, seed)] = a
    same_a = all(np.allclose(mixing[(t, s)], mixing[(0.9, s)]) for t in THETAS for s in SEEDS)
    for seed in SEEDS:
        s, x, _, _ = make_case(seed, 0.9)
        with np.load(R1 / f"outputs/datasets/D2_seed{seed}.npz") as d:
            if not (np.allclose(s, d["S_np"], atol=1e-12, rtol=0) and np.allclose(x, d["X_np"], atol=1e-12, rtol=0)):
                raise RuntimeError(f"Generator does not reproduce Table 4 at seed {seed}.")
    ref = archived_table4()
    if len(ref) != 40:
        raise RuntimeError("Archived Table 4 values incomplete.")
    files = code_files()
    if LOCK.exists():
        if read(LOCK)["files"] != files:
            raise RuntimeError("Lock differs from current files; do not edit after validation.")
        print("Lock already present and unchanged.")
    else:
        write_new(LOCK, dict(utc=utc(), files=files, mixing_identical_across_theta=same_a, cases=rows))
        print("Protocol frozen:", LOCK)
    print("Generator reproduces the Table 4 datasets at theta = 0.9 for all 20 seeds.")
    print("Mixing matrix identical across theta for each seed:", same_a,
          "(the FGM sampler uses rejection, so the mixing drawn after it can change with theta;"
          " comparisons across theta are therefore unpaired)" if not same_a else "")
    print(f"{len(THETAS)} theta values x {len(SEEDS)} seeds; intervention at {INTERVENTION_THETAS}.")
    print("VALIDATE OK - no training performed.")


def worker(theta):
    import numpy as np
    import torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    ref = archived_table4() if theta == 0.9 else None
    for seed in SEEDS:
        rp = result_path(theta, seed)
        if rp.exists():
            continue
        if STOP.exists():
            print("STOP_AFTER_RUN present: stopping.", flush=True)
            return
        try:
            torch.cuda.empty_cache()
            s, x, a, a_eff = make_case(seed, theta)
            xc = x - x.mean(0)
            w_dv, t_dv, diag, snaps, loss = fit_dv(x, a_eff, theta, CLIP)
            dv = dict(scores(xc @ w_dv.T, w_dv, s, a_eff), seconds=t_dv)
            traj = [dict(update=LOG_EVERY * k, **scores(xc @ snaps[k].T, snaps[k], s, a_eff))
                    for k in range(len(snaps))]
            states, elapsed = keziou_trajectory(x, theta, budget_seconds=t_dv)
            k_match = max(i for i, t in enumerate(elapsed) if t <= t_dv)
            w30, wm = states[KEZIOU_ORIGINAL_ITERS], states[k_match]
            kz30 = dict(scores(xc @ w30.T, w30, s, a_eff), seconds=float(elapsed[KEZIOU_ORIGINAL_ITERS]),
                        iterations=KEZIOU_ORIGINAL_ITERS)
            kzm = dict(scores(xc @ wm.T, wm, s, a_eff), seconds=float(elapsed[k_match]), iterations=int(k_match))
            rec = dict(utc=utc(), theta=theta, kendall_tau=2 * theta / 9, seed=seed, status="ok",
                       CopulaDV=dv, Keziou30=kz30, Keziou_matched_time=kzm,
                       keziou_total_iterations=int(len(states) - 1),
                       CopulaDV_diagnostics=dict(columns=DIAG_COLS, every=LOG_EVERY, values=diag),
                       CopulaDV_trajectory=traj)
            if ref is not None:
                d1 = dv["SNR_dB"] - ref[("CopulaDV", seed)]
                d2 = kz30["SNR_dB"] - ref[("Keziou30", seed)]
                rec["table4_gate"] = dict(CopulaDV_difference_dB=d1, Keziou30_difference_dB=d2)
                if abs(d1) > GATE_TOL_DB or abs(d2) > GATE_TOL_DB:
                    STOP.touch(exist_ok=True)
                    write_new(OUT / "errors" / f"gate_{tag(theta)}_seed{seed:02d}.json", rec)
                    raise RuntimeError(f"Table 4 not reproduced at seed {seed}: DV {d1:+.3f} dB, Keziou {d2:+.3f} dB")
            if theta in INTERVENTION_THETAS:
                w16, t16, diag16, snaps16, _ = fit_dv(x, a_eff, theta, CLIP_INTERVENTION)
                rec["CopulaDV_clip16"] = dict(scores(xc @ w16.T, w16, s, a_eff), seconds=t16)
                rec["CopulaDV_clip16_diagnostics"] = dict(columns=DIAG_COLS, every=LOG_EVERY, values=diag16)
            np.savez_compressed(_mk(rp.parent) / f"seed{seed:02d}_states.npz", keziou_states=states,
                                keziou_elapsed=elapsed, W_dv=w_dv, dv_snapshots=snaps, dv_objective=loss)
            write_new(rp, rec)
            msg = (f"{utc()} theta {theta:.3f} seed {seed:2d} | DV {dv['SNR_dB']:6.2f} dB {t_dv:5.1f} s "
                   f"clip {diag[-10:, 0].mean():.3f} | Kz30 {kz30['SNR_dB']:6.2f} dB {kz30['seconds']:5.1f} s | "
                   f"Kz@time {kzm['SNR_dB']:6.2f} dB ({k_match} it.)")
            if "CopulaDV_clip16" in rec:
                msg += f" | DV clip16 {rec['CopulaDV_clip16']['SNR_dB']:6.2f} dB"
            if ref is not None:
                msg += f" | Table 4 diff {rec['table4_gate']['CopulaDV_difference_dB']:+.3f}/" \
                       f"{rec['table4_gate']['Keziou30_difference_dB']:+.3f}"
            print(msg, flush=True)
        except Exception:
            STOP.touch(exist_ok=True)
            p = OUT / "errors" / f"{tag(theta)}_seed{seed:02d}.json"
            if not p.exists():
                write_new(p, dict(utc=utc(), traceback=traceback.format_exc()))
            raise


def checks():
    import torch
    if "RTX 2060" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Expected the RTX 2060 used for Table 4.")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    write_new(OUT / "loop_checks.json", dict(utc=utc(), copula_dv=check_dv_loop(), keziou=check_keziou_loop()))
    print("Instrumented Copula-DV and Keziou loops identical to the original functions.", flush=True)


def run():
    if not LOCK.exists() or read(LOCK)["files"] != code_files():
        raise RuntimeError("Run 'validate' first, and do not edit files after it.")
    if STOP.exists():
        raise RuntimeError("STOP_AFTER_RUN present: remove it explicitly before resuming.")
    if not (OUT / "loop_checks.json").exists():
        print("--- equivalence checks (fresh process)", flush=True)
        r = subprocess.run([sys.executable, "-B", "-u", str(Path(__file__)), "checks"])
        if r.returncode != 0:
            raise RuntimeError("Equivalence checks failed. Nothing was run.")
    for theta in RUN_ORDER:
        if all(result_path(theta, s).exists() for s in SEEDS):
            continue
        print(f"--- theta/theta_max = {theta} (fresh process)", flush=True)
        r = subprocess.run([sys.executable, "-B", "-u", str(Path(__file__)), "worker", repr(theta)])
        if r.returncode != 0 or STOP.exists():
            raise RuntimeError(f"Worker for theta = {theta} stopped. See outputs/errors.")
    print("RUN COMPLETE. Next: analyze")


def analyze():
    import numpy as np
    from scipy import stats
    R = {(t, s): read(result_path(t, s)) for t in THETAS for s in SEEDS}
    A = _mk(OUT / "analysis")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")

    def v(t, m, key="SNR_dB"):
        return np.array([R[(t, s)][m][key] for s in SEEDS], dtype=float)

    def ci(d):
        se = d.std(ddof=1) / math.sqrt(len(d))
        q = stats.t.ppf(0.975, len(d) - 1)
        return d.mean() - q * se, d.mean() + q * se

    def holm(rows):
        order = np.argsort([r["p"] for r in rows])
        run_max = 0.0
        for i, idx in enumerate(order):
            run_max = max(run_max, min(1.0, (len(rows) - i) * rows[idx]["p"]))
            rows[idx]["p_holm"] = run_max

    def clip_share(t, key="CopulaDV_diagnostics", rows=slice(-10, None)):
        return np.array([np.asarray(R[(t, s)][key]["values"])[rows, 0].mean() for s in SEEDS])

    methods = ("CopulaDV", "Keziou30", "Keziou_matched_time")
    summary = []
    for t in THETAS:
        for m in methods:
            snr = v(t, m)
            summary.append(dict(theta=t, tau=2 * t / 9, method=m, SNR_mean=snr.mean(), SNR_sd=snr.std(ddof=1),
                                SNR_min=snr.min(), below_25dB=int((snr < FAIL_DB).sum()),
                                abs_r_mean=v(t, m, "abs_r").mean(), abs_r_sd=v(t, m, "abs_r").std(ddof=1),
                                MSE_mean=v(t, m, "MSE").mean(), MSE_sd=v(t, m, "MSE").std(ddof=1),
                                Amari_mean=v(t, m, "Amari").mean(), Amari_sd=v(t, m, "Amari").std(ddof=1),
                                seconds_mean=v(t, m, "seconds").mean(), seconds_sd=v(t, m, "seconds").std(ddof=1),
                                iterations_median=float(np.median(v(t, m, "iterations"))) if m != "CopulaDV" else 800.0))
    primary = []
    for t in THETAS:
        for m in ("Keziou30", "Keziou_matched_time"):
            d = v(t, "CopulaDV") - v(t, m)
            lo, hi = ci(d)
            primary.append(dict(theta=t, contrast=f"CopulaDV - {m}", mean=d.mean(), ci95_low=lo, ci95_high=hi,
                                p=float(stats.ttest_1samp(d, 0).pvalue), wins=int((d > 0).sum())))
    holm(primary)
    second = []
    for t in THETAS:
        if t == 0.9:
            continue
        a, b = v(t, "CopulaDV"), v(0.9, "CopulaDV")
        second.append(dict(theta=t, contrast="CopulaDV(theta) - CopulaDV(0.9)", mean=a.mean() - b.mean(),
                           p=float(stats.ttest_ind(a, b, equal_var=False).pvalue)))
    holm(second)
    diagn = []
    all_clip, all_snr = [], []
    for t in THETAS:
        c_end, c_early = clip_share(t), clip_share(t, rows=slice(0, 30))
        snr = v(t, "CopulaDV")
        all_clip += list(c_end)
        all_snr += list(snr)
        fail = snr < FAIL_DB
        diagn.append(dict(theta=t, clip_share_last100=c_end.mean(), clip_share_first300=c_early.mean(),
                          clip_share_failed=c_end[fail].mean() if fail.any() else float("nan"),
                          clip_share_ok=c_end[~fail].mean() if (~fail).any() else float("nan"),
                          n_failed=int(fail.sum())))
    rho, p_rho = stats.spearmanr(all_clip, all_snr)
    inter = []
    for t in INTERVENTION_THETAS:
        d = v(t, "CopulaDV_clip16") - v(t, "CopulaDV")
        lo, hi = ci(d)
        inter.append(dict(theta=t, contrast="clip16 - clip8", mean=d.mean(), ci95_low=lo, ci95_high=hi,
                          p=float(stats.ttest_1samp(d, 0).pvalue), wins=int((d > 0).sum()),
                          clip16_SNR_mean=v(t, "CopulaDV_clip16").mean(),
                          clip16_below_25dB=int((v(t, "CopulaDV_clip16") < FAIL_DB).sum()),
                          clip16_share_last100=clip_share(t, "CopulaDV_clip16_diagnostics").mean()))
    holm(inter)
    gate = [R[(0.9, s)]["table4_gate"] for s in SEEDS]
    for name, rows in (("summary", summary), ("primary_contrasts", primary), ("theta_vs_0.9", second),
                       ("clip_diagnostics", diagn), ("clip_intervention", inter)):
        with (A / f"{name}_{stamp}.csv").open("x", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    L = [f"Exp. 7, FGM strength, D = 2, N = 4000, 20 seeds - {utc()}",
         "Table 4 reproduction at theta = 0.9, max |difference|: Copula-DV "
         f"{max(abs(g['CopulaDV_difference_dB']) for g in gate):.4f} dB, Keziou 30 "
         f"{max(abs(g['Keziou30_difference_dB']) for g in gate):.4f} dB", ""]
    for r in summary:
        L.append(f"theta {r['theta']:.3f} tau {r['tau']:.3f} {r['method']:20s} SNR {r['SNR_mean']:6.2f} +/- "
                 f"{r['SNR_sd']:5.2f} (min {r['SNR_min']:6.2f}, <25 dB {r['below_25dB']:2d}) | Amari "
                 f"{r['Amari_mean']:.4f} | {r['seconds_mean']:6.2f} s | {r['iterations_median']:.0f} it.")
    L += ["", "Primary contrasts (Holm over 20):"]
    for r in primary:
        L.append(f"theta {r['theta']:.3f} {r['contrast']:32s} {r['mean']:+6.2f} [{r['ci95_low']:+.2f}, "
                 f"{r['ci95_high']:+.2f}] p Holm {r['p_holm']:.3g} wins {r['wins']}/20")
    L += ["", "Copula-DV versus theta = 0.9 (Welch, Holm over 9):"]
    for r in second:
        L.append(f"theta {r['theta']:.3f} {r['mean']:+6.2f} dB p Holm {r['p_holm']:.3g}")
    L += ["", "Critic saturation (share of recovered-batch outputs at the +clip bound):"]
    for r in diagn:
        L.append(f"theta {r['theta']:.3f} last 100 upd. {r['clip_share_last100']:.4f} | first 300 "
                 f"{r['clip_share_first300']:.4f} | failed runs {r['clip_share_failed']:.4f} "
                 f"(n={r['n_failed']}) | other runs {r['clip_share_ok']:.4f}")
    L.append(f"Spearman(clip share, final SNR) over all runs: rho = {rho:.3f}, p = {p_rho:.3g}")
    L += ["", "Intervention, critic clip 16 versus 8 (Holm over 4):"]
    for r in inter:
        L.append(f"theta {r['theta']:.3f} {r['mean']:+6.2f} [{r['ci95_low']:+.2f}, {r['ci95_high']:+.2f}] "
                 f"p Holm {r['p_holm']:.3g} wins {r['wins']}/20 | clip16 SNR {r['clip16_SNR_mean']:.2f}, "
                 f"<25 dB {r['clip16_below_25dB']}, share at bound {r['clip16_share_last100']:.4f}")
    (A / f"report_{stamp}.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "validate"
    if cmd == "worker":
        worker(float(sys.argv[2]))
    else:
        {"validate": validate, "checks": checks, "run": run, "analyze": analyze}[cmd]()
