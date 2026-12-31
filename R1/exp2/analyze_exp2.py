from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
EXP = Path(__file__).resolve().parent
R1 = EXP.parent
CODE = R1.parent / "article5_2" / "article5_2"
for p in (str(CODE), str(CODE / "experience_1")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import linear_sum_assignment

from benchmark_utils import evaluate_method, whiten_observations_np, amari_error

OUT = EXP / "outputs"
SEEDS = list(range(20))
EPS = 1e-14


def paths(seed):
    return {
        "data": R1 / "outputs" / "datasets" / f"D2_seed{seed}.npz",
        "copdv_fgm": R1 / "remaining" / "outputs" / "core" / f"theta_D2_seed{seed}_DV_theta0.9_h128_norm1",
        "copdv_ind": R1 / "remaining" / "outputs" / "core" / f"theta_D2_seed{seed}_DV_theta0.0_h128_norm1",
        "keziou": R1 / "outputs" / "runs" / f"D2_seed{seed}_Keziou_full_b1024_h128_lr1.0_p0.8",
    }


def signed_scores(Y, W, S, A):
    m = evaluate_method("x", Y, W, S, A)
    perm = np.asarray(m["perm"], dtype=int)
    Yp = Y[:, perm] - Y[:, perm].mean(0)
    Sc = S - S.mean(0)
    alpha = np.sum(Yp * Sc, 0) / np.sum(Sc * Sc, 0)
    signs = np.sign(alpha)
    consistent = bool(np.all(signs == signs[0]))
    g = signs[0] if abs(alpha[0]) >= abs(alpha[1]) else signs[1]
    snr_c = []
    for i in range(S.shape[1]):
        a_i = abs(alpha[i]) * g
        err = Yp[:, i] - a_i * Sc[:, i]
        snr_c.append(10 * np.log10(np.mean((a_i * Sc[:, i]) ** 2) / (np.mean(err ** 2) + EPS)))
    tau_out = stats.kendalltau(Yp[:, 0], Yp[:, 1])[0]
    return {"SNR": float(m["SNR(dB)"]), "Amari": float(m["Amari"]), "signs_consistent": consistent,
            "SNR_sign_consistent": float(np.mean(snr_c)), "tau_outputs": float(tau_out)}


def decorrelation_floor(X, S, A_eff, n_angles=7200):
    Xw, A_w, Wh, _ = whiten_observations_np(X, A_eff)
    best_am, best_phi = np.inf, None
    Sc = S - S.mean(0)
    for phi in np.linspace(0.0, np.pi, n_angles, endpoint=False):
        c, s = math.cos(phi), math.sin(phi)
        for refl in (1.0, -1.0):
            R = np.array([[c, -s], [refl * s, refl * c]])
            am = amari_error(R, A_w)
            if am < best_am:
                best_am, best_phi = am, (phi, refl)
    c, s = math.cos(best_phi[0]), math.sin(best_phi[0])
    R = np.array([[c, -s], [best_phi[1] * s, best_phi[1] * c]])
    W = R @ Wh
    Y = (X - X.mean(0)) @ W.T
    m = evaluate_method("floor", Y, W, S, A_eff)
    return {"floor_Amari": float(best_am), "floor_SNR": float(m["SNR(dB)"])}


def analytic_floor(rho):
    a, b = 1 / math.sqrt(1 + rho), 1 / math.sqrt(1 - rho)
    return abs(b - a) / (a + b)


def run_baselines(X, S, A_eff, seed):
    from methodes.fastica_method import run_fastica
    from methodes.jade_method import run_jade
    out = {}
    f = run_fastica(X, random_state=seed, max_iter=2000, tol=1e-4, whiten="unit-variance")
    out["FastICA"] = signed_scores(f["Y"], f["W"], S, A_eff)
    j = run_jade(X)
    out["JADE"] = signed_scores(j["Y"], j["W"], S, A_eff)
    return out


def from_states(folder, idx, X, S, A_eff):
    W = np.load(Path(folder) / "states.npz")["W"][idx]
    Y = (X - X.mean(0)) @ W.T
    return signed_scores(Y, W, S, A_eff)


def tau_figure() -> None:
    f = R1 / "remaining" / "outputs" / "tables" / "strong_summary.csv"
    if not f.exists():
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = pd.read_csv(f)
    names = {"DV": "Copula-DV BSS (matched target)", "DV_independence": "Copula-DV BSS (independence target)",
             "FastICA": "FastICA", "JADE": "JADE"}
    styles = {"DV": ("#d95f02", "-"), "DV_independence": ("#7570b3", "--"), "FastICA": ("#1b9e77", ":"),
              "JADE": ("#666666", "-.")}
    fams = {"clayton": "Clayton", "gumbel": "Gumbel", "student_t4": "Student-t (4 df)"}
    for metric, label, fname in (("SNR(dB)_mean", "mean SNR (dB)", "exp2_strong_snr_vs_tau"),
                                 ("Amari_mean", "mean Amari index", "exp2_strong_amari_vs_tau")):
        fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharex=True)
        for i, D in enumerate((2, 5)):
            for j, (fk, fn) in enumerate(fams.items()):
                ax = axes[i, j]
                for m, (col, ls) in styles.items():
                    sub = s[(s.D == D) & (s.family == fk) & (s.method == m)].sort_values("tau")
                    ax.plot(sub.tau, sub[metric], color=col, ls=ls, marker="o", ms=4, label=names[m])
                ax.set_title(f"{fn}, D={D}", fontsize=10)
                ax.grid(alpha=0.3)
                if j == 0:
                    ax.set_ylabel(label)
                if i == 1:
                    ax.set_xlabel("Kendall's tau")
        axes[0, 0].legend(fontsize=7)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(OUT / f"{fname}.{ext}", dpi=200, bbox_inches="tight")
        plt.close(fig)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in SEEDS:
        p = paths(seed)
        d = np.load(p["data"])
        X, S, A = d["X_np"], d["S_np"], d["A_eff_np"]
        rho = float(np.corrcoef(S.T)[0, 1])
        tau_src = float(stats.kendalltau(S[:, 0], S[:, 1])[0])
        rho_s = float(stats.spearmanr(S[:, 0], S[:, 1])[0])
        fl = decorrelation_floor(X, S, A)
        base = {"seed": seed, "rho_sources": rho, "spearman_sources": rho_s, "tau_sources": tau_src,
                "analytic_floor_Amari": analytic_floor(rho), **fl}
        methods = run_baselines(X, S, A, seed)
        methods["Copula-DV BSS (independence target)"] = from_states(p["copdv_ind"], -1, X, S, A)
        methods["Copula-DV BSS (FGM target)"] = from_states(p["copdv_fgm"], -1, X, S, A)
        methods["Keziou 2014 (30 it.)"] = from_states(p["keziou"], 30, X, S, A)
        methods["Keziou 2014 (120 it.)"] = from_states(p["keziou"], -1, X, S, A)
        for name, r in methods.items():
            rows.append({**base, "method": name, **r})
        print(f"seed {seed:2d}: rho={rho:.3f} tau={tau_src:.3f} floor Amari={fl['floor_Amari']:.4f} "
              f"FastICA={methods['FastICA']['Amari']:.4f} CopDV={methods['Copula-DV BSS (FGM target)']['Amari']:.4f}",
              flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "per_seed.csv", index=False)

    order = ["FastICA", "JADE", "Copula-DV BSS (independence target)", "Keziou 2014 (30 it.)",
             "Keziou 2014 (120 it.)", "Copula-DV BSS (FGM target)"]
    summ = df.groupby("method").agg(
        n=("seed", "count"), SNR=("SNR", "mean"), SNR_sd=("SNR", "std"),
        SNR_sign_consistent=("SNR_sign_consistent", "mean"), SNR_sign_consistent_sd=("SNR_sign_consistent", "std"),
        Amari=("Amari", "mean"), Amari_sd=("Amari", "std"),
        signs_consistent=("signs_consistent", "sum"), tau_outputs=("tau_outputs", "mean"),
        below_floor=("Amari", lambda s: int((s.values < df.loc[s.index, "floor_Amari"].values - 1e-4).sum())),
    ).reindex(order)
    summ.to_csv(OUT / "summary.csv")
    sc = df.drop_duplicates("seed")
    v = {
        "rho_mean": f"{sc.rho_sources.mean():.3f}", "rho_sd": f"{sc.rho_sources.std():.3f}",
        "spearman_mean": f"{sc.spearman_sources.mean():.3f}", "tau_mean": f"{sc.tau_sources.mean():.3f}",
        "floor_amari_mean": f"{sc.floor_Amari.mean():.4f}", "floor_amari_sd": f"{sc.floor_Amari.std():.4f}",
        "analytic_floor_mean": f"{sc.analytic_floor_Amari.mean():.4f}",
        "floor_snr_mean": f"{sc.floor_SNR.mean():.2f}", "floor_snr_sd": f"{sc.floor_SNR.std():.2f}",
    }
    for name in order:
        r = summ.loc[name]
        k = name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace(".", "").replace("-", "")
        v[f"{k}_snr"] = f"{r.SNR:.2f} ± {r.SNR_sd:.2f}"
        v[f"{k}_snr_sc"] = f"{r.SNR_sign_consistent:.2f} ± {r.SNR_sign_consistent_sd:.2f}"
        v[f"{k}_amari"] = f"{r.Amari:.4f} ± {r.Amari_sd:.4f}"
        v[f"{k}_signs_ok"] = f"{int(r.signs_consistent)}/{int(r.n)}"
        v[f"{k}_below_floor"] = f"{int(r.below_floor)}/{int(r.n)}"
        v[f"{k}_tau_out"] = f"{r.tau_outputs:.3f}"
    (OUT / "values.json").write_text(json.dumps(v, indent=1, ensure_ascii=False), encoding="utf-8")
    with (OUT / "report.txt").open("w", encoding="utf-8") as f:
        f.write("Sources (20 Exp. 2 scenarios): Pearson rho = %s ± %s, Spearman = %s, Kendall tau = %s\n"
                % (v["rho_mean"], v["rho_sd"], v["spearman_mean"], v["tau_mean"]))
        f.write("Decorrelation floor: best Amari over all separators with uncorrelated outputs = %s ± %s "
                "(analytic symmetric C^-1/2: %s); SNR of this separator = %s ± %s dB\n\n"
                % (v["floor_amari_mean"], v["floor_amari_sd"], v["analytic_floor_mean"], v["floor_snr_mean"],
                   v["floor_snr_sd"]))
        f.write(summ.round(4).to_string())
    tau_figure()
    print((OUT / "report.txt").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
