from __future__ import annotations

import json
import math
import string
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exp1_lib as L

import numpy as np
import pandas as pd
from scipy import stats

OUT = HERE / "outputs" / "analysis"
TAB = OUT / "tables"
FIG = OUT / "figures"
REND = HERE / "outputs" / "rendered"
TPL = HERE / "templates"
REF = "Copula-DV BSS (theta=0)"
METRICS = ["SNR(dB)", "|r|", "MSE", "Amari", "SIR(dB)", "SIR_min(dB)", "cond(W)", "sigma_min(W_rownorm)",
           "cond(G)", "cond(G_rownorm)", "time_outer(s)"]
LATEX_NAME = {"Copula-DV BSS (theta=0)": r"Copula-DV BSS ($\theta=0$)", "Keziou 2014 (30 it.)": "Keziou 2014 (30 it.)",
              "Keziou 2014 (120 it.)": "Keziou 2014 (120 it.)"}


def _cond_rownorm_gain(r: dict, protocol: dict, cache: dict) -> float:
    W = r.get("W")
    if W is None or r.get("status") != "ok":
        return float("nan")
    key = (int(r["D"]), r["profile"], int(r["seed"]))
    if key not in cache:
        cache[key] = L.make_scenario(protocol["N"], key[0], protocol["profiles"][key[1]]["indices"][str(key[0])],
                                     key[2], protocol["cond_max"])
    sc = cache[key]
    A_in = sc["A_std"] if r.get("input") == "std" else sc["A_white"]
    G = np.asarray(W, dtype=float) @ A_in
    G = G / (np.linalg.norm(G, axis=1, keepdims=True) + 1e-14)
    return float(np.linalg.cond(G))


def load_runs() -> pd.DataFrame:
    protocol = L.load_protocol()
    cache = {}
    rows = []
    for p in sorted(L.RUNS_DIR.rglob("*.json")):
        if ".error_" in p.name:
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        r["cond(G_rownorm)"] = _cond_rownorm_gain(r, protocol, cache)
        r.pop("W", None)
        r.pop("traceback", None)
        r.pop("environment", None)
        meta = r.pop("meta", {}) or {}
        bw = r.pop("bandwidths", None)
        if bw:
            r["h_marginal_mean"] = float(np.mean(bw["h_marginal"]))
            r["H_copula_mean"] = float(np.mean(bw["H_copula"]))
        r["meta_device"] = meta.get("device", "")
        r["perm"] = str(r.get("perm", ""))
        r["profile_indices"] = str(r.get("profile_indices", ""))
        rows.append(r)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for m in METRICS:
        if m not in df:
            df[m] = np.nan
    return df


def fmt(x, nd=2):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{x:.{nd}f}"


def fmt_ms(series, nd=2):
    s = pd.Series(series).dropna()
    if s.empty:
        return "n/a"
    return f"{s.mean():.{nd}f} ± {s.std(ddof=1) if len(s) > 1 else 0.0:.{nd}f}"


def fmt_p(p):
    if p is None or not np.isfinite(p):
        return "n/a"
    return f"{p:.2e}" if p < 1e-3 else f"{p:.3f}"


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    idx = np.argsort(np.where(ok, p, np.inf))
    m = ok.sum()
    running = 0.0
    for rank, i in enumerate(idx[:m]):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out


def paired(df, a, b, metric, keys):
    A = df[df.method == a].set_index(keys)[metric]
    B = df[df.method == b].set_index(keys)[metric]
    j = pd.concat([A.rename("a"), B.rename("b")], axis=1).dropna()
    n = len(j)
    res = {"n": n, "mean_a": np.nan, "mean_b": np.nan, "mean_diff": np.nan, "ci_low": np.nan, "ci_high": np.nan,
           "p_t": np.nan, "p_w": np.nan, "wins": 0, "losses": 0, "ties": 0, "dz": np.nan}
    if n < 2:
        return res
    d = (j.a - j.b).to_numpy()
    sd = d.std(ddof=1)
    se = sd / math.sqrt(n)
    tcrit = stats.t.ppf(0.975, n - 1)
    res.update(mean_a=j.a.mean(), mean_b=j.b.mean(), mean_diff=d.mean(), ci_low=d.mean() - tcrit * se,
               ci_high=d.mean() + tcrit * se, wins=int((d > 0).sum()), losses=int((d < 0).sum()),
               ties=int((d == 0).sum()), dz=d.mean() / sd if sd > 0 else np.nan)
    if sd > 0:
        res["p_t"] = float(stats.ttest_rel(j.a, j.b).pvalue)
    if np.any(d != 0):
        res["p_w"] = float(stats.wilcoxon(j.a, j.b).pvalue)
    return res


def replication_check(df):
    rows = []
    rep = df[(df.block == "replication") & (df.status == "ok")]
    if rep.empty or not L.ORIGINAL_RESULTS.exists():
        return pd.DataFrame(rows)
    orig = pd.read_csv(L.ORIGINAL_RESULTS)
    name_map = {"FastICA": "FastICA", "JADE": "JADE", "RADICAL": "RADICAL", "Keziou 2014 (30 it.)": "Keziou 2014",
                "ANICA-linear": "ANICA-linear", "DDICA": "DDICA", "GB-ICA": "GB-ICA",
                "Copula-DV BSS (theta=0)": "Copula DV (theta=0)"}
    for _, r in rep.iterrows():
        on = name_map.get(r.method)
        if on is None:
            continue
        o = orig[(orig.Method == on) & (orig.seed == r.seed)]
        if o.empty:
            continue
        o = o.iloc[0]
        rows.append({"method": r.method, "seed": r.seed, "SNR_published": o["SNR(dB)"], "SNR_new": r["SNR(dB)"],
                     "abs_diff_SNR": abs(o["SNR(dB)"] - r["SNR(dB)"]), "Amari_published": o["Amari"],
                     "Amari_new": r["Amari"], "time_published": o["time(s)"], "time_new": r["time_outer(s)"]})
    out = pd.DataFrame(rows)
    dv = rep[rep.method == "DV-ICA"]
    if not dv.empty and L.ORIGINAL_DV8000_SUMMARY.exists():
        s = pd.read_csv(L.ORIGINAL_DV8000_SUMMARY).iloc[0]
        out = pd.concat([out, pd.DataFrame([{"method": "DV-ICA (mean of 5 seeds)", "seed": -1,
                                             "SNR_published": s["SNR(dB)_mean"], "SNR_new": dv["SNR(dB)"].mean(),
                                             "abs_diff_SNR": abs(s["SNR(dB)_mean"] - dv["SNR(dB)"].mean()),
                                             "Amari_published": s["Amari_mean"], "Amari_new": dv["Amari"].mean(),
                                             "time_published": s["time(s)_mean"],
                                             "time_new": dv["time_outer(s)"].mean()}])])
    return out


def summaries(df):
    ok = df[df.status == "ok"]
    agg = {m: ["mean", "std", "median", "min", "max"] for m in METRICS}
    by_cell = ok.groupby(["block", "D", "profile", "method"]).agg(agg)
    by_cell.columns = [f"{a}_{b}" for a, b in by_cell.columns]
    counts = df.groupby(["block", "D", "profile", "method"]).status.agg(
        n_ok=lambda s: int((s == "ok").sum()), n_error=lambda s: int((s != "ok").sum()))
    by_cell = by_cell.join(counts, how="outer").reset_index()
    main = ok[ok.block == "main"]
    pooled = main.groupby(["D", "method"]).agg(agg)
    pooled.columns = [f"{a}_{b}" for a, b in pooled.columns]
    pooled = pooled.join(df[df.block == "main"].groupby(["D", "method"]).status.agg(
        n_ok=lambda s: int((s == "ok").sum()), n_error=lambda s: int((s != "ok").sum())), how="outer").reset_index()
    return by_cell, pooled


def tests(df, protocol):
    ok = df[(df.status == "ok") & (df.block == "main")]
    rows = []
    for D in sorted(ok.D.unique()):
        cells = [(p, ok[(ok.D == D) & (ok.profile == p)], ["seed"]) for p in sorted(ok[ok.D == D].profile.unique())]
        cells.append(("pooled", ok[ok.D == D], ["profile", "seed"]))
        for prof, sub, keys in cells:
            others = [m for m in protocol["methods"] if m != REF and m in set(sub.method)]
            for metric in ("SNR(dB)", "Amari", "SIR(dB)"):
                block_rows = []
                for m in others:
                    r = paired(sub, REF, m, metric, keys)
                    r.update(D=D, profile=prof, metric=metric, method=m)
                    block_rows.append(r)
                ph_t = holm([r["p_t"] for r in block_rows])
                ph_w = holm([r["p_w"] for r in block_rows])
                for r, a, b in zip(block_rows, ph_t, ph_w):
                    r["p_t_holm"], r["p_w_holm"] = a, b
                rows += block_rows
    cols = ["D", "profile", "metric", "method", "n", "mean_a", "mean_b", "mean_diff", "ci_low", "ci_high", "dz",
            "p_t", "p_t_holm", "p_w", "p_w_holm", "wins", "losses", "ties"]
    return pd.DataFrame(rows, columns=cols)


def equivalence(df, protocol):
    eq = protocol["statistics"]["equivalence"]
    margin = float(eq["margin_db"])
    ok = df[(df.status == "ok") & (df.block == "main")]
    rows = []
    for D in sorted(ok.D.unique()):
        for prof in sorted(ok[ok.D == D].profile.unique()) + ["pooled"]:
            sub = ok[ok.D == D] if prof == "pooled" else ok[(ok.D == D) & (ok.profile == prof)]
            keys = ["profile", "seed"] if prof == "pooled" else ["seed"]
            A = sub[sub.method == eq["comparison"][0]].set_index(keys)["SNR(dB)"]
            B = sub[sub.method == eq["comparison"][1]].set_index(keys)["SNR(dB)"]
            j = pd.concat([A.rename("a"), B.rename("b")], axis=1).dropna()
            if len(j) < 3:
                continue
            d = (j.a - j.b).to_numpy()
            n, mu, se = len(d), d.mean(), d.std(ddof=1) / math.sqrt(len(d))
            t90 = stats.t.ppf(0.95, n - 1)
            p_low = 1 - stats.t.cdf((mu + margin) / se, n - 1)
            p_up = stats.t.cdf((mu - margin) / se, n - 1)
            rows.append({"D": D, "profile": prof, "n": n, "mean_diff": mu, "ci90_low": mu - t90 * se,
                         "ci90_high": mu + t90 * se, "margin": margin, "p_tost": max(p_low, p_up),
                         "equivalent": bool(max(p_low, p_up) < protocol["statistics"]["alpha"])})
    return pd.DataFrame(rows)


def mean_ranks(df):
    ok = df[(df.status == "ok") & (df.block == "main")].copy()
    if ok.empty:
        return pd.DataFrame()
    ok["rank"] = ok.groupby(["D", "profile", "seed"])["SNR(dB)"].rank(ascending=False, method="average")
    return ok.groupby(["D", "method"])["rank"].agg(["mean", "std"]).reset_index()


def timing(df):
    ok = df[df.status == "ok"]
    gpu = ok[(ok.block == "main") & (ok.profile == "A") & (ok.seed.isin([0, 1, 2]))]
    cpu = ok[ok.block == "cpu_timing"]
    g = gpu.groupby(["D", "method"]).agg(time_gpu_median=("time_outer(s)", "median"),
                                         device_gpu_block=("device", lambda s: "/".join(sorted(set(s)))))
    c = cpu.groupby(["D", "method"]).agg(time_cpu_median=("time_outer(s)", "median"),
                                         snr_cpu_mean=("SNR(dB)", "mean"))
    return g.join(c, how="outer").reset_index()


def critic_complexity():
    rows = []
    try:
        sys.path.insert(0, str(L.CODE_DIR))
        from methodes.copula_dv_method import DVTestFunction
        from methodes.gb_ica_method import MINE_Net
        from methodes.anica_method import build_discriminator
        import torch
    except Exception as exc:
        return pd.DataFrame([{"error": repr(exc)}])

    def count(mod):
        return int(sum(p.numel() for p in mod.parameters()))

    def port_net(d):
        import torch
        layers = []
        for j in range(7):
            layers.append(torch.nn.Linear(d if j == 0 else 64, 64))
        return torch.nn.ModuleList(layers)

    for M in (2, 3, 5, 8, 10):
        rows.append({"M": M, "Copula-DV BSS / DV-ICA critic (3x128 ReLU)": count(DVTestFunction(M, 128)),
                     "GB-ICA MINE critic (7x64)": count(MINE_Net(input_dim=M, hidden_dim=64, num_layers=7))
                     if M == 2 else count(port_net(M)),
                     "ANICA-linear discriminator (64)": count(build_discriminator(M, 64)),
                     "DDICA (kernel estimator, no critic)": 0,
                     "linear separator B (M x M)": M * M})
    return pd.DataFrame(rows)


def latex_main(pooled, ranks, protocol):
    lines = [r"\begin{table}[H]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\renewcommand{\arraystretch}{1.1}",
             r"\caption{Independent-source reference benchmark (revised Exp.~1). Mean $\pm$ standard deviation "
             r"over three source profiles $\times$ 20 paired seeds (60 runs per method and dimension). "
             r"$\bar G$ is the row-normalized global gain $WA$; its condition number equals 1 for a perfect separator. "
             r"With independent unit-variance sources and no noise, the SIR coincides with the scale-aligned SNR and is not repeated. "
             r"Time is the median wall-clock time on the RTX~2060 for torch methods and on the CPU for FastICA, JADE and RADICAL.}",
             r"\label{tab:exp1_independent_revised}",
             r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{clccccc}", r"\toprule",
             r"$D$ & Method & SNR (dB) & Amari index & mean rank & $\mathrm{cond}(\bar G)$ (max) & Time (s) \\",
             r"\midrule"]
    for D in sorted(pooled.D.unique()):
        sub = pooled[pooled.D == D].set_index("method")
        best_snr = sub["SNR(dB)_mean"].max()
        best_am = sub["Amari_mean"].min()
        for m in protocol["methods"]:
            if m not in sub.index or not np.isfinite(sub.loc[m, "SNR(dB)_mean"]):
                continue
            r = sub.loc[m]
            rk = ranks[(ranks.D == D) & (ranks.method == m)]
            snr = f"${r['SNR(dB)_mean']:.2f} \\pm {r['SNR(dB)_std']:.2f}$"
            am = f"${r['Amari_mean']:.4f} \\pm {r['Amari_std']:.4f}$"
            if r["SNR(dB)_mean"] == best_snr:
                snr = r"$\mathbf{" + snr.strip("$") + "}$"
            if r["Amari_mean"] == best_am:
                am = r"$\mathbf{" + am.strip("$") + "}$"
            lines.append(f"{D} & {LATEX_NAME.get(m, m)} & {snr} & "
                         f"{am} & {rk['mean'].iloc[0]:.2f} & {r['cond(G_rownorm)_max']:.2f} & {r['time_outer(s)_median']:.3g} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", "}", r"\end{table}"]
    return "\n".join(lines)


def latex_profiles(by_cell, protocol):
    main = by_cell[by_cell.block == "main"]
    profs = sorted(main.profile.unique())
    Ds = sorted(int(d) for d in main.D.unique())
    lines = [r"\begin{table}[H]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{Revised Exp.~1: SNR (dB) per source-generating profile, mean $\pm$ standard deviation over 20 paired seeds.}",
             r"\label{tab:exp1_profiles}",
             r"\begin{tabular}{l" + "c" * (len(Ds) * len(profs)) + "}", r"\toprule",
             " & " + " & ".join([f"\\multicolumn{{{len(profs)}}}{{c}}{{$D={D}$}}" for D in Ds]) + r" \\",
             "Method & " + " & ".join([f"Profile {p}" for p in profs] * len(Ds)) + r" \\", r"\midrule"]
    for m in protocol["methods"]:
        cells = []
        for D in Ds:
            for p in profs:
                r = main[(main.D == D) & (main.profile == p) & (main.method == m)]
                cells.append("n/a" if r.empty or not np.isfinite(r["SNR(dB)_mean"].iloc[0]) else
                             f"${r['SNR(dB)_mean'].iloc[0]:.2f} \\pm {r['SNR(dB)_std'].iloc[0]:.2f}$")
        lines.append(f"{LATEX_NAME.get(m, m)} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def latex_tests(tst, eqv):
    lines = [r"\begin{table}[H]", r"\centering", r"\scriptsize", r"\setlength{\tabcolsep}{3pt}",
             r"\caption{Revised Exp.~1: paired SNR differences, Copula-DV BSS ($\theta=0$) minus each method, "
             r"pooled over profiles and seeds ($n=60$ per dimension). $p$-values are Holm-corrected over the nine comparisons of each dimension.}",
             r"\label{tab:exp1_paired}", r"\begin{tabular}{clcccc}", r"\toprule",
             r"$D$ & Compared method & Mean diff. (dB) [95\% CI] & $p_t$ (Holm) & $p_W$ (Holm) & wins/losses \\",
             r"\midrule"]
    sub = tst[(tst.profile == "pooled") & (tst.metric == "SNR(dB)")]
    for D in sorted(sub.D.unique()):
        for _, r in sub[sub.D == D].iterrows():
            lines.append(f"{D} & {LATEX_NAME.get(r.method, r.method)} & ${r.mean_diff:.2f}$ [${r.ci_low:.2f}, {r.ci_high:.2f}$] & "
                         f"{fmt_p(r.p_t_holm)} & {fmt_p(r.p_w_holm)} & {r.wins}/{r.losses} \\\\")
        e = eqv[(eqv.D == D) & (eqv.profile == "pooled")]
        if not e.empty:
            e = e.iloc[0]
            lines.append(f"{D} & \\multicolumn{{5}}{{l}}{{TOST vs DV-ICA, margin $\\pm{e.margin:.0f}$ dB: 90\\% CI "
                         f"[${e.ci90_low:.2f}, {e.ci90_high:.2f}$], $p={fmt_p(e.p_tost)}$ "
                         f"({'equivalent' if e.equivalent else 'equivalence not shown'})}} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def latex_timing(tm, protocol):
    Ds = sorted(int(d) for d in tm.D.unique())
    lines = [r"\begin{table}[H]", r"\centering", r"\scriptsize",
             r"\caption{Revised Exp.~1: median wall-clock time (s) of the same scenarios (profile A, seeds 0--2) "
             r"executed with the GPU configuration of the paper and with every method on the same CPU "
             f"({protocol['cpu_threads']} threads).}}",
             r"\label{tab:exp1_timing}", r"\begin{tabular}{l" + "cc" * len(Ds) + "}", r"\toprule",
             " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{$D={D}$}}" for D in Ds) + r" \\",
             "Method & " + " & ".join(["GPU config. & common CPU"] * len(Ds)) + r" \\", r"\midrule"]
    for m in protocol["methods"]:
        cells = []
        for D in Ds:
            r = tm[(tm.D == D) & (tm.method == m)]
            g = r.time_gpu_median.iloc[0] if not r.empty else np.nan
            c = r.time_cpu_median.iloc[0] if not r.empty and "time_cpu_median" in r else np.nan
            cells += [fmt(g, 3) if m not in L.CPU_ONLY else fmt(g, 3) + "$^{\\dagger}$", fmt(c, 3)]
        lines.append(f"{LATEX_NAME.get(m, m)} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", f"\\multicolumn{{{1 + 2 * len(Ds)}}}{{l}}"+ r"{\footnotesize $^{\dagger}$ CPU implementation in both columns.}\\",
              r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def latex_critic(cc):
    if "error" in cc:
        return "% critic complexity unavailable: " + str(cc["error"].iloc[0])
    cols = [c for c in cc.columns if c != "M"]
    lines = [r"\begin{table}[H]", r"\centering", r"\scriptsize",
             r"\caption{Number of trainable parameters of the critic/discriminator of each neural method as a function of the number of sources $M$.}",
             r"\label{tab:critic_complexity}", r"\resizebox{\textwidth}{!}{%",
             r"\begin{tabular}{c" + "c" * len(cols) + "}", r"\toprule",
             "$M$ & " + " & ".join(cols) + r" \\", r"\midrule"]
    for _, r in cc.iterrows():
        lines.append(f"{int(r.M)} & " + " & ".join(f"{int(r[c]):,}".replace(",", "\\,") for c in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", "}", r"\end{table}"]
    return "\n".join(lines)


def figures(df, protocol):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    ok = df[(df.status == "ok") & (df.block == "main")]
    if ok.empty:
        return
    methods = [m for m in protocol["methods"] if m in set(ok.method)]
    short = {m: m.replace("Copula-DV BSS (theta=0)", "Copula-DV BSS\n(θ=0)").replace("Keziou 2014 ", "Keziou\n")
             for m in methods}
    Ds = sorted(ok.D.unique())
    fig, axes = plt.subplots(1, len(Ds), figsize=(6.5 * len(Ds), 4.2), squeeze=False)
    for ax, D in zip(axes[0], Ds):
        data = [ok[(ok.D == D) & (ok.method == m)]["SNR(dB)"].to_numpy() for m in methods]
        bp = ax.boxplot(data, patch_artist=True, showfliers=True)
        for patch, m in zip(bp["boxes"], methods):
            patch.set_facecolor("#d95f02" if m == REF else "#c6dbef")
        ax.set_xticks(range(1, len(methods) + 1))
        ax.set_xticklabels([short[m] for m in methods], rotation=60, ha="right", fontsize=7)
        ax.set_ylabel("SNR (dB)")
        ax.set_title(f"Independent sources, D={D} (3 profiles × 20 seeds)")
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"exp1_snr_boxplots.{ext}", dpi=200)
    plt.close(fig)

    tm = timing(df)
    if not tm.empty and "time_cpu_median" in tm:
        fig, axes = plt.subplots(1, len(Ds), figsize=(6.5 * len(Ds), 4.4), squeeze=False)
        for ax, D in zip(axes[0], Ds):
            sub = tm[tm.D == D].set_index("method").reindex(methods)
            x = np.arange(len(methods))
            ax.bar(x - 0.2, sub.time_gpu_median, 0.4, label="paper configuration (GPU for torch methods)")
            ax.bar(x + 0.2, sub.time_cpu_median, 0.4, label="all methods on the same CPU")
            ax.set_yscale("log")
            ax.set_xticks(x)
            ax.set_xticklabels([short[m] for m in methods], rotation=60, ha="right", fontsize=7)
            ax.set_ylabel("median wall-clock time (s)")
            ax.set_title(f"Runtime, D={D}")
            ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=2, frameon=False)
            ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(FIG / f"exp1_runtime_gpu_cpu.{ext}", dpi=200, bbox_inches="tight")
        plt.close(fig)


def build_values(df, by_cell, pooled, tst, eqv, ranks, tm, rep, cc, kb):
    v = {}
    ok = df[df.status == "ok"] if not df.empty else df
    v["n_fits_ok"] = int((df.status == "ok").sum()) if not df.empty else 0
    v["n_fits_error"] = int((df.status != "ok").sum()) if not df.empty else 0
    for D in (2,):
        for m, slug in L.METHOD_SLUGS.items():
            sub = ok[(ok.block == "main") & (ok.D == D) & (ok.method == m)] if not ok.empty else ok
            key = f"D{D}_{slug}"
            v[f"{key}_snr"] = fmt_ms(sub["SNR(dB)"]) if not sub.empty else "n/a"
            v[f"{key}_sir"] = fmt_ms(sub["SIR(dB)"]) if not sub.empty else "n/a"
            v[f"{key}_amari"] = fmt_ms(sub["Amari"], 4) if not sub.empty else "n/a"
            v[f"{key}_condw"] = fmt(sub["cond(W)"].median()) if not sub.empty else "n/a"
            v[f"{key}_condw_max"] = fmt(sub["cond(W)"].max()) if not sub.empty else "n/a"
            v[f"{key}_condg_med"] = fmt(sub["cond(G_rownorm)"].median(), 3) if not sub.empty else "n/a"
            v[f"{key}_condg_max"] = fmt(sub["cond(G_rownorm)"].max(), 3) if not sub.empty else "n/a"
            v[f"{key}_min_snr"] = fmt(sub["SNR(dB)"].min()) if not sub.empty else "n/a"
            v[f"{key}_sigmin_min"] = fmt(sub["sigma_min(W_rownorm)"].min(), 3) if not sub.empty else "n/a"
            v[f"{key}_n"] = int(len(sub))
            for prof in ("A", "B", "C"):
                sp = sub[sub.profile == prof] if not sub.empty else sub
                v[f"D{D}_{prof}_{slug}_snr"] = fmt_ms(sp["SNR(dB)"]) if not sp.empty else "n/a"
            r = ranks[(ranks.D == D) & (ranks.method == m)] if not ranks.empty else ranks
            v[f"{key}_rank"] = fmt(r["mean"].iloc[0]) if not r.empty else "n/a"
            t = tm[(tm.D == D) & (tm.method == m)] if not tm.empty else tm
            v[f"{key}_tgpu"] = fmt(t["time_gpu_median"].iloc[0], 3) if not t.empty and "time_gpu_median" in t else "n/a"
            v[f"{key}_tcpu"] = fmt(t["time_cpu_median"].iloc[0], 3) if not t.empty and "time_cpu_median" in t else "n/a"
            if m != REF and not tst.empty:
                s = tst[(tst.D == D) & (tst.profile == "pooled") & (tst.metric == "SNR(dB)") & (tst.method == m)]
                if not s.empty:
                    s = s.iloc[0]
                    v[f"D{D}_vs_{slug}_diff"] = fmt(s.mean_diff)
                    v[f"D{D}_vs_{slug}_ci"] = f"[{fmt(s.ci_low)}, {fmt(s.ci_high)}]"
                    v[f"D{D}_vs_{slug}_pt"] = fmt_p(s.p_t_holm)
                    v[f"D{D}_vs_{slug}_pw"] = fmt_p(s.p_w_holm)
                    v[f"D{D}_vs_{slug}_wins"] = f"{s.wins}/{s.n}"
        e = eqv[(eqv.D == D) & (eqv.profile == "pooled")] if not eqv.empty else eqv
        if not e.empty:
            e = e.iloc[0]
            v[f"D{D}_tost_ci90"] = f"[{fmt(e.ci90_low)}, {fmt(e.ci90_high)}]"
            v[f"D{D}_tost_p"] = fmt_p(e.p_tost)
            v[f"D{D}_tost_result"] = "equivalent within ±3 dB" if e.equivalent else "equivalence within ±3 dB not established"
        k30 = ok[(ok.block == "main") & (ok.D == D) & (ok.method == "Keziou 2014 (30 it.)")] if not ok.empty else ok
        k120 = ok[(ok.block == "main") & (ok.D == D) & (ok.method == "Keziou 2014 (120 it.)")] if not ok.empty else ok
        if not k30.empty and not k120.empty:
            r = paired(ok[(ok.block == "main") & (ok.D == D)], "Keziou 2014 (120 it.)", "Keziou 2014 (30 it.)",
                       "SNR(dB)", ["profile", "seed"])
            v[f"D{D}_kez120_minus_30"] = fmt(r["mean_diff"])
            v[f"D{D}_kez120_minus_30_ci"] = f"[{fmt(r['ci_low'])}, {fmt(r['ci_high'])}]"
        if not kb.empty:
            sb = kb[(kb.D == D)]
            v[f"D{D}_kez_h"] = fmt(sb.h_marginal_mean.mean(), 3) if not sb.empty else "n/a"
            v[f"D{D}_kez_H"] = fmt(sb.H_copula_mean.mean(), 3) if not sb.empty else "n/a"
    if not rep.empty:
        per_seed = rep[rep.seed >= 0]
        v["repl_max_abs_diff_snr"] = fmt(per_seed.abs_diff_SNR.max(), 3)
        v["repl_n_identical"] = f"{int((per_seed.abs_diff_SNR < 1e-6).sum())}/{len(per_seed)}"
        v["repl_n_within_0p5db"] = f"{int((per_seed.abs_diff_SNR < 0.5).sum())}/{len(per_seed)}"
    if not cc.empty and "error" not in cc:
        for _, r in cc.iterrows():
            M = int(r.M)
            v[f"crit_copdv_M{M}"] = f"{int(r['Copula-DV BSS / DV-ICA critic (3x128 ReLU)']):,}"
            v[f"crit_gbica_M{M}"] = f"{int(r['GB-ICA MINE critic (7x64)']):,}"
            v[f"crit_anica_M{M}"] = f"{int(r['ANICA-linear discriminator (64)']):,}"
    return v


def render_templates(values):
    REND.mkdir(parents=True, exist_ok=True)

    class _Tpl(string.Template):
        delimiter = "$"
        idpattern = r"[A-Za-z0-9_]+"

    for tpl in sorted(TPL.glob("*.tpl")):
        text = tpl.read_text(encoding="utf-8")
        is_tex = tpl.stem.endswith(".tex")
        vals = {k: (str(x).replace("±", r"$\pm$") if is_tex else str(x)) for k, x in values.items()}
        out = _Tpl(text).safe_substitute(vals)
        (REND / tpl.stem).write_text(out, encoding="utf-8")


def main() -> int:
    protocol = L.load_protocol()
    for d in (OUT, TAB, FIG):
        d.mkdir(parents=True, exist_ok=True)
    df = load_runs()
    if df.empty:
        print("No results yet.")
        cc = critic_complexity()
        cc.to_csv(OUT / "critic_complexity.csv", index=False)
        (TAB / "table_critic_complexity.tex").write_text(latex_critic(cc), encoding="utf-8")
        values = build_values(pd.DataFrame(columns=["status"]), None, None, pd.DataFrame(), pd.DataFrame(),
                              pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), cc, pd.DataFrame())
        (OUT / "values.json").write_text(json.dumps(values, indent=1, ensure_ascii=False), encoding="utf-8")
        render_templates(values)
        return 0
    df.to_csv(OUT / "runs.csv", index=False)
    rep = replication_check(df)
    rep.to_csv(OUT / "replication_check.csv", index=False)
    by_cell, pooled = summaries(df)
    by_cell.to_csv(OUT / "summary_by_cell.csv", index=False)
    pooled.to_csv(OUT / "summary_pooled_main.csv", index=False)
    tst = tests(df, protocol)
    tst.to_csv(OUT / "paired_tests.csv", index=False)
    eqv = equivalence(df, protocol)
    eqv.to_csv(OUT / "equivalence_dvica.csv", index=False)
    ranks = mean_ranks(df)
    ranks.to_csv(OUT / "mean_ranks.csv", index=False)
    tm = timing(df)
    tm.to_csv(OUT / "timing_gpu_cpu.csv", index=False)
    cc = critic_complexity()
    cc.to_csv(OUT / "critic_complexity.csv", index=False)
    kcols = ["block", "D", "profile", "seed", "method", "h_marginal_mean", "H_copula_mean"]
    kb = df[df.method.str.startswith("Keziou") & (df.status == "ok")] if "h_marginal_mean" in df else pd.DataFrame()
    if not kb.empty:
        kb = kb[kcols]
        kb.to_csv(OUT / "keziou_bandwidths.csv", index=False)
        kb = kb[kb.block == "main"]
    if not pooled.empty and not ranks.empty:
        (TAB / "table_exp1_main.tex").write_text(latex_main(pooled, ranks, protocol), encoding="utf-8")
        (TAB / "table_exp1_profiles.tex").write_text(latex_profiles(by_cell, protocol), encoding="utf-8")
    if not tst.empty:
        (TAB / "table_exp1_paired.tex").write_text(latex_tests(tst, eqv), encoding="utf-8")
    if not tm.empty:
        (TAB / "table_exp1_timing.tex").write_text(latex_timing(tm, protocol), encoding="utf-8")
    (TAB / "table_critic_complexity.tex").write_text(latex_critic(cc), encoding="utf-8")
    figures(df, protocol)
    values = build_values(df, by_cell, pooled, tst, eqv, ranks, tm, rep, cc, kb if isinstance(kb, pd.DataFrame) else pd.DataFrame())
    (OUT / "values.json").write_text(json.dumps(values, indent=1, ensure_ascii=False), encoding="utf-8")
    render_templates(values)
    print(f"Fits ok: {values['n_fits_ok']}, errors: {values['n_fits_error']}")
    print("Analysis written to", OUT)
    print("Rendered response drafts in", REND)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
