from __future__ import annotations

import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
EXP = Path(__file__).resolve().parent
R1 = EXP.parent
SRC = R1 / "remaining" / "outputs" / "tables" / "conditioning_every_seed.csv"
OUT = EXP / "outputs"

import numpy as np
import pandas as pd


def spearman(a, b):
    ra, rb = pd.Series(a).rank(), pd.Series(b).rank()
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    c = pd.read_csv(SRC)
    worst_rows, q_rows, r_rows, summ = [], [], [], {}
    for D in sorted(c.D.unique()):
        p = c[c.D == D].pivot_table(index="seed", columns="normalize_rows", values="SNR(dB)")
        p = p.rename(columns={True: "with_norm", False: "without_norm"})
        p["gain_norm"] = p.with_norm - p.without_norm
        k = 5
        w = p.sort_values("without_norm").head(k)
        for s, r in w.iterrows():
            worst_rows.append({"D": D, "seed": s, "SNR_without_norm": r.without_norm, "SNR_with_norm": r.with_norm,
                               "gain_norm": r.gain_norm})
        for arm in ("without_norm", "with_norm"):
            qs = p[arm].quantile([0, .1, .25, .5, .75, .9, 1.0])
            q_rows.append({"D": D, "arm": arm, **{f"q{int(a * 100)}": v for a, v in qs.items()},
                           "mean": p[arm].mean(), "sd": p[arm].std()})
        for norm, g in c[c.D == D].groupby("normalize_rows"):
            r_rows.append({"D": D, "normalize_rows": bool(norm), "n": len(g),
                           "rho_sigma_min_final_vs_SNR": spearman(g.final_sigma_min_B, g["SNR(dB)"]),
                           "rho_max_cond_training_vs_SNR": spearman(g.maximum_condition_B_over_training, g["SNR(dB)"]),
                           "min_sigma_min_over_training": float(g.minimum_sigma_B_over_training.min()),
                           "max_cond_over_training": float(g.maximum_condition_B_over_training.max()),
                           "near_singular_runs": int(g.near_singular_sqrt_eps.sum()),
                           "relative_sigma_below_1e-2_runs": int(g.relative_sigma_below_1e_2.sum())})
        summ[f"D{D}"] = {"worst5_wins_with_norm": int((w.gain_norm > 0).sum()),
                         "worst5_gain_range": [float(w.gain_norm.min()), float(w.gain_norm.max())],
                         "min_without_norm": float(p.without_norm.min()), "min_with_norm": float(p.with_norm.min()),
                         "max_without_norm": float(p.without_norm.max()), "max_with_norm": float(p.with_norm.max())}
    pd.DataFrame(worst_rows).to_csv(OUT / "worst_runs.csv", index=False)
    pd.DataFrame(q_rows).to_csv(OUT / "quantiles.csv", index=False)
    pd.DataFrame(r_rows).to_csv(OUT / "rank_correlations.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    txt = ["WORST RUNS (5 lowest SNR without normalization, paired with the normalized run)",
           pd.DataFrame(worst_rows).round(2).to_string(index=False), "",
           "QUANTILES OF SNR (dB)", pd.DataFrame(q_rows).round(2).to_string(index=False), "",
           "CONDITIONING AND RANK CORRELATIONS WITH SNR", pd.DataFrame(r_rows).round(3).to_string(index=False), "",
           json.dumps(summ, indent=1)]
    (OUT / "report.txt").write_text("\n".join(txt), encoding="utf-8")
    print("\n".join(txt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
