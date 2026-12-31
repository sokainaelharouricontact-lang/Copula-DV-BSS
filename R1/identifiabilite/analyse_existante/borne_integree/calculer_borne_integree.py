from __future__ import annotations

import csv
import hashlib
import html
import json
import math
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[3]
CALIBRATION = ROOT / "R1/exp2/r41_finalisation_v2/outputs/delivery/20261209T155950_825556/calibration_candidates.csv"
PREVIOUS = BASE.parent / "outputs/20261210T144727_738066/bornes_calibration_individuelles.json"
THETA0 = 0.9


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summary(values):
    values = np.asarray(values, dtype=float)
    return {"n": len(values), "mean": float(values.mean()), "sample_std": float(values.std(ddof=1)),
            "median": float(np.median(values)), "min": float(values.min()), "max": float(values.max())}


def quadrature_grid(order):
    nodes, weights = np.polynomial.legendre.leggauss(order)
    z = nodes[:, None] * nodes[None, :]
    weights2 = weights[:, None] * weights[None, :] / 4.0
    return z, weights2


def evaluate(theta_hat, z, weights):
    r = 1.0 + THETA0 * z
    q = 1.0 + theta_hat * z
    kl_r_q = float(np.sum(weights * r * (-np.log1p((theta_hat - THETA0) * z / r))))
    chi2_q_r = float(np.sum(weights * ((theta_hat - THETA0) * z) ** 2 / r))
    return kl_r_q, chi2_q_r, 2.0 * kl_r_q + math.log1p(chi2_q_r)


PROOF = """RELECTURE INDEPENDANTE : BORNE INTEGREE DE MAUVAISE SPECIFICATION

R est la copule cible exacte, Q la reference estimee, et P la copule du
separateur selectionne. Supposer Q absolument continue par rapport a R,
chi2(Q||R)<infini, d=KL(R||Q)<infini, et KL(P||Q)<=d+eta, eta>=0.
Le vrai separateur doit etre admissible dans le meme ensemble K que le
separateur selectionne. Aucun rapport de densites borne n'est necessaire.

Pour toute fonction mesurable f bornee, l'inegalite variationnelle DV sous Q
appliquee a f/2, puis Cauchy-Schwarz sous R, donnent successivement
  E_P f <= 2 KL(P||Q)+2 log E_Q exp(f/2),
  E_Q exp(f/2)=E_R[(dQ/dR) exp(f/2)]
              <= sqrt(E_R[(dQ/dR)^2]) sqrt(E_R exp(f)).
Ainsi E_P f-log E_R exp(f)
  <= 2 KL(P||Q)+log(1+chi2(Q||R)).
Prendre le supremum sur f bornee donne directement la finitude de KL(P||R)
et la borne KL(P||R)<=2 KL(P||Q)+log(1+chi2(Q||R)), d'ou
  KL(P||R) <= 2 KL(R||Q)+log(1+chi2(Q||R))+2 eta.

Si |J_tilde(B)-KL(P_B||Q)|<=delta uniformement sur K, et si B_hat dans K
satisfait J_tilde(B_hat)<=inf_K J_tilde+eta, la comparaison au vrai separateur
donne KL(P_Bhat||Q)<=KL(R||Q)+eta+2 delta. La borne devient
  KL(P_Bhat||R) <= 2 KL(R||Q)+log(1+chi2(Q||R))+2 eta+4 delta.
Cela n'etablit ni eta ni delta pour les entrainements DV historiques.

Pour FGM(theta0), z=(1-2u)(1-2v), r=1+theta0*z, q=1+theta_hat*z,
  chi2(Q||R)=(theta_hat-theta0)^2 I(theta0),
  I(a)=integrale z^2/(1+a*z) du dv
      =somme_{k>=0} a^(2k)/(2k+3)^2, |a|<1.
La serie geometrique est uniformement convergente, et les moments impairs
de z sont nuls. Pour N termes, le reste positif est au plus
  a^(2N)/[(2N+3)^2*(1-a^2)].
Ce reste borne l'erreur de troncature en arithmetique exacte, pas les arrondis.

Toutes les valeurs numeriques ci-dessous supposent conditionnellement eta=0
et delta=0. Elles quantifient l'effet de la reference, pas le KL effectivement
atteint par un separateur, et ne constituent pas une garantie de SNR. La
localisation du separateur requiert encore une borne inferieure quantitative
sur le gap d'identification Delta(rayon), non fournie par cette analyse.
Les quadratures 128/256 et la serie controlent la stabilite numerique, sans
fournir un calcul en arithmetique d'intervalles des KL. Cette analyse conserve
les 20 calibrations, y compris celles dont le SNR observe se degrade.
"""


def main():
    started = time.perf_counter()
    input_hashes = {str(path.relative_to(ROOT)): sha256(path) for path in (CALIBRATION, PREVIOUS)}
    with CALIBRATION.open(encoding="utf-8-sig", newline="") as stream:
        calibration = [row for row in csv.DictReader(stream) if row["family"] == "fgm"]
    old = {row["seed"]: row for row in json.loads(PREVIOUS.read_text(encoding="utf-8"))}
    assert len(calibration) == 20 and len(old) == 20
    grids = {order: quadrature_grid(order) for order in (128, 256)}
    integral = {order: float(np.sum(weight * z ** 2 / (1 + THETA0 * z)))
                for order, (z, weight) in grids.items()}
    terms = 256
    series_integral = math.fsum(THETA0 ** (2*k) / (2*k+3) ** 2 for k in range(terms))
    series_remainder_bound = THETA0 ** (2*terms) / ((2*terms+3)**2 * (1-THETA0**2))
    rows = []
    for item in calibration:
        seed, theta_hat = int(item["seed"]), float(item["parameter"])
        assert -1 < theta_hat < 1 and old[seed]["theta_hat"] == theta_hat
        kl128, chi128, bound128 = evaluate(theta_hat, *grids[128])
        kl256, chi256, bound256 = evaluate(theta_hat, *grids[256])
        epsilon = max(abs(math.log((1+theta_hat)/(1+THETA0))),
                      abs(math.log((1-theta_hat)/(1-THETA0))))
        assert math.isclose(epsilon, old[seed]["epsilon_log_density_uniform"], abs_tol=2e-15)
        chi_series = (theta_hat-THETA0)**2 * series_integral
        ratio_endpoints = [(1+theta_hat)/(1+THETA0), (1-theta_hat)/(1-THETA0)]
        rows.append({
            "seed": seed, "theta_hat": theta_hat, "theta_error": theta_hat-THETA0,
            "ratio_q_over_r_min": min(ratio_endpoints), "ratio_q_over_r_max": max(ratio_endpoints),
            "epsilon_uniform_previous": old[seed]["epsilon_log_density_uniform"],
            "old_conditional_bound_2epsilon_eta0": old[seed]["conditional_upper_bound_eta0"],
            "KL_R_Q_128": kl128, "KL_R_Q_256": kl256,
            "chi2_Q_R_128": chi128, "chi2_Q_R_256": chi256, "chi2_Q_R_series256": chi_series,
            "integrated_conditional_bound_eta0_delta0_128": bound128,
            "integrated_conditional_bound_eta0_delta0_256": bound256,
            "bound_refinement_absolute_128_256": abs(bound128-bound256),
            "KL_refinement_absolute_128_256": abs(kl128-kl256),
            "chi2_quadrature_series_absolute_difference": abs(chi256-chi_series),
            "KL_previous_absolute_difference": abs(kl256-old[seed]["KL_true_reference_to_estimated_reference"]),
            "old_bound_over_integrated_bound": old[seed]["conditional_upper_bound_eta0"]/bound256,
            "test_SNR_estimated_minus_exact_archived": old[seed]["test_SNR_estimated_minus_exact"],
            "test_Amari_estimated_minus_exact_archived": old[seed]["test_Amari_estimated_minus_exact"],
            "optimization_eta_certified": False, "uniform_criterion_delta_certified": False,
        })
    rows.sort(key=lambda row: row["seed"])
    quantities = ("epsilon_uniform_previous", "old_conditional_bound_2epsilon_eta0", "KL_R_Q_256",
                  "chi2_Q_R_256", "integrated_conditional_bound_eta0_delta0_256", "old_bound_over_integrated_bound")
    aggregates = {name: summary([row[name] for row in rows]) for name in quantities}
    numerical = {"I_FGM_09_quadrature": integral, "I_FGM_09_series256": series_integral,
                 "series_truncation_error_upper_bound_exact_arithmetic": series_remainder_bound,
                 "I_quadrature128_256_difference": abs(integral[128]-integral[256]),
                 "I_quadrature256_series256_difference": abs(integral[256]-series_integral),
                 "max_bound_refinement_absolute_128_256": max(row["bound_refinement_absolute_128_256"] for row in rows),
                 "max_KL_refinement_absolute_128_256": max(row["KL_refinement_absolute_128_256"] for row in rows),
                 "max_chi2_quadrature_series_absolute_difference": max(row["chi2_quadrature_series_absolute_difference"] for row in rows),
                 "interval_arithmetic_certificate": False}
    assert numerical["max_bound_refinement_absolute_128_256"] < 1e-12
    assert numerical["I_quadrature256_series256_difference"] < 1e-12
    assert all(row["integrated_conditional_bound_eta0_delta0_256"] < row["old_conditional_bound_2epsilon_eta0"] for row in rows)
    out = BASE / "outputs" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    payload = {"target": "FGM(theta0=0.9)", "n": len(rows), "conditional_assumptions": {"eta": 0, "delta": 0},
               "general_bound": "KL(P||R) <= 2 KL(R||Q) + log(1+chi2(Q||R)) + 2 eta + 4 delta",
               "summary": aggregates, "numerical_checks": numerical, "individual": rows}
    (out / "bornes_integrees.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out / "bornes_integrees_individuelles.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    table_header = "seed | theta_hat | epsilon | ancienne borne 2epsilon | nouvelle borne eta=delta=0 | SNR estime-exact archive"
    table_rows = [f"{r['seed']} | {r['theta_hat']:.12g} | {r['epsilon_uniform_previous']:.12g} | "
                  f"{r['old_conditional_bound_2epsilon_eta0']:.12g} | {r['integrated_conditional_bound_eta0_delta0_256']:.12g} | "
                  f"{r['test_SNR_estimated_minus_exact_archived']:.8g}" for r in rows]
    report = PROOF + "\n\nAGREGATS\n" + json.dumps(aggregates, indent=2, ensure_ascii=False)
    report += "\n\nCONTROLES NUMERIQUES\n" + json.dumps(numerical, indent=2, ensure_ascii=False)
    report += "\n\nRESULTATS INDIVIDUELS\n" + table_header + "\n" + "\n".join(table_rows)
    (out / "relecture_et_resultats.txt").write_text(report + "\n", encoding="utf-8")
    (out / "rapport_borne_integree.html").write_text(
        '<!doctype html><html lang="fr"><meta charset="utf-8"><title>Borne intégrée de calibration</title>'
        '<style>body{font:16px/1.5 system-ui;margin:3em;max-width:100em;color:#172438}pre{white-space:pre-wrap;overflow-wrap:anywhere}h1{color:#113e60}</style>'
        '<h1>Borne intégrée de calibration — 20 références FGM</h1><pre>'+html.escape(report)+'</pre></html>', encoding="utf-8")
    hashes_after = {str(path.relative_to(ROOT)): sha256(path) for path in (CALIBRATION, PREVIOUS)}
    assert input_hashes == hashes_after
    audit = {"created_utc": datetime.now(timezone.utc).isoformat(), "python": sys.version,
             "python_executable": sys.executable, "numpy": np.__version__, "platform": platform.platform(),
             "input_SHA256_before": input_hashes, "input_SHA256_after": hashes_after,
             "inputs_unchanged": True, "script_SHA256": sha256(Path(__file__)),
             "threads_requested": {name: os.environ[name] for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")},
             "PYTHONDONTWRITEBYTECODE": os.environ["PYTHONDONTWRITEBYTECODE"], "training_count": 0,
             "GPU_used": False, "elapsed_seconds": time.perf_counter()-started,
             "outputs_SHA256": {path.name: sha256(path) for path in sorted(out.iterdir())}}
    (out / "audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"output": str(out), "summary": aggregates, "numerical_checks": numerical,
                      "elapsed_seconds": audit["elapsed_seconds"], "inputs_unchanged": True}, indent=2))


if __name__ == "__main__":
    main()
