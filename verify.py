import csv
import hashlib
import json
import sys
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def read(name, **criteria):
    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as stream:
        return [r for r in csv.DictReader(stream)
                if all(r[k] == str(v) for k, v in criteria.items())]


def check(name, group, key, n, expected):
    values = [float(x[key]) for x in group]
    if len(values) != n or abs(mean(values) - expected) > 0.00501:
        raise ValueError((name, len(values), mean(values), expected))
    print(f"{name:38s} n={n:3d}  mean={mean(values):.5f}  SD={stdev(values):.5f}")


def verify():
    check("Table 3 / independence", read("Exp01/individual_results.csv",
          method="Copula-DV BSS (theta=0)"), "SNR(dB)", 60, 44.83)
    path = "Exp02/Table4/table4_reporting_float32.csv"
    dv = read(path, method="Copula-DV BSS (FGM target)")
    check("Table 4 / FGM", dv, "SNR(dB)", 20, 39.96)
    kz = {x["seed"]: float(x["SNR(dB)"]) for x in read(path, method="Keziou 2014 (30 it.)")}
    gains = [float(x["SNR(dB)"]) - kz[x["seed"]] for x in dv]
    if round(mean(gains), 2) != 5.23 or sum(x > 0 for x in gains) != 16:
        raise ValueError("Table 4 pairing")
    check("Table 5 / full model", read("Exp03/inputs/ablation_results.csv",
          Variant="Full method"), "snr_db", 20, 39.96)
    check("Table 6 / Gaussian", read("Exp04/table6_statistics/inputs/results_exp12_bad_copula.csv",
          Target="Gaussian"), "snr_db", 20, 26.56)
    check("Table 7 / N=1000", read("Exp05/individual_results.csv", method="dv",
          endpoint="fixed", N=1000), "SNR(dB)", 20, 34.53)
    for d, score in [(2, 51.61), (10, 17.85)]:
        check(f"Table 8 / D={d}", read("Exp06/final_results.csv", D=d, method="DV"),
              "SNR_dB", 20, score)
    check("Table 9 / theta=0", read("Exp07/individual.csv", endpoint="DV800",
          part="fgm", level="0.0"), "SNR_dB", 20, 39.92)
    strong = read("Exp07/paired_tests.csv", test_family="strong_primary_SNR_dB")
    if len(strong) != 18 or min(float(x["difference_mean"]) for x in strong) <= 0:
        raise ValueError("S7 strong dependence")
    check("Table 10 / Gaussian", read("Exp08/exp8_evidence_final/individual_endpoints.csv",
          method="CopulaDV", family="gaussian", kind="fixed_updates"), "SNR_dB", 80, 33.34)
    check("Table 11 / speech, SI-SDR", read("Exp09/audio_speech_evidence_final/individual_results.csv",
          method="DV_calibration", condition="speech_shared_gain", endpoint="fixed"),
          "SI_SDR_dB", 10, 62.92)
    for d, scores in [(3, [39.90, 33.80, 40.67]), (6, [27.83, 26.28, 24.84])]:
        for scenario, score in zip(["clayton_055", "clayton_070", "quadratic"], scores):
            data = read("Exp10/dependence_aware_evidence/individual_results.csv",
                        D=d, method="dv", scenario=scenario, split="fitting")
            check(f"Table 12 / D={d}, {scenario}", [x for x in data if x["seed"] != "1912241000"],
                  "SNR_dB", 19, score)
    calibration = json.loads((RESULTS / "T1/t1_calibration_reference_bounds.json").read_text(encoding="utf8"))["individual"]
    if len(calibration) != 20 or abs(mean(v["integrated_conditional_bound_eta0_delta0_256"] for v in calibration) - 0.000507473) > 1e-9:
        raise ValueError("T1 reference bounds")
    for variant, score in [("calibration", 41.08), ("jointFGM", 36.88), ("jointAIC", 30.07)]:
        check("S4 / " + variant, read("Exp04/estimation/estimated_final_parameters.csv",
              D=2, variant=variant), "SNR(dB)", 20, score)
    frozen = read("T2/summary.csv", reference="shared_rank", batch=4096)
    off = [x for x in frozen if x["context"] != "true"]
    if len(off) != 9 or min(float(x["cosine_with_KL"]) for x in off) <= 0:
        raise ValueError("Note T2, Section T2.10")
    if abs(mean(float(x["RMSE_vs_KL"]) for x in off) - .171736) > 1e-6:
        raise ValueError("Note T2, KL discrepancy")
    print("All selected numerical checks passed.")


if __name__ == "__main__":
    verify()
    if "--files" in sys.argv:
        with (ROOT / "manifest.csv").open(encoding="utf8", newline="") as stream:
            for item in csv.DictReader(stream):
                if hashlib.sha256((ROOT / item["path"]).read_bytes()).hexdigest() != item["sha256"]:
                    raise ValueError(item["path"])
        print("File integrity verified.")
