from pathlib import Path
import csv
import hashlib
import itertools
import json
import platform

import numpy as np
import scipy
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = next(
    (parent for parent in HERE.parents
     if (parent / "article5_2/article5_2/Exp12_bad_copula/results_exp12_bad_copula.csv").is_file()),
    None,
)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(name, rows):
    with (HERE / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_signed_rank_check(difference):
    ranks = stats.rankdata(np.abs(difference))
    assert np.all(difference != 0)
    assert len(set(np.abs(difference))) == len(difference)
    assert np.all(ranks == ranks.astype(int))
    positive = int(ranks[difference > 0].sum())
    total = len(difference) * (len(difference) + 1) // 2
    counts = [0] * (total + 1)
    counts[0] = 1
    for rank in range(1, len(difference) + 1):
        for index in range(total, rank - 1, -1):
            counts[index] += counts[index - rank]
    denominator = 2 ** len(difference)
    assert sum(counts) == denominator
    lower = sum(counts[:positive + 1]) / denominator
    upper = sum(counts[positive:]) / denominator
    return min(1.0, 2 * min(lower, upper))


def holm(pvalues):
    pvalues = np.asarray(pvalues, dtype=float)
    order = np.argsort(pvalues)
    adjusted = np.empty_like(pvalues)
    adjusted[order] = np.minimum(
        1.0, np.maximum.accumulate(pvalues[order] * np.arange(len(pvalues), 0, -1))
    )
    for index in range(len(pvalues)):
        closed = 0.0
        for size in range(1, len(pvalues) + 1):
            for subset in itertools.combinations(range(len(pvalues)), size):
                if index in subset:
                    closed = max(closed, min(1.0, size * min(pvalues[list(subset)])))
        assert np.isclose(adjusted[index], closed, rtol=1e-12, atol=0)
    return adjusted


def main():
    protocol = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
    original_sources_available = ROOT is not None
    for relative, expected in protocol["source_hashes"].items():
        source = ROOT / relative if ROOT is not None else None
        if source is not None and source.exists():
            assert sha256(source) == expected, relative
        else:
            original_sources_available = False

    input_path = HERE / "inputs/results_exp12_bad_copula.csv"
    summary_path = HERE / "inputs/summary_exp12_bad_copula.csv"
    for path in (input_path, summary_path):
        key = "article5_2/article5_2/Exp12_bad_copula/" + path.name
        assert sha256(path) == protocol["source_hashes"][key], path.name

    rows = read_csv(input_path)
    targets = protocol["targets"]
    seeds = protocol["seeds"]
    assert len(rows) == 60
    index = {}
    for row in rows:
        key = (row["Target"], int(row["seed"]))
        assert key not in index, key
        assert row["status"] == "ok", key
        assert np.isfinite(float(row["snr_db"])), key
        index[key] = row
    assert set(index) == set(itertools.product(targets, seeds))

    paired_fields = [
        "scenario_digest", "mixing_condition_number", "N", "D",
        "data_copula_family", "data_copula_param", "data_copula_kendall_tau",
        "num_epochs", "batch_size", "learning_rate", "hidden_dim",
        "torch_seed", "copula_seed",
    ]
    for seed in seeds:
        for field in paired_fields:
            assert len({index[target, seed][field] for target in targets}) == 1, (seed, field)
        assert index["FGM", seed]["N"] == "4000"
        assert index["FGM", seed]["D"] == "2"
        assert all(abs(float(index[target, seed]["model_copula_kendall_tau"]) - 0.2) < 1e-12 for target in targets)
    assert len({index["FGM", seed]["scenario_digest"] for seed in seeds}) == 20

    values = {target: np.array([float(index[target, seed]["snr_db"]) for seed in seeds]) for target in targets}
    archived_summary = {row["Target"]: row for row in read_csv(summary_path)}
    summaries = []
    for target, value in values.items():
        assert np.isclose(value.mean(), float(archived_summary[target]["snr_db_mean"]), atol=1e-9, rtol=0)
        assert np.isclose(value.std(ddof=1), float(archived_summary[target]["snr_db_std"]), atol=1e-9, rtol=0)
        summaries.append({"target": target, "n": len(value), "SNR_dB_mean": value.mean(), "SNR_dB_sd": value.std(ddof=1)})

    tests = []
    differences = []
    for target in ("Gaussian", "AMH"):
        delta = values["FGM"] - values[target]
        contrast = "FGM minus " + target
        se = stats.sem(delta)
        critical = stats.t.ppf(0.975, len(delta) - 1)
        ttest = stats.ttest_rel(values["FGM"], values[target], alternative="two-sided")
        manual_t = float(delta.mean() / se)
        assert np.isclose(ttest.statistic, manual_t, atol=1e-12, rtol=1e-12)
        wilcoxon = stats.wilcoxon(delta, zero_method="wilcox", correction=False, alternative="two-sided", method="exact")
        assert np.isclose(wilcoxon.pvalue, exact_signed_rank_check(delta), rtol=1e-12, atol=0)
        for seed, value in zip(seeds, delta):
            differences.append({"contrast": contrast, "seed": seed, "scenario_digest": index["FGM", seed]["scenario_digest"], "FGM_SNR_dB": index["FGM", seed]["snr_db"], "comparator_SNR_dB": index[target, seed]["snr_db"], "difference_dB": value})
        common = {"contrast": contrast, "n_pairs": len(delta), "mean_difference_dB": delta.mean(), "difference_sd_dB": delta.std(ddof=1), "ci95_pointwise_low": delta.mean() - critical * se, "ci95_pointwise_high": delta.mean() + critical * se, "FGM_wins": int((delta > 0).sum()), "FGM_losses": int((delta < 0).sum()), "ties": int((delta == 0).sum())}
        for label, result in (("paired_t", ttest), ("wilcoxon_exact", wilcoxon)):
            tests.append({**common, "test": label, "statistic": float(result.statistic), "p_raw": float(result.pvalue)})
    adjusted = holm([row["p_raw"] for row in tests])
    for row, value in zip(tests, adjusted):
        row.update(p_holm=float(value), holm_family_size=4, significant_holm_0_05=bool(value < 0.05))

    expected_raw = [4.97e-11, 1.91e-6, 0.054, 0.030]
    assert all(np.isclose(row["p_raw"], expected, rtol=0.02, atol=0) for row, expected in zip(tests, expected_raw))
    for relative, expected in protocol["source_hashes"].items():
        source = ROOT / relative if ROOT is not None else None
        if source is not None and source.exists():
            assert sha256(source) == expected, relative

    write_csv("summary_snr.csv", summaries)
    write_csv("paired_differences.csv", differences)
    write_csv("paired_tests_holm.csv", tests)
    audit = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__, "input_rows": len(rows), "paired_seeds": len(seeds), "scenario_digests_agree_within_seed": True, "training_metadata_agree_within_seed": True, "source_summary_reproduced": True, "nominal_tests_reproduced": True, "exact_wilcoxon_independent_check": True, "holm_closed_bonferroni_check": True, "original_sources_available_and_hash_checked": original_sources_available, "no_training": True, "source_hashes": protocol["source_hashes"], "tests": tests}
    (HERE / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    for row in tests:
        print(f"{row['contrast']}: {row['test']}; delta={row['mean_difference_dB']:.8f}; raw={row['p_raw']:.12g}; Holm={row['p_holm']:.12g}; wins={row['FGM_wins']}/20")


if __name__ == "__main__":
    main()
