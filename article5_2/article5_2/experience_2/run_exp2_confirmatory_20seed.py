from __future__ import annotations

import argparse
import csv
import hashlib
import platform
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

EXPERIENCE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIENCE_DIR.parent
OUTPUT_DIR = EXPERIENCE_DIR / "outputs"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import torch
except Exception:
    torch = None

from benchmark_utils import (
    build_dependent_sources,
    evaluate_method,
    fgm_theta_limit,
    make_dense_mixing_matrix,
    standardize_with_params,
    whiten_observations_np,
)
from methodes.copula_dv_method import run_copula_dv
from methodes.keziou_method import run_keziou


BASE_RUNS_PATH = OUTPUT_DIR / "exp2_dependent_runs.csv"

INCREMENTAL_PATH = OUTPUT_DIR / "exp2_confirmatory_20seed_incremental.csv"
FINAL_RUNS_PATH = OUTPUT_DIR / "exp2_confirmatory_20seed_runs.csv"
SUMMARY_PATH = OUTPUT_DIR / "exp2_confirmatory_20seed_summary.csv"
DIFFS_PATH = OUTPUT_DIR / "exp2_confirmatory_20seed_differences.csv"
STATS_PATH = OUTPUT_DIR / "exp2_confirmatory_20seed_stats.csv"
README_PATH = OUTPUT_DIR / "exp2_confirmatory_20seed_README.md"

COPULA_METHOD = "Copula DV (FGM theta>0)"
KEZIOU_METHOD = "Keziou 2014 (FGM theta>0)"
METHODS = (COPULA_METHOD, KEZIOU_METHOD)

N_SAMPLES = 4000
N_SRC = 2
SEEDS_REUSED = tuple(range(5))
SEEDS_TO_RUN = tuple(range(5, 20))
ALL_SEEDS = tuple(range(20))
COND_MAX = 15.0
COPULA_THETA = 0.90
WHITEN_DV_INPUT = True
WHITEN_KEZIOU_INPUT = False

KEZIOU_CONFIG = {
    "theta_pair": COPULA_THETA,
    "num_epochs": 30,
    "learning_rate": 1.0,
    "schedule_power": 0.8,
}

COPULA_DV_CONFIG = {
    "num_epochs": 800,
    "lr": 1e-3,
    "batch_size": 1024,
    "hidden_dim": 128,
    "theta_pair": COPULA_THETA,
    "copula_theta_pair": COPULA_THETA,
    "log_every": 200,
    "verbose": False,
}

EXPECTED_OLD_DIFFS = {
    0: 5.8237,
    1: 7.4757,
    2: -0.0873,
    3: 9.9616,
    4: -0.0897,
}

FIELDNAMES = [
    "seed",
    "method",
    "snr_db",
    "mse",
    "abs_corr",
    "amari",
    "runtime_s",
    "success_status",
    "permutation",
    "scenario",
    "preprocess",
    "device",
    "device_name",
    "result_source",
    "scenario_digest",
    "mixing_condition_number",
    "n_samples",
    "n_src",
    "copula_family",
    "copula_param",
    "copula_kendall_tau",
    "num_epochs",
    "batch_size",
    "learning_rate",
    "hidden_dim",
    "torch_seed",
    "copula_seed",
    "error_type",
    "error_message",
    "traceback",
    "wall_time_recorded_at",
]


def ensure_import_path() -> None:
    root = str(PROJECT_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def array_digest(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.shape).encode("ascii"))
        digest.update(str(contiguous.dtype).encode("ascii"))
        digest.update(contiguous.tobytes())
    return digest.hexdigest()[:16]


def make_dependent_scenario(seed: int) -> dict[str, np.ndarray | float | str]:
    rng = np.random.default_rng(int(seed))
    sources = build_dependent_sources(
        N_SAMPLES,
        N_SRC,
        rng,
        copula_theta=float(COPULA_THETA),
    )
    mixing = make_dense_mixing_matrix(N_SRC, rng, cond_max=float(COND_MAX))
    x_raw = (sources @ mixing.T).astype(np.float64)

    x_columns: list[np.ndarray] = []
    scales: list[float] = []
    for col in range(N_SRC):
        x_standard, _, scale = standardize_with_params(x_raw[:, col])
        x_columns.append(x_standard)
        scales.append(scale)

    x_standard = np.column_stack(x_columns).astype(np.float64)
    standardizer = np.diag([1.0 / scale for scale in scales]).astype(np.float64)
    effective_mixing = (standardizer @ mixing).astype(np.float64)

    digest = array_digest(sources, x_standard, effective_mixing)
    return {
        "sources": sources,
        "x_standard": x_standard,
        "mixing": mixing,
        "effective_mixing": effective_mixing,
        "scenario_digest": digest,
        "mixing_condition_number": float(np.linalg.cond(mixing)),
    }


def cpu_name() -> str:
    name = platform.processor() or platform.machine()
    return name or "CPU"


def cuda_name() -> str:
    if torch is None or not torch.cuda.is_available():
        return ""
    try:
        return str(torch.cuda.get_device_name(0))
    except Exception:
        return "CUDA device"


def row_for_failure(
    *,
    seed: int,
    method: str,
    scenario: dict[str, Any],
    preprocess: str,
    result_source: str,
    device: str,
    device_name: str,
    error: BaseException,
) -> dict[str, Any]:
    return {
        "seed": int(seed),
        "method": method,
        "snr_db": np.nan,
        "mse": np.nan,
        "abs_corr": np.nan,
        "amari": np.nan,
        "runtime_s": np.nan,
        "success_status": "failed",
        "permutation": "",
        "scenario": "dependent_fgm",
        "preprocess": preprocess,
        "device": device,
        "device_name": device_name,
        "result_source": result_source,
        "scenario_digest": scenario["scenario_digest"],
        "mixing_condition_number": scenario["mixing_condition_number"],
        "n_samples": N_SAMPLES,
        "n_src": N_SRC,
        "copula_family": "fgm",
        "copula_param": COPULA_THETA,
        "copula_kendall_tau": 2.0 * COPULA_THETA / 9.0,
        "num_epochs": (
            COPULA_DV_CONFIG["num_epochs"]
            if method == COPULA_METHOD
            else KEZIOU_CONFIG["num_epochs"]
        ),
        "batch_size": COPULA_DV_CONFIG["batch_size"] if method == COPULA_METHOD else "",
        "learning_rate": (
            COPULA_DV_CONFIG["lr"]
            if method == COPULA_METHOD
            else KEZIOU_CONFIG["learning_rate"]
        ),
        "hidden_dim": COPULA_DV_CONFIG["hidden_dim"] if method == COPULA_METHOD else "",
        "torch_seed": 42 if method == COPULA_METHOD else "",
        "copula_seed": 1234 if method == COPULA_METHOD else "",
        "error_type": type(error).__name__,
        "error_message": str(error),
        "traceback": traceback.format_exc(limit=8),
        "wall_time_recorded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def row_for_success(
    *,
    seed: int,
    method: str,
    metrics: dict[str, Any],
    result: dict[str, Any],
    scenario: dict[str, Any],
    preprocess: str,
    result_source: str,
    device: str,
    device_name: str,
) -> dict[str, Any]:
    meta = result.get("meta", {}) or {}
    return {
        "seed": int(seed),
        "method": method,
        "snr_db": float(metrics["SNR(dB)"]),
        "mse": float(metrics["MSE"]),
        "abs_corr": float(metrics["|r|"]),
        "amari": float(metrics["Amari"]),
        "runtime_s": float(result["elapsed"]),
        "success_status": "ok",
        "permutation": str(metrics.get("perm", "")),
        "scenario": "dependent_fgm",
        "preprocess": preprocess,
        "device": device,
        "device_name": device_name,
        "result_source": result_source,
        "scenario_digest": scenario["scenario_digest"],
        "mixing_condition_number": scenario["mixing_condition_number"],
        "n_samples": N_SAMPLES,
        "n_src": N_SRC,
        "copula_family": meta.get("copula_family", "fgm"),
        "copula_param": meta.get("copula_param", COPULA_THETA),
        "copula_kendall_tau": meta.get("copula_kendall_tau", 2.0 * COPULA_THETA / 9.0),
        "num_epochs": meta.get("num_epochs", ""),
        "batch_size": meta.get("batch_size", ""),
        "learning_rate": (
            meta.get("learning_rate")
            if meta.get("learning_rate") is not None
            else meta.get("lr", "")
        ),
        "hidden_dim": meta.get("hidden_dim", ""),
        "torch_seed": meta.get("torch_seed", ""),
        "copula_seed": meta.get("copula_seed", ""),
        "error_type": "",
        "error_message": "",
        "traceback": "",
        "wall_time_recorded_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def normalize_reused_row(row: pd.Series) -> dict[str, Any]:
    method = str(row["Method"])
    seed = int(row["seed"])
    device = str(row.get("meta.device", ""))
    if not device or device == "nan":
        device = "cpu" if method == KEZIOU_METHOD else ""
    device_name = str(row.get("meta.device_name", ""))
    if not device_name or device_name == "nan":
        device_name = cuda_name() if device == "cuda" else (cpu_name() if device == "cpu" else "")
    return {
        "seed": seed,
        "method": method,
        "snr_db": float(row["SNR(dB)"]),
        "mse": float(row["MSE"]),
        "abs_corr": float(row["|r|"]),
        "amari": float(row["Amari"]),
        "runtime_s": float(row["time(s)"]),
        "success_status": "ok",
        "permutation": str(row.get("perm", "")),
        "scenario": str(row.get("scenario", "dependent_fgm")),
        "preprocess": str(row.get("preprocess", "")),
        "device": device,
        "device_name": device_name,
        "result_source": str(BASE_RUNS_PATH.name),
        "scenario_digest": "",
        "mixing_condition_number": "",
        "n_samples": N_SAMPLES,
        "n_src": N_SRC,
        "copula_family": str(row.get("meta.copula_family", "fgm")),
        "copula_param": row.get("meta.copula_param", COPULA_THETA),
        "copula_kendall_tau": row.get("meta.copula_kendall_tau", 2.0 * COPULA_THETA / 9.0),
        "num_epochs": row.get("meta.num_epochs", ""),
        "batch_size": row.get("meta.batch_size", ""),
        "learning_rate": (
            row.get("meta.lr", "")
            if method == COPULA_METHOD
            else row.get("meta.learning_rate", "")
        ),
        "hidden_dim": row.get("meta.hidden_dim", ""),
        "torch_seed": row.get("meta.torch_seed", ""),
        "copula_seed": row.get("meta.copula_seed", ""),
        "error_type": "",
        "error_message": "",
        "traceback": "",
        "wall_time_recorded_at": "",
    }


def append_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in FIELDNAMES})


def read_incremental() -> pd.DataFrame:
    if not INCREMENTAL_PATH.exists():
        return pd.DataFrame(columns=FIELDNAMES)
    return pd.read_csv(INCREMENTAL_PATH)


def verify_existing_results() -> tuple[bool, list[str], pd.DataFrame]:
    messages: list[str] = []
    if not BASE_RUNS_PATH.exists():
        return False, [f"Missing base results file: {BASE_RUNS_PATH}"], pd.DataFrame()

    base = pd.read_csv(BASE_RUNS_PATH)
    subset = base[base["Method"].isin(METHODS)].copy()
    required = ["SNR(dB)", "|r|", "MSE", "Amari", "time(s)", "seed", "scenario", "preprocess"]
    ok = True

    for seed in SEEDS_REUSED:
        seed_rows = subset[subset["seed"].astype(int) == seed]
        for method in METHODS:
            method_rows = seed_rows[seed_rows["Method"] == method]
            if len(method_rows) != 1:
                ok = False
                messages.append(f"Expected exactly one reused row for seed {seed}, method {method}; found {len(method_rows)}.")
                continue
            row = method_rows.iloc[0]
            missing = [col for col in required if col not in row.index or pd.isna(row[col]) or str(row[col]) == ""]
            if missing:
                ok = False
                messages.append(f"Seed {seed}, method {method} has missing required fields: {missing}.")

        if all(len(seed_rows[seed_rows["Method"] == method]) == 1 for method in METHODS):
            copula = float(seed_rows[seed_rows["Method"] == COPULA_METHOD].iloc[0]["SNR(dB)"])
            keziou = float(seed_rows[seed_rows["Method"] == KEZIOU_METHOD].iloc[0]["SNR(dB)"])
            diff = copula - keziou
            expected = EXPECTED_OLD_DIFFS[seed]
            if round(diff, 4) != round(expected, 4):
                ok = False
                messages.append(
                    f"Seed {seed} SNR difference mismatch: got {diff:.10f}, expected {expected:.4f}."
                )

    if ok:
        messages.append("Existing seeds 0-4 verified and reused without modification.")
    return ok, messages, subset


def successful_incremental_keys() -> set[tuple[int, str]]:
    frame = read_incremental()
    if frame.empty:
        return set()
    ok_rows = frame[frame["success_status"] == "ok"]
    return {(int(row.seed), str(row.method)) for row in ok_rows.itertuples(index=False)}


def run_one(seed: int, method: str, scenario: dict[str, Any]) -> dict[str, Any]:
    if method == COPULA_METHOD:
        if WHITEN_DV_INPUT:
            x_method, method_mixing, _, _ = whiten_observations_np(
                scenario["x_standard"],
                scenario["effective_mixing"],
            )
            preprocess = "standardized+whitened"
        else:
            x_method = scenario["x_standard"]
            method_mixing = scenario["effective_mixing"]
            preprocess = "standardized"
        device = "cuda" if torch is not None and torch.cuda.is_available() else "cpu"
        device_name = cuda_name() if device == "cuda" else cpu_name()
        try:
            result = run_copula_dv(x_method, scenario["sources"], **COPULA_DV_CONFIG)
            metrics = evaluate_method(method, result["Y"], result["W"], scenario["sources"], method_mixing)
            return row_for_success(
                seed=seed,
                method=method,
                metrics=metrics,
                result=result,
                scenario=scenario,
                preprocess=preprocess,
                result_source=str(INCREMENTAL_PATH.name),
                device=device,
                device_name=device_name,
            )
        except Exception as exc:
            return row_for_failure(
                seed=seed,
                method=method,
                scenario=scenario,
                preprocess=preprocess,
                result_source=str(INCREMENTAL_PATH.name),
                device=device,
                device_name=device_name,
                error=exc,
            )

    if method == KEZIOU_METHOD:
        if WHITEN_KEZIOU_INPUT:
            x_method, method_mixing, _, _ = whiten_observations_np(
                scenario["x_standard"],
                scenario["effective_mixing"],
            )
            preprocess = "standardized+whitened"
        else:
            x_method = scenario["x_standard"]
            method_mixing = scenario["effective_mixing"]
            preprocess = "standardized"
        try:
            result = run_keziou(x_method, **KEZIOU_CONFIG)
            metrics = evaluate_method(method, result["Y"], result["W"], scenario["sources"], method_mixing)
            meta = result.get("meta", {}) or {}
            device = str(meta.get("device", "cuda" if torch is not None and torch.cuda.is_available() else "cpu"))
            device_name = str(meta.get("device_name", cuda_name() if device == "cuda" else cpu_name()))
            return row_for_success(
                seed=seed,
                method=method,
                metrics=metrics,
                result=result,
                scenario=scenario,
                preprocess=preprocess,
                result_source=str(INCREMENTAL_PATH.name),
                device=device,
                device_name=device_name,
            )
        except Exception as exc:
            device = "cuda" if torch is not None and torch.cuda.is_available() else "cpu"
            return row_for_failure(
                seed=seed,
                method=method,
                scenario=scenario,
                preprocess=preprocess,
                result_source=str(INCREMENTAL_PATH.name),
                device=device,
                device_name=cuda_name() if device == "cuda" else cpu_name(),
                error=exc,
            )

    raise ValueError(f"Unknown method: {method}")


def build_final_outputs(base_subset: pd.DataFrame) -> None:
    reused_rows: list[dict[str, Any]] = []
    for _, row in base_subset.iterrows():
        if int(row["seed"]) in SEEDS_REUSED and str(row["Method"]) in METHODS:
            reused_rows.append(normalize_reused_row(row))

    incremental = read_incremental()
    if incremental.empty:
        inc_rows = pd.DataFrame(columns=FIELDNAMES)
    else:
        inc_rows = incremental[incremental["method"].isin(METHODS)].copy()
        inc_rows = inc_rows[inc_rows["seed"].astype(int).isin(SEEDS_TO_RUN)]

    final = pd.concat([pd.DataFrame(reused_rows), inc_rows], ignore_index=True)
    if not final.empty:
        final = final.sort_values(["seed", "method"]).reset_index(drop=True)
    final.to_csv(FINAL_RUNS_PATH, index=False, float_format="%.12g")

    ok_final = final[final["success_status"] == "ok"].copy()
    summary_rows: list[dict[str, Any]] = []
    for method in METHODS:
        subset = ok_final[ok_final["method"] == method]
        row: dict[str, Any] = {
            "method": method,
            "n_success": int(len(subset)),
            "n_total_expected": len(ALL_SEEDS),
        }
        for col in ["snr_db", "mse", "amari", "abs_corr", "runtime_s"]:
            values = subset[col].astype(float).to_numpy()
            row[f"{col}_mean"] = float(np.mean(values)) if len(values) else np.nan
            row[f"{col}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else np.nan
            row[f"{col}_median"] = float(np.median(values)) if len(values) else np.nan
        summary_rows.append(row)
    pd.DataFrame(summary_rows).to_csv(SUMMARY_PATH, index=False, float_format="%.12g")

    diff_rows: list[dict[str, Any]] = []
    for seed in ALL_SEEDS:
        cop = ok_final[(ok_final["seed"].astype(int) == seed) & (ok_final["method"] == COPULA_METHOD)]
        kez = ok_final[(ok_final["seed"].astype(int) == seed) & (ok_final["method"] == KEZIOU_METHOD)]
        if len(cop) == 1 and len(kez) == 1:
            cop_snr = float(cop.iloc[0]["snr_db"])
            kez_snr = float(kez.iloc[0]["snr_db"])
            diff_rows.append(
                {
                    "seed": seed,
                    "copula_snr_db": cop_snr,
                    "keziou_snr_db": kez_snr,
                    "snr_diff_copula_minus_keziou": cop_snr - kez_snr,
                    "winner": COPULA_METHOD if cop_snr > kez_snr else KEZIOU_METHOD,
                    "copula_runtime_s": float(cop.iloc[0]["runtime_s"]),
                    "keziou_runtime_s": float(kez.iloc[0]["runtime_s"]),
                }
            )
    diffs = pd.DataFrame(diff_rows)
    diffs.to_csv(DIFFS_PATH, index=False, float_format="%.12g")

    stats_row = paired_stats(ok_final, diffs)
    pd.DataFrame([stats_row]).to_csv(STATS_PATH, index=False, float_format="%.12g")
    write_readme(final, pd.DataFrame(summary_rows), diffs, stats_row)


def paired_stats(ok_final: pd.DataFrame, diffs: pd.DataFrame) -> dict[str, Any]:
    diff_values = diffs["snr_diff_copula_minus_keziou"].astype(float).to_numpy()
    n = int(len(diff_values))
    mean_diff = float(np.mean(diff_values)) if n else np.nan
    std_diff = float(np.std(diff_values, ddof=1)) if n > 1 else np.nan
    if n > 1 and np.isfinite(std_diff):
        se = std_diff / np.sqrt(n)
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        ci_low = mean_diff - t_crit * se
        ci_high = mean_diff + t_crit * se
        t_res = stats.ttest_rel(
            diffs["copula_snr_db"].astype(float).to_numpy(),
            diffs["keziou_snr_db"].astype(float).to_numpy(),
            alternative="two-sided",
        )
        t_one = stats.ttest_rel(
            diffs["copula_snr_db"].astype(float).to_numpy(),
            diffs["keziou_snr_db"].astype(float).to_numpy(),
            alternative="greater",
        )
        try:
            w_res = stats.wilcoxon(diff_values, alternative="two-sided", zero_method="wilcox")
            wilcoxon_stat = float(w_res.statistic)
            wilcoxon_p = float(w_res.pvalue)
        except Exception:
            wilcoxon_stat = np.nan
            wilcoxon_p = np.nan
        dz = mean_diff / std_diff if std_diff > 0 else np.nan
    else:
        ci_low = ci_high = np.nan
        t_res = t_one = None
        wilcoxon_stat = wilcoxon_p = dz = np.nan

    cop_wins = int(np.sum(diff_values > 0)) if n else 0
    kez_wins = int(np.sum(diff_values < 0)) if n else 0
    ties = int(np.sum(np.isclose(diff_values, 0.0))) if n else 0
    return {
        "n_pairs": n,
        "mean_snr_diff_db": mean_diff,
        "std_snr_diff_db": std_diff,
        "ci95_low_db": float(ci_low),
        "ci95_high_db": float(ci_high),
        "paired_t_statistic_two_sided": np.nan if t_res is None else float(t_res.statistic),
        "paired_t_p_two_sided": np.nan if t_res is None else float(t_res.pvalue),
        "paired_t_statistic_one_sided_greater": np.nan if t_one is None else float(t_one.statistic),
        "paired_t_p_one_sided_greater": np.nan if t_one is None else float(t_one.pvalue),
        "wilcoxon_statistic_two_sided": wilcoxon_stat,
        "wilcoxon_p_two_sided": wilcoxon_p,
        "paired_effect_size_dz": float(dz),
        "copula_wins": cop_wins,
        "keziou_wins": kez_wins,
        "ties": ties,
    }


def write_readme(
    final: pd.DataFrame,
    summary: pd.DataFrame,
    diffs: pd.DataFrame,
    stats_row: dict[str, Any],
) -> None:
    lines = [
        "# Exp. 2 confirmatory 20-seed paired comparison",
        "",
        "This output reuses seeds 0--4 from `exp2_dependent_runs.csv` and adds",
        "seeds 5--19 for Copula-DV BSS and Keziou 2014 only.",
        "",
        f"- Incremental new-run rows: `{INCREMENTAL_PATH.name}`",
        f"- Final paired rows: `{FINAL_RUNS_PATH.name}`",
        f"- Summary: `{SUMMARY_PATH.name}`",
        f"- Seed-level SNR differences: `{DIFFS_PATH.name}`",
        f"- Paired statistics: `{STATS_PATH.name}`",
        "",
        "## Completion",
        "",
    ]
    for method in METHODS:
        count = int(len(final[(final["method"] == method) & (final["success_status"] == "ok")]))
        lines.append(f"- {method}: {count}/20 successful rows")
    lines.extend(
        [
            "",
            "## Statistical result",
            "",
            f"- Mean SNR difference: {stats_row['mean_snr_diff_db']:.6g} dB",
            f"- 95% CI: [{stats_row['ci95_low_db']:.6g}, {stats_row['ci95_high_db']:.6g}] dB",
            f"- Two-sided paired t-test p: {stats_row['paired_t_p_two_sided']:.6g}",
            f"- Two-sided Wilcoxon p: {stats_row['wilcoxon_p_two_sided']:.6g}",
            f"- dz: {stats_row['paired_effect_size_dz']:.6g}",
            f"- Copula-DV wins: {stats_row['copula_wins']}; Keziou wins: {stats_row['keziou_wins']}; ties: {stats_row['ties']}",
            "",
            "## Summary",
            "",
            "```text",
            summary.to_string(index=False),
            "```",
            "",
        ]
    )
    README_PATH.write_text("\n".join(lines), encoding="utf-8")


def run_missing() -> float:
    started = time.perf_counter()
    keys = successful_incremental_keys()
    for seed in SEEDS_TO_RUN:
        scenario = make_dependent_scenario(seed)
        for method in METHODS:
            if (seed, method) in keys:
                print(f"Skipping existing successful row: seed={seed}, method={method}", flush=True)
                continue
            print(f"Running seed={seed}, method={method}", flush=True)
            row = run_one(seed, method, scenario)
            append_row(INCREMENTAL_PATH, row)
            keys.add((seed, method)) if row["success_status"] == "ok" else None
            print(
                f"Saved seed={seed}, method={method}, status={row['success_status']}, "
                f"SNR={row.get('snr_db')}",
                flush=True,
            )
    return time.perf_counter() - started


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--build-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    ensure_import_path()
    if abs(COPULA_THETA) >= fgm_theta_limit(N_SRC):
        raise ValueError("COPULA_THETA is outside the valid FGM range.")

    ok, messages, base_subset = verify_existing_results()
    for message in messages:
        print(message, flush=True)
    if not ok:
        raise RuntimeError("Existing seeds 0-4 failed verification; not running new seeds.")

    args = parse_args()
    if args.verify_only:
        return

    run_elapsed = 0.0
    if not args.build_only:
        run_elapsed = run_missing()
        print(f"New-run phase wall time: {run_elapsed:.2f} s", flush=True)

    build_final_outputs(base_subset)
    print(f"Wrote {FINAL_RUNS_PATH}", flush=True)
    print(f"Wrote {SUMMARY_PATH}", flush=True)
    print(f"Wrote {DIFFS_PATH}", flush=True)
    print(f"Wrote {STATS_PATH}", flush=True)


if __name__ == "__main__":
    main()
