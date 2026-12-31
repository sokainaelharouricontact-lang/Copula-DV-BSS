from __future__ import annotations

import argparse
import hashlib
import logging
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


EXPERIMENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
sys.dont_write_bytecode = True

import config_exp12 as cfg
from experience_2.benchmark_utils import (
    build_dependent_sources,
    evaluate_method,
    fgm_theta_limit,
    make_dense_mixing_matrix,
    standardize_with_params,
    whiten_observations_np,
)
from methodes._copula_utils import (
    copula_parameter_label,
    resolve_copula_parameter,
)
from methodes.copula_dv_method import run_copula_dv


LOGGER = logging.getLogger("exp12_bad_copula")
TARGET_ORDER = {"FGM": 0, "Gaussian": 1, "AMH": 2}


def configure_utf8_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


def configure_logging(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.setLevel(logging.INFO)
    LOGGER.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    LOGGER.addHandler(file_handler)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    LOGGER.addHandler(stream_handler)


def array_digest(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.shape).encode("ascii"))
        digest.update(str(contiguous.dtype).encode("ascii"))
        digest.update(contiguous.tobytes())
    return digest.hexdigest()[:16]


def make_dependent_fgm_scenario(
    seed: int,
    n_samples: int,
    *,
    copula_theta: float = cfg.DATA_COPULA_THETA,
    cond_max: float = cfg.COND_MAX,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    sources = build_dependent_sources(
        int(n_samples),
        cfg.DIMENSION,
        rng,
        copula_theta=float(copula_theta),
    )
    mixing = make_dense_mixing_matrix(cfg.DIMENSION, rng, cond_max=float(cond_max))
    x_raw = (sources @ mixing.T).astype(np.float64)

    x_columns: list[np.ndarray] = []
    scales: list[float] = []
    for col in range(cfg.DIMENSION):
        x_standard, _, scale = standardize_with_params(x_raw[:, col])
        x_columns.append(x_standard)
        scales.append(scale)

    x_standard = np.column_stack(x_columns).astype(np.float64)
    standardizer = np.diag([1.0 / scale for scale in scales]).astype(np.float64)
    effective_mixing = (standardizer @ mixing).astype(np.float64)

    if cfg.WHITEN_INPUT:
        x_method, method_mixing, _, _ = whiten_observations_np(
            x_standard,
            effective_mixing,
        )
    else:
        x_method, method_mixing = x_standard, effective_mixing

    return {
        "sources": sources,
        "x_method": x_method,
        "mixing": mixing,
        "method_mixing": method_mixing,
    }


def mean_absolute_output_correlation(y_estimated: np.ndarray) -> float:
    corr = np.corrcoef(y_estimated, rowvar=False)
    upper = np.triu_indices(corr.shape[0], k=1)
    return float(np.mean(np.abs(corr[upper])))


def build_target_grid(data_tau: float) -> tuple[dict[str, Any], ...]:
    fgm_param, fgm_tau = resolve_copula_parameter(
        "fgm",
        cfg.DIMENSION,
        param=float(cfg.DATA_COPULA_THETA),
    )
    gaussian_param, gaussian_tau = resolve_copula_parameter(
        "gaussian",
        cfg.DIMENSION,
        kendall_tau=float(data_tau),
    )
    amh_param, amh_tau = resolve_copula_parameter(
        "amh",
        cfg.DIMENSION,
        kendall_tau=float(data_tau),
    )
    return (
        {
            "Target": "FGM",
            "target_status": "correct",
            "model_copula_family": "fgm",
            "model_copula_param": float(fgm_param),
            "model_copula_kendall_tau": float(fgm_tau),
        },
        {
            "Target": "Gaussian",
            "target_status": "wrong",
            "model_copula_family": "gaussian",
            "model_copula_param": float(gaussian_param),
            "model_copula_kendall_tau": float(gaussian_tau),
        },
        {
            "Target": "AMH",
            "target_status": "wrong",
            "model_copula_family": "amh",
            "model_copula_param": float(amh_param),
            "model_copula_kendall_tau": float(amh_tau),
        },
    )


def run_one_target(
    scenario: dict[str, np.ndarray],
    seed: int,
    target: dict[str, Any],
    *,
    n_samples: int,
    num_epochs: int,
    data_tau: float,
) -> dict[str, Any]:
    started = time.perf_counter()
    row: dict[str, Any] = {
        "Target": str(target["Target"]),
        "target_status": str(target["target_status"]),
        "seed": int(seed),
        "N": int(n_samples),
        "D": int(cfg.DIMENSION),
        "data_copula_family": cfg.DATA_COPULA_FAMILY,
        "data_copula_param_name": copula_parameter_label(cfg.DATA_COPULA_FAMILY),
        "data_copula_param": float(cfg.DATA_COPULA_THETA),
        "data_copula_kendall_tau": float(data_tau),
        "model_copula_family": str(target["model_copula_family"]),
        "model_copula_param_name": copula_parameter_label(
            str(target["model_copula_family"])
        ),
        "model_copula_param": float(target["model_copula_param"]),
        "model_copula_kendall_tau": float(target["model_copula_kendall_tau"]),
        "num_epochs": int(num_epochs),
        "batch_size": int(cfg.BATCH_SIZE),
        "learning_rate": float(cfg.LEARNING_RATE),
        "hidden_dim": int(cfg.HIDDEN_DIM),
        "torch_seed": int(cfg.TORCH_SEED),
        "copula_seed": int(cfg.COPULA_SEED),
        "mixing_condition_number": float(np.linalg.cond(scenario["mixing"])),
        "scenario_digest": array_digest(
            scenario["sources"],
            scenario["x_method"],
            scenario["method_mixing"],
        ),
        "status": "ok",
        "error_type": "",
        "error_message": "",
    }

    try:
        result = run_copula_dv(
            scenario["x_method"],
            None,
            copula_family=str(target["model_copula_family"]),
            copula_param=float(target["model_copula_param"]),
            num_epochs=int(num_epochs),
            batch_size=int(cfg.BATCH_SIZE),
            lr=float(cfg.LEARNING_RATE),
            hidden_dim=int(cfg.HIDDEN_DIM),
            log_every=int(cfg.LOG_EVERY),
            output_clip=float(cfg.OUTPUT_CLIP),
            critic_steps=int(cfg.CRITIC_STEPS),
            lr_gamma=float(cfg.LR_GAMMA),
            milestones=cfg.MILESTONES,
            torch_seed=int(cfg.TORCH_SEED),
            copula_seed=int(cfg.COPULA_SEED),
            verbose=False,
        )
        metrics = evaluate_method(
            str(target["Target"]),
            result["Y"],
            result["W"],
            scenario["sources"],
            scenario["method_mixing"],
        )
        row.update(
            {
                "snr_db": float(metrics["SNR(dB)"]),
                "mse": float(metrics["MSE"]),
                "amari": float(metrics["Amari"]),
                "matched_abs_corr": float(metrics["|r|"]),
                "mean_abs_output_corr": mean_absolute_output_correlation(result["Y"]),
                "time_s": float(result["elapsed"]),
                "total_time_s": float(time.perf_counter() - started),
                "device": str((result.get("meta", {}) or {}).get("device", "")),
                "permutation": str(metrics["perm"]),
            }
        )
    except Exception as exc:
        LOGGER.exception(
            "Target %s failed for seed %s",
            target["Target"],
            seed,
        )
        row.update(
            {
                "status": "error",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "snr_db": np.nan,
                "mse": np.nan,
                "amari": np.nan,
                "matched_abs_corr": np.nan,
                "mean_abs_output_corr": np.nan,
                "time_s": np.nan,
                "total_time_s": float(time.perf_counter() - started),
                "device": "",
                "permutation": "",
            }
        )
    return row


def run_grid(
    *,
    seeds: tuple[int, ...],
    n_samples: int,
    num_epochs: int,
    skip_pairs: set[tuple[str, int]] | None = None,
) -> pd.DataFrame:
    if abs(cfg.DATA_COPULA_THETA) >= fgm_theta_limit(cfg.DIMENSION):
        raise ValueError("DATA_COPULA_THETA is outside the valid FGM range.")

    _, data_tau = resolve_copula_parameter(
        cfg.DATA_COPULA_FAMILY,
        cfg.DIMENSION,
        param=float(cfg.DATA_COPULA_THETA),
    )
    targets = build_target_grid(float(data_tau))
    skip_pairs = set() if skip_pairs is None else set(skip_pairs)
    rows: list[dict[str, Any]] = []

    LOGGER.info(
        "Starting Exp12: seeds=%s, N=%d, D=%d, data=%s(theta=%.2f, tau=%.3f)",
        list(seeds),
        int(n_samples),
        cfg.DIMENSION,
        cfg.DATA_COPULA_FAMILY,
        cfg.DATA_COPULA_THETA,
        data_tau,
    )
    for target in targets:
        LOGGER.info(
            "Target %-8s | status=%s | family=%s | param=%.6g | tau=%.6g",
            target["Target"],
            target["target_status"],
            target["model_copula_family"],
            target["model_copula_param"],
            target["model_copula_kendall_tau"],
        )

    for seed in seeds:
        targets_for_seed = [
            target
            for target in targets
            if (str(target["Target"]), int(seed)) not in skip_pairs
        ]
        if not targets_for_seed:
            LOGGER.info("Seed %d: all target rows already exist; skipping", int(seed))
            continue

        scenario = make_dependent_fgm_scenario(
            int(seed),
            int(n_samples),
            copula_theta=float(cfg.DATA_COPULA_THETA),
            cond_max=float(cfg.COND_MAX),
        )
        scenario_id = array_digest(
            scenario["sources"],
            scenario["x_method"],
            scenario["method_mixing"],
        )
        LOGGER.info(
            "Seed %d: scenario=%s, cond(A)=%.3f",
            int(seed),
            scenario_id,
            np.linalg.cond(scenario["mixing"]),
        )
        for target in targets_for_seed:
            LOGGER.info("Seed %d: running target %s", int(seed), target["Target"])
            row = run_one_target(
                scenario,
                int(seed),
                target,
                n_samples=int(n_samples),
                num_epochs=int(num_epochs),
                data_tau=float(data_tau),
            )
            rows.append(row)
            LOGGER.info(
                "Seed %d target %s: status=%s, SNR=%s, time=%.2fs",
                int(seed),
                target["Target"],
                row["status"],
                "NA" if not np.isfinite(row["snr_db"]) else f"{row['snr_db']:.3f}",
                row["total_time_s"],
            )

    results = pd.DataFrame(rows)
    results = sort_results(results)
    return results.reset_index(drop=True)


def sort_results(results: pd.DataFrame) -> pd.DataFrame:
    if results.empty:
        return results
    sorted_results = results.copy()
    sorted_results["_target_order"] = sorted_results["Target"].map(TARGET_ORDER)
    sorted_results = sorted_results.sort_values(["_target_order", "seed"]).drop(
        columns="_target_order"
    )
    return sorted_results.reset_index(drop=True)


def expected_pairs(seeds: tuple[int, ...]) -> set[tuple[str, int]]:
    return {
        (target, int(seed))
        for target in TARGET_ORDER
        for seed in seeds
    }


def merge_existing_results(
    existing: pd.DataFrame,
    refreshed: pd.DataFrame,
    *,
    seeds: tuple[int, ...],
) -> pd.DataFrame:
    expected = expected_pairs(seeds)
    keep_existing = existing.loc[
        [
            (str(row.Target), int(row.seed)) in expected
            for row in existing[["Target", "seed"]].itertuples(index=False)
        ]
    ].copy()
    combined = pd.concat([keep_existing, refreshed], ignore_index=True, sort=False)
    combined = combined.drop_duplicates(subset=["Target", "seed"], keep="last")
    return sort_results(combined)


def build_summary(results: pd.DataFrame) -> pd.DataFrame:
    ok = results.loc[results["status"] == "ok"].copy()
    rows: list[dict[str, Any]] = []
    for target in ("FGM", "Gaussian", "AMH"):
        subset = ok.loc[ok["Target"] == target]
        total = int((results["Target"] == target).sum())
        status = (
            str(results.loc[results["Target"] == target, "target_status"].iloc[0])
            if total
            else ""
        )
        rows.append(
            {
                "Target": target,
                "target_status": status,
                "n_success": int(len(subset)),
                "n_total": total,
                "snr_db_mean": float(subset["snr_db"].mean()) if len(subset) else np.nan,
                "snr_db_std": float(subset["snr_db"].std(ddof=1)) if len(subset) > 1 else 0.0,
                "snr_db_median": float(subset["snr_db"].median()) if len(subset) else np.nan,
                "mse_mean": float(subset["mse"].mean()) if len(subset) else np.nan,
                "amari_mean": float(subset["amari"].mean()) if len(subset) else np.nan,
                "matched_abs_corr_mean": (
                    float(subset["matched_abs_corr"].mean()) if len(subset) else np.nan
                ),
                "time_s_mean": float(subset["time_s"].mean()) if len(subset) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def build_final_table(summary: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, row in summary.iterrows():
        mean = float(row["snr_db_mean"])
        std = float(row["snr_db_std"])
        if np.isfinite(mean) and np.isfinite(std):
            snr_display = f"{mean:.2f} +/- {std:.2f}"
        else:
            snr_display = "NA"
        rows.append(
            {
                "Target": str(row["Target"]),
                "Status": str(row["target_status"]),
                "SNR(dB)": snr_display,
                "Successful runs": f"{int(row['n_success'])}/{int(row['n_total'])}",
            }
        )
    return pd.DataFrame(rows)


def dataframe_to_markdown(frame: pd.DataFrame) -> str:
    headers = [str(col) for col in frame.columns]
    rows = [
        [str(value) for value in row]
        for row in frame.astype(str).itertuples(index=False, name=None)
    ]
    widths = [
        max(len(headers[col_idx]), *(len(row[col_idx]) for row in rows))
        if rows
        else len(headers[col_idx])
        for col_idx in range(len(headers))
    ]

    def render(values: list[str]) -> str:
        cells = [
            f" {value.ljust(widths[idx])} "
            for idx, value in enumerate(values)
        ]
        return "|" + "|".join(cells) + "|"

    separator = "|" + "|".join("-" * (width + 2) for width in widths) + "|"
    return "\n".join([render(headers), separator, *(render(row) for row in rows)])


def write_readme(output_dir: Path, final_table: pd.DataFrame) -> None:
    table_md = dataframe_to_markdown(final_table)
    text = f"""# Experiment 12: wrong target copula

Data are generated with an FGM copula (`theta={cfg.DATA_COPULA_THETA}`,
`N={cfg.N_SAMPLES}`, `D={cfg.DIMENSION}`) over seeds `{list(cfg.SEEDS)}`.
The three Copula-DV runs use the same paired source/mixing scenarios and differ
only in the target copula used to build the rank-matched reference sample.

Gaussian and AMH target parameters are chosen to match the Kendall tau of the
FGM data-generating copula. This isolates copula-family misspecification from a
change in dependence strength.

Final table:

{table_md}
"""
    (output_dir / cfg.README_FILENAME).write_text(text, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run one seed, 256 samples and two epochs under logs/smoke_outputs.",
    )
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help="Rebuild summary, final table and README from the existing detailed CSV.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse existing target/seed rows and run only missing configured rows.",
    )
    return parser.parse_args()


def main() -> int:
    configure_utf8_console()
    args = parse_args()
    if args.smoke_test:
        output_dir = EXPERIMENT_DIR / "logs" / "smoke_outputs"
        seeds = cfg.SEEDS[:1]
        n_samples = 256
        num_epochs = 2
        log_path = output_dir / "smoke_test.log"
    else:
        output_dir = EXPERIMENT_DIR
        seeds = cfg.SEEDS
        n_samples = cfg.N_SAMPLES
        num_epochs = cfg.NUM_EPOCHS
        log_path = EXPERIMENT_DIR / cfg.LOG_FILENAME

    output_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(log_path)

    results_path = output_dir / cfg.RESULTS_FILENAME
    summary_path = output_dir / cfg.SUMMARY_FILENAME
    final_path = output_dir / cfg.FINAL_TABLE_FILENAME

    if args.summarize_only:
        if not results_path.exists():
            raise FileNotFoundError(f"Missing detailed results CSV: {results_path}")
        LOGGER.info("Reading existing results from %s", results_path)
        results = pd.read_csv(results_path)
    else:
        existing_results = (
            pd.read_csv(results_path)
            if args.resume and results_path.exists()
            else pd.DataFrame()
        )
        skip_pairs: set[tuple[str, int]] = set()
        if args.resume and not existing_results.empty:
            configured = expected_pairs(tuple(int(seed) for seed in seeds))
            skip_pairs = {
                (str(row.Target), int(row.seed))
                for row in existing_results[["Target", "seed"]].itertuples(index=False)
                if (str(row.Target), int(row.seed)) in configured
            }
            LOGGER.info(
                "Resume mode: found %d/%d configured target-seed rows",
                len(skip_pairs),
                len(configured),
            )

        refreshed = run_grid(
            seeds=tuple(int(seed) for seed in seeds),
            n_samples=int(n_samples),
            num_epochs=int(num_epochs),
            skip_pairs=skip_pairs,
        )
        if args.resume and not existing_results.empty:
            results = merge_existing_results(
                existing_results,
                refreshed,
                seeds=tuple(int(seed) for seed in seeds),
            )
        else:
            results = refreshed

    summary = build_summary(results)
    final_table = build_final_table(summary)

    results.to_csv(results_path, index=False, float_format="%.12g")
    summary.to_csv(summary_path, index=False, float_format="%.12g")
    final_table.to_csv(final_path, index=False)
    if not args.smoke_test:
        write_readme(output_dir, final_table)

    LOGGER.info("Wrote %s", results_path)
    LOGGER.info("Wrote %s", summary_path)
    LOGGER.info("Wrote %s", final_path)
    print("\nFinal table:")
    print(final_table.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
