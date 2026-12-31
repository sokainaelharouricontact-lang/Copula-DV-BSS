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
import torch
import torch.nn as nn
import torch.optim as optim
from scipy import stats


EXPERIMENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
sys.dont_write_bytecode = True

import config_exp11 as cfg
from experience_2.benchmark_utils import (
    build_dependent_sources,
    evaluate_method,
    fgm_theta_limit,
    make_dense_mixing_matrix,
    standardize_with_params,
    whiten_observations_np,
)
from methodes._copula_utils import sample_copula_np
from methodes.copula_dv_method import (
    DVTestFunction,
    best_assignment_by_snr,
    build_training_milestones,
    resolve_learning_rates,
    resolve_training_copula,
    sample_batch_torch,
)
from methodes._utils import package_result, resolve_device


EPS = 1e-14
LOGGER = logging.getLogger("exp11_ablation")
TRAINING_DIAGNOSTIC_KEYS = (
    "max_abs_critic_output",
    "max_grad_norm_critic",
    "max_grad_norm_B",
    "max_grad_norm_separator",
    "num_output_clip_checks",
    "num_output_clip_activations",
    "num_critic_grad_clip_checks",
    "num_critic_grad_clip_activations",
    "num_separator_grad_clip_checks",
    "num_separator_grad_clip_activations",
    "num_nonfinite_events",
)
DEMIXING_DIAGNOSTIC_KEYS = (
    "final_B_row_norm_min",
    "final_B_row_norm_max",
    "final_B_row_norm_mean",
    "final_B_row_norm_std",
    "final_B_condition_number",
    "max_abs_B_value",
)
CLIPPING_ABLATION_VARIANTS = (
    "Full method",
    "without critic/gradient clipping",
)


def configure_utf8_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            reconfigure(encoding="utf-8", errors="replace")


class NumericalDivergenceError(FloatingPointError):

    def __init__(self, message: str, diagnostics: dict[str, float | int]):
        super().__init__(message)
        self.diagnostics = dict(diagnostics)


def new_training_diagnostics() -> dict[str, float | int]:
    return {
        "max_abs_critic_output": 0.0,
        "max_grad_norm_critic": 0.0,
        "max_grad_norm_B": 0.0,
        "max_grad_norm_separator": 0.0,
        "num_output_clip_checks": 0,
        "num_output_clip_activations": 0,
        "num_critic_grad_clip_checks": 0,
        "num_critic_grad_clip_activations": 0,
        "num_separator_grad_clip_checks": 0,
        "num_separator_grad_clip_activations": 0,
        "num_nonfinite_events": 0,
    }


def update_critic_output_diagnostics(
    diagnostics: dict[str, float | int],
    *outputs: torch.Tensor,
    output_clip: float | None = None,
) -> None:
    for output in outputs:
        detached = output.detach()
        if not bool(torch.isfinite(detached).all()):
            diagnostics["num_nonfinite_events"] = int(diagnostics["num_nonfinite_events"]) + 1
            diagnostics["max_abs_critic_output"] = float("inf")
            continue
        observed = float(detached.abs().max().item())
        diagnostics["max_abs_critic_output"] = max(
            float(diagnostics["max_abs_critic_output"]), observed
        )
        if output_clip is not None:
            diagnostics["num_output_clip_checks"] = (
                int(diagnostics["num_output_clip_checks"]) + 1
            )
            if observed > float(output_clip):
                diagnostics["num_output_clip_activations"] = (
                    int(diagnostics["num_output_clip_activations"]) + 1
                )


def gradient_l2_norm(parameters) -> tuple[float, bool]:
    squared_norm = 0.0
    has_gradient = False
    for parameter in parameters:
        if parameter.grad is None:
            continue
        has_gradient = True
        gradient = parameter.grad.detach()
        if not bool(torch.isfinite(gradient).all()):
            return float("inf"), False
        squared_norm += float(torch.sum(gradient.double() ** 2).item())
    return (float(np.sqrt(squared_norm)) if has_gradient else 0.0), True


def raise_if_nonfinite_loss(
    loss: torch.Tensor,
    diagnostics: dict[str, float | int],
    context: str,
) -> None:
    if bool(torch.isfinite(loss).all()):
        return
    diagnostics["num_nonfinite_events"] = int(diagnostics["num_nonfinite_events"]) + 1
    raise NumericalDivergenceError(
        f"Non-finite {context} loss/objective.", diagnostics
    )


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


def make_dependent_fgm_scenario(
    seed: int,
    n_samples: int,
    *,
    copula_theta: float = cfg.COPULA_THETA,
    cond_max: float = cfg.COND_MAX,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    sources = build_dependent_sources(
        n_samples,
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
        x_method, method_mixing, _, _ = whiten_observations_np(x_standard, effective_mixing)
    else:
        x_method, method_mixing = x_standard, effective_mixing

    return {
        "sources": sources,
        "x_method": x_method,
        "mixing": mixing,
        "method_mixing": method_mixing,
    }


def array_digest(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        contiguous = np.ascontiguousarray(array)
        digest.update(str(contiguous.shape).encode("ascii"))
        digest.update(str(contiguous.dtype).encode("ascii"))
        digest.update(contiguous.tobytes())
    return digest.hexdigest()[:16]


def build_negative_sample_ablation(
    y_batch: torch.Tensor,
    n_src: int,
    copula_family: str,
    copula_param: float,
    copula_rng: np.random.Generator,
    *,
    use_rank_matching: bool = True,
    permutation_generator: torch.Generator | None = None,
) -> torch.Tensor:
    batch_size = int(y_batch.shape[0])
    if not use_rank_matching:
        negative = torch.empty_like(y_batch)
        for col in range(n_src):
            perm = torch.randperm(
                batch_size,
                device=y_batch.device,
                generator=permutation_generator,
            )
            negative[:, col] = y_batch[perm, col]
        return negative

    u_np, _ = sample_copula_np(
        batch_size,
        n_src=n_src,
        family=copula_family,
        param=float(copula_param),
        rng=copula_rng,
    )
    u = torch.as_tensor(u_np, dtype=y_batch.dtype, device=y_batch.device)

    if use_rank_matching:
        negative = torch.empty_like(y_batch)
        for col in range(n_src):
            ranks = torch.argsort(torch.argsort(u[:, col]))
            y_sorted, _ = torch.sort(y_batch[:, col])
            negative[:, col] = y_sorted[ranks]
        return negative

    raise AssertionError("Unreachable rank-matching branch.")


def clipped_critic_output(
    values: torch.Tensor,
    output_clip: float | None,
) -> torch.Tensor:
    if output_clip is None:
        return values
    return torch.clamp(values, min=-float(output_clip), max=float(output_clip))


def dv_exponential_mean(values: torch.Tensor, use_exp_clipping: bool) -> torch.Tensor:
    exp_input = torch.clamp(values, max=cfg.EXP_CLIP) if use_exp_clipping else values
    return torch.exp(exp_input).mean() + EPS


def normalize_demixing_rows(
    demixing: torch.Tensor,
    *,
    use_row_normalization: bool = True,
) -> None:
    if not use_row_normalization:
        return
    row_norms = torch.linalg.norm(demixing, dim=1, keepdim=True).clamp_min(1e-6)
    demixing.div_(row_norms)


def run_copula_dv_ablation(
    x_np: np.ndarray,
    sources_np: np.ndarray,
    *,
    use_rank_matching: bool = True,
    use_clipping: bool = True,
    use_row_normalization: bool = True,
    num_epochs: int = cfg.NUM_EPOCHS,
    copula_theta: float = cfg.COPULA_THETA,
    learning_rate: float = cfg.LEARNING_RATE,
    track_training_snr: bool = cfg.TRACK_TRAINING_SNR,
    device: str | None = None,
) -> dict[str, object]:
    n_src = int(x_np.shape[1])
    copula_setup = resolve_training_copula(
        n_src=n_src,
        theta_pair=float(copula_theta),
        copula_theta_pair=float(copula_theta),
        copula_family=cfg.COPULA_FAMILY,
        copula_param=float(copula_theta),
        copula_kendall_tau=None,
    )
    device_t = resolve_device(device)
    lr_t, lr_b = resolve_learning_rates(float(learning_rate), None, None, None)

    torch.manual_seed(cfg.TORCH_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.TORCH_SEED)
    copula_rng = np.random.default_rng(cfg.COPULA_SEED)
    permutation_generator = torch.Generator(device=device_t)
    permutation_generator.manual_seed(cfg.COPULA_SEED)

    x_data = torch.as_tensor(x_np.astype(np.float32), dtype=torch.float32, device=device_t)
    sources_64 = sources_np.astype(np.float64)
    critic = DVTestFunction(input_dim=n_src, hidden_dim=cfg.HIDDEN_DIM).to(device_t)
    demixing = nn.Parameter(torch.eye(n_src, dtype=torch.float32, device=device_t))

    optimizer_t = optim.Adam(critic.parameters(), lr=lr_t)
    optimizer_b = optim.Adam([demixing], lr=lr_b)
    milestones = build_training_milestones(int(num_epochs), cfg.MILESTONES)
    scheduler_t = optim.lr_scheduler.MultiStepLR(
        optimizer_t, milestones=list(milestones), gamma=cfg.LR_GAMMA
    )
    scheduler_b = optim.lr_scheduler.MultiStepLR(
        optimizer_b, milestones=list(milestones), gamma=cfg.LR_GAMMA
    )

    loss_history: list[float] = []
    mean_snr_history: list[float] = []
    source_snr_histories: list[list[float]] = [[] for _ in range(n_src)]
    diagnostics = new_training_diagnostics()
    output_clip_use = float(cfg.OUTPUT_CLIP) if use_clipping else None
    critic_grad_clip_use = float(cfg.GRAD_CLIP) if use_clipping else None
    separator_grad_clip_use = float(cfg.GRAD_CLIP) if use_clipping else None
    use_exp_clipping = bool(use_clipping)
    started = time.perf_counter()

    for epoch in range(int(num_epochs)):
        for _ in range(max(1, int(cfg.CRITIC_STEPS))):
            x_batch = sample_batch_torch(x_data, cfg.BATCH_SIZE)
            y_batch = (x_batch @ demixing.T).detach()
            y_negative = build_negative_sample_ablation(
                y_batch,
                n_src,
                str(copula_setup["family"]),
                float(copula_setup["param"]),
                copula_rng,
                use_rank_matching=use_rank_matching,
                permutation_generator=permutation_generator,
            )
            joint_score_raw = critic(y_batch)
            reference_score_raw = critic(y_negative)
            update_critic_output_diagnostics(
                diagnostics,
                joint_score_raw,
                reference_score_raw,
                output_clip=output_clip_use,
            )
            joint_score = clipped_critic_output(joint_score_raw, output_clip_use).mean()
            reference_score = clipped_critic_output(reference_score_raw, output_clip_use)
            dv_objective = joint_score - torch.log(
                dv_exponential_mean(reference_score, use_exp_clipping)
            )
            raise_if_nonfinite_loss(dv_objective, diagnostics, "critic")

            optimizer_t.zero_grad(set_to_none=True)
            (-dv_objective).backward()
            critic_grad_norm, critic_grad_finite = gradient_l2_norm(critic.parameters())
            diagnostics["max_grad_norm_critic"] = max(
                float(diagnostics["max_grad_norm_critic"]), critic_grad_norm
            )
            if not critic_grad_finite:
                diagnostics["num_nonfinite_events"] = int(diagnostics["num_nonfinite_events"]) + 1
                raise NumericalDivergenceError(
                    f"Non-finite critic gradient at epoch {epoch + 1}.", diagnostics
                )
            if critic_grad_clip_use is not None:
                diagnostics["num_critic_grad_clip_checks"] = (
                    int(diagnostics["num_critic_grad_clip_checks"]) + 1
                )
                if critic_grad_norm > critic_grad_clip_use:
                    diagnostics["num_critic_grad_clip_activations"] = (
                        int(diagnostics["num_critic_grad_clip_activations"]) + 1
                    )
                torch.nn.utils.clip_grad_norm_(critic.parameters(), critic_grad_clip_use)
            optimizer_t.step()

        for parameter in critic.parameters():
            parameter.requires_grad_(False)

        x_batch = sample_batch_torch(x_data, cfg.BATCH_SIZE)
        y_batch = x_batch @ demixing.T
        y_negative = build_negative_sample_ablation(
            y_batch,
            n_src,
            str(copula_setup["family"]),
            float(copula_setup["param"]),
            copula_rng,
            use_rank_matching=use_rank_matching,
            permutation_generator=permutation_generator,
        )
        joint_score_raw = critic(y_batch)
        reference_score_raw = critic(y_negative)
        update_critic_output_diagnostics(
            diagnostics,
            joint_score_raw,
            reference_score_raw,
            output_clip=output_clip_use,
        )
        joint_score = clipped_critic_output(joint_score_raw, output_clip_use).mean()
        reference_score = clipped_critic_output(reference_score_raw, output_clip_use)
        dv_objective = joint_score - torch.log(
            dv_exponential_mean(reference_score, use_exp_clipping)
        )
        raise_if_nonfinite_loss(dv_objective, diagnostics, "demixing")

        optimizer_b.zero_grad(set_to_none=True)
        dv_objective.backward()
        b_grad_norm, b_grad_finite = gradient_l2_norm([demixing])
        diagnostics["max_grad_norm_B"] = max(
            float(diagnostics["max_grad_norm_B"]), b_grad_norm
        )
        diagnostics["max_grad_norm_separator"] = max(
            float(diagnostics["max_grad_norm_separator"]), b_grad_norm
        )
        if not b_grad_finite:
            diagnostics["num_nonfinite_events"] = int(diagnostics["num_nonfinite_events"]) + 1
            raise NumericalDivergenceError(
                f"Non-finite demixing gradient at epoch {epoch + 1}.", diagnostics
            )
        if separator_grad_clip_use is not None:
            diagnostics["num_separator_grad_clip_checks"] = (
                int(diagnostics["num_separator_grad_clip_checks"]) + 1
            )
            if b_grad_norm > separator_grad_clip_use:
                diagnostics["num_separator_grad_clip_activations"] = (
                    int(diagnostics["num_separator_grad_clip_activations"]) + 1
                )
            torch.nn.utils.clip_grad_norm_([demixing], separator_grad_clip_use)
        optimizer_b.step()

        with torch.no_grad():
            normalize_demixing_rows(
                demixing,
                use_row_normalization=use_row_normalization,
            )
            if not bool(torch.isfinite(demixing).all()):
                diagnostics["num_nonfinite_events"] = int(diagnostics["num_nonfinite_events"]) + 1
                raise NumericalDivergenceError(
                    f"Non-finite demixing matrix at epoch {epoch + 1}.", diagnostics
                )

        for parameter in critic.parameters():
            parameter.requires_grad_(True)

        scheduler_t.step()
        scheduler_b.step()
        loss_history.append(float(dv_objective.item()))

        if track_training_snr:
            with torch.no_grad():
                current_y = (x_data @ demixing.T).detach().cpu().numpy().astype(np.float64)
            _, _, source_snrs = best_assignment_by_snr(sources_64, current_y)
            mean_snr_history.append(float(np.mean(source_snrs)))
            for source_idx, value in enumerate(source_snrs):
                source_snr_histories[source_idx].append(float(value))

    elapsed = time.perf_counter() - started
    with torch.no_grad():
        y_estimated = (x_data @ demixing.T).detach().cpu().numpy().astype(np.float64)
        w_estimated = demixing.detach().cpu().numpy().astype(np.float64)

    return package_result(
        "Copula DV ablation",
        y_estimated,
        w_estimated,
        elapsed,
        loss_hist=loss_history,
        mean_snr_hist=mean_snr_history,
        snr_hists=source_snr_histories,
        diagnostics=diagnostics,
        meta={
            "device": str(device_t),
            "num_epochs": int(num_epochs),
            "batch_size": int(cfg.BATCH_SIZE),
            "learning_rate": float(learning_rate),
            "copula_theta": float(copula_theta),
            "hidden_dim": int(cfg.HIDDEN_DIM),
            "torch_seed": int(cfg.TORCH_SEED),
            "copula_seed": int(cfg.COPULA_SEED),
            "track_training_snr": bool(track_training_snr),
            "use_rank_matching": bool(use_rank_matching),
            "use_clipping": bool(use_clipping),
            "output_clip": output_clip_use,
            "critic_grad_clip": critic_grad_clip_use,
            "separator_grad_clip": separator_grad_clip_use,
            "use_row_normalization": bool(use_row_normalization),
        },
    )


def mean_absolute_output_correlation(y_estimated: np.ndarray) -> float:
    corr = np.corrcoef(y_estimated, rowvar=False)
    upper = np.triu_indices(corr.shape[0], k=1)
    return float(np.mean(np.abs(corr[upper])))


def demixing_matrix_diagnostics(w_estimated: np.ndarray) -> dict[str, float]:
    w = np.asarray(w_estimated, dtype=np.float64)
    row_norms = np.linalg.norm(w, axis=1)
    return {
        "final_B_row_norm_min": float(np.min(row_norms)),
        "final_B_row_norm_max": float(np.max(row_norms)),
        "final_B_row_norm_mean": float(np.mean(row_norms)),
        "final_B_row_norm_std": float(np.std(row_norms)),
        "final_B_condition_number": float(np.linalg.cond(w)),
        "max_abs_B_value": float(np.max(np.abs(w))),
    }


def run_one_variant(
    variant: dict[str, Any],
    scenario: dict[str, np.ndarray],
    seed: int,
    num_epochs: int,
    *,
    copula_theta: float = cfg.COPULA_THETA,
    learning_rate: float = cfg.LEARNING_RATE,
) -> dict[str, Any]:
    started = time.perf_counter()
    output_clip = float(cfg.OUTPUT_CLIP) if bool(variant["use_clipping"]) else np.nan
    critic_grad_clip = float(cfg.GRAD_CLIP) if bool(variant["use_clipping"]) else np.nan
    separator_grad_clip = float(cfg.GRAD_CLIP) if bool(variant["use_clipping"]) else np.nan
    base_row: dict[str, Any] = {
        "Variant": str(variant["name"]),
        "seed": int(seed),
        "use_rank_matching": bool(variant["use_rank_matching"]),
        "use_clipping": bool(variant["use_clipping"]),
        "output_clip": output_clip,
        "critic_grad_clip": critic_grad_clip,
        "separator_grad_clip": separator_grad_clip,
        "use_row_normalization": bool(variant["use_row_normalization"]),
        "N": int(scenario["sources"].shape[0]),
        "D": int(scenario["sources"].shape[1]),
        "copula": cfg.COPULA_FAMILY,
        "theta": float(copula_theta),
        "batch_size": int(cfg.BATCH_SIZE),
        "num_epochs": int(num_epochs),
        "learning_rate": float(learning_rate),
        "hidden_dim": int(cfg.HIDDEN_DIM),
        "torch_seed": int(cfg.TORCH_SEED),
        "copula_seed": int(cfg.COPULA_SEED),
        "mixing_condition_number": float(np.linalg.cond(scenario["mixing"])),
        "scenario_digest": array_digest(
            scenario["sources"], scenario["x_method"], scenario["method_mixing"]
        ),
        "status": "ok",
        "error_type": "",
        "error_message": "",
    }
    try:
        result = run_copula_dv_ablation(
            scenario["x_method"],
            scenario["sources"],
            use_rank_matching=bool(variant["use_rank_matching"]),
            use_clipping=bool(variant["use_clipping"]),
            use_row_normalization=bool(variant["use_row_normalization"]),
            num_epochs=int(num_epochs),
            copula_theta=float(copula_theta),
            learning_rate=float(learning_rate),
        )
        metrics = evaluate_method(
            str(variant["name"]),
            result["Y"],
            result["W"],
            scenario["sources"],
            scenario["method_mixing"],
        )
        base_row.update(
            {
                "snr_db": float(metrics["SNR(dB)"]),
                "mse": float(metrics["MSE"]),
                "amari": float(metrics["Amari"]),
                "mean_abs_output_corr": mean_absolute_output_correlation(result["Y"]),
                "matched_abs_corr": float(metrics["|r|"]),
                "time_s": float(result["elapsed"]),
                "device": str((result.get("meta", {}) or {}).get("device", "")),
                "permutation": str(metrics["perm"]),
            }
        )
        base_row.update(demixing_matrix_diagnostics(result["W"]))
        base_row.update(
            {
                key: result["diagnostics"][key]
                for key in TRAINING_DIAGNOSTIC_KEYS
            }
        )
    except Exception as exc:
        LOGGER.exception("Variant %s failed for seed %s", variant["name"], seed)
        failure_diagnostics = getattr(exc, "diagnostics", {})
        base_row.update(
            {
                "status": "error",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "snr_db": np.nan,
                "mse": np.nan,
                "amari": np.nan,
                "mean_abs_output_corr": np.nan,
                "matched_abs_corr": np.nan,
                "time_s": float(time.perf_counter() - started),
                "device": "",
                "permutation": "",
            }
        )
        for key in DEMIXING_DIAGNOSTIC_KEYS:
            base_row[key] = np.nan
        for key in TRAINING_DIAGNOSTIC_KEYS:
            base_row[key] = failure_diagnostics.get(key, np.nan)
    return base_row


def compute_numeric_summary(
    results: pd.DataFrame,
    variants: tuple[dict[str, Any], ...] | list[dict[str, Any]] | None = None,
) -> pd.DataFrame:
    metric_keys = [spec[0] for spec in cfg.METRIC_SPECS]
    successful = results.loc[results["status"] == "ok"].copy()
    records: list[dict[str, Any]] = []
    variants_use = cfg.VARIANTS if variants is None else variants
    for variant in variants_use:
        name = str(variant["name"])
        subset = successful.loc[successful["Variant"] == name]
        record: dict[str, Any] = {
            "Variant": name,
            "n_success": int(len(subset)),
            "n_total": int((results["Variant"] == name).sum()),
        }
        for key in metric_keys:
            record[f"{key}_mean"] = float(subset[key].mean()) if len(subset) else np.nan
            record[f"{key}_std"] = float(subset[key].std(ddof=1)) if len(subset) > 1 else 0.0
        records.append(record)
    return pd.DataFrame(records)


def format_mean_std(mean: float, std: float, number_format: str) -> str:
    if not np.isfinite(mean) or not np.isfinite(std):
        return "NA"
    return f"{format(mean, number_format)} ± {format(std, number_format)}"


def build_display_summary(numeric_summary: pd.DataFrame) -> pd.DataFrame:
    display = pd.DataFrame({"Variant": numeric_summary["Variant"]})
    for key, label, _, number_format in cfg.METRIC_SPECS:
        display[label] = [
            format_mean_std(mean, std, number_format)
            for mean, std in zip(
                numeric_summary[f"{key}_mean"], numeric_summary[f"{key}_std"]
            )
        ]
    display["Successful runs"] = [
        f"{int(ok)}/{int(total)}"
        for ok, total in zip(numeric_summary["n_success"], numeric_summary["n_total"])
    ]
    return display


def latex_escape(text: str) -> str:
    return text.replace("&", r"\&").replace("_", r"\_")


def write_latex_table(numeric_summary: pd.DataFrame, destination: Path) -> None:
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Ablation study on the dependent FGM benchmark ($\theta=0.90$, $N=4000$, $D=2$).}",
        r"\label{tab:exp11-ablation}",
        r"\small",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Variant & SNR $\uparrow$ & MSE $\downarrow$ & Amari $\downarrow$ & $|r| \uparrow$ & Time (s) $\downarrow$ \\",
        r"\midrule",
    ]

    for _, row in numeric_summary.iterrows():
        cells = [latex_escape(str(row["Variant"]))]
        for key, _, _, number_format in cfg.METRIC_SPECS:
            mean = float(row[f"{key}_mean"])
            std = float(row[f"{key}_std"])
            if np.isfinite(mean) and np.isfinite(std):
                rendered = f"{format(mean, number_format)} $\\pm$ {format(std, number_format)}"
            else:
                rendered = "NA"
            cells.append(rendered)
        lines.append(" & ".join(cells) + r" \\")

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"}%",
            r"\end{table}",
            "",
        ]
    )
    destination.write_text("\n".join(lines), encoding="utf-8")


def compute_paired_statistics(results: pd.DataFrame) -> pd.DataFrame:
    full_name = "Full method"
    comparison_variants = (
        "without target-copula rank matching",
        "without critic/gradient clipping",
        "without row normalization",
    )
    metric_directions = {
        "snr_db": "max",
        "mse": "min",
        "amari": "min",
        "matched_abs_corr": "max",
    }

    successful = results.loc[results["status"] == "ok"].copy()
    rows: list[dict[str, Any]] = []
    for ablation_name in comparison_variants:
        metrics = tuple(metric_directions)
        comparison = f"{full_name} vs {ablation_name}"
        full = successful.loc[successful["Variant"] == full_name, ["seed", *metrics]]
        ablation = successful.loc[
            successful["Variant"] == ablation_name, ["seed", *metrics]
        ]
        paired = full.merge(ablation, on="seed", suffixes=("_full", "_ablation"))
        paired = paired.sort_values("seed").reset_index(drop=True)

        for metric, direction in metric_directions.items():
            full_values = paired[f"{metric}_full"].to_numpy(dtype=float)
            ablation_values = paired[f"{metric}_ablation"].to_numpy(dtype=float)
            differences = full_values - ablation_values
            n_pairs = int(len(differences))
            mean_diff = float(np.mean(differences)) if n_pairs else np.nan
            std_diff = float(np.std(differences, ddof=1)) if n_pairs > 1 else 0.0
            if n_pairs > 1 and std_diff > 0.0:
                half_width = float(
                    stats.t.ppf(0.975, df=n_pairs - 1) * std_diff / np.sqrt(n_pairs)
                )
                ci_low = mean_diff - half_width
                ci_high = mean_diff + half_width
            else:
                ci_low = mean_diff
                ci_high = mean_diff

            ties = np.isclose(full_values, ablation_values, rtol=1e-12, atol=1e-14)
            if direction == "max":
                full_better = (full_values > ablation_values) & ~ties
                ablation_better = (ablation_values > full_values) & ~ties
            else:
                full_better = (full_values < ablation_values) & ~ties
                ablation_better = (ablation_values < full_values) & ~ties

            if metric == "snr_db":
                effect_size_dz = (
                    0.0
                    if std_diff == 0.0 and mean_diff == 0.0
                    else float(mean_diff / std_diff) if std_diff > 0.0 else np.nan
                )
            else:
                effect_size_dz = np.nan

            common = {
                "comparison": comparison,
                "ablation_variant": ablation_name,
                "metric": metric,
                "direction": direction,
                "mean_full": float(np.mean(full_values)) if n_pairs else np.nan,
                "mean_ablation": float(np.mean(ablation_values)) if n_pairs else np.nan,
                "mean_difference_full_minus_ablation": mean_diff,
                "ci95_low": ci_low,
                "ci95_high": ci_high,
                "paired_effect_size_dz": effect_size_dz,
                "n_pairs": n_pairs,
                "n_full_better": int(np.sum(full_better)),
                "n_ablation_better": int(np.sum(ablation_better)),
                "n_ties": int(np.sum(ties)),
            }

            identical = bool(n_pairs > 0 and np.all(ties))
            for test_name in ("paired_t_test", "wilcoxon_signed_rank"):
                row = {
                    **common,
                    "test": test_name,
                    "statistic": np.nan,
                    "p_value": np.nan,
                    "status": "ok",
                    "error_message": "",
                }
                if identical:
                    row["status"] = "identical"
                    row["statistic"] = 0.0
                    row["error_message"] = "All paired differences are zero; no informative test is needed."
                    rows.append(row)
                    continue

                try:
                    if test_name == "paired_t_test":
                        if n_pairs < 2:
                            raise ValueError("Paired t-test requires at least two paired seeds.")
                        result = stats.ttest_rel(full_values, ablation_values, nan_policy="raise")
                    else:
                        if n_pairs < 1:
                            raise ValueError("Wilcoxon test requires at least one paired seed.")
                        result = stats.wilcoxon(
                            full_values,
                            ablation_values,
                            zero_method="wilcox",
                            alternative="two-sided",
                            method="auto",
                        )
                    statistic = float(result.statistic)
                    p_value = float(result.pvalue)
                    if not np.isfinite(statistic) or not np.isfinite(p_value):
                        raise FloatingPointError("The statistical test returned a non-finite value.")
                    row["statistic"] = statistic
                    row["p_value"] = p_value
                except Exception as exc:
                    row["status"] = "failed"
                    row["error_message"] = f"{type(exc).__name__}: {exc}"
                rows.append(row)

    columns = [
        "comparison",
        "ablation_variant",
        "metric",
        "direction",
        "test",
        "statistic",
        "p_value",
        "mean_full",
        "mean_ablation",
        "mean_difference_full_minus_ablation",
        "ci95_low",
        "ci95_high",
        "paired_effect_size_dz",
        "n_pairs",
        "n_full_better",
        "n_ablation_better",
        "n_ties",
        "status",
        "error_message",
    ]
    return pd.DataFrame(rows, columns=columns)


def compute_directional_counts(results: pd.DataFrame) -> pd.DataFrame:
    full_name = "Full method"
    comparison_variants = (
        "without target-copula rank matching",
        "without critic/gradient clipping",
        "without row normalization",
    )
    metric_directions = {
        "snr_db": "max",
        "mse": "min",
        "amari": "min",
        "matched_abs_corr": "max",
    }

    successful = results.loc[results["status"] == "ok"].copy()
    metric_names = list(metric_directions)

    rows: list[dict[str, Any]] = []
    for ablation_name in comparison_variants:
        comparison = f"{full_name} vs {ablation_name}"
        full = successful.loc[
            successful["Variant"] == full_name, ["seed", *metric_names]
        ]
        ablation = successful.loc[
            successful["Variant"] == ablation_name, ["seed", *metric_names]
        ]
        paired = full.merge(ablation, on="seed", suffixes=("_full", "_ablation"))
        paired = paired.sort_values("seed").reset_index(drop=True)

        for metric, direction in metric_directions.items():
            full_values = paired[f"{metric}_full"].to_numpy(dtype=float)
            ablation_values = paired[f"{metric}_ablation"].to_numpy(dtype=float)
            ties = np.isclose(full_values, ablation_values, rtol=1e-12, atol=1e-14)
            if direction == "max":
                full_better = (full_values > ablation_values) & ~ties
                ablation_better = (ablation_values > full_values) & ~ties
            else:
                full_better = (full_values < ablation_values) & ~ties
                ablation_better = (ablation_values < full_values) & ~ties
            rows.append(
                {
                    "metric": metric,
                    "comparison": comparison,
                    "n_pairs": int(len(full_values)),
                    "n_full_better": int(np.sum(full_better)),
                    "n_ablation_better": int(np.sum(ablation_better)),
                    "n_ties": int(np.sum(ties)),
                }
            )

    return pd.DataFrame(
        rows,
        columns=[
            "metric",
            "comparison",
            "n_pairs",
            "n_full_better",
            "n_ablation_better",
            "n_ties",
        ],
    )


def write_automatic_interpretation(
    results: pd.DataFrame,
    statistics: pd.DataFrame,
    destination: Path,
) -> None:
    successful = results.loc[results["status"] == "ok"]

    def variant_rows(name: str) -> pd.DataFrame:
        return successful.loc[successful["Variant"] == name]

    def mean_value(name: str, metric: str) -> float:
        return float(variant_rows(name)[metric].mean())

    full_name = "Full method"
    rank_name = "without target-copula rank matching"
    clipping_name = "without critic/gradient clipping"
    row_name = "without row normalization"

    snr_full = mean_value(full_name, "snr_db")
    snr_rank = mean_value(rank_name, "snr_db")
    mse_full = mean_value(full_name, "mse")
    mse_rank = mean_value(rank_name, "mse")
    amari_full = mean_value(full_name, "amari")
    amari_rank = mean_value(rank_name, "amari")
    corr_full = mean_value(full_name, "matched_abs_corr")
    corr_rank = mean_value(rank_name, "matched_abs_corr")

    performance_metrics = ("snr_db", "mse", "amari", "matched_abs_corr")
    clipping_equivalent = all(
        np.isclose(
            mean_value(full_name, metric),
            mean_value(clipping_name, metric),
            rtol=1e-10,
            atol=1e-12,
        )
        for metric in performance_metrics
    )
    full_nonfinite = int(variant_rows(full_name)["num_nonfinite_events"].sum())
    unclipped_nonfinite = int(variant_rows(clipping_name)["num_nonfinite_events"].sum())
    max_critic_full = float(variant_rows(full_name)["max_abs_critic_output"].max())
    max_critic_unclipped = float(
        variant_rows(clipping_name)["max_abs_critic_output"].max()
    )
    max_grad_t_unclipped = float(
        variant_rows(clipping_name)["max_grad_norm_critic"].max()
    )
    max_grad_b_unclipped = float(variant_rows(clipping_name)["max_grad_norm_B"].max())

    full_row_norm = mean_value(full_name, "final_B_row_norm_mean")
    unnormalized_row_norm = mean_value(row_name, "final_B_row_norm_mean")
    unnormalized_row_min = float(variant_rows(row_name)["final_B_row_norm_min"].min())
    unnormalized_row_max = float(variant_rows(row_name)["final_B_row_norm_max"].max())
    row_snr = mean_value(row_name, "snr_db")

    t_row = statistics.loc[
        (statistics["comparison"] == f"{full_name} vs {rank_name}")
        & (statistics["metric"] == "snr_db")
        & (statistics["test"] == "paired_t_test")
        & (statistics["status"] == "ok")
    ]
    w_row = statistics.loc[
        (statistics["comparison"] == f"{full_name} vs {rank_name}")
        & (statistics["metric"] == "snr_db")
        & (statistics["test"] == "wilcoxon_signed_rank")
        & (statistics["status"] == "ok")
    ]
    test_sentence = ""
    if len(t_row) and len(w_row):
        test_sentence = (
            " For SNR, the paired t-test gives "
            f"$p={float(t_row.iloc[0]['p_value']):.4g}$ and the Wilcoxon signed-rank "
            f"test gives $p={float(w_row.iloc[0]['p_value']):.4g}$ over the 20 paired seeds."
        )

    clipping_sentence = (
        "Removing critic/gradient clipping yields the same mean separation metrics at "
        "numerical precision in this stable low-dimensional setting"
        if clipping_equivalent
        else "Removing critic/gradient clipping changes at least one mean separation metric"
    )

    text = f"""# Interpretation of Experiment 11

The ablation identifies the target-copula rank-matching construction as the main accuracy-driving component on this dependent FGM benchmark. Removing it changes mean SNR from {snr_full:.2f} dB to {snr_rank:.2f} dB, MSE from {mse_full:.3e} to {mse_rank:.3e}, Amari index from {amari_full:.4f} to {amari_rank:.4f}, and matched $|r|$ from {corr_full:.4f} to {corr_rank:.4f}.{test_sentence}

{clipping_sentence}. The largest raw critic outputs are {max_critic_full:.3f} with clipping enabled and {max_critic_unclipped:.3f} without clipping; in the unclipped runs, the observed maximum pre-clipping gradient norms are {max_grad_t_unclipped:.3f} for the critic and {max_grad_b_unclipped:.3f} for $B$. The corresponding non-finite-event counts are {full_nonfinite} and {unclipped_nonfinite}. These observations support interpreting clipping primarily as a numerical safeguard here, rather than claiming a systematic accuracy improvement.

Row normalization does not systematically improve the separation metrics in this benchmark (mean SNR {snr_full:.2f} dB with normalization versus {row_snr:.2f} dB without it), but it provides explicit scale control for the demixing matrix. The mean final row norm is {full_row_norm:.4f} for the full method, whereas the unnormalized runs span observed row norms from {unnormalized_row_min:.4f} to {unnormalized_row_max:.4f} (mean {unnormalized_row_norm:.4f}). Thus, row normalization is best interpreted as controlling the scale of $B$, not as a component that must always increase SNR.

The secondary `mean_abs_output_corr` diagnostic is retained in the detailed CSV but is not used as a primary accuracy metric because the benchmark sources are intentionally dependent. The optional clipping stress-test is {'enabled' if cfg.RUN_CLIPPING_STRESS_TEST else 'disabled'} in the current configuration.
"""
    destination.write_text(text, encoding="utf-8")


def assert_paired_scenarios(results: pd.DataFrame) -> None:
    counts = results.groupby("seed")["scenario_digest"].nunique()
    if not bool((counts == 1).all()):
        raise AssertionError("Variants did not receive identical scenarios within every seed.")


def sort_results_by_config(results: pd.DataFrame) -> pd.DataFrame:
    variant_order = {variant["name"]: idx for idx, variant in enumerate(cfg.VARIANTS)}
    sorted_results = results.copy()
    sorted_results["_variant_order"] = sorted_results["Variant"].map(variant_order)
    sorted_results["_variant_order"] = sorted_results["_variant_order"].fillna(
        len(variant_order)
    )
    sorted_results = sorted_results.sort_values(["_variant_order", "seed"]).drop(
        columns="_variant_order"
    )
    return sorted_results.reset_index(drop=True)


def select_variants(args: argparse.Namespace) -> tuple[dict[str, Any], ...]:
    requested_names: list[str] = []
    if args.clipping_only:
        requested_names.extend(CLIPPING_ABLATION_VARIANTS)
    if args.only_variant:
        requested_names.extend(args.only_variant)

    if not requested_names:
        return tuple(cfg.VARIANTS)

    configured = {str(variant["name"]): variant for variant in cfg.VARIANTS}
    unknown = sorted(set(requested_names).difference(configured))
    if unknown:
        known = ", ".join(configured)
        raise ValueError(
            f"Unknown variant(s): {unknown}. Available variants are: {known}"
        )

    requested_set = set(requested_names)
    return tuple(
        variant for variant in cfg.VARIANTS if str(variant["name"]) in requested_set
    )


def merge_refreshed_results(
    existing_results: pd.DataFrame,
    refreshed_results: pd.DataFrame,
) -> pd.DataFrame:
    if existing_results.empty:
        combined = refreshed_results.copy()
    else:
        refreshed_variants = set(refreshed_results["Variant"].astype(str))
        refreshed_seeds = set(refreshed_results["seed"].astype(int))
        keep_mask = ~(
            existing_results["Variant"].astype(str).isin(refreshed_variants)
            & existing_results["seed"].astype(int).isin(refreshed_seeds)
        )
        combined = pd.concat(
            [existing_results.loc[keep_mask], refreshed_results],
            ignore_index=True,
            sort=False,
        )

    combined = sort_results_by_config(combined)
    assert_paired_scenarios(combined)
    return combined


def append_incremental_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(
        path,
        mode="a",
        header=not path.exists(),
        index=False,
        float_format="%.12g",
    )


def canonicalize_incremental_results(
    frame: pd.DataFrame,
    *,
    seeds,
    variants,
) -> pd.DataFrame:
    if frame.empty:
        return frame
    variant_names = [str(variant["name"]) for variant in variants]
    selected = frame.loc[
        frame["Variant"].astype(str).isin(variant_names)
        & frame["seed"].astype(int).isin([int(seed) for seed in seeds])
    ].copy()
    if selected.empty:
        return selected
    selected["_variant_order"] = selected["Variant"].map(
        {name: idx for idx, name in enumerate(variant_names)}
    )
    selected["_row_order"] = np.arange(len(selected))
    selected = selected.sort_values(["_row_order"]).drop_duplicates(
        ["Variant", "seed"],
        keep="last",
    )
    selected = selected.drop(columns=["_row_order"])
    selected = selected.sort_values(["_variant_order", "seed"]).drop(
        columns="_variant_order"
    )
    return selected.reset_index(drop=True)


def run_variant_grid(
    *,
    seeds,
    n_samples: int,
    num_epochs: int,
    variants,
    copula_theta: float,
    cond_max: float,
    learning_rate: float,
    run_label: str,
    incremental_path: Path | None = None,
) -> pd.DataFrame:
    LOGGER.info(
        "Starting %s: seeds=%s, N=%d, D=%d, theta=%.2f, epochs=%d, lr=%.2g",
        run_label,
        list(seeds),
        n_samples,
        cfg.DIMENSION,
        copula_theta,
        num_epochs,
        learning_rate,
    )
    existing_incremental = (
        pd.read_csv(incremental_path)
        if incremental_path is not None and incremental_path.exists()
        else pd.DataFrame()
    )
    canonical_existing = canonicalize_incremental_results(
        existing_incremental,
        seeds=seeds,
        variants=variants,
    )
    completed_keys = set()
    if not canonical_existing.empty:
        ok_existing = canonical_existing.loc[canonical_existing["status"] == "ok"]
        completed_keys = {
            (int(row.seed), str(row.Variant))
            for row in ok_existing.itertuples(index=False)
        }
        LOGGER.info(
            "%s: reusing %d completed rows from %s",
            run_label,
            len(completed_keys),
            incremental_path,
        )

    rows: list[dict[str, Any]] = canonical_existing.to_dict("records")
    for seed in seeds:
        scenario = make_dependent_fgm_scenario(
            int(seed),
            int(n_samples),
            copula_theta=float(copula_theta),
            cond_max=float(cond_max),
        )
        digest = array_digest(
            scenario["sources"], scenario["x_method"], scenario["method_mixing"]
        )
        LOGGER.info(
            "%s seed %d: scenario=%s, cond(A)=%.3f",
            run_label,
            seed,
            digest,
            np.linalg.cond(scenario["mixing"]),
        )
        for variant in variants:
            key = (int(seed), str(variant["name"]))
            if key in completed_keys:
                LOGGER.info(
                    "%s seed %d: skipping already completed %s",
                    run_label,
                    seed,
                    variant["name"],
                )
                continue
            output_clip = float(cfg.OUTPUT_CLIP) if bool(variant["use_clipping"]) else None
            critic_grad_clip = float(cfg.GRAD_CLIP) if bool(variant["use_clipping"]) else None
            separator_grad_clip = float(cfg.GRAD_CLIP) if bool(variant["use_clipping"]) else None
            LOGGER.info(
                (
                    "%s seed %d: running %s | rank_matching=%s, output_clip=%s, "
                    "critic_grad_clip=%s, separator_grad_clip=%s, row_norm=%s, "
                    "batch=%d, epochs=%d, lr=%.3g, target=%s, theta=%.2f"
                ),
                run_label,
                seed,
                variant["name"],
                bool(variant["use_rank_matching"]),
                output_clip,
                critic_grad_clip,
                separator_grad_clip,
                bool(variant["use_row_normalization"]),
                cfg.BATCH_SIZE,
                num_epochs,
                learning_rate,
                cfg.COPULA_FAMILY,
                copula_theta,
            )
            row = run_one_variant(
                variant,
                scenario,
                int(seed),
                int(num_epochs),
                copula_theta=float(copula_theta),
                learning_rate=float(learning_rate),
            )
            rows.append(row)
            if incremental_path is not None:
                append_incremental_row(incremental_path, row)
            LOGGER.info(
                "%s seed %d: %s -> status=%s, SNR=%s, time=%.2fs, nonfinite=%s",
                run_label,
                seed,
                variant["name"],
                row["status"],
                "NA" if not np.isfinite(row["snr_db"]) else f"{row['snr_db']:.3f}",
                row["time_s"],
                row.get("num_nonfinite_events", "NA"),
            )

    if incremental_path is not None and incremental_path.exists():
        results = canonicalize_incremental_results(
            pd.read_csv(incremental_path),
            seeds=seeds,
            variants=variants,
        )
    else:
        results = pd.DataFrame(rows)
    results = sort_results_by_config(results)
    assert_paired_scenarios(results)
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run one seed, 256 samples, and two epochs; write only under logs/smoke_outputs.",
    )
    parser.add_argument(
        "--clipping-only",
        action="store_true",
        help=(
            "Run only the clipping pair: Full method and without "
            "critic/gradient clipping."
        ),
    )
    parser.add_argument(
        "--only-variant",
        action="append",
        default=None,
        help=(
            "Run only a configured variant by exact name. Can be repeated. "
            "Ignored when no value is provided."
        ),
    )
    parser.add_argument(
        "--refresh-existing",
        action="store_true",
        help=(
            "After a partial non-smoke run, replace matching variant/seed rows in "
            "results_exp11_ablation.csv and rebuild the derived tables."
        ),
    )
    return parser.parse_args()


def main() -> int:
    configure_utf8_console()
    args = parse_args()
    if abs(cfg.COPULA_THETA) >= fgm_theta_limit(cfg.DIMENSION):
        raise ValueError("COPULA_THETA is outside the valid FGM range.")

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
    selected_variants = select_variants(args)
    if args.refresh_existing and args.smoke_test:
        raise ValueError("--refresh-existing is only allowed for the full output directory.")
    if args.refresh_existing and len(selected_variants) == len(cfg.VARIANTS):
        LOGGER.warning(
            "--refresh-existing was requested with the full variant grid; this is equivalent "
            "to regenerating the full result file."
        )

    refreshed_results = run_variant_grid(
        seeds=seeds,
        n_samples=int(n_samples),
        num_epochs=int(num_epochs),
        variants=selected_variants,
        copula_theta=cfg.COPULA_THETA,
        cond_max=cfg.COND_MAX,
        learning_rate=cfg.LEARNING_RATE,
        run_label="Exp11 main",
        incremental_path=output_dir / cfg.INCREMENTAL_RESULTS_FILENAME,
    )

    results_path = output_dir / cfg.RESULTS_FILENAME
    if args.refresh_existing:
        existing_results = (
            pd.read_csv(results_path) if results_path.exists() else pd.DataFrame()
        )
        results = merge_refreshed_results(existing_results, refreshed_results)
        summary_variants = cfg.VARIANTS
    else:
        results = refreshed_results
        summary_variants = selected_variants

    numeric_summary = compute_numeric_summary(results, variants=summary_variants)
    display_summary = build_display_summary(numeric_summary)
    statistics = compute_paired_statistics(results)
    directional_counts = compute_directional_counts(results)
    summary_path = output_dir / cfg.SUMMARY_FILENAME
    latex_path = output_dir / cfg.LATEX_FILENAME
    stats_path = output_dir / cfg.STATS_FILENAME
    directional_counts_path = output_dir / cfg.DIRECTIONAL_COUNTS_FILENAME
    interpretation_path = output_dir / cfg.INTERPRETATION_FILENAME
    results.to_csv(results_path, index=False, float_format="%.12g")
    display_summary.to_csv(summary_path, index=False)
    write_latex_table(numeric_summary, latex_path)
    statistics.to_csv(stats_path, index=False, float_format="%.12g")
    directional_counts.to_csv(directional_counts_path, index=False)
    write_automatic_interpretation(results, statistics, interpretation_path)

    LOGGER.info("Wrote %s", results_path)
    LOGGER.info("Wrote %s", summary_path)
    LOGGER.info("Wrote %s", latex_path)
    LOGGER.info("Wrote %s", stats_path)
    LOGGER.info("Wrote %s", directional_counts_path)
    LOGGER.info("Wrote %s", interpretation_path)
    LOGGER.info("Successful runs: %d/%d", int((results["status"] == "ok").sum()), len(results))

    successful_runs = (
        results.assign(success=results["status"].eq("ok").astype(int))
        .groupby("Variant", sort=False)
        .agg(n_success=("success", "sum"), n_total=("status", "size"))
        .reset_index()
    )
    successful_runs["Successful runs"] = successful_runs.apply(
        lambda row: f"{int(row['n_success'])}/{int(row['n_total'])}", axis=1
    )
    successful_runs = successful_runs[["Variant", "Successful runs"]]

    print("\n=== Exp11 summary ===")
    print(display_summary.to_string(index=False))
    print("\n=== Paired statistical tests ===")
    print(statistics.to_string(index=False))
    print("\n=== Directional counts ===")
    print(directional_counts.to_string(index=False))
    print("\n=== Successful runs by variant ===")
    print(successful_runs.to_string(index=False))

    if cfg.RUN_CLIPPING_STRESS_TEST and not args.smoke_test:
        if abs(cfg.STRESS_THETA) >= fgm_theta_limit(cfg.DIMENSION):
            raise ValueError("STRESS_THETA is outside the valid FGM range.")
        stress_names = {"Full method", "without critic/gradient clipping"}
        stress_variants = tuple(
            variant for variant in cfg.VARIANTS if variant["name"] in stress_names
        )
        stress_results = run_variant_grid(
            seeds=cfg.SEEDS,
            n_samples=cfg.N_SAMPLES,
            num_epochs=cfg.STRESS_NUM_EPOCHS,
            variants=stress_variants,
            copula_theta=cfg.STRESS_THETA,
            cond_max=cfg.STRESS_COND_MAX,
            learning_rate=cfg.STRESS_LEARNING_RATE,
            run_label="Exp11 clipping stress-test",
        )
        stress_numeric = compute_numeric_summary(stress_results, variants=stress_variants)
        stress_display = build_display_summary(stress_numeric)
        stress_results_path = output_dir / cfg.STRESS_RESULTS_FILENAME
        stress_summary_path = output_dir / cfg.STRESS_SUMMARY_FILENAME
        stress_results.to_csv(stress_results_path, index=False, float_format="%.12g")
        stress_display.to_csv(stress_summary_path, index=False)
        LOGGER.info("Wrote %s", stress_results_path)
        LOGGER.info("Wrote %s", stress_summary_path)
    elif cfg.RUN_CLIPPING_STRESS_TEST and args.smoke_test:
        LOGGER.info("Skipping optional clipping stress-test during --smoke-test.")
    else:
        LOGGER.info("Optional clipping stress-test is disabled.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
