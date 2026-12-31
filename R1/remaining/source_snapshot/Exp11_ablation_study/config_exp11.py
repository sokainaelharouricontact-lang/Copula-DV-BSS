from __future__ import annotations


N_SAMPLES = 4000
DIMENSION = 2
SEEDS = tuple(range(20))
COND_MAX = 15.0
COPULA_FAMILY = "fgm"
COPULA_THETA = 0.90
WHITEN_INPUT = True


NUM_EPOCHS = 800
BATCH_SIZE = 1024
LEARNING_RATE = 1e-3
HIDDEN_DIM = 128
LOG_EVERY = 200
OUTPUT_CLIP = 8.0
EXP_CLIP = 10.0
GRAD_CLIP = 5.0
PROBABILITY_CLIP_EPS = 1e-6
CRITIC_STEPS = 1
LR_GAMMA = 0.1
MILESTONES = None
TRACK_TRAINING_SNR = False


RUN_CLIPPING_STRESS_TEST = False
STRESS_THETA = 0.95
STRESS_COND_MAX = 30.0
STRESS_LEARNING_RATE = 2e-3
STRESS_NUM_EPOCHS = 800


TORCH_SEED = 42
COPULA_SEED = 1234


VARIANTS = (
    {
        "name": "Full method",
        "use_rank_matching": True,
        "use_clipping": True,
        "use_row_normalization": True,
    },
    {
        "name": "without target-copula rank matching",
        "use_rank_matching": False,
        "use_clipping": True,
        "use_row_normalization": True,
    },
    {
        "name": "without critic/gradient clipping",
        "use_rank_matching": True,
        "use_clipping": False,
        "use_row_normalization": True,
    },
    {
        "name": "without row normalization",
        "use_rank_matching": True,
        "use_clipping": True,
        "use_row_normalization": False,
    },
)


RESULTS_FILENAME = "results_exp11_ablation.csv"
INCREMENTAL_RESULTS_FILENAME = "results_exp11_ablation_incremental.csv"
SUMMARY_FILENAME = "summary_exp11_ablation.csv"
LATEX_FILENAME = "summary_exp11_ablation.tex"
STATS_FILENAME = "stats_exp11_ablation.csv"
DIRECTIONAL_COUNTS_FILENAME = "directional_counts_exp11.csv"
INTERPRETATION_FILENAME = "interpretation_exp11_ablation.md"
STRESS_RESULTS_FILENAME = "results_exp11_clipping_stress.csv"
STRESS_SUMMARY_FILENAME = "summary_exp11_clipping_stress.csv"
LOG_FILENAME = "logs/run_exp11_ablation.log"


METRIC_SPECS = (
    ("snr_db", "SNR ↑", "max", ".2f"),
    ("mse", "MSE ↓", "min", ".3e"),
    ("amari", "Amari ↓", "min", ".4f"),
    ("matched_abs_corr", "|r| ↑", "max", ".4f"),
    ("time_s", "Time (s) ↓", "min", ".2f"),
)
