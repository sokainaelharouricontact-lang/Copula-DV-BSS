from __future__ import annotations


N_SAMPLES = 4000
DIMENSION = 2
SEEDS = tuple(range(20))
COND_MAX = 15.0
DATA_COPULA_FAMILY = "fgm"
DATA_COPULA_THETA = 0.90
WHITEN_INPUT = True


NUM_EPOCHS = 800
BATCH_SIZE = 1024
LEARNING_RATE = 1e-3
HIDDEN_DIM = 128
LOG_EVERY = 200
OUTPUT_CLIP = 8.0
CRITIC_STEPS = 1
LR_GAMMA = 0.1
MILESTONES = None
TORCH_SEED = 42
COPULA_SEED = 1234


RESULTS_FILENAME = "results_exp12_bad_copula.csv"
SUMMARY_FILENAME = "summary_exp12_bad_copula.csv"
FINAL_TABLE_FILENAME = "final_table_exp12_bad_copula.csv"
README_FILENAME = "README_exp12.md"
LOG_FILENAME = "logs/run_exp12_bad_copula.log"
