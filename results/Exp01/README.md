# Exp01 · Independent-copula reference benchmark

[Repository](../../README.md) · [Response index](../../responses.md) · **3.2 · S1** Independent-source control

Three profiles, 20 seeds each. Use individual_results.csv for the 600 main measurements, including Keziou at 30 and 120 updates in float32. For Table S2, use the profile A timing medians on seeds 0–2. The CPU timing pass is separate. In S3, average each contrast over profiles within seed before inference. The 60 input files were reconstructed with make_scenario and checked against all archived mixing matrices.

[Open the main records](individual_results.csv) · [Input data](data/)

## Published tables

| ID | Description |
|---|---|
| [3](tables/Table_3.csv) | Independent-source control: mean ± standard deviation over 60 paired cases (three profiles, 20 seeds each). Time is elapsed fitting time under each method's training budget; FastICA, JADE and RADICAL run on CPU, the other methods on CUDA. Timing conventions are given in Supplementary Section S1. |
| [S1](tables/Table_S1.csv) | SNR (dB), mean ± standard deviation over 20 paired cases per profile. |
| [S2](tables/Table_S2.csv) | Minimum SNR over all 60 cases (three profiles × 20 seeds) and median/maximum final conditioning over the same cases; median runtime (s) on profile A, seeds 0–2 only. Main: CUDA except FastICA, JADE and RADICAL (CPU). CPU pass: six PyTorch threads, OpenMP=6. Keziou: single-precision Torch/CUDA and double-precision NumPy/CPU; no 120-update CPU measurement. |
| [S3](tables/Table_S3.csv) | SNR inference: Copula-DV BSS (θ =0) minus comparator. A: tests and pointwise 95% intervals on 20 seed means, Holm correction over nine contrasts per test; W/L counts seed means (no ties). B: TOST; equivalence requires the 90% interval inside [-3,3] dB. |

## Source files

- [exp1/run_exp1.py](../../R1/exp1/run_exp1.py)
- [exp1/exp1_lib.py](../../R1/exp1/exp1_lib.py)
- [exp1/keziou_blocs_precision/study.py](../../R1/exp1/keziou_blocs_precision/study.py)

## Response letter

R1.7, R4.2

The consolidated file merges the main rows with the blockwise single-precision Keziou endpoints. The two S3 files recompute seed-level differences and pooled paired tests from those rows. The test families cover nine comparators each.
