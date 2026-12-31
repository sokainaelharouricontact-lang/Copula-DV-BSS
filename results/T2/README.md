# T2 · Theoretical Note T2 — Stabilized rank-matched gradient

[Repository](../../README.md) · [Response index](../../responses.md) · **2.2 · T2** 

Use summary.csv and descent_checks.csv for Section T2.10. The fixed-critic error uses all 12 states. The comparison with the KL gradient excludes the three true-separator states. Each individual file records a specific seed and state. The input arrays and frozen critic states are in R1/exp2/diagnostic_rank_init.

[Open the main records](summary.csv) · [Inputs and frozen states](../../R1/exp2/diagnostic_rank_init/)

## Published tables

| ID | Description |
|---|---|
| [T2.1](tables/Table_T2.1.csv) | Mean per-state gradient RMSE (nat/radian) by reference construction and batch size. |

## Figures

- [Figure T2.1 · t2_gradient_errors.png](Figure_T2.1/t2_gradient_errors.png)

## Source files

- [identifiabilite/r43_gradient_fgm/run_diagnostic.py](../../R1/identifiabilite/r43_gradient_fgm/run_diagnostic.py)
- [identifiabilite/r43_gradient_fgm/refine_precision.py](../../R1/identifiabilite/r43_gradient_fgm/refine_precision.py)

## Response letter

R2.3, R2.4, R2.8, R4.3
