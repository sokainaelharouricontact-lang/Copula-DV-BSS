# Exp04 · Sensitivity to target-copula specification and calibration

[Repository](../../README.md) · [Response index](../../responses.md) · **3.5 · S4** Target-copula specification and calibration

Table 6 uses the three reference families in table6_statistics/inputs. For Tables S13–S17 see estimation, densities and training_diagnostic. The seven paired comparisons against the exact reference and the eight fixed-parameter comparisons have separate Holm adjustments. The five-source calibration experiment is distinct from the main bivariate benchmark.

[Open the main records](table6_statistics/inputs/results_exp12_bad_copula.csv) · [Shared inputs](../Exp02/data/)

## Published tables

| ID | Description |
|---|---|
| [6](tables/Table_6.csv) | Target-family comparison on the FGM benchmark of Exp. 2: mean ± standard deviation over 20 paired cases. Completed runs count executions without numerical failure, not cases meeting a recovery threshold. |
| [S13](tables/Table_S13.csv) | Exact versus calibrated FGM references (20 paired seeds per dimension). SNR: mean ± standard deviation; Amari and θ : means. |
| [S14](tables/Table_S14.csv) | Exact-minus-calibrated SNR differences (dB), paired over 20 seeds. Intervals are pointwise; Holm correction uses the seven-contrast family defined above. W/L counts exact-reference wins/losses, with no ties. |
| [S15](tables/Table_S15.csv) | Reference distances from FGM(0.9); KL in nats. CDF RMSE is integrated; MMD uses Gaussian widths 0.05/0.1/0.2/0.4. |
| [S16](tables/Table_S16.csv) | Assumed FGM parameter: 20 paired seeds at D=2; SNR is mean ± standard deviation and Amari is the mean. Δ is true-parameter minus assumed-parameter SNR, with pointwise 95% intervals. Holm correction covers eight paired t-tests; W counts true-parameter wins. |
| [S17](tables/Table_S17.csv) | Reference estimation from recovered outputs and independence controls (D=2, 20 paired seeds). Δ is exact-minus-variant SNR; Holm correction retains the original seven-contrast family defined in Section S4.2. W counts exact-reference wins. Parameter entries are mean last estimates; the AIC row reports family-selection frequency. |

## Figures

- [Figure S2 · copula_densities.pdf](Figure_S2/copula_densities.pdf)
- [Figure S3 · trajectories_worst_source.pdf](Figure_S3/trajectories_worst_source.pdf)

## Source files

- [remaining/source_snapshot/Exp12_bad_copula/run_exp12_bad_copula.py](../../R1/remaining/source_snapshot/Exp12_bad_copula/run_exp12_bad_copula.py)
- [remaining/src/run_core.py](../../R1/remaining/src/run_core.py)
- [remaining/src/run_extended.py](../../R1/remaining/src/run_extended.py)
- [exp4/diagnostic_local_table6/diagnostic.py](../../R1/exp4/diagnostic_local_table6/diagnostic.py)
- [exp4/diagnostic_entrainement_table6/diagnostic.py](../../R1/exp4/diagnostic_entrainement_table6/diagnostic.py)

## Response letter

R1.3, R2.5, R3.8, R3.9, R4.1
