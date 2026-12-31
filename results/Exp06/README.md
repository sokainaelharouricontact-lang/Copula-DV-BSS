# Exp06 · Dimension scalability

[Repository](../../README.md) · [Response index](../../responses.md) · **3.7 · S6** Dimension scalability

The Gumbel study holds pairwise Kendall dependence at 0.5. Use final_results.csv for 600 final fits over five source counts and individual_results.csv for additional checkpoints. There are 100 unique inputs, shared across methods. The setting-selection folder contains the separate grid described in S6.1. The pilot seed is excluded from final results.

[Open the main records](final_results.csv) · [Input data](data/)

## Published tables

| ID | Description |
|---|---|
| [8](tables/Table_8.csv) | Dimension scalability with Gumbel dependence (τ =0.5, N=4000), over 20 paired seeds. SNR: mean ± standard deviation; other entries: means. MSE uses source-scale alignment. |
| [S19](tables/Table_S19.csv) | Copula-DV BSS recovery variability over 20 seeds. SNR summaries are in dB. |
| [S20](tables/Table_S20.csv) | Copula-DV BSS minus full-sample Keziou: paired SNR gains and Holm-adjusted tests. W counts wins among 20 seeds. |
| [S21](tables/Table_S21.csv) | Fitting time (mean ± SD, seconds) and mean peak allocated GPU memory (MiB). |

## Figures

- [Figure 2 · dimension_scalability.pdf](Figure_2/dimension_scalability.pdf)

## Source files

- [dimension_scalability/gumbel_final_20261227/campaign.py](../../R1/dimension_scalability/gumbel_final_20261227/campaign.py)

## Response letter

R1.7, R2.5, R3.15, R4.2, R4.4
