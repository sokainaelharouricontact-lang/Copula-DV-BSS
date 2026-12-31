# Exp07 · Sensitivity to dependence strength

[Repository](../../README.md) · [Response index](../../responses.md) · **3.8 · S7** Sensitivity to dependence strength

Filter individual.csv by part. For Table 9 use fgm with DV800 and Keziou_fixed30. For Figure 3 use strong with DV1600, Keziou_matched_long and FastICA. The sir folder supports S28a and S28b. The setting-selection cohort is separate from the 20 comparison seeds.

[Open the main records](individual.csv) · [Input data](data/)

## Retrospective diagnostics for Sections S7.1 and S7.3

The [retrospective bounds](retrospective_oracle_bounds.csv) report the highest SNR observed along each Keziou trajectory within the specified time horizon. Computing this diagnostic requires the true sources. The analysis evaluates it after fitting and stores it separately from the endpoints used in the comparisons. Use [individual.csv](individual.csv) to reproduce the reported comparisons.

## Published tables

| ID | Description |
|---|---|
| [9](tables/Table_9.csv) | FGM dependence at D=2 : mean ± standard deviation over 20 paired cases. Bold denotes the better mean recovery metric at each level. |
| [S22](tables/Table_S22.csv) | Keziou within the fitting time of Copula-DV BSS at 800 updates. SNR is mean ± standard deviation over 20 cases; Amari and elapsed time are means; update counts are medians. Fixed-update results are given in Table 9 of the main manuscript. |
| [S23](tables/Table_S23.csv) | Paired Copula-DV BSS minus Keziou SNR differences (dB), pointwise 95% confidence intervals and Holm-adjusted p -values. W counts Copula-DV BSS wins among 20 cases. |
| [S24](tables/Table_S24.csv) | Copula-DV BSS continuation from 800 to 3200 updates, 20 paired cases. SNR is mean ± standard deviation; gain intervals are pointwise 95%; p -values use Holm correction over five levels. Time is the mean fitting time at 3200 updates. |
| [S25](tables/Table_S25.csv) | Keziou within the Copula-DV BSS 3200-update time, 20 paired cases. SNR is mean ± standard deviation; updates are medians. Differences are Copula-DV BSS minus Keziou, with pointwise 95% intervals and Holm correction over five levels. W counts Copula-DV BSS SNR wins. |
| [S26](tables/Table_S26.csv) | Keziou setting verification at τ =0.55 : three independent seeds per cell, 60 updates for each setting. SNR is mean ± standard deviation; Amari is the mean. These cases were not used to select the setting. |
| [S27](tables/Table_S27.csv) | Strong-dependence recovery at matched fitting budgets, 20 paired cases per cell. SNR and Amari are mean ± standard deviation; times are means. DV denotes Copula-DV BSS at 1600 updates; K denotes Keziou with the selected setting. |
| [S28](tables/Table_S28.csv) | Paired Copula-DV BSS minus Keziou differences at the main strong-dependence budget. Intervals are pointwise 95%; Holm correction covers 18 cells separately for each metric. W/L denotes SNR wins/losses; there are no ties. |
| [S28a](tables/Table_S28a.csv) | Strong-dependence SIR at matched fitting budgets. Scores are mean ± standard deviation over 20 cases. Differences are DV minus Keziou, with pointwise 95% intervals and Holm-adjusted p -values. W/L counts SIR wins/losses. |
| [S28b](tables/Table_S28b.csv) | FGM SIR (dB), mean ± standard deviation over 20 paired cases. K_30 denotes Keziou at 30 updates; K_t uses the corresponding Copula-DV BSS fitting time. The 3200-update extension is restricted to θ ≥ 0.90 . |

## Figures

- [Figure 3 · strong_dependence.pdf](Figure_3/strong_dependence.pdf)

## Source files

- [exp7/keziou_blocs_cloture_20261222/campaign.py](../../R1/exp7/keziou_blocs_cloture_20261222/campaign.py)
- [exp7/keziou_blocs_cloture_20261222/analysis.py](../../R1/exp7/keziou_blocs_cloture_20261222/analysis.py)
- [exp7/sir_archives_20261224/calculate_sir.py](../../R1/exp7/sir_archives_20261224/calculate_sir.py)

## Response letter

R1.7, R2.6, R4.2, R4.4
