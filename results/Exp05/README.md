# Exp05 · Sample-size scalability

[Repository](../../README.md) · [Response index](../../responses.md) · **3.6 · S5** Sample-size scalability

Seven sample sizes × 20 seeds. Use fixed endpoints for Table 7. Table S18 uses matched800 and matched1600. Figure 1 uses trajectory_metrics.csv. A case is paired across methods at a fixed sample size. Samples are not nested across sizes.

[Open the main records](individual_results.csv) · [Input data](data/)

## Published tables

| ID | Description |
|---|---|
| [7](tables/Table_7.csv) | Sample-size scalability at D=2 : 800 updates for Copula-DV BSS and 30 for Keziou. All entries are mean ± standard deviation over 20 paired seeds. Bold denotes the better mean recovery metric at each N . Timing details are given in Supplementary Section S5. |
| [S18](tables/Table_S18.csv) | Matched-time recovery over 20 paired seeds. T is mean Copula-DV BSS time (s); SNR is mean ± standard deviation. Δ denotes Copula-DV BSS minus Keziou SNR, with pointwise 95% intervals. Adjusted p -values use separate 14-test Holm families for the two budgets. K is the median number of completed Keziou updates; W counts Copula-DV BSS wins. |
| [S18a](tables/Table_S18a.csv) | Mean peak allocated PyTorch memory over 20 cases at each sample size. |

## Figures

- [Figure 1 · precision_time_publication.pdf](Figure_1/precision_time_publication.pdf)

## Source files

- [exp5/extension_memoire_grands_N_v2/campaign.py](../../R1/exp5/extension_memoire_grands_N_v2/campaign.py)
- [exp5/extension_memoire_grands_N_v2/analyze_campaign.py](../../R1/exp5/extension_memoire_grands_N_v2/analyze_campaign.py)

## Response letter

R1.5, R2.6, R4.2, R4.4
