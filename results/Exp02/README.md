# Exp02 · Dependent FGM benchmark

[Repository](../../README.md) · [Response index](../../responses.md) · **3.3 · S2** Dependent-source validation

Start with Table4/table4_reporting_float32.csv. Table 4 uses Keziou at 30 updates. Table S4 also reports 60 and 120. The 20-test Holm family includes 30 and 120. In S2/individual_results.csv, quantile maps to S5, latent to S6–S7, and matched to S8. The benchmark files also supply Experiments 3 and 4. Seeds 10000–10019 are reserved for external calibration. Shared-factor calibration and held-out sources are separate. Alignment records are for the sign diagnostic only.

[Open the main records](Table4/table4_reporting_float32.csv) · [Input data](data/)

## Published tables

| ID | Description |
|---|---|
| [4](tables/Table_4.csv) | Dependent FGM benchmark over 20 paired cases (mean ± standard deviation). MSE is reported in units of 10^-3, and time in seconds. Timing conventions are detailed in Supplementary Section S2.1. |
| [S4](tables/Table_S4.csv) | Keziou at three fixed iteration budgets on 20 paired datasets (mean ± standard deviation). |
| [S5](tables/Table_S5.csv) | Generation control on the 20 Table 4 cases: SNR (dB), mean ± standard deviation, and the paired quantile-minus-rank difference with pointwise 95% interval; Holm correction over the three methods. |
| [S6](tables/Table_S6.csv) | Shared-factor study with the Table 4 mixing generator and identity start, 20 paired seeds: mean ± standard deviation, number of cases with SNR ≥ 30 dB, and median elapsed time to the evaluated iterate (s). |
| [S7](tables/Table_S7.csv) | Paired SNR contrasts (dB) for Table S6. Intervals are pointwise; Holm correction covers the five contrasts. W/L are wins/losses for the first configuration. |
| [S8](tables/Table_S8.csv) | SNR (dB), mean ± standard deviation. Paired t-test p-values compare DV with each Keziou variant; Holm covers six contrasts. |

## Source files

- [exp2/table4_complet_20graines/run_table4.py](../../R1/exp2/table4_complet_20graines/run_table4.py)
- [exp2/keziou_blocs_precision/study.py](../../R1/exp2/keziou_blocs_precision/study.py)
- [exp2/complements_harmonises_80_v3_20261222/analyze_final.py](../../R1/exp2/complements_harmonises_80_v3_20261222/analyze_final.py)
- [exp2/latent_melange_historique/study.py](../../R1/exp2/latent_melange_historique/study.py)
- [exp2/controle_generation_historique/study.py](../../R1/exp2/controle_generation_historique/study.py)

## Response letter

R1.5, R1.7, R1.8, R1.12, R3.3, R3.7, R4.1, R4.2
