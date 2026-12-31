# Exp08 · Generalization across copula families and source profiles

[Repository](../../README.md) · [Response index](../../responses.md) · **3.9 · S8** Copula-family and marginal-profile comparison

Use exp8_evidence_final/individual_endpoints.csv. Table 10 and S29 use fixed_updates, S30–S31 use matched_time. S8.4 uses a separate 24-case development set for step selection. The 240 evaluation datasets cover three copulas and four marginal profiles. The archive contains the final increasing-CDF evaluation.

[Open the main records](exp8_evidence_final/individual_endpoints.csv) · [Input data](data/)

## Published tables

| ID | Description |
|---|---|
| [10](tables/Table_10.csv) | Recovery across copula families at fixed update budgets: descriptive mean ± standard deviation over four profiles and 20 paired seeds. |
| [S29](tables/Table_S29.csv) | Profile-level recovery at fixed update budgets: mean ± standard deviation over 20 paired seeds. |
| [S30](tables/Table_S30.csv) | Paired contrasts at 8.31 s: Copula-DV BSS minus Keziou, with pointwise 95% SNR intervals and Holm-adjusted probabilities. |
| [S31](tables/Table_S31.csv) | Descriptive recovery at common time budgets over 240 cases: mean ± standard deviation and mean completed updates. |

## Figures

- [Figure 4 · family_profiles_20seeds.pdf](Figure_4/family_profiles_20seeds.pdf)

## Source files

- [exp8/reevaluation_cdf_pas_20261224/experiment.py](../../R1/exp8/reevaluation_cdf_pas_20261224/experiment.py)
- [exp8/reevaluation_cdf_pas_20261224/analysis.py](../../R1/exp8/reevaluation_cdf_pas_20261224/analysis.py)

## Response letter

R2.1, R3.10, R3.14, R4.2, R4.4
