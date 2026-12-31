# Exp03 · Ablation study on the dependent FGM benchmark

[Repository](../../README.md) · [Response index](../../responses.md) · **3.4 · S3** Component ablation and numerical diagnostics

For Table 5 use inputs/ablation_results.csv. The four variants share 20 seeds. S3.1 uses conditioning_individual.csv and 80 trajectories, with and without normalization in two and five dimensions. The logdet directory restricts the extended experiment to the original mixing law and identity start. S3.2 includes width, batch size, variational estimators and the Gaussian gradient diagnostic. The FGM gradient experiment is in T2.

[Open the main records](inputs/ablation_results.csv) · [Shared inputs](../Exp02/data/)

## Published tables

| ID | Description |
|---|---|
| [5](tables/Table_5.csv) | Ablation on the dependent FGM benchmark: mean ± standard deviation over 20 paired seeds. Bold indicates the best mean in each column. |
| [S9](tables/Table_S9.csv) | Paired SNR differences (dB) between the full method and each ablation control over 20 seeds. |
| [S10](tables/Table_S10.csv) | Recovery and separator conditioning with and without row normalization, 20 paired seeds per dimension. |
| [S11](tables/Table_S11.csv) | Sensitivity to log-determinant regularization at 800 updates, 20 paired seeds per dimension. |
| [S12](tables/Table_S12.csv) | Sensitivity to critic width and mini-batch size, 20 paired seeds per setting. |

## Figures

- [Figure S1 · conditioning_diagnostics.pdf](Figure_S1/conditioning_diagnostics.pdf)

## Source files

- [remaining/source_snapshot/Exp11_ablation_study/run_exp11_ablation.py](../../R1/remaining/source_snapshot/Exp11_ablation_study/run_exp11_ablation.py)
- [exp3/ablation_etendue/study.py](../../R1/exp3/ablation_etendue/study.py)
- [exp3/complement_20_graines_20261224/campaign.py](../../R1/exp3/complement_20_graines_20261224/campaign.py)
- [src/reference_diagnostic.py](../../R1/src/reference_diagnostic.py)
- [protocol/reference_details.json](../../R1/protocol/reference_details.json)

## Response letter

R1.6, R2.2, R2.3, R3.4, R3.5, R3.6, R4.3
