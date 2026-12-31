# Copula-DV BSS

**Variational Blind Source Separation with Prescribed Dependence**

[Response letter index](responses.md) · [Table catalogue](tables.csv) · [Main implementation](R1/source_snapshot/methodes/copula_dv_method.py) · [File manifest](manifest.csv) · [License](LICENSE)

Choose an experiment to find its individual records, data, code, statistical comparisons and figures. Table numbers follow the revised manuscript and consolidated supplement. Table S34 is split into separate files for three and six sources.

## Find a result

| Study | Article section title | Tables | Figures |
|---|---|---|---|
| Protocol · 3.1 | [Experimental rationale and protocol](results/Protocol/) | [1](results/Protocol/tables/Table_1.csv), [2](results/Protocol/tables/Table_2.csv) | — |
| Exp01 · 3.2 · S1 | [Independent-copula reference benchmark](results/Exp01/) | [3](results/Exp01/tables/Table_3.csv), [S1](results/Exp01/tables/Table_S1.csv), [S2](results/Exp01/tables/Table_S2.csv), [S3](results/Exp01/tables/Table_S3.csv) | — |
| Exp02 · 3.3 · S2 | [Dependent FGM benchmark](results/Exp02/) | [4](results/Exp02/tables/Table_4.csv), [S4](results/Exp02/tables/Table_S4.csv), [S5](results/Exp02/tables/Table_S5.csv), [S6](results/Exp02/tables/Table_S6.csv), [S7](results/Exp02/tables/Table_S7.csv), [S8](results/Exp02/tables/Table_S8.csv) | — |
| Exp03 · 3.4 · S3 | [Ablation study on the dependent FGM benchmark](results/Exp03/) | [5](results/Exp03/tables/Table_5.csv), [S9](results/Exp03/tables/Table_S9.csv), [S10](results/Exp03/tables/Table_S10.csv), [S11](results/Exp03/tables/Table_S11.csv), [S12](results/Exp03/tables/Table_S12.csv) | [S1](results/Exp03/Figure_S1/conditioning_diagnostics.pdf) |
| Exp04 · 3.5 · S4 | [Sensitivity to target-copula specification and calibration](results/Exp04/) | [6](results/Exp04/tables/Table_6.csv), [S13](results/Exp04/tables/Table_S13.csv), [S14](results/Exp04/tables/Table_S14.csv), [S15](results/Exp04/tables/Table_S15.csv), [S16](results/Exp04/tables/Table_S16.csv), [S17](results/Exp04/tables/Table_S17.csv) | [S2](results/Exp04/Figure_S2/copula_densities.pdf), [S3](results/Exp04/Figure_S3/trajectories_worst_source.pdf) |
| Exp05 · 3.6 · S5 | [Sample-size scalability](results/Exp05/) | [7](results/Exp05/tables/Table_7.csv), [S18](results/Exp05/tables/Table_S18.csv), [S18a](results/Exp05/tables/Table_S18a.csv) | [1](results/Exp05/Figure_1/precision_time_publication.pdf) |
| Exp06 · 3.7 · S6 | [Dimension scalability](results/Exp06/) | [8](results/Exp06/tables/Table_8.csv), [S19](results/Exp06/tables/Table_S19.csv), [S20](results/Exp06/tables/Table_S20.csv), [S21](results/Exp06/tables/Table_S21.csv) | [2](results/Exp06/Figure_2/dimension_scalability.pdf) |
| Exp07 · 3.8 · S7 | [Sensitivity to dependence strength](results/Exp07/) | [9](results/Exp07/tables/Table_9.csv), [S22](results/Exp07/tables/Table_S22.csv), [S23](results/Exp07/tables/Table_S23.csv), [S24](results/Exp07/tables/Table_S24.csv), [S25](results/Exp07/tables/Table_S25.csv), [S26](results/Exp07/tables/Table_S26.csv), [S27](results/Exp07/tables/Table_S27.csv), [S28](results/Exp07/tables/Table_S28.csv), [S28a](results/Exp07/tables/Table_S28a.csv), [S28b](results/Exp07/tables/Table_S28b.csv) | [3](results/Exp07/Figure_3/strong_dependence.pdf) |
| Exp08 · 3.9 · S8 | [Generalization across copula families and source profiles](results/Exp08/) | [10](results/Exp08/tables/Table_10.csv), [S29](results/Exp08/tables/Table_S29.csv), [S30](results/Exp08/tables/Table_S30.csv), [S31](results/Exp08/tables/Table_S31.csv) | [4](results/Exp08/Figure_4/family_profiles_20seeds.pdf) |
| Exp09 · 3.10 · S9 | [Controlled real-audio proof of concept](results/Exp09/) | [11](results/Exp09/tables/Table_11.csv), [S32](results/Exp09/tables/Table_S32.csv), [S33](results/Exp09/tables/Table_S33.csv) | — |
| Exp10 · 3.11 · S10 | [Comparison with dependence-aware methods](results/Exp10/) | [12](results/Exp10/tables/Table_12.csv), [S33a](results/Exp10/tables/Table_S33a.csv), [S34_D3](results/Exp10/tables/Table_S34_D3.csv), [S34_D6](results/Exp10/tables/Table_S34_D6.csv) | — |
| T1 · 2.1 · T1 | [Theoretical Note T1 — Identifiability](results/T1/) | [T1.1](results/T1/tables/Table_T1.1.csv), [T1.1a](results/T1/tables/Table_T1.1a.csv), [T1.2](results/T1/tables/Table_T1.2.csv) | [T1.1](results/T1/Figure_T1.1/t1_landscape_global_1820000000.png) |
| T2 · 2.2 · T2 | [Theoretical Note T2 — Stabilized rank-matched gradient](results/T2/) | [T2.1](results/T2/tables/Table_T2.1.csv) | [T2.1](results/T2/Figure_T2.1/t2_gradient_errors.png) |

## Verify the published numbers

From the repository root, run the following commands with Python 3.10 or later. The checks use the standard library and read the saved measurements without fitting a model.

~~~sh
python verify.py
python verify.py --files
~~~

The first command recalculates selected results from each of Tables 3–12, the paired FGM gain, the 18 strong-dependence comparisons, the calibration comparisons, the T1 bound and the nine off-solution gradient directions. The second also verifies the SHA-256 digest of each distributed file except the manifest itself.

## Reading the archive

- The tables directories are UTF-8 CSV transcriptions of the typeset values, including rounded means and standard deviations. Blank grouping cells continue the preceding group. See the individual records for full precision.
- A row may correspond to a checkpoint, comparison or source. Count cases by experiment, condition and seed. The speech study uses recording pairs as the statistical units.
- Inputs are NumPy archives. Read them with numpy.load(path, allow_pickle=False). The data for Experiments 3 and 4 share the FGM benchmark in Experiment 2. The first and tenth experiments use reconstructed inputs, as documented in their guides.
- Results for the settings selected in the paper are separated from the development records discussed in S6–S8. Legacy labels inside code and original machine-readable records are preserved. Use the experiment directory and table number for navigation.
- Input files are grouped by published experiment. For S2, matched inputs with identical values may be recorded separately under the two computational methods. The main timings were obtained on the authors' hardware. See [the recorded environment](results/Protocol/environment.json). Timings and floating-point trajectories may differ on another system.

## Code and execution

The [R1](R1/) and [article5_2](article5_2/) trees preserve the source layout used by the experiments. Use the links in each experiment guide to locate the relevant programs. The original folders Exp11_ablation_study and Exp12_bad_copula correspond to published Experiments 3 and 4.

For example, from the repository root in PowerShell, the following commands display the available options for these two training scripts.

~~~powershell
$env:PYTHONPATH = (Resolve-Path R1/source_snapshot).Path
python -B R1/remaining/source_snapshot/Exp11_ablation_study/run_exp11_ablation.py --help
python -B R1/remaining/source_snapshot/Exp12_bad_copula/run_exp12_bad_copula.py --help
~~~

The programs are research source snapshots. Protocols document design choices made before fitting. The individual results and final tables describe the completed runs. Several original campaign launchers check local Windows paths, CUDA devices, process state and historical run manifests. The curated results use publication-based paths. Full retraining with those launchers requires configuring their input locations and external dependencies. Original working directories, process logs and unrelated experiments are omitted. The verification commands above do not require those dependencies.

## Data and external methods

The [speech data](results/Exp09/data/) are derived from the dev-clean split of [LibriSpeech ASR corpus](https://www.openslr.org/12/), V. Panayotov, G. Chen, D. Povey and S. Khudanpur, distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The experiment concatenates utterances, selects ten-second excerpts, resamples to 8 kHz and applies a shared gain in one condition. The selection and provenance files identify the recordings and transformations. The full corpus is excluded.

For external implementations, see [source URLs and hashes](R1/remaining/protocol/third_party_sources.json) and [the comparison manifest](results/Exp10/dependence_aware_evidence/third_party_manifest.json). External source bundles, Octave binaries and installation archives are excluded. Original source hashes refer to the experimental environment. Use the root manifest for distributed copies.

## Installation

The verification script uses only the Python standard library. Retraining requires the packages in [requirements.txt](requirements.txt); the versions of NumPy, SciPy, pandas and PyTorch are those recorded for the experiments. A CUDA build of PyTorch reproduces the reported timings most closely.

~~~sh
python -m pip install -r requirements.txt
~~~

## Check the experimental setup

After installing the dependencies, run the following command from the repository root.

~~~sh
python check_setup.py
~~~

This command checks the statistical routines for Experiment 2, the study plans for Experiments 3 and 9, and the Keziou audit import for Experiment 7. It also imports the source generators and checks the shapes and numerical values of the 240 evaluation datasets for Experiment 8. To run just that check, use `python check_setup.py Exp08`.

These checks do not train models or require the original campaign logs. The archived launchers still refer to the original directory layout and hardware checks described above. The [Experiment 7 guide](results/Exp07/README.md) explains how to distinguish reported endpoints from retrospective diagnostics.

## License

The source code written by the authors is released under the [MIT License](LICENSE). The derived LibriSpeech speech data remain under CC BY 4.0. External implementations are not distributed and keep their own licenses.

## Citation

If you use this code or these results, please cite:

S. Elharouri, A. Ghazdali, Copula-DV BSS: Variational Blind Source Separation with Prescribed Dependence, submitted manuscript, 2026.
