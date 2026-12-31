# Exp09 · Controlled real-audio proof of concept

[Repository](../../README.md) · [Response index](../../responses.md) · **3.10 · S9** Controlled speech separation

Use audio_speech_evidence_final for all results. Table 11 uses speech_shared_gain, endpoint fixed, mixing seed 0. S32 uses the unmodulated condition. Average the five remixes within each pair for matched-time inference. The two calibration pairs are disjoint from the ten evaluation pairs. See the attribution in the repository guide.

[Open the main records](audio_speech_evidence_final/individual_results.csv) · [Input data](data/)

## Published tables

| ID | Description |
|---|---|
| [11](tables/Table_11.csv) | Speech separation with shared gain: mean ± standard deviation over ten paired recordings at fixed update budgets. |
| [S32](tables/Table_S32.csv) | Unmodulated speech: mean ± standard deviation across ten pairs. |
| [S33](tables/Table_S33.csv) | Shared-gain speech: complementary mean recovery metrics; SI-SDR, SDR, SIR and SAR in dB. |

## Source files

- [SOUMISSION_R1/audio_speech_10s_campaign/run_audio_revision.py](../../R1/SOUMISSION_R1/audio_speech_10s_campaign/run_audio_revision.py)
- [SOUMISSION_R1/audio_speech_10s_campaign/revision/analysis_audio.py](../../R1/SOUMISSION_R1/audio_speech_10s_campaign/revision/analysis_audio.py)
- [remaining/src/prepare_audio_data.py](../../R1/remaining/src/prepare_audio_data.py)

## Response letter

R2.7, R3.11, R3.12, R3.13, R4.2, R4.6
