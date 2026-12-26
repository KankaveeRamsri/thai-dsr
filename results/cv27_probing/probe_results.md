# Layer probes: speaker, F0 and content

Validation: 305 clips, 48 speakers not used for fitting. Score [95% CI], 10,000 speaker resamples. Descriptive. Method and reading rules: `docs/probing_plan.md`. **Content comes from the corrected probe (Deviation 1)**; the registered one did not converge and is listed under secondary scores.

## Main table

| target | layer | clean | severe | clean − severe | reading |
|---|---|---|---|---|---|
| Speaker, AUC | 3 | 1.00 [0.99, 1.00] | 0.88 [0.85, 0.90] | 0.12 [0.09, 0.15] | reduced by the distortion |
| Speaker, AUC | 6 | 0.99 [0.99, 1.00] | 0.86 [0.83, 0.89] | 0.13 [0.11, 0.16] | reduced by the distortion |
| Speaker, AUC | 9 | 0.98 [0.98, 0.99] | 0.83 [0.81, 0.86] | 0.15 [0.13, 0.18] | reduced by the distortion |
| Speaker, AUC | 12 | 0.94 [0.92, 0.96] | 0.78 [0.75, 0.81] | 0.17 [0.14, 0.19] | reduced by the distortion |
| Speaker, AUC | 18 | 0.91 [0.88, 0.93] | 0.74 [0.70, 0.77] | 0.17 [0.14, 0.20] | reduced by the distortion |
| Speaker, AUC | 24 | 0.83 [0.80, 0.86] | 0.65 [0.62, 0.68] | 0.18 [0.15, 0.21] | reduced by the distortion |
| F0, R² | 3 | 0.88 [0.83, 0.92] | 0.83 [0.79, 0.86] | 0.05 [0.01, 0.09] | reduced by the distortion |
| F0, R² | 6 | 0.83 [0.78, 0.88] | 0.80 [0.76, 0.83] | 0.03 [-0.01, 0.07] | no reduction shown |
| F0, R² | 9 | 0.75 [0.70, 0.80] | 0.74 [0.70, 0.77] | 0.01 [-0.03, 0.06] | no reduction shown |
| F0, R² | 12 | 0.69 [0.63, 0.73] | 0.68 [0.64, 0.72] | 0.01 [-0.04, 0.05] | no reduction shown |
| F0, R² | 18 | 0.60 [0.55, 0.64] | 0.61 [0.57, 0.65] | -0.02 [-0.06, 0.02] | no reduction shown |
| F0, R² | 24 | 0.45 [0.40, 0.50] | 0.48 [0.43, 0.52] | -0.03 [-0.08, 0.02] | no reduction shown |
| Content, 1 − CER | 3 | 0.47 [0.45, 0.49] | 0.18 [0.17, 0.19] | 0.29 [0.27, 0.31] | reduced by the distortion |
| Content, 1 − CER | 6 | 0.62 [0.60, 0.64] | 0.24 [0.23, 0.25] | 0.38 [0.36, 0.39] | reduced by the distortion |
| Content, 1 − CER | 9 | 0.76 [0.74, 0.78] | 0.27 [0.26, 0.29] | 0.49 [0.48, 0.51] | reduced by the distortion |
| Content, 1 − CER | 12 | 0.84 [0.82, 0.85] | 0.31 [0.29, 0.32] | 0.53 [0.52, 0.55] | reduced by the distortion |
| Content, 1 − CER | 18 | 0.98 [0.97, 0.99] | 0.41 [0.39, 0.44] | 0.57 [0.54, 0.59] | reduced by the distortion |
| Content, 1 − CER | 24 | 0.99 [0.98, 0.99] | 0.44 [0.41, 0.47] | 0.55 [0.51, 0.57] | reduced by the distortion |

Chance: 0.5 for the speaker AUC, 0 for F0, and for content the same outputs against other speakers' sentences (-0.09 to 0.06). The encoder was fine-tuned with character CTC on Common Voice 7.0 Thai, which holds most of these clips: content scores do not show how it does on new speech.

## Expected pattern (written before the run)

| target | input | expected | seen | deciding difference | result |
|---|---|---|---|---|---|
| Speaker, AUC | clean | falls with depth | Spearman -1.00 | L3 − L24: 0.16 [0.14, 0.19] | **as expected** |
| Speaker, AUC | severe | falls with depth | Spearman -1.00 | L3 − L24: 0.23 [0.20, 0.26] | **as expected** |
| F0, R² | clean | falls with depth | Spearman -1.00 | L3 − L24: 0.43 [0.39, 0.48] | **as expected** |
| F0, R² | severe | falls with depth | Spearman -1.00 | L3 − L24: 0.35 [0.32, 0.38] | **as expected** |
| Content, 1 − CER | clean | highest at 12, 18 or 24 | highest at layer 24 | L24 − L3: 0.52 [0.50, 0.54] | **as expected** |
| Content, 1 − CER | severe | highest at 12, 18 or 24 | highest at layer 24 | L24 − L3: 0.26 [0.23, 0.29] | **as expected** |

## Speaker separation (AUC, 0.5 = chance)

One LDA per layer, fitted on clean and severe train clips together.

| reader | clean – clean | severe – severe | severe – clean | severe – clean, 2 clips averaged | severe – clean, no LDA |
|---|---|---|---|---|---|
| layer03 | 1.00 [0.99, 1.00] | 0.88 [0.85, 0.90] | 0.90 [0.88, 0.92] | 0.96 [0.95, 0.97] | 0.77 [0.72, 0.82] |
| layer06 | 0.99 [0.99, 1.00] | 0.86 [0.83, 0.89] | 0.89 [0.87, 0.91] | 0.96 [0.95, 0.97] | 0.77 [0.72, 0.82] |
| layer09 | 0.98 [0.98, 0.99] | 0.83 [0.81, 0.86] | 0.86 [0.83, 0.88] | 0.94 [0.92, 0.96] | 0.72 [0.67, 0.77] |
| layer12 | 0.94 [0.92, 0.96] | 0.78 [0.75, 0.81] | 0.80 [0.77, 0.83] | 0.91 [0.88, 0.93] | 0.66 [0.62, 0.70] |
| layer18 | 0.91 [0.88, 0.93] | 0.74 [0.70, 0.77] | 0.75 [0.72, 0.78] | 0.86 [0.82, 0.89] | 0.61 [0.58, 0.65] |
| layer24 | 0.83 [0.80, 0.86] | 0.65 [0.62, 0.68] | 0.67 [0.64, 0.69] | 0.78 [0.74, 0.81] | 0.57 [0.54, 0.61] |
| ECAPA | 0.99 [0.98, 0.99] | 0.71 [0.69, 0.74] | 0.76 [0.72, 0.79] | 0.84 [0.81, 0.87] | – |

Clips averaged per side, the 21 speakers with 8 clips:

| reader | severe – clean, k = 1 | k = 2 | k = 4 | k = 4 − k = 1 | clean – clean, k = 4 |
|---|---|---|---|---|---|
| layer03 | 0.88 [0.85, 0.91] | 0.96 [0.94, 0.97] | 0.98 [0.97, 0.99] | 0.10 [0.08, 0.12] | 1.00 [1.00, 1.00] |
| layer06 | 0.88 [0.84, 0.91] | 0.95 [0.94, 0.97] | 0.99 [0.98, 1.00] | 0.11 [0.08, 0.14] | 1.00 [1.00, 1.00] |
| layer09 | 0.84 [0.81, 0.87] | 0.94 [0.91, 0.96] | 0.98 [0.98, 0.99] | 0.15 [0.12, 0.17] | 1.00 [1.00, 1.00] |
| layer12 | 0.77 [0.72, 0.82] | 0.88 [0.84, 0.91] | 0.96 [0.94, 0.98] | 0.19 [0.16, 0.22] | 1.00 [1.00, 1.00] |
| layer18 | 0.72 [0.68, 0.77] | 0.83 [0.77, 0.88] | 0.93 [0.88, 0.96] | 0.20 [0.17, 0.23] | 1.00 [1.00, 1.00] |
| layer24 | 0.65 [0.62, 0.68] | 0.75 [0.72, 0.79] | 0.87 [0.84, 0.90] | 0.22 [0.21, 0.24] | 0.99 [0.99, 1.00] |
| ECAPA | 0.77 [0.72, 0.82] | 0.84 [0.79, 0.89] | 0.89 [0.84, 0.94] | 0.12 [0.10, 0.15] | 1.00 [1.00, 1.00] |

Mean cosine gap, own speaker minus others (single clips); not comparable between readers:

| reader | clean – clean | severe – severe | severe – clean |
|---|---|---|---|
| layer03 | 0.513 [0.483, 0.542] | 0.237 [0.208, 0.268] | 0.224 [0.202, 0.247] |
| layer06 | 0.471 [0.446, 0.497] | 0.206 [0.179, 0.233] | 0.212 [0.191, 0.235] |
| layer09 | 0.369 [0.344, 0.395] | 0.176 [0.153, 0.200] | 0.177 [0.157, 0.198] |
| layer12 | 0.270 [0.246, 0.294] | 0.132 [0.112, 0.154] | 0.138 [0.120, 0.157] |
| layer18 | 0.217 [0.194, 0.238] | 0.101 [0.084, 0.119] | 0.105 [0.089, 0.121] |
| layer24 | 0.149 [0.133, 0.166] | 0.057 [0.046, 0.068] | 0.065 [0.055, 0.075] |
| ECAPA | 0.394 [0.370, 0.417] | 0.103 [0.089, 0.118] | 0.090 [0.076, 0.104] |

Check with permuted speakers: AUC 0.473 to 0.507.

## Secondary scores

| layer | F0 melody only, clean | F0 melody only, severe | F0: fitted on clean, severe input | content: fitted on clean, severe input |
|---|---|---|---|---|
| 3 | 0.68 [0.62, 0.75] | 0.51 [0.45, 0.57] | 0.76 [0.72, 0.79] | 0.10 [0.10, 0.11] |
| 6 | 0.58 [0.53, 0.64] | 0.44 [0.37, 0.50] | 0.70 [0.66, 0.73] | 0.19 [0.18, 0.20] |
| 9 | 0.46 [0.41, 0.51] | 0.32 [0.26, 0.38] | 0.44 [0.37, 0.50] | 0.25 [0.24, 0.26] |
| 12 | 0.39 [0.33, 0.44] | 0.23 [0.16, 0.29] | 0.26 [0.15, 0.36] | 0.28 [0.26, 0.30] |
| 18 | 0.33 [0.28, 0.38] | 0.14 [0.08, 0.20] | 0.34 [0.27, 0.41] | 0.47 [0.45, 0.50] |
| 24 | 0.27 [0.22, 0.32] | 0.08 [0.02, 0.13] | 0.33 [0.27, 0.38] | 0.41 [0.38, 0.45] |

Content with the registered probe, which did not converge (Deviation 1):

| layer | clean | severe | fitted on clean, severe input |
|---|---|---|---|
| 3 | 0.08 [0.05, 0.10] | 0.13 [0.12, 0.13] | 0.01 [-0.03, 0.05] |
| 6 | 0.11 [0.09, 0.13] | 0.12 [0.11, 0.13] | 0.07 [0.05, 0.09] |
| 9 | 0.75 [0.73, 0.77] | 0.17 [0.16, 0.18] | -0.11 [-0.16, -0.07] |
| 12 | 0.85 [0.83, 0.86] | 0.17 [0.15, 0.20] | 0.07 [0.03, 0.11] |
| 18 | 0.95 [0.94, 0.96] | 0.14 [0.13, 0.15] | 0.29 [0.25, 0.33] |
| 24 | 0.44 [0.39, 0.48] | 0.11 [0.09, 0.13] | 0.06 [0.02, 0.09] |

The distortion moves the median F0 of a clip by 3.0 semitones on average (mean +0.2, SD 3.1); between the clean clips the SD is 5.2.

## Overlap with the encoder's training data

| split | clips | in its train list | in its dev or test list | sentence in its train list | speakers seen |
|---|---|---|---|---|---|
| train | 2383 | 1712 (72%) | 0 | 2048 (86%) | 327 of 379 |
| val | 305 | 211 (69%) | 0 | 253 (83%) | 38 of 48 |

Validation clips outside its train list: 94, from 25 speakers. The encoder was fine-tuned with character CTC on Common Voice 7.0 Thai, which holds most of these clips: content scores do not show how it does on new speech.

| layer | clean, seen clips | clean, unseen clips | severe, seen clips | severe, unseen clips |
|---|---|---|---|---|
| 3 | 0.47 [0.45, 0.50] | 0.46 [0.43, 0.49] | 0.18 [0.17, 0.19] | 0.19 [0.17, 0.20] |
| 6 | 0.62 [0.60, 0.65] | 0.61 [0.57, 0.64] | 0.24 [0.23, 0.26] | 0.23 [0.21, 0.25] |
| 9 | 0.77 [0.75, 0.79] | 0.74 [0.71, 0.78] | 0.28 [0.27, 0.30] | 0.26 [0.23, 0.28] |
| 12 | 0.85 [0.84, 0.87] | 0.81 [0.77, 0.84] | 0.31 [0.29, 0.33] | 0.29 [0.27, 0.33] |
| 18 | 0.99 [0.99, 0.99] | 0.96 [0.95, 0.97] | 0.43 [0.40, 0.46] | 0.38 [0.34, 0.42] |
| 24 | 1.00 [0.99, 1.00] | 0.97 [0.96, 0.98] | 0.46 [0.43, 0.50] | 0.40 [0.35, 0.44] |
