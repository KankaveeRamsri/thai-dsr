# Fusion mapper, layers 3 + 18 (severe): plan

**Status: written 2026-12-26 16:02 +0700 (commit `e7537b2`), approved 2026-12-26 with no change to the go rule. Code added 2026-12-26 18:00 +0700; no fusion model
has been trained.**
Registered as Amendment 11 of `docs/ablation_plan.md`.

## Question

Does a mapper that reads layers 3 and 18 of the *same distorted audio* give the speaker scores of layer 3 and the CER of
layer 18 at once, and does that come from the second layer's information or only from a larger model?

## Why these two layers

Probes on severe validation audio (`results/cv27_probing/probe_results.md`):

| layer | speaker AUC | F0 R² | content 1 − CER |
|---|---|---|---|
| 3 | **0.88** | **0.83** | 0.18 |
| 18 | 0.74 | 0.61 | **0.41** |

Layer 24 probes slightly higher for content (0.44) but its mapper has the worst validation CER (0.710). One pair, no search over pairs.

## What was known when this was written

- **The test set is not fresh.** The same 308 severe clips were already used for the `tempo` ablation, the six Stage 1 DTW layers, the
  signal-processing baselines, the exploratory `spk_margin` table and the unseen-clip analysis (Amendment 10).
  Layer 3 is also the best of six layers on that test set. The probes used validation only, but were planned after those results.
  A fusion result on this test set is therefore supporting evidence, and a confirmation needs new speakers.
- Single-layer mappers:

| system | val CER | val `spk_sim_other` | val `spk_margin` | test CER | test `spk_sim_other` | test `spk_margin` |
|---|---|---|---|---|---|---|
| layer 3 | 0.679 | 0.259 | 0.102 | 0.689 | 0.273 | 0.104 |
| layer 18 | 0.638 | 0.189 | not computed | 0.686 | 0.209 | 0.055 |
| distorted floor | not computed | 0.195 | 0.091 | 0.656 | 0.206 | 0.092 |

- **The CER advantage of layer 18 is seen on validation only** (−0.041 [−0.074, −0.011]). On test it is −0.003 [−0.052, 0.049]. Layer 18 was
  picked as the lowest validation CER of six, so that number is optimistic. The CER part of the idea is the weak part.
- The encoder saw 69% of the validation clips and 70% of the test clips in its own fine-tuning. The content probe of layer 18 scores 0.43 on seen
  and 0.38 on unseen severe clips, so a layer-18 benefit could be somewhat inflated.

## Models

All read **distorted audio only**. DTW targets are used in training only, as in Stage 1. No `tempo_segments` or other distortion parameter.

| name | input | size | parameters | role |
|---|---|---|---|---|
| **F** | layer 3 ⊕ layer 18 | 2,048 | 17,078,608 | **primary** |
| D3 | layer 3 ⊕ layer 3 | 2,048 | 17,078,608 | size control |
| D18 | layer 18 ⊕ layer 18 | 2,048 | 17,078,608 | size control |
| L3, L18 | one layer | 1,024 | 12,884,304 | existing Stage 1 runs, not retrained |

- **Normalisation:** each layer gets its own per-dimension mean and SD from the 2,383 train clips. They must match the statistics stored in
  the single-layer checkpoints (relative difference ≤ 1e-3).
- **Recipe:** Stage 1 unchanged. Same DTW targets, BiLSTM 2 × 512, Adam 1e-3, batch 4, 50 epochs, seed 42, `best.pt` by validation loss,
  UNIVERSAL_V1. Only `input_dim` changes.

### More information or more parameters?

- The 4,194,304 extra parameters are all input weights of the first LSTM layer. F, D3 and D18 have the same shapes, the same count and, with
  seed 42, the same starting weights and clip order. **Only the content of the input differs**, so F − D3 is the effect of adding layer 18
  and F − D18 the effect of adding layer 3.
- D3 − L3 and D18 − L18 show the effect of the wider input alone. They also indicate how much a run moves without new information.
- **Limit of this control.** A duplicated input adds parameters but no new function: the two weight sets act as their sum. It controls for
  count, start values and optimisation, not for extra *usable* capacity. That is unlikely to matter here: the single-layer mappers already
  overfit (layer 3: train loss 0.56, validation 1.06; best epochs 31 and 18 of 50).
- **Not chosen:** a learned projection 2,048 → 1,024 adds 2.1 million weights of its own, so its size does not match either. A fixed PCA to
  2 × 512 matches the single-layer size exactly but discards information, so a null result could not be read.
- F cannot tell "layer 18" from "any deeper second layer". That needs another pair and is not part of this plan.

## Hypotheses (severe test, F against the others)

| # | comparison | metric | prediction | test |
|---|---|---|---|---|
| FU1 | F − L3 | CER | lower | superiority, Holm over FU1–FU3 |
| FU2 | F − L18 | `spk_sim_other` | higher | superiority, same family |
| FU3 | F − L18 | `spk_margin` | higher | superiority, same family |
| FU4 | F − L3 | `spk_sim_other` | not lower by 0.02 or more | non-inferiority: 95% CI above −0.02 |
| FU5 | F − L3 | `spk_margin` | not lower by 0.015 or more | non-inferiority: 95% CI above −0.015 |
| FU6 | F − L18 | CER | none | two-sided, reported with its CI |
| FC1 | F − D3 | CER | lower | size control, Holm over FC1–FC3 |
| FC2 | F − D18 | `spk_sim_other` | higher | size control, same family |
| FC3 | F − D18 | `spk_margin` | higher | size control, same family |
| FH5 | F − floor | CER | lower | the thesis success criterion, one test |

- Statistics as in Stage 1: two-sided Wilcoxon on 48 speakers, α = 0.05, 95% speaker-clustered bootstrap (10,000, seed 42), and the seed-43 rule for
  significant differences below 0.02.
- The margins 0.02 and 0.015 are about one third of the layer 3 − layer 18 gaps on test (0.063 and 0.049).
- **Power.** The test CI of a paired CER difference is about ±0.05, and the largest gain layer 18 has shown is 0.041. FU1 and FC1 can easily
  miss a real gain, and FU6 cannot show that F and L18 are equal.
- **Expected:** FU2 and FU3 likely, FU4 and FU5 open, FU1 uncertain, FH5 unlikely. The mapper is trained on mel L1, which layer 3 already serves
  better (validation loss 1.059 against 1.164), so F may lean on layer 3 and behave like it.

**Wording**
- "Combines the strengths of both layers" only if FU1–FU5 all pass. Otherwise name only the metrics that passed.
- "Because of the added layer, not the size" for a metric only if its FC test passes too.
- "Improves intelligibility" only if FH5 passes. No statement that F preserves speaker identity: rule B3 is not reopened.

## Go / no-go on validation (305 severe clips, 48 speakers)

Point estimates, fixed now. **Go only if all hold:**

| | condition | single layers |
|---|---|---|
| G1 | CER ≤ 0.658 (layer 18 + 0.02) | L3 fails (0.679) |
| G2 | `spk_sim_other` ≥ 0.239 (layer 3 − 0.02) | L18 fails (0.189) |
| G3 | `spk_margin` ≥ 0.087 (layer 3 − 0.015) | L18 computed in this run |
| G4 | F beats D3 by ≥ 0.02 CER, and D18 by ≥ 0.02 `spk_sim_other` and ≥ 0.015 `spk_margin` | |

- **No-go:** the validation table is the result and the test set is not touched. No second try with other layers, sizes or settings.
- **Go:** one test run on the 308 severe clips with F, D3 and D18, after separate approval. L3, L18 and floor scores are reused. Everything
  is reported whatever the outcome.
- Validation already served the DTW feature, `best.pt`, the Stage 2 layer, the baselines and the probes, so its scores are optimistic and support no claim.
- Descriptive on validation: CER of the floor, seen and unseen clips separately, and the change in mel L1 when one half of F's input is set to its mean
  (shows which layer F relies on). On test, F's comparisons are also shown on the 93 unseen clips.

## Compute

| part | where | basis | time |
|---|---|---|---|
| SMOKE | Kaggle T4 | a few clips, 2 epochs; measures seconds per epoch | about 0.3 h |
| extraction (both layers, one pass) and checks | Kaggle T4 | 254 s per pass measured | about 0.3 h |
| F, D3, D18 | Kaggle T4 | 97 s per epoch at 1,024; **assumed** 97–130 s at 2,048 | 4.0–5.4 h |
| **Kaggle total** | one session | time guard at 11 h | **about 4.5–6 h** |
| validation synthesis and speaker scores | Mac | as in Stage 1 | under 1 h |
| validation CER: F, D3, D18, floor | Mac, Whisper | 8.5 s per clip measured | about 2.9 h |
| test CER, only after a go: F, D3, D18 | Mac, Whisper | the same | about 2.2 h |

- The existing dataset `thai-dsr-cv27-dtw` has everything; no new upload. About 5 GB of embeddings go to Kaggle's scratch disk.
- The notebook trains F first, then D3, then D18. Test embeddings are not extracted and the trainer's test pass is switched off, so no `test_loss` exists.
  The 12-clip extraction check of Stage 1 stays; it compares features and gives no score.
- Stage 2 no longer competes for the Kaggle quota: layer 18 is finished and layer 3 will not be run (`docs/ablation_plan.md`, Amendment 12).

## Before the full run

1. Code: two layers in dataset, trainer, inference and evaluator, behind an option. Single-layer runs must give identical results.
2. Tests: per-layer normalisation equals the single-layer statistics; D3's halves are identical; F's halves are layers 3 and 18 in that order; inference
   opens the distorted file only.
3. SMOKE on Kaggle. It needs a push of this branch, which needs approval.

### Implementation notes (added with the code, before any output; hypotheses, go rule and recipe unchanged)

- Trainer: `src/training/train.py --layers 3 18`. Notebook: `notebooks/kaggle_fusion.ipynb`, order F, D3, D18, one folder per model.
- "Relative difference ≤ 1e-3" of the input statistics is the relative L2 difference of the mean vector and of the SD vector, per layer, against
  `results/cv27_dtw_runs/input_stats_layers03_18.npz` (from the Stage 1 checkpoints). Checked before training starts.
- The three models must start from the same weights: a SHA-256 of the initial weights is stored in each checkpoint and compared.
- SMOKE uses 400 train and 80 validation clips and 4 epochs instead of "a few clips, 2 epochs", because a few batches do not give a usable speed. The first
  epoch is not counted. It also times layer 3 alone, to compare the projection with the 96.9 s per epoch measured in Stage 1. Its models are deleted.
- The run stops cleanly at 11 h and continues from the last finished epoch when its output is attached.

## Limits

One seed, one pair of layers, one simulated distortion, a reused test set, an encoder that knows most of the clips, and Whisper as the only listener.
