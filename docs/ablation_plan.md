# Fixed-layer ablation: which wav2vec2 layer feeds the mapper (pre-registered)

Status: **pre-registration.** This file is committed before any ablation model is
trained. Anything changed after that commit goes in "Deviations" at the end,
with the date and the reason. The commit that adds this file is the
registration record (`git log --follow docs/ablation_plan.md`).

## Background

- Tempo alignment (option A, `--alignment tempo`) is the standard for this and
  every future run. On the full CV 27.0 test set, the layer-9 tempo mapper beat
  the linear-stretch mapper on every main metric for all 48 test speakers.
  - stoi_melwarp: 0.612 for tempo vs 0.341 (linear, oracle length) and 0.385
    (linear, deployable length).
  - Results are in `<data root>/eval/test_full/summary/`.
- Listening and analysis of the layer-9 tempo mapper show it is intelligible and
  denoised, but harmonics and pitch are smeared. Symptoms: low HNR, F0 errors,
  and low speaker similarity (spk_sim_other 0.203, about the 0.200 level of
  clean clips from *different* speakers).
- This ablation asks how much of that comes from the choice of layer 9. It does
  so by training the identical mapper on other frozen layers.

## Layers and the index convention

Layers: **3, 6, 9, 12, 18, 24.**

A layer number is the index into `outputs.hidden_states` of
`transformers.Wav2Vec2Model(...)(input_values, output_hidden_states=True)` for
`airesearch/wav2vec2-large-xlsr-53-th`. That model has 24 transformer blocks and
`do_stable_layer_norm = true` (pre-LayerNorm blocks). `hidden_states` has 25
entries:

| index | what it is |
|---|---|
| 0 | CNN feature encoder → feature projection, plus the convolutional positional embedding. This is the input to block 1. |
| k = 1…23 | output of transformer block k (residual stream, no final LayerNorm) |
| 24 | output of block 24 **after** the encoder's final LayerNorm (= `last_hidden_state`) |

- This is the convention already used for "layer 9":
  - `src/preprocessing/extract_embedding.py` and `Wav2Vec2ContentEncoder` both
    use `hidden_states[layer]`.
  - Files are named `<clip>_<severity>_layer<NN>.npy`.
- Layer 24 is the only one that passes through a LayerNorm, so its scale differs
  from the others (see Confounds).

## What is held fixed

Everything except the layer is identical across all six runs (3, 6, 9, 12, 18, 24).
All six are trained with the same code, including a new layer-9 run. The recipe is
the W2 layer-9 tempo run (`cv27_layer9_tempo`; commit ef6b427, best epoch 18, best
val loss 1.1004) **plus per-layer input normalisation**. This was added by
Amendment 1 before any ablation training; see Deviations.

| setting | value |
|---|---|
| alignment | `tempo` (target = clean mel warped onto the distorted timeline with the logged tempo segments; embedding interpolated to the distorted mel frame count) |
| encoder | `airesearch/wav2vec2-large-xlsr-53-th`, frozen, fp32 |
| mapper | BiLSTM, `configs/model.yaml` unchanged (2 × 512, LayerNorm, 256 → 80 projection, dropout 0.1) |
| input normalisation (Amendment 1) | `(x − mean) / std` per input dimension. Mean and std are computed per layer over every mapper-input frame of the **train split only**: 2,383 clips, embeddings interpolated to the mel frame count exactly as the mapper sees them. They are stored as model buffers in every checkpoint and in `input_norm.npz` next to `best.pt`, and applied inside `MapperModel.forward`, so training and inference use the same code. Setting: `configs/train.yaml` `data.input_norm: true`. |
| vocoder | HiFi-GAN UNIVERSAL_V1 (evaluation only) |
| data | CV 27.0 Thai speaker split (`data/manifests/cv27_th_*`): train = 2,383 severe clips from 379 speakers; val = 305 severe clips from 48 speakers; test = 308 clips × mild/moderate/severe, 48 speakers |
| optimisation | Adam, lr 1e-3, weight decay 0, batch size 4, ReduceLROnPlateau (patience 5), **50 epochs**, seed 42 |
| model selection | `best.pt` = lowest validation loss over the 50 epochs |
| hardware | Colab GPU. Recorded per session in `run_info.json`; T4 where possible, as for layer 9. |

- Layer 9 is retrained under this recipe (Amendment 1). The W2 layer-9 run
  (`cv27_layer9_tempo`, no input normalisation) is kept unchanged as the W2
  result and is not part of the ablation comparisons.
- Apart from input normalisation, training code is unchanged since ef6b427: the
  loss, optimiser, scheduler, data loading and seeding are the same.
- The only change in `src/utils/time_warp.py` is new inverse functions.
  `warp_frames` gives bit-identical output (max abs diff 0 on 200 clips).
- Tempo targets come from the same cached `mel_cache/tempo/` archive.

### Embeddings

- Extracted on the Colab GPU from the frozen distorted wavs (`derived/distorted/`, never
  regenerated): 3,612 files, i.e. 2,996 severe plus 308 each of mild and moderate.
- One forward pass per file gives all requested layers. The code path is the
  same one that produced layer 9: `src/preprocessing/extract_embedding.py`, with
  `Wav2Vec2FeatureExtractor` normalisation, fp32, no attention mask.
- Before training, the notebook recomputes layer 9 for a sample of files on the
  GPU and compares it with the existing layer-9 archive. This confirms the index
  convention and preprocessing are the same.

## Metrics

All metrics come from `scripts/evaluate_cv_aligned.py --system mapper --alignment tempo --layer L`.
They are computed on the full test set (924 rows) against the **untouched clean
clip** on the clean timeline. Outputs are moved onto that timeline with the
mel-domain inverse warp (melwarp). Summaries use the speaker-clustered bootstrap
in `scripts/summarize_cv_eval.py`.

| group | metric | direction |
|---|---|---|
| intelligibility (main) | `stoi_melwarp` | higher |
| quality | `pesq_melwarp` | higher |
| pitch / tone | `f0_corr`: Pearson correlation of F0 (semitones) on frames voiced in both | higher |
| | `f0_rmse_st`: RMS F0 error in semitones on frames voiced in both | lower |
| | `vuv_agree`: share of frames with the same voiced/unvoiced decision | higher |
| | `hnr_db`: mean harmonics-to-noise ratio of the output (reported with the clean clip's `hnr_clean_db`) | closer to clean |
| speaker identity | `spk_sim_other`: ECAPA cosine to the speaker's *other* clean clips | higher |
| | `spk_sim_same`: ECAPA cosine to the same clean clip | higher |
| spectral | `mel_l1_clean`: mel L1 on the clean grid | lower |
| secondary | `stoi` / `pesq` with the waveform inverse warp | higher |

- F0 and HNR come from Praat via parselmouth:
  - autocorrelation pitch: 75–500 Hz, 10 ms step
  - cross-correlation harmonicity: 10 ms step, 75 Hz floor, silence threshold 0.1, 1 period per window
- A clip with fewer than 10 frames voiced in both gets NaN for `f0_corr` and
  `f0_rmse_st`; the count of such clips is reported.

## Pre-registered hypotheses

- **H1.** Lower layers (3, 6) preserve F0 and speaker identity better than layer 9:
  - higher `f0_corr`
  - lower `f0_rmse_st`
  - higher `spk_sim_other`

  They may be less intelligible (lower `stoi_melwarp`). This is the expected
  trade-off; it is reported but not tested as a directional claim.
- **H2.** Deeper layers (18, 24) lose more speaker identity than layer 9: lower
  `spk_sim_other`.

Layer 12 has no hypothesis and is reported descriptively. Every other metric
and layer comparison is exploratory.

### Test procedure

- **Unit of analysis.** Paired per-clip differences of layer L minus the
  *retrained* layer 9 (same recipe, Amendment 1),
  pooled over the three severities (924 pairs). Per-severity results are
  descriptive.
- **Test.** Two-sided Wilcoxon signed-rank on the 48 per-speaker mean
  differences (`p_wilcoxon_speaker`), with a 95% speaker-clustered bootstrap CI
  (10,000 resamples, seed 42).
- **Multiple comparisons.** Holm-Bonferroni within each family at α = 0.05:
  - H1: layers {3, 6} × {`f0_corr`, `f0_rmse_st`, `spk_sim_other`}, 6 tests
  - H2: layers {18, 24} × {`spk_sim_other`}, 2 tests
- **Decision rule.** A (layer, metric) claim is *supported* if the
  Holm-adjusted p < 0.05 and the mean difference is in the predicted direction.
  - The same result in the opposite direction is reported as *contradicted*.
  - Anything else is *not supported*.
  - H1 is supported for a layer only if `spk_sim_other` and at least one F0
    metric are supported for it.

## Confounds and limits

- **One seed per layer.** Seed-to-seed variance is unknown, so a small
  difference may be seed noise even if it is statistically significant across
  speakers. If a pre-registered result hinges on a difference smaller than
  0.01 STOI or 0.02 cosine, layer 9 and that layer are re-run with seed 43
  before any claim is made.
- **Input scale.** The residual-stream scale differs a lot across layers. Mean
  frame L2 norm on sample files: layer 3 ≈ 120, 6 ≈ 187, 12 ≈ 291, 18 ≈ 384, and
  24 ≈ 15 because it is re-normalised.
  - Amendment 1 removes the first-order part of this (per-dimension location and
    scale) with train-split statistics.
  - Differences in correlation structure across dimensions remain, and no other
    per-layer tuning is done.
  - The per-layer mean frame norm is still reported alongside the results.
- **Proxy metrics.** STOI is a proxy for intelligibility (no ASR or listening
  test here), and ECAPA similarity is a proxy for speaker identity.
- **Same code for all six runs.** All six ablation runs, layer 9 included, are
  trained from one pinned commit, recorded in each `run_info.json`.
- **W2 comparison.** The W2 layer-9 run (ef6b427) differs from the new layer-9
  run only by input normalisation. Comparing the two is exploratory and not part
  of H1/H2.

## Artefacts

- Drive embedding archives: `cv27_embeddings_layer<NN>.tar` (same layout as
  `cv27_embeddings_layer09.tar`), each with a `.sha256` file.
- Drive runs: `runs/cv27_layer<NN>_tempo/` with a two-digit layer, including
  `cv27_layer09_tempo` for the retrained layer 9. Each holds `best.pt`,
  `latest.pt`, `input_norm.npz`, `run_info.json` and `train.log`. The W2 run
  stays untouched at `runs/cv27_layer9_tempo/`.
- Mac checkpoints: `<data root>/checkpoints/cv27_layer<NN>_tempo/`. The W2 run
  stays at `cv27_layer9_tempo/`.
- Mac evaluation: `<data root>/eval/test_full/mapper_tempo_norm_layer<NN>/`.
  The W2 evaluation stays at `mapper_tempo/`.

## Deviations

### Amendment 1 (2026-11-18, before any ablation training): per-layer input normalisation; layer 9 retrained

**Change.** The mapper normalises its input per dimension: `(x − mean) / std`.
- Mean and std are computed per layer over every mapper-input frame of the
  train split only. Validation and test clips are never read for this.
- Frames are the embeddings interpolated to the mel frame count, i.e. exactly
  what the mapper receives.
- Accumulation is in float64; std is floored at 1e-5.
- The statistics are model buffers. They are saved in every checkpoint (`best.pt`,
  `latest.pt`) together with metadata: layer, split, number of clips and frames,
  and a sha256 of the sorted train clip ids. They are also written to
  `input_norm.npz` next to `best.pt`.
- Normalisation runs inside `MapperModel.forward`, so training, validation and
  inference all use the same code. A checkpoint without these buffers (W2) loads
  as before, without normalisation.
- On resume, the statistics are recomputed and must equal the stored ones.

**Applies to** all six ablation runs: 3, 6, 9, 12, 18 and 24. Layer 9 is
retrained under the same recipe, so every layer is trained with identical code.
The W2 layer-9 tempo run (ef6b427, no normalisation) is kept unchanged as the
W2 result. It is no longer the ablation's reference.

**Why.** Without it, the comparison is confounded by input scale:
- The mapper has no input normalisation, and wav2vec2 hidden-state scale changes
  strongly with depth. The mean frame norm goes from about 120 at layer 3 to
  about 384 at layer 18, then drops to about 15 at layer 24 after the final
  LayerNorm. A few dimensions have very large values (|x| up to about 800 at
  layer 9).
- With one fixed optimiser recipe (Adam, lr 1e-3), each layer would see a
  different effective input scale and LSTM gate saturation. A layer effect could
  then partly be "this layer's scale suits lr 1e-3".
- Train-split statistics remove that first-order confound without per-layer
  tuning and without using validation or test data.
- Retraining layer 9 under the same recipe keeps the reference comparable. The
  W2 run would differ from the other layers in code as well as in layer.

**Unchanged:** layers, data, splits, loss, optimiser, scheduler, epochs, seed,
model selection, metrics, hypotheses, test procedure and decision rules.

### Deviation 2 (2026-11-19, before any ablation training): runs move from Colab to Kaggle

Colab GPU quota ran out, so the ablation runs on Kaggle Notebooks (GPU T4) with
`notebooks/kaggle_ablation.ipynb`. **The recipe does not change.** Training clones the
recipe commit b6c04e3 (Amendment 1 included) and runs the same `src.training.train`
command with the same arguments, data and checks as `colab_train.ipynb`. Only the
procedure around it changes:

- **Embeddings.** One layer at a time, extracted on the Kaggle GPU into local disk
  and deleted after that layer's training. Only the 2,996 severe clips the trainer
  reads are extracted. Nothing is stored on Drive.
  - The mild/moderate test embeddings needed for evaluation are extracted on the
    Mac with the same code, as before.
- **Inputs.** One Kaggle Dataset, `thai-dsr-cv27-ablation`:
  - the frozen distorted wavs
  - the tempo mel targets, byte-identical to the W2 `cv27_mel_cache.tar` members
  - the four manifests
  - `files.sha256`
  - a layer-9 reference of 12 test clips taken from the W2 embedding archive
  The notebook verifies every file and stops before training if layer 9, freshly
  extracted, differs from the reference by a relative L2 error above 1e-3.
- **Outputs** go to `/kaggle/working/runs/cv27_layer<NN>_tempo/`: `best.pt`,
  `run_info.json`, `input_norm.npz`, `train.log` and `loss_curve.png`. Each
  `run_info.json` records `platform: kaggle`, the GPU, library versions and the
  layer-9 check.
- **Library versions** are Kaggle's preinstalled ones, not Colab's. All six layers
  run in the same Kaggle environment, so the comparison stays like-for-like.

### Deviation 3 (found 2026-11-26, after training, before any claim): Kaggle layer 24 is block 24 *before* the final LayerNorm

On Kaggle the extraction ran with transformers 5.20.2. There, `outputs.hidden_states[24]`
is the output of block 24 **without** the encoder's final LayerNorm. This plan (and
transformers 4.57.6 on the Mac) defines index 24 as the output **after** it. Layers
0–23 are unaffected.

Evidence:
- The per-dimension mean of the layer-24 training statistics (`input_norm.npz`)
  correlates 0.998 with the pre-LayerNorm block-24 output on the Mac, and 0.83 with
  the post-LayerNorm output.
- The mean |mean| and mean std are 8.08 and 13.6, against 8.22 and 14.4 pre-LN and
  0.23 and 0.30 post-LN.
- For layers 3–18 the Kaggle training statistics agree with the Mac test embeddings.
- Layer 9 was checked directly against the W2 archive: relative L2 error 4.6e-6.

Consequences:
- The layer-24 checkpoint (`cv27_layer24_tempo`) was trained on pre-LN block-24
  outputs.
- Its first evaluation, with post-LN Mac test embeddings, fed it inputs from a
  different distribution and is **invalid**: near-zero speaker similarity and
  F0 correlation, HNR 29 dB. H2 for layer 24 is therefore not decided.
- The Kaggle reference check covered layer 9 only, which is why this was not caught.

Remedy: open, to be decided.
- (a) Re-evaluate the existing checkpoint with pre-LN test embeddings and redefine
  the ablation's "layer 24" as block 24 before the final LayerNorm.
- (b) Retrain layer 24 on post-LN embeddings, as registered.
- Either way, future Kaggle runs must pin the transformers version, or check every
  extracted layer against a Mac reference.

### Amendment 4 (2026-12-24, before any DTW diagnostics or DTW training): alignment without oracle information, and new hypotheses

**Why.** `--alignment tempo` builds the training target from the logged `tempo_segments`
of the simulated distortion. That is information a real recording does not have, so
every tempo result is an oracle result. The system must learn from the raw distorted
audio alone. The research question also changes: does the choice of layer trade speaker
identity against intelligibility, and is any output easier to understand than the
distorted input it started from?

#### Conditions

| condition | target | role |
|---|---|---|
| `dtw` | clean mel moved onto the distorted timeline by dynamic time warping between clean and distorted **audio features** | **primary** |
| `tempo` | clean mel warped with `tempo_segments` (the existing runs) | oracle upper bound only, never a proposed system |

- The parallel clean clip is used to build training targets, as in any supervised
  mapping. At inference the system gets the distorted audio only, as before.
- The `dtw` training path (feature extraction, alignment, target cache, training
  manifest, dataset, trainer, Kaggle notebook) never opens
  `cv27_th_distortion_params.csv` and never receives a tempo segment, rate, SNR or any
  other distortion parameter. `--alignment dtw` together with `--distortion-params` is
  an error. The training manifest is built from a plain file index (paths, checksums,
  sample counts, severity label) instead.
- Everything else is the Amendment 1 recipe, unchanged: layers 3, 6, 9, 12, 18, 24;
  input normalisation; 2,383 severe train clips; 50 epochs; seed 42; `best.pt` by
  validation loss (now against the DTW target).
- All six runs share one set of DTW targets.

#### DTW configuration (fixed here, before any diagnostic is run)

- Grid: the HiFi-GAN mel frame grid (22.05 kHz, hop 256, 11.6 ms) for both clips.
- Feature types compared:
  - `logmel`: the 80-band HiFi-GAN log-mel; Euclidean distance.
  - `w2v03`, `w2v06`, `w2v09`, `w2v12`, `w2v18`, `w2v24`: frozen wav2vec2 layers,
    linearly interpolated to the mel grid at their true frame centres; cosine distance.
  - Every type is first z-normalised per dimension within each clip.
- Path: both ends fixed; Sakoe-Chiba symmetric step pattern with slope constraint P = 1
  (local slope between 1/2 and 2, path weights sum to a constant). No other window.
- Time map: linear interpolation between the end points of successive steps, so it is
  continuous and strictly increasing. No smoothing.
- The slope range is the textbook P = 1 constraint, not the distortion's logged rate
  range. The simulated rates do fall inside it, which favours DTW here. Real
  dysarthric speech can be slower than half of typical speed; that is a limitation.

#### Diagnostics and choice of feature type (validation split only)

- The DTW map is compared with the oracle map from `tempo_segments` on the 305 severe
  validation clips. The error of a distorted frame is |DTW clean position − oracle clean
  position| in mel frames. Median and p95 are reported per feature type, over all
  frames and over speech frames (clean frame energy within 40 dB of the clip maximum),
  with uniform linear stretching as the baseline.
- **Rule.** Among types whose speech-frame median is within 1 mel frame of the best
  median, take the lowest speech-frame p95.
- The oracle is used here only to pick one of seven feature types. No oracle value enters
  a target or a model. This is still an indirect use of simulation labels, and is
  reported as such. Test clips are not used.
- The chosen type is recorded below ("Outcome") before training.

#### Hypotheses

The deep/shallow contrasts are layers {3, 6} against {18, 24}, all in the `dtw`
condition: (3, 18), (3, 24), (6, 18), (6, 24). Layers 9 and 12 are descriptive.

- **H3 (identity).** Shallow layers preserve the speaker better: higher `spk_sim_other`
  for the shallow layer. 4 tests.
- **H4 (intelligibility).** Deep layers are easier to understand: lower CER for the deep
  layer. 4 tests.
- **Trade-off.** Supported for a pair only if both H3 and H4 are supported for it.
- **H5 (success criterion).** The output is more intelligible than its input: CER of
  layer L below the CER of the distorted input (floor). 6 tests, one per layer.
  - The thesis goal is met by a layer only if H5 is supported for it. Its
    `spk_sim_other` is then reported next to the floor's (0.317) as the identity cost.
    Beating the other layers is not success.

**Test procedure.** *(The primary rows were changed from pooled to severe only by
Revision 1 below, before any DTW training.)*
- As registered: 924 paired rows (308 clips × 3 severities pooled), 48 speakers,
  two-sided Wilcoxon signed-rank on the per-speaker differences, 95% speaker-clustered
  bootstrap CI (10,000 resamples, seed 42), Holm-Bonferroni within each of H3, H4 and H5
  at α = 0.05, and the same supported / contradicted / not supported rule.
- CER comes from `scripts/evaluate_asr.py` (Whisper large-v3, pinned settings) on the
  native output. A speaker's CER is Σ edits / Σ reference characters over that
  speaker's rows.
- Per-severity results are descriptive. Training uses severe clips only, so severe is
  the matched condition and mild/moderate test generalisation.
- Seed rule: a decision that hinges on a difference below 0.02 (cosine) or 0.02 (CER) is
  re-run with seed 43 before any claim.
- The two primary endpoints, CER and `spk_sim_other`, need no time alignment. Metrics
  that do (`stoi_melwarp`, `pesq_melwarp`, F0, `mel_l1_clean`) still use
  `tempo_segments` for **scoring only** and are secondary.

**Oracle gap.** Per layer, `dtw` minus `tempo` on CER and `spk_sim_other` is reported
descriptively. The `tempo` layer-24 checkpoint is invalid (Deviation 3), so layer 24 has
no upper bound.

**What is already known (so these are not blind tests).**
- The `tempo` runs were scored on this same test set. There, layer 3 beat layer 9 and
  layer 18 lost to it on `spk_sim_other`, so H3 is close to a replication.
- CER was never computed for the six ablation runs, so H4 and H5 are new. STOI under
  `tempo` was highest for layer 3 and lower for layer 18, which points against H4.
- The W2 layer-9 `tempo` model has a *higher* CER than the floor at every severity
  (0.637 against 0.459 pooled), even with oracle alignment. H5 is therefore a demanding
  criterion and may well fail.

#### Explaining the layers

Each layer needs an account of what its features encode, not only a downstream score.
The diagnostics above give one piece: how well each layer matches the same speech
across the distortion. Probes for speaker, F0 and phonetic content on the frozen features
will be specified in a later amendment before they are run. They are descriptive.

#### Layer 24

This settles Deviation 3 with remedy (b): layer 24 is retrained on the registered
definition, after the final LayerNorm.
- The extraction code takes index 24 from `last_hidden_state`, which is the
  post-LayerNorm output whatever the transformers version puts in `hidden_states[24]`.
- Before any training, the notebook compares **all six** layers on 12 clips with
  embeddings extracted on the Mac (transformers 4.57.6) and stops if any relative L2
  error exceeds 1e-3.
- The pre-LayerNorm layer-24 checkpoint is not used for any claim.

#### Artefacts

- Targets: `<data root>/mel_cache/dtw/`, with the feature type and DTW settings in
  `dtw_meta.json`.
- Runs: `cv27_layer<NN>_dtw/`. Evaluation: `mapper_dtw_norm_layer<NN>/`.
- Diagnostics: `results/cv27_dtw_alignment/`.

#### Outcome of the feature choice (2026-12-24, before any DTW training)

The registered rule gives **`w2v06`** on the 305 severe validation clips. Errors are in mel
frames, speech frames only:

| feature | median | p95 |
|---|---|---|
| linear stretch (baseline) | 8.52 | 26.79 |
| logmel | 1.92 | 5.54 |
| w2v03 | 1.58 | 4.57 |
| **w2v06** | 1.39 | 4.52 |
| w2v09 | 1.33 | 4.56 |
| w2v12 | 1.35 | 4.78 |
| w2v18 | 1.43 | 5.57 |
| w2v24 | 1.55 | 6.48 |

- Layers 3, 6 and 9 are practically tied. The choice says nothing about which layer is
  the better mapper input.
- The targets come from a layer that is itself under test. All six runs share them, but
  layer 6 could be slightly favoured. H3 uses layer 6 as a shallow layer, so if a layer-6
  contrast decides H3 or H4, the layer-3 contrast is reported beside it.
- Part of the error is not DTW's: the simulated reverb delays the distorted audio by
  1.1-1.5 frames, which `tempo_segments` does not record.
- Details: `results/cv27_dtw_alignment/README.md`.

### Amendment 4, Revision 1 (2026-12-24 12:46 +0700, before any DTW training)

No DTW-trained model exists at this point, so none of these decisions could be based on a
DTW result. Where this revision differs from the text above, the revision applies.

#### Unchanged

- **Success criterion (H5).** Output CER significantly below the CER of the distorted
  input: speaker-level Wilcoxon signed-rank, Holm-Bonferroni, α = 0.05.
- **Deep-layer hypothesis (H4).** Deep layers (18, 24) are easier to understand than
  shallow layers (3, 6). It stays as registered although STOI under `tempo` points the
  other way. A significant result in the opposite direction is reported as a finding
  ("contradicted"), not dropped or reworded.
- **DTW feature.** wav2vec2 layer 6 (`w2v06`), chosen on validation by the rule committed
  before the diagnostics ran. Layers 3, 6 and 9 were near-tied (speech p95 4.57, 4.52 and
  4.56 frames). The oracle it was compared with is itself about 1.1-1.5 frames off on
  severe clips, because `tempo_segments` does not record the reverb delay.

#### Primary analysis: severe only

- **Primary.** H3, H4, the trade-off and H5 are tested on the 308 **severe** test clips
  (48 speakers), against the severe floor. Training uses severe clips only, so this is the
  condition the models were trained for. Families, tests and Holm correction are
  otherwise unchanged.
- **Secondary.** Mild and moderate measure generalisation to severities not seen in
  training. They are reported separately with the same statistics and uncorrected p-values,
  and cannot establish or rescue H3, H4 or H5. The pooled result is also reported as
  secondary.

**What was known when this was decided.** The choice precedes every DTW result, but not
the W2 and `tempo` ablation results on the same test set:
- W2 layer-9 `tempo` CER minus floor was +0.300 at mild, +0.162 at moderate and +0.073 at
  severe (0.729 against 0.656). Severe is thus where the gap to the floor was smallest.
  The reason for the choice is the match with training, but it also favours H5.
- The floor's `spk_sim_other` depends strongly on severity: 0.429 mild, 0.315 moderate,
  0.206 severe (0.317 pooled). Under `tempo` at severe, layers 3, 6 and 9 scored 0.259,
  0.242 and 0.242, above the severe floor, while in the pooled data they were below it.
  The identity cost named under H5 is therefore read against the severe floor, 0.206.

#### Stage 2: fine-tuned vocoder

| stage | system |
|---|---|
| Stage 1 | mapper + HiFi-GAN UNIVERSAL_V1 (everything above) |
| Stage 2 | the same frozen mapper + HiFi-GAN fine-tuned on that mapper's outputs |

- **Why.** The universal vocoder was trained on mels of natural speech, not on the
  smoothed mels a mapper predicts. Fine-tuning on mapper outputs targets that mismatch.
- **Data.** Mapper outputs for the **train split only** (2,383 severe clips), starting
  from UNIVERSAL_V1. Validation is used for model selection. Test clips are never used
  for training or for any choice.
- **No oracle information.** A mapper output lies on the distorted timeline and must be
  paired with a clean waveform. That pairing may use the audio-only DTW map, never
  `tempo_segments` or another distortion parameter.
- **Evaluation.** The same as Stage 1: the same test clips, severe primary and
  mild/moderate secondary, and the same metrics (CER, `spk_sim_other`, F0 and STOI). The
  success criterion is also the same: CER below the distorted floor, speaker-level
  Wilcoxon, Holm across the Stage 2 systems tested, as a family separate from Stage 1.
- **Stage 2 against Stage 1.** The paired difference per layer is reported for every
  metric, descriptively. An improvement over Stage 1 is not success by itself.
- **Reporting.** Both stages are reported whatever the outcome. A Stage 2 success does not
  replace a Stage 1 failure: a claim names the stage it holds for.
- **Still open.** The layers to fine-tune (all six by default), the number of steps, the
  learning rate, the losses and the exact mel/waveform pairing are fixed in a further
  amendment before any Stage 2 training. *(Now Amendment 5, below.)* Stage 1 test results may be known by then; that
  amendment will say so, and any selection among layers or settings uses validation only.

### Amendment 5 (2026-12-25 11:08 +0700, before any DTW test-set evaluation and before Stage 2 training): HiFi-GAN fine-tuning

This fixes what Revision 1 left open for Stage 2.

#### What was known when this was written

- The six DTW runs finished. Their validation losses were read: 1.059, 1.095, 1.116, 1.151,
  1.164 and 1.214 for layers 3, 6, 9, 12, 18 and 24.
- No DTW output had been scored on test (no CER, STOI, F0 or speaker similarity).
- **Disclosure.** The Kaggle trainer writes a `test_loss` (mel L1 on the test split) into its
  logs. The value for layer 24 (1.209) was visible in a screenshot of a Kaggle log. It was not
  used for any decision. The other five were not looked at.
- The `tempo` and W2 test results were known, as listed in Amendment 4 and Revision 1.
- The pairing below was tried on 60 train and 60 validation clips with the layer-9 mapper
  (`scripts/diagnose_stage2_pairing.py`, `results/cv27_dtw_runs/pairing.csv`).

#### Layer: one, chosen on validation CER

This replaces the "all six by default" of Revision 1.

1. Run all six Stage 1 systems (mapper + UNIVERSAL_V1) on the 305 **severe validation** clips.
2. Score the native output with the pinned Whisper setup. CER is Σ edits / Σ reference
   characters over all clips.
3. Every layer within 0.02 CER of the lowest is a candidate. Take the candidate with the
   highest mean `spk_sim_other` on the same clips. An exact tie goes to the lower layer.

- CER is used because it is the success criterion. No validation CER had been computed when
  this was written, whereas the ranking by validation loss was already known.
- One layer means one confirmatory test and one Stage 2 system. The layer comparison (H3, H4)
  stays in Stage 1.
- **The rule is binding.** Stage 1 test results will be known before the layer is chosen. The
  layer is the one this rule gives, even if the test results point to another. Stage 2 is run
  whether Stage 1 passes H5 or not.
- The result is recorded below ("Outcome") before Stage 2 training.

#### Vocoder input for training: out-of-fold mapper mels

A mapper does much better on clips it was trained on: mel L1 0.69 on train against 1.14 on
validation (layer 9, 60 clips each). A vocoder fine-tuned on in-sample mels would learn from
inputs cleaner than any it will meet. So every training mel comes from a mapper that never
saw the speaker. This replaces "the same frozen mapper" of Revision 1 for the training
inputs only.

- **Folds.** The 379 train speakers are split into 5 speaker-disjoint folds
  (`data/manifests/cv27_th_train_folds.csv`, seed 42; 466-488 clips, 75-76 speakers each).
- **Fold mappers.** For the chosen layer, 5 mappers are trained, each on the other four folds,
  with the Stage 1 configuration, targets and seed. Input normalisation uses that fold's
  training clips only.
- **Length.** Exactly E epochs, E being the `best_epoch` of the full run of that layer. The
  last epoch is used; no validation loss is computed or used for selection.
- **Learning rate.** The full run lowered its learning rate when the validation loss
  stopped improving. The fold runs have no validation loss, so they replay the full run's
  schedule: 1e-3, then 1e-4 from the epoch listed here.

  | layer | 3 | 6 | 9 | 12 | 18 | 24 |
  |---|---|---|---|---|---|---|
  | E (epochs) | 31 | 20 | 24 | 9 | 18 | 12 |
  | 1e-4 from epoch | 29 | 15 | 24 | – | 16 | 12 |

  E and the schedule come from the full run's validation loss, so validation enters
  indirectly, through these two numbers.
- **Use.** Each fold mapper predicts mels for its held-out speakers only, which gives one
  out-of-fold mel per train clip (2,383).
- **Validation and test mels come from the original full-train mapper**, the Stage 1 system.
  The fold mappers are used for nothing else.
- **Check, reported whatever it shows.** Mel L1 on the distorted timeline against the DTW
  target for the chosen layer: full mapper on train (in-sample), out-of-fold on train, full
  mapper on validation, over all clips. The layer-9 figures above (0.69 and 1.14) are shown
  next to it. The gap counts as closed if the out-of-fold value is nearer to validation than
  to in-sample train. This is descriptive and stops nothing.

#### Pairing for training: un-warp the mel, keep the real waveform

| option | vocoder input | target waveform | decision |
|---|---|---|---|
| **(a)** | mapper mel un-warped to the clean timeline | untouched clean recording | **used** |
| (b) | mapper mel as predicted | clean recording warped to the distorted timeline | rejected |

- **Procedure.** The DTW map of the clip (`w2v06`, audio only, the same map as its training
  target) is inverted: clean frame *i* reads the mapper mel at the interpolated distorted
  position. The target is the clean clip resampled to 22.05 kHz. Neither `tempo_segments`
  nor any other distortion parameter is read.
- **Why not (b).** The target would carry time-stretching artefacts and the vocoder would
  learn to reproduce them. The existing control that stretches clean speech and stretches it
  back (`pv_roundtrip`) scores only STOI 0.721 and PESQ 1.42 at severe.
- **Evidence for (a), validation clips.**
  - Interpolating forth and back costs 0.05 mel L1, against a mapper error of 1.14.
  - 89% of 64-frame speech windows are within 1 frame of the clean clip and 94% within 2;
    4% are off by 5 or more. All clips are kept, with no filtering.

#### No un-warping at inference

- At validation and test, the system is: distorted audio → wav2vec2 → mapper → vocoder. The
  vocoder gets the mapper mel as predicted, on the distorted timeline. No DTW runs and no
  clean audio is read. `tests/test_inference_path.py` checks this on the inference code.
- Un-warping exists only to build training pairs, with **one exception in model selection**:
  the validation mel L1 that picks the checkpoint needs a time-aligned clean waveform, so
  it uses un-warped validation mels.
- **Scoring is separate from inference.** STOI, PESQ and F0 need the output on the clean
  timeline. As since W2, the evaluator makes a second, scoring-only copy of each output by
  un-warping its mel with `tempo_segments` and vocoding it (`*_melwarp`). That copy is
  measurement only. CER and `spk_sim_other` are taken from the native output.
- **Remaining mismatch.** The vocoder trains on un-warped mels and runs on native ones. Mean
  frame-to-frame change differs by 3% (0.183 native, 0.189 un-warped, validation).

#### Training

| item | value |
|---|---|
| data | out-of-fold mapper mels for the 2,383 severe train clips |
| start | UNIVERSAL_V1, step 2,500,000: generator `g_02500000` and discriminators `do_02500000` (weights only, new optimisers) |
| steps | 10,000 generator updates, batch 16, 8,192-sample segments (32 frames), random crops; about 67 epochs |
| optimiser | AdamW, betas (0.8, 0.99); generator lr 1e-4, discriminators 2e-4; both × 0.999 per epoch |
| losses | HiFi-GAN's: least-squares adversarial (1) + feature matching (2) + mel L1 (45), all at full weight from step 1 |
| mel L1 band | 0-8 kHz. The clips are 16 kHz recordings, so the bands above 8 kHz hold no target |
| precision, seed | float32, seed 42 |

- **Discriminators.** The official HiFi-GAN release provides `do_02500000` (916 MB, in the
  UNIVERSAL_V1 folder linked from its README). It is therefore used, and there is no warm-up.
  Its checksum is recorded when it is downloaded. If it cannot be obtained or does not load
  exactly into the MPD and MSD, training does not start and this amendment is revised first.
- One configuration, no search. A non-finite loss stops the run and is reported.
- **Checkpoint selection.** Every 1,000 steps, and at step 0, the vocoder runs on the full
  un-warped mels of the 305 severe validation clips. The checkpoint with the lowest mean mel
  L1 (0-8 kHz) against the clean waveform is used.
- **If step 0 wins**, fine-tuning did not help. There is then no Stage 2 system; this is
  reported as a null result and H5-S2 as not supported.

**Cost on one Kaggle T4.**

| part | basis | layer 3 | 6 | 9 | 12 | 18 | 24 |
|---|---|---|---|---|---|---|---|
| 5 fold mappers | measured: 97 s per full epoch, × 0.8 | 3.3 h | 2.2 h | 2.6 h | 1.0 h | 1.9 h | 1.3 h |
| embeddings, mels, DTW maps | rough | 0.5 h | 0.5 h | 0.5 h | 0.5 h | 0.5 h | 0.5 h |
| HiFi-GAN, 10,000 steps + validation | **assumed** 1 s per step, not measured | 3-4 h | 3-4 h | 3-4 h | 3-4 h | 3-4 h | 3-4 h |
| total | | 7-8 h | 6-7 h | 6-7 h | 4.5-5.5 h | 5.5-6.5 h | 5-6 h |

A SMOKE run measures the step time first. If the projected total exceeds 11 h, the fold
mappers and the vocoder run in two sessions; the settings do not change.

#### Tests

Both comparisons of the Stage 2 system are reported, on the 308 severe test clips, paired by
clip and averaged per speaker (48), with two-sided Wilcoxon signed-rank and the
speaker-clustered bootstrap CI of Amendment 4.

| comparison | metric | role |
|---|---|---|
| **Stage 2 − distorted floor** (H5-S2) | CER | **the success criterion**; the only test in its family, α = 0.05 |
| Stage 2 − distorted floor | `spk_sim_other` | secondary, one test |
| **Stage 2 − Stage 1, same layer** | CER, `spk_sim_other` | secondary: effect of fine-tuning, Holm over the 2 tests |
| Stage 2 − Stage 1, same layer | all other metrics | descriptive |

- Better than Stage 1 but not better than the floor is **not** success.
- Revision 1 made the Stage 2 − Stage 1 difference descriptive only; it now has a test for
  these two metrics.
- **Stage 1 identity against the floor (secondary; Amendment 4 has no such test).**
  `spk_sim_other` of the output minus that of the distorted input at severe: six tests, one
  per layer, Holm within the family.
- None of the secondary tests can establish or rescue H3, H4, H5 or H5-S2.
- The severe floor (0.206) and the `tempo` scores (0.259, 0.242 and 0.242 for layers 3, 6
  and 9) were known, so the identity tests are not blind.
- The distorted input carries noise and reverb, which lower ECAPA scores by themselves. A
  score above the floor may therefore reflect cleaner audio, not a better-kept voice.
- Mild and moderate stay secondary. The seed-43 rule of Amendment 4 applies.

#### Control: clean mels

UNIVERSAL_V1 and the fine-tuned vocoder both run on the clean mels of the 308 test clips
(`copysynth_clean`). The fine-tuned vocoder counts as **degraded** if any of these holds:

| metric | degraded if |
|---|---|
| STOI | falls by more than 0.02 (now 0.942) |
| PESQ | falls by more than 0.2 (now 2.93) |
| `spk_sim_same` | falls by more than 0.02 |
| CER | rises by more than 0.02 |

The margins are judgement calls fixed in advance. A degraded vocoder does not cancel H5-S2,
but the claim must then say the vocoder is specialised to this mapper's outputs. The same
comparison on validation is reported and changes nothing.

#### Limits

- The fold mappers see 80% of the clips and make 20% fewer updates in the same number of
  epochs. Their mels may be somewhat worse than those of the full mapper on unseen speakers.
- Validation now serves four choices: the DTW feature, `best.pt` (and through it E and the
  learning-rate schedule), the Stage 2 layer and the Stage 2 checkpoint. Validation scores
  are therefore optimistic and support no claim.
- One seed and one layer. Stage 2 says nothing about the other five layers.

#### Artefacts

`cv27_layer<NN>_dtw_fold<K>/` (fold mappers), `<data root>/mel_cache/stage2/` (out-of-fold
and un-warped mels), `cv27_layer<NN>_dtw_ftvoc/` (run), `mapper_dtw_norm_layer<NN>_ftvoc/`
and `copysynth_clean_ftvoc/` (evaluation).

#### Outcome of the layer choice

*(filled in 2026-12-26 09:59 +0700, before Stage 2 training)* The registered rule gives **layer 18**
(305 severe validation clips, `results/cv27_dtw_runs/stage2_layer_selection.csv`):

| layer | 3 | 6 | 9 | 12 | **18** | 24 |
|---|---|---|---|---|---|---|
| CER | 0.679 | 0.661 | 0.662 | 0.700 | **0.638** | 0.710 |
| `spk_sim_other` | 0.259 | 0.229 | 0.219 | 0.172 | **0.189** | 0.138 |

Candidates need a CER of at most 0.658, so layer 18 is the only one and the speaker-similarity
step was not needed. Layers 6 and 9 missed the margin by 0.003 and 0.004.

#### Outcome of the vocoder training

*(filled in 2026-12-26 23:06 +0700)* Layer 18 completed 10,000 steps. **Step 0 won**: validation mel L1 1.1895, against 1.2251 at
step 10,000. As registered above, there is no Stage 2 system, this is a null result and **H5-S2 is not supported**. No test run was made.
Selection used mel L1 only, so this says nothing about perceived intelligibility. Details: `results/cv27_stage2/stage2_results.md`.

### Amendment 6 (2026-12-26 09:59 +0700, after the Stage 1 severe test results and before any Stage 2 training): an exploratory Stage 2 run on layer 3

**Layer 18 stays the only confirmatory Stage 2 run.** Its rule, configuration, tests and success
criterion (H5-S2) are those of Amendment 5, unchanged. This amendment adds a second,
**exploratory** run on layer 3.

#### What was known when this was written

This run was added **after seeing the Stage 1 test results**, and because of them:

- Severe test, Stage 1 (`results/cv27_dtw_runs/severe_results.md`):

  | system | CER | `spk_sim_other` |
  |---|---|---|
  | distorted floor | 0.656 | 0.206 |
  | layer 3 | 0.689 | **0.273**, the highest of the six |
  | layer 18 | 0.686 | 0.209 |

- H3 was supported for all four pairs, H4 for none and H5 for no layer.
- Layer 3 was above the floor on `spk_sim_other` (+0.066). For layer 18 no difference from the
  floor was shown.
- The mild and moderate results were known for all non-ASR metrics, and for layer 3 also the CER.
- On validation, layer 3 fails the registered rule: its CER is 0.041 above layer 18's.

#### Why

Identity. Layer 18 was chosen on CER and starts from a mapper that keeps no more of the speaker
than the distorted input does. Layer 3 keeps the most, at a test CER close to layer 18's.
The question is what fine-tuning does to a system that starts with more speaker identity.

#### Configuration

The same as for layer 18 in every item of Amendment 5: folds, targets, un-warping, vocoder start,
steps, optimiser, losses, seed, validation clips and checkpoint rule. Only the two numbers that
Amendment 5 already lists per layer differ:

| | layer 18 | layer 3 |
|---|---|---|
| role | confirmatory | exploratory |
| E (epochs of the fold mappers) | 18 | 31 |
| learning rate 1e-4 from epoch | 16 | 29 |

#### Rules for the exploratory run

- It cannot establish or rescue H5-S2 or any other hypothesis, whatever its CER. A good result is
  a hypothesis for new data.
- It has the comparisons, metrics and clean-mel control of Amendment 5, with uncorrected
  p-values, and is labelled "exploratory, added after the Stage 1 test results" wherever it
  is reported.
- Layer 3 against layer 18 in Stage 2 is descriptive only.
- It does not enter the Holm family or the wording of the layer-18 result.
- Layer 18 runs first and layer 3 in a separate session. Layer 3 is run and reported whatever
  layer 18 gives. No setting is changed between the two.
- No further layer is added to Stage 2.

#### Implementation details left open by Amendment 5 (both runs)

- An epoch of vocoder training is one shuffled pass over the 2,383 clips, last incomplete batch
  dropped: 148 updates. Every clip is longer than one segment, so nothing is padded.
- The mels are clamped to the range used at inference (`MEL_CLAMP_MIN`, `MEL_CLAMP_MAX`) before
  they enter the vocoder, in training and in validation.
- Data order and crops depend only on the seed, epoch and clip, so a run split over two sessions
  sees the same batches as an uninterrupted one.
- The DTW maps are recomputed on Kaggle with the code that made the targets. Each map must
  reproduce its cached target: a mean absolute mel difference above 0.05 on more than 1% of the
  clips stops the run.
- E and the learning-rate epoch are read from the full run's checkpoint and must equal the table.
- SMOKE mode uses a few clips and steps to measure seconds per step and project the total time.
  Its models are discarded and support no decision about the settings.


### Amendment 7 (2026-12-26 10:56 +0700, after the Stage 1 severe test results and before any baseline output): signal-processing baseline

The full plan is `docs/sp_baseline_plan.md`. It asks whether the layer-3 `spk_sim_other` gain is larger than
what noise reduction, dereverberation and time-stretch give from the distorted audio alone. It was
designed after that gain was known.

- Settings are chosen on validation `spk_sim_other` only. The test set needs a separate approval.
- "Closer to the speaker's voice" may be written only if layer 3 beats the distorted floor and
  SP1–SP3 on `spk_margin` as well as on `spk_sim_other`. Otherwise the gain may come from cleaner audio.
- The SP settings are not tuned for CER, so their CER is not the best a baseline could reach. This is
  stated wherever CER is compared.
- No earlier hypothesis, test or decision changes.

### Amendment 8 (2026-12-26 12:32 +0700, after the validation table of Amendment 7 and before any `spk_margin` value on the test set): approval and an exploratory table

- **Approved:** the baseline test run, once, with the frozen settings and the rules of Amendment 7 unchanged.
  `spk_sim_other` and `spk_margin` come first. CER follows in `scripts/run_asr_dtw_overnight.sh`, after mild and moderate.
- **Exploratory, added after seeing validation:** `spk_margin` on the 308 severe test clips for the six DTW
  layers, the floor, `copysynth_tempo` (the ceiling row of the severe table) and the clean clips.
  - The four H3 pairs (3 and 6 minus 18 and 24) and each layer minus floor, with 95% CIs and Holm p-values within
    each set of comparisons. No "supported" or "not supported" label is given.
  - Distance to the ceiling: (layer − floor) / (ceiling − floor), for copysynth and for clean.
- **H3 stays as registered, on `spk_sim_other`.** Nothing in this table changes its decision, the Stage 2
  layers or the wording rule. Layer 3 minus floor, SP1, SP2 and SP3 is decided by family B3 only.
- **Wording:** no text, table or figure may say that a system preserves speaker identity unless the B3 rule
  passes. The sentences of H1–H3 above are hypotheses, kept as registered; results are described by metric name.

### Amendment 9 (2026-12-26 12:47 +0700, approved 2026-12-26 13:04, before any probe was run): layer probing

The probes announced in "Explaining the layers" (Amendment 4) are specified in `docs/probing_plan.md`: linear probes for
speaker, F0 and content on the six layers, clean and severe input, fitted on train and reported on validation.
They are descriptive. No earlier hypothesis, test or decision changes, and the test set is not used.

### Amendment 10 (2026-12-26 15:59 +0700, after all Stage 1 severe results and the overlap count, before any score on the unseen subset): test clips the encoder has not seen

The frozen encoder was fine-tuned on the Common Voice 7.0 training list of vistec-AI. Of the 308 test clips, 215 are in that
list. This sensitivity analysis repeats the severe Stage 1 comparisons on the other **93 clips (31 speakers)**. No new inference:
same outputs, same CER, `spk_sim_other` and `spk_margin` values. `scripts/unseen_sensitivity.py`.

- **Unseen** means that the clip id is not in the encoder's training list. Of the 93 clips, 53 have a sentence and 57 a speaker that
  the list contains through other clips. Two stricter subsets are shown as estimates without tests: sentence also unseen
  (40 clips), speaker also unseen (36 clips, 7 speakers). Only 13 clips from 6 speakers are unseen in every sense, too few to report.
- **Comparisons:** H3, H4, H5 and identity as in `scripts/dtw_severe_tests.py`, and the two exploratory `spk_margin` sets of
  Amendment 8. Same tests, with Holm inside each family.
- **Also:** the effect on seen clips minus the effect on unseen clips, with a 95% CI from resampling all 48 speakers. This is the direct check
  that the overlap matters. It is uncorrected.
- **Reading, fixed here.** Significant means Holm p < 0.05.

  | full set | unseen clips | reading |
  |---|---|---|
  | same significance, and same sign if significant | | unchanged |
  | significant | not significant, same sign | weaker evidence (fewer clips) |
  | significant | opposite sign | **changed** |
  | not significant | significant | **changed** |

- With 30% of the clips, a lost p-value is expected and is not evidence that the overlap caused the result. "Unchanged" for a
  non-significant comparison is weak evidence too.
- The registered decisions stay those of the full set. This analysis cannot establish or rescue a hypothesis.

**Outcome** *(added 2026-12-26, after the run; `results/cv27_dtw_runs/unseen_results.md`)*. The text above said 13 speakers for the
speaker-unseen subset; the correct number is 7, and it was corrected here. Nothing else above was changed.

- 23 of 30 comparisons read "unchanged", 5 "weaker evidence" (H4 L24 - L3 and L24 - L6; H5 L24 - floor; identity L6 and L9
  minus floor) and 2 "changed".
- **Changed 1: H5, L12 - floor.** Significantly worse than the floor on the full set (+0.085); on unseen clips -0.031 [-0.200, 0.113],
  not significant. The CER of the *floor* is higher on unseen clips (0.739 against 0.620 on seen clips), and the floor does not
  use the encoder. Post hoc: four unseen floor clips have a CER above 1.5 (one seen clip does), while the median clip CER is the same (0.674 and
  0.679). With the CER capped at 1 per clip, layer 12 is worse than the floor on unseen clips too (0.675 against 0.625).
- **Changed 2: `spk_margin`, L9 - floor.** Below the floor on both sets (-0.015 and -0.023); only the unseen one is significant.
- H3 holds for all four pairs on both speaker metrics. H4 and H5 are supported nowhere, as before. Layer 3 is still above the
  floor on `spk_sim_other` and not shown to be above it on `spk_margin`. **No main conclusion changes.**
- Four H5 comparisons (L3, L6, L9, L12) have a seen-minus-unseen interval that excludes 0, in the direction of *better* results on
  unseen clips. This is the opposite of what exposure of the encoder would give, and comes with the four floor clips above.

### Amendment 11 (2026-12-26 16:02 +0700, after all Stage 1 and baseline results, before any fusion code or output): fusion of layers 3 and 18

The plan is `docs/fusion_plan.md`, approved 2026-12-26 with no change to the go rule. One mapper reads layers 3 and 18 of the distorted audio, with two size controls (each layer
duplicated). Go/no-go on validation, then at most one run on a test set that was already used. No earlier hypothesis, test or decision changes.

### Deviation, Amendment 12 (2026-12-26 23:06 +0700, after the layer 18 Stage 2 null result, before any fusion training): layer 3 Stage 2 is not run

Amendment 6 says that layer 3 "is run and reported whatever layer 18 gives". **It will not be run.**

- **When and why.** Decided after seeing the layer 18 null result, to keep the Kaggle GPU quota for the fusion mappers (Amendment 11).
  The decision is therefore not independent of that result.
- **Consequence.** The question of Amendment 6, what fine-tuning does to a system that starts with more speaker identity, stays open.
  The layer 18 result must not be extended to layer 3.
- The run was exploratory and could not support any hypothesis, so no registered hypothesis, test or decision changes.
