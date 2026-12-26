# Signal-processing baseline (severe): plan

**Status: approved 2026-12-26 for the code, the packages and validation runs, with two edits (the
`spk_margin` rule and the CER limitation). The test run was approved separately on 2026-12-26 12:32, once,
with the frozen settings and these rules unchanged (Amendment 8).** Registered as Amendment 7 of
`docs/ablation_plan.md`, before any baseline code or output existed.

## Question

Stage 1 with layer 3 raised `spk_sim_other` over the distorted floor by +0.066 [0.048, 0.085]
(0.206 to 0.273, 308 severe test clips, 48 speakers). ECAPA also reacts to noise and
reverberation, so part of that gain may only be cleaner audio.

**Main question: is the layer-3 gain larger than what simple signal processing gives?**
Second question: does signal processing change CER?

## What was known when this was written

- All Stage 1 severe test results. Layer 3 is the **highest of six layers on this same test
  set**, so its gain is probably somewhat overestimated. Layer 18, the layer picked on validation,
  shows no gain (+0.003).
- The distortion code: pitch and formant shifts, local tempo changes, additive noise, reverberation.
  The steps below are generic and their settings come from validation, not from that code.
- On clean audio, clips of *different* speakers already score 0.200 and other clips of the *same*
  speaker 0.583. The floor (0.206) is close to the first number.

## Systems

Each one receives **only the distorted waveform** and the same fixed settings for every clip.

| system | steps | tool |
|---|---|---|
| SP1 | noise reduction | spectral gating, `noisereduce` 3.0.3; noise level estimated from the clip itself |
| SP2 | dereverberation, then SP1 | WPE, `nara_wpe` 0.0.11 (also needs `bottleneck`, `click`), one channel, STFT 512/128, delay 3, 3 iterations |
| SP3 | SP2, then time-stretch | Praat overlap-add (parselmouth, installed), one factor per clip |
| SP2-voc | SP2, then mel and UNIVERSAL_V1 | control: layer 3 also goes through the vocoder |

- WPE comes before noise reduction: it is a linear filter, and spectral gating breaks its assumptions.
- **SP3 factor** = syllable rate of the clip divided by the median rate of the **distorted train
  clips**, limited to 0.75–1.33 (above 1 lengthens). Rate: voiced intensity peaks at least 2 dB above the
  dip before them and within 25 dB of the clip's maximum, per second of audio within those 25 dB (after
  de Jong & Wempe 2009), measured on the distorted input. A clip without peaks is not stretched. The distortion changes
  tempo every few hundred ms, and one factor per clip cannot undo that. Local correction would need
  the true segment boundaries, which are off limits. Little effect is expected.
- Nothing undoes the pitch or formant shift: a correction needs the speaker's true values.

### Never read

`tempo_segments`, `cv27_th_distortion_params.csv`, the clean waveform of the clip being processed,
transcripts. Clean audio enters only in scoring. The baseline gets its own scorer, because
`scripts/evaluate_cv_aligned.py` reads the parameter file for its time-aligned metrics; CER and
`spk_sim_other` need no alignment.

## Settings: chosen on validation only

| step | candidates |
|---|---|
| SP1 | stationary or non-stationary gating × strength (`prop_decrease`) 0.6, 0.8, 1.0 |
| SP2 | WPE taps 10 or 30, with the SP1 setting already chosen |

Everything else keeps the package defaults (`noisereduce`: FFT 1024 at 16 kHz). No loudness normalisation;
outputs are 16-bit, 16 kHz.

Take the candidate with the highest mean `spk_sim_other` on the 305 severe validation clips; on a tie
within 0.002, the weaker processing. This makes the baseline as strong as possible on the main
question, which works **against** the layer-3 claim. CER plays no part in the choice. The choice is
committed before any test clip is processed, and the test set is run once.

## Metrics

| metric | role |
|---|---|
| `spk_sim_other` | primary, as registered: ECAPA cosine to the speaker's other clean clips |
| CER | secondary, Whisper setup unchanged |
| `spk_margin` | secondary, new: `spk_sim_other` minus the mean cosine to clean clips of the *other* speakers |

`spk_margin` separates identity from cleanliness: cleaner audio may move an output closer to every
speaker, identity only closer to its own. The second term is the mean over the other speakers of the
split of each one's mean cosine, so every speaker counts once.

## Tests

308 severe test clips, two-sided Wilcoxon on 48 per-speaker differences, 10,000 speaker-clustered
bootstrap resamples (seed 42), Holm within family at 0.05, as in the Stage 1 tests.

| family | comparison | metric | size |
|---|---|---|---|
| **B1, primary** | L3 minus SP1, SP2, SP3; predicted higher | `spk_sim_other` | 3 |
| B2 | SP1, SP2, SP3 minus floor | `spk_sim_other` | 3 |
| **B3, needed for the wording** | L3 minus floor, SP1, SP2, SP3; predicted higher | `spk_margin` | 4 |
| B4 | SP1, SP2, SP3 minus floor | CER | 3 |
| B5 | L3 minus SP1, SP2, SP3 | CER | 3 |

**Claim rule.** "The layer-3 gain is more than simple signal processing gives" needs **all three** B1
tests supported. A significant difference below 0.02 is undetermined (seed-43 rule).

**Wording rule.** "Layer 3 is closer to the speaker's voice" may be written only if layer 3 beats
the distorted floor **and** SP1, SP2 and SP3 on `spk_margin` (B3 4/4 supported) as well as on `spk_sim_other`
(B1 3/3; the floor comparison was supported in Stage 1). In every other case the text says that
**the gain may come from cleaner audio**.

| B1 (`spk_sim_other`) | B3 (`spk_margin`) | what may be written |
|---|---|---|
| 3/3 supported | 4/4 supported | more than simple signal processing gives, and closer to the speaker's voice |
| 3/3 supported | anything else | more than simple signal processing gives, but the gain may come from cleaner audio |
| any not supported | any | not shown to exceed signal processing (not the same as equal); the gain may come from cleaner audio |
| any contradicted | any | as above, and that baseline scores higher than layer 3 |

**CER wording.** The SP settings are tuned for `spk_sim_other`, so their CER is not the best a
signal-processing baseline could reach. This is stated next to every CER comparison with SP1–SP3 (B4, B5):
in the table, in the text and in any figure caption. "Layer 3 has a lower CER than signal
processing" may be written only about these settings.

- Descriptive: the share of the layer-3 gain that each baseline reaches, (SP − floor) / (L3 − floor),
  with a bootstrap CI; L3 minus SP2-voc; layer 18 beside layer 3.
- If L3 beats SP2 but not SP2-voc, the vocoder may explain the gain, and the text must say so.
- Power: the per-speaker SD of L3 minus floor is 0.063, so with a similar SD a difference of about
  0.025 is detectable with 80% power. Smaller ones may be missed.

## Order of work

1. Code and unit tests on synthetic signals, including a test that no parameter file is opened.
2. Validation: choose the settings, freeze and commit them. The scorer must first reproduce the
   stored layer-3 validation scores.
3. **Stop and ask for approval to use the test set.**
4. Test: 4 systems × 308 clips. Whisper takes about 2.7 h at 8 s per clip, and must not
   overlap with the mild/moderate Whisper run.
5. Tests, table, and a report with the decisions above.

## Limits

- **The CER of SP1–SP3 is not a best case**: their settings maximise `spk_sim_other`, not CER.
- The noise here is synthetic and steady, the easiest case for noise reduction. That favours the
  baseline. It says nothing about recordings of real patients.
- Simple, untrained methods only. A trained speech enhancer could do better and is not tested.
- ECAPA was not trained on dysarthric or Thai speech in particular; `spk_sim_other` is a proxy.
- The comparison was designed after the layer-3 result was known. It tests an explanation of that
  result and is not independent evidence for it.
