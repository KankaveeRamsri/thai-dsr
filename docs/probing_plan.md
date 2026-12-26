# Layer probing (layers 3, 6, 9, 12, 18, 24): plan

**Status: approved 2026-12-26 13:04 for train and validation only, with three additions (one LDA for all pairings, the
expected pattern, disk use). When this version was committed no feature had been extracted and no probe had
been run.** Referenced as Amendment 9 of `docs/ablation_plan.md`. Descriptive: no hypothesis test, and no earlier decision changes.

## Questions

1. What can a linear probe read from each layer: speaker, F0, content?
2. When something cannot be read from severe input, does the **layer** not encode it, or did the
   **distortion** remove it?
3. How much speaker information is left in the distorted audio?

**Already known.** On the severe test clips the distorted input has `spk_margin` 0.092 and clean clips have
0.383. So some speaker information is left and most is not found by ECAPA. The open points are where
it is lost and whether averaging clips brings it back.

## Data

| | clips | speakers | use |
|---|---|---|---|
| train | 2,383, clean and severe | 379 | fit the probes and the feature mean and std |
| val | 305, clean and severe | 48, none in train; no sentence shared with train | report only |

**Test is never opened. No distortion parameter is read.** Transcripts are read for the content probe only.
Features: the frozen encoder of Stage 1, definitions of Amendment 4 (layer 24 after the final LayerNorm), all
extracted again on CPU so that every condition has the same origin.

## Probes: linear, one fixed setting, no tuning

Features are standardised with train statistics per layer: per input condition for F0 and content, over
clean and severe together for the speaker probe.

| target | probe | fixed setting | main score on val | chance |
|---|---|---|---|---|
| **Speaker** | LDA on the clip mean, then cosine | pooled within-class covariance, Ledoit-Wolf shrinkage, 100 dimensions | AUC, same speaker against other speakers | 0.5, checked with permuted speakers |
| **F0** | ridge per 20 ms voiced frame, target in semitones | penalty 1,000 | R² | 0 = always the train mean |
| **Content** | one linear layer with CTC on characters, greedy decoding | Adam 1e-3, batch 16, 30 epochs, last epoch, seed 42 | 1 − CER | the same outputs scored against other clips' sentences |

- **The speaker LDA is fitted on clean and severe train clips together** (4,766 clip means, 379 speakers), one
  LDA per layer, used for all three pairings below. Both sides of a severe – clean pair therefore go
  through the same projection, and the three pairings are comparable.
- **Input conditions for F0 and content.** Main: fit and report on clean; fit and report on severe. Secondary: fit on clean, report
  on severe. If this fails while severe-on-severe works, the information is there in another form.
- **F0 target** = Praat F0 of the audio the layer receives, so the severe score asks what the layer
  encodes of its input. Separately, without a probe: how far the distortion moves each clip's median F0
  (severe against clean audio). Secondary score: R² after removing each clip's mean, the melody and tone part.
- **Content** uses the normalisation of `src/evaluation/thai_text.py` (74 characters in train).

### Speaker separation on unseen speakers

Two disjoint groups of k clips per speaker, each averaged, 200 random draws (seed 42). For each
speaker: how often its own group is closer than another speaker's group (AUC). The mean cosine gap is
reported too.

| comparison (same LDA for all) | question |
|---|---|
| clean – clean | does the layer encode the speaker? |
| severe – severe | are the distorted clips of one speaker still alike? |
| **severe – clean** | can distorted audio still be matched to the speaker's real voice? |

- k = 1 and 2 for all 48 speakers; k = 1, 2 and 4 for the 21 speakers with 8 clips. The two groups never share
  a sentence.
- **ECAPA** goes through the same protocol as a reference that hears the audio directly.
- Raw cosine without LDA is reported as a no-training control.

## Expected pattern, written before the run

| target | expected across layers 3 → 24 |
|---|---|
| speaker | falls with depth |
| F0 | falls with depth |
| content | rises up to about layer 18 |

**This is informed by the Stage 1 results and is not an independent prediction**: with depth `spk_sim_other`
fell, and layer 18 had the lowest validation CER. For speaker and F0 the pattern holds if the Spearman correlation between
layer order and score is negative and layer 3 minus layer 24 has a 95% CI above 0. For content it holds if the
score is highest at layer 12, 18 or 24 and the best of those minus layer 3 has a 95% CI above 0. It is checked on clean and on severe
input separately. **Any mismatch is reported as a finding**, not explained away.

## Reading rules, fixed now

95% CIs from 10,000 resamples of the 48 speakers (seed 42); differences are paired by speaker.

| clean | severe | what we write |
|---|---|---|
| CI includes chance | – | not linearly readable from this layer |
| above chance | CI includes chance | not linearly readable after the distortion |
| above chance | above chance, clean − severe CI above 0 | reduced by the distortion |
| above chance | above chance, otherwise | no reduction shown |

- "Lost in the audio" is not something a probe can prove. If ECAPA and all six layers fail on
  severe – clean, we write "not found by these seven readers".
- If ECAPA separates the speakers and a layer does not, the layer is the limit, not the audio.
- If the AUC rises with k, single clips are noisy around a voice that is still there. If it stays low
  at k = 4, averaging does not bring it back.
- Three scores on different scales: compare layers within a target, never one target with another.

## Deviation 1 (2026-12-26 14:23, after the registered probes were scored, before any score of the corrected probe)

**The registered content probe did not converge, so its scores are not a fair reading of the layers.** Speaker and F0
are solved in closed form and are not affected.

- **How it showed:** on severe input at layer 18 the probe fitted on severe scored 0.14 and the one fitted on
  clean 0.29, although both have the same form. Layer 24 on clean scored 0.44, although the encoder's own character output is a
  linear layer on exactly these features. The training loss was still 3.3 to 5.2 per character in 9 of 12 fits.
- **Cause, found on training loss only** (800 train clips, layers 3, 9, 18, 24): strongly correlated features, and a blank
  bias that learns too slowly. The optimiser stays on a plateau.
- **Correction, one setting for all layers and both conditions:** features whitened with the train covariance (floor 1% of
  the mean variance), one constant input of 30, Adam 1e-2 falling to 0 along a cosine. Still one linear layer with CTC,
  batch 16, 30 epochs, last epoch, seed 42. The final training loss on those clips after 30 epochs fell from 3.6 to 0.0 (layer 24, clean) and from 5.1 to
  1.0 (layer 18, severe). No validation score was used to choose it.
- **Reporting:** the corrected probe is used for the content curve and the reading rules, marked as a deviation. The
  registered scores stay in the results next to it.

## Figure

`results/cv27_probing/layer_probes.png`: two panels, clean and severe, layers on the x-axis, three
curves with CIs. 0 is chance and 1 is perfect: 2·AUC − 1 (k = 1, clean – clean and severe – severe), R², 1 − CER,
with the measured content chance level drawn as well. A table holds every number.

## The encoder has probably seen these clips

`airesearch/wav2vec2-large-xlsr-53-th` was fine-tuned with a character CTC loss on Common Voice **7.0** Thai: 86,586
train, 3,027 validation and 2,502 test clips (model card). Our clips come from Common Voice 27.0,
which includes the older releases, so a large overlap is likely. The card does not say whether speakers were
kept apart between its splits.

- **Check:** its split lists are public (`train_cleaned.tsv`, `dev_cleaned.tsv`, `test_cleaned.tsv` in
  `vistec-AI/wav2vec2-large-xlsr-53-th`, `notebooks/artifacts/`, 11.5 MB in total). Count how many of our train and
  val clips, sentences and speakers are in them.
- **Report:** content scores for val clips inside and outside its training list, the second only if it
  has at least 10 speakers.
- **Limitation, stated beside every content number:** the encoder was trained on this task, and probably on
  these clips. High content scores in layers 18 and 24 are partly built in and do not show how the encoder
  does on new speech. The severe versions were never seen, but their sentences were.
- Not run: the same probes on the encoder before fine-tuning (another download of about 1.2 GB).

## Time and memory

| step | estimate | based on |
|---|---|---|
| features, 5,376 clips, 6 layers | 20 min; up to 90 min | earlier runs on this Mac: 4.6 and 1.0 clips/s |
| Praat F0 and ECAPA | 2 min | timed: 7 ms and 30 ms per clip |
| speaker (LDA) | 2–3 min | timed on random numbers: 2 s per fit |
| F0 (ridge) | 3 min | timed on random numbers, plus reading |
| content (CTC), 12 fits | 8–12 min | timed on random numbers: 8 ms per batch |
| CIs and figure | 2 min | – |
| **total** | **about 40 min, at worst 2 h** | |

- **Memory: about 3 GB at the peak.** One process, one layer and one condition at a time, 16-bit features.
- Disk: about 16 GB in `~/data/cv-th/derived/probing/`, outside git. The script refuses to start with less
  than 25 GB free. Once all scores are saved, the frame-level features are deleted and the pooled
  speaker vectors are kept.
- **Whisper comes first.** Every step can be resumed. The script refuses to start while the Whisper job holds its
  lock, and stops by itself 2.5 h after the start.

## Order of work

1. Approval of this plan and of the 11.5 MB download: given.
2. Code and unit tests on synthetic features: a planted speaker, F0 and character signal must be found,
   pure noise must score at chance, and a test clip must raise an error.
3. Overlap check, features, probes, table and figure. Commit without audio or features. Report.

## Limits

- **Linear and fixed.** A low score means "not linearly readable with this probe", not "absent". A clip mean
  drops everything about the speaker that lies in timing.
- **"Speaker" includes the recording.** A speaker's Common Voice clips often share a microphone and a room, which helps
  every same-speaker comparison. A `client_id` is an account, not a verified person.
- The severe distortion draws new pitch and formant shifts for every clip, so it also makes clips of one
  speaker differ from each other. This is synthetic and may not hold for real dysarthric speech.
- Praat F0 is less reliable on noisy severe audio, which lowers the severe F0 score by itself.
- 48 speakers, one seed, one encoder. The six Stage 1 results were known when this was written.
