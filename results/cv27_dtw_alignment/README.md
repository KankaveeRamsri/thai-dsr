# DTW alignment diagnostics (Amendment 4)

How close the audio-only DTW map gets to the oracle map from `tempo_segments`, on the
305 severe **validation** clips. Diagnostics only: the oracle never enters a training
target. DTW settings and the selection rule were committed (a502c1d) before this was run.

| file | what it is |
|---|---|
| `summary.md`, `summary.csv` | Frame error per feature type (`scripts/diagnose_dtw_alignment.py`) |
| `per_clip.csv` | The same per clip |
| `offset.csv` | Exploratory: which distortion stage causes the constant offset (`scripts/diagnose_dtw_offset.py`) |

**Choice: `w2v06`**, by the registered rule. Layers 3, 6 and 9 are practically tied
(speech p95 4.57, 4.52 and 4.56 frames), so this does not show that layer 6 aligns
better than its neighbours.

**What the numbers show**
- Uniform stretching is far off (median 8.5 frames, p95 26.8). Every DTW variant is
  within 2 frames at the median.
- Middle and shallow layers match the same speech across the distortion best. Log-mel
  and the deepest layers (18, 24) have the heavier tails.
- **The oracle is not exact either.** On severe clips DTW sits 1.1–1.5 frames
  (13–18 ms) behind it. Rebuilding the distortion stage by stage gives almost no offset
  for tempo alone or tempo + noise, and −1.3 to −1.6 frames once reverb is added. The
  simulated reverb delays the sound and `tempo_segments` does not record that. Part of
  the "error" is therefore DTW following the audio as it is. With the offset removed,
  `w2v06` has median 1.1 and p95 4.1 frames (61 clips).

**Limits**
- The oracle was used to pick one of seven feature types, on validation only.
- `w2v06` comes from one of the layers under test. All six runs share the same targets,
  but the layer-6 run could be slightly favoured.
- The simulated rates (0.6–1.4) fall inside DTW's slope limit (1/2 to 2). Real
  dysarthric speech may not.
