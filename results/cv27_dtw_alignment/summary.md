# DTW vs oracle alignment, val split (305 severe clips)

Diagnostics only; the oracle (`tempo_segments`) never enters a training target. Written by `scripts/diagnose_dtw_alignment.py`.

Frame error in mel frames (1 frame = 11.6 ms), pooled over frames. `target L1` is the mean absolute log-mel difference between the DTW and the oracle target on speech frames.

| feature | median (speech) | p95 (speech) | within 50 ms (speech) | median (all) | p95 (all) | target L1 |
|---|---|---|---|---|---|---|
| linear | 8.52 | 26.79 | 27.4% | 6.78 | 24.76 | 1.391 |
| logmel | 1.92 | 5.54 | 88.4% | 2.18 | 9.25 | 0.716 |
| w2v03 | 1.58 | 4.57 | 93.7% | 1.87 | 8.08 | 0.608 |
| **w2v06** (chosen) | 1.39 | 4.52 | 94.1% | 1.74 | 9.20 | 0.561 |
| w2v09 | 1.33 | 4.56 | 94.1% | 1.69 | 9.68 | 0.548 |
| w2v12 | 1.35 | 4.78 | 93.3% | 1.73 | 10.13 | 0.558 |
| w2v18 | 1.43 | 5.57 | 90.9% | 1.83 | 10.79 | 0.585 |
| w2v24 | 1.55 | 6.48 | 88.5% | 1.98 | 11.79 | 0.615 |

Rule (Amendment 4): speech median within 1 frame of the best, then lowest speech p95 → **w2v06**.
