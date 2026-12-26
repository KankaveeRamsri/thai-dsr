# Stage 2 (fine-tuned vocoder): results

Registered in `docs/ablation_plan.md`, Amendment 5 (layer 18, confirmatory) and Amendment 6 (layer 3, exploratory).
The numbers come from the Kaggle run as reported on 2026-12-26. The run's logs and checkpoints are not in this repository.

## Layer 18 (confirmatory): null result

The run completed all 10,000 steps. Mean mel L1 (0-8 kHz) on the 305 severe validation clips, lower is better:

| checkpoint | val mel L1 | |
|---|---|---|
| **step 0** (UNIVERSAL_V1, not fine-tuned) | **1.1895** | best, selected by the registered rule |
| step 10,000 | 1.2251 | +0.0356 (3.0% worse) |

- Step 0 was the best of all checkpoints scored (every 1,000 steps). By the rule fixed before training, **there is no Stage 2 system and
  H5-S2 is not supported**.
- **No test run was made.** H5-S2 fails by the checkpoint rule, not by a CER test. The Stage 2 comparisons and the clean-mel control
  of Amendment 5 are not run, because there is no fine-tuned vocoder to evaluate.
- The layer 18 system stays the Stage 1 one: frozen mapper and UNIVERSAL_V1.

**Limitation.** Selection used mel L1 only. No CER, speaker similarity or listening test was done on the fine-tuned checkpoints, so this
result says nothing about perceived intelligibility. It shows that this configuration did not lower validation mel L1. It does not
show that vocoder fine-tuning cannot help. One layer, one seed, one configuration.

## Layer 3 (exploratory): not run

Deviation from Amendment 6, recorded as Amendment 12. It was decided after seeing the layer 18 null result, to keep the Kaggle GPU
quota for the fusion mappers. The effect of fine-tuning on layer 3 is **unknown**; it is not a second null result.
