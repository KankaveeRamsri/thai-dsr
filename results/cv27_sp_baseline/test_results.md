# Signal-processing baseline, severe, test split

**CER is pending** (B4 and B5): the Whisper run of the four baselines is not finished.

| system | spk_sim_other [95% CI] | spk_margin [95% CI] | share of the L3 gain |
|---|---|---|---|
| floor | 0.206 [0.194, 0.218] | 0.092 [0.080, 0.103] | – |
| SP1 | 0.216 [0.203, 0.228] | 0.086 [0.075, 0.097] | 0.14 [0.04, 0.27] |
| SP2 | 0.218 [0.205, 0.230] | 0.088 [0.076, 0.098] | 0.18 [0.08, 0.31] |
| SP3 | 0.201 [0.188, 0.212] | 0.075 [0.064, 0.086] | -0.08 [-0.20, 0.01] |
| SP2-voc | 0.218 [0.206, 0.229] | 0.085 [0.075, 0.095] | 0.17 [0.07, 0.31] |
| L3 | 0.273 [0.254, 0.291] | 0.104 [0.087, 0.121] | – |

## B1: spk_sim_other

| comparison | diff [95% CI] | p Holm | decision |
|---|---|---|---|
| L3 - SP1 | 0.057 [0.037, 0.077] | 3.5e-06 | **supported** |
| L3 - SP2 | 0.054 [0.035, 0.075] | 3.5e-06 | **supported** |
| L3 - SP3 | 0.072 [0.052, 0.092] | 5.7e-09 | **supported** |

## B2: spk_sim_other

| comparison | diff [95% CI] | p Holm | decision |
|---|---|---|---|
| SP1 - floor | 0.009 [0.003, 0.016] | 0.0081 | **undetermined (seed 43)** |
| SP2 - floor | 0.012 [0.005, 0.018] | 0.0029 | **undetermined (seed 43)** |
| SP3 - floor | -0.006 [-0.012, 0.001] | 0.18 | **no difference shown** |

## B3: spk_margin

| comparison | diff [95% CI] | p Holm | decision |
|---|---|---|---|
| L3 - floor | 0.012 [-0.004, 0.029] | 0.36 | **not supported** |
| L3 - SP1 | 0.018 [0.000, 0.036] | 0.36 | **not supported** |
| L3 - SP2 | 0.017 [-0.001, 0.035] | 0.36 | **not supported** |
| L3 - SP3 | 0.029 [0.012, 0.047] | 0.018 | **supported** |

## Layer 3 minus SP2-voc (descriptive, no decision)

| metric | diff [95% CI] |
|---|---|
| spk_sim_other | 0.055 [0.035, 0.074] |
| spk_margin | 0.019 [0.002, 0.037] |

**Allowed wording:** layer 3 gives more than simple signal processing gives, but the gain may come from cleaner audio.
