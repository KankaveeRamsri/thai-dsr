# Signal-processing baseline, severe, val split

**Descriptive only.** The SP settings were chosen on these clips. No claim is made from this table, and CER was not measured (it plays no part in the choice).

| system | spk_sim_other [95% CI] | spk_margin [95% CI] | share of the L3 gain |
|---|---|---|---|
| floor | 0.195 [0.181, 0.210] | 0.091 [0.077, 0.105] | – |
| SP1 | 0.213 [0.201, 0.226] | 0.086 [0.074, 0.098] | 0.29 [0.18, 0.42] |
| SP2 | 0.216 [0.203, 0.229] | 0.087 [0.075, 0.099] | 0.33 [0.22, 0.48] |
| SP3 | 0.200 [0.187, 0.214] | 0.075 [0.062, 0.087] | 0.07 [-0.07, 0.19] |
| SP2-voc | 0.215 [0.203, 0.229] | 0.085 [0.072, 0.098] | 0.32 [0.21, 0.47] |
| L3 | 0.259 [0.238, 0.280] | 0.102 [0.085, 0.119] | – |

## B1: spk_sim_other

| comparison | diff [95% CI] | p Holm |
|---|---|---|
| L3 - SP1 | 0.045 [0.027, 0.063] | 9.8e-05 |
| L3 - SP2 | 0.043 [0.025, 0.060] | 0.00011 |
| L3 - SP3 | 0.059 [0.041, 0.077] | 1.4e-06 |

## B2: spk_sim_other

| comparison | diff [95% CI] | p Holm |
|---|---|---|
| SP1 - floor | 0.018 [0.011, 0.025] | 7.1e-06 |
| SP2 - floor | 0.021 [0.014, 0.027] | 8.4e-07 |
| SP3 - floor | 0.004 [-0.004, 0.012] | 0.12 |

## B3: spk_margin

| comparison | diff [95% CI] | p Holm |
|---|---|---|
| L3 - floor | 0.012 [-0.005, 0.027] | 0.23 |
| L3 - SP1 | 0.017 [0.001, 0.032] | 0.22 |
| L3 - SP2 | 0.016 [0.000, 0.031] | 0.22 |
| L3 - SP3 | 0.027 [0.012, 0.043] | 0.011 |
