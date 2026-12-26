# DTW layers, severe (primary): registered tests

308 severe test clips, 48 speakers, Stage 1 (mapper + UNIVERSAL_V1), native output. Mean [95% CI], speaker-clustered bootstrap. Method and decision rule: `scripts/dtw_severe_tests.py`.

| system | CER (lower is better) | spk_sim_other (higher is better) |
|---|---|---|
| floor (distorted input) | 0.656 [0.603, 0.714] | 0.206 [0.194, 0.218] |
| layer 3 | 0.689 [0.642, 0.738] | 0.273 [0.254, 0.291] |
| layer 6 | 0.685 [0.636, 0.739] | 0.244 [0.225, 0.262] |
| layer 9 | 0.679 [0.626, 0.738] | 0.241 [0.224, 0.257] |
| layer 12 | 0.741 [0.687, 0.801] | 0.188 [0.173, 0.203] |
| layer 18 | 0.686 [0.636, 0.738] | 0.209 [0.193, 0.225] |
| layer 24 | 0.764 [0.713, 0.822] | 0.157 [0.141, 0.171] |
| copysynth (distorted timeline) | 0.102 [0.087, 0.118] | 0.556 [0.532, 0.580] |

## H3: spk_sim_other, predicted higher

| comparison | diff [95% CI] | p | p Holm | decision |
|---|---|---|---|---|
| L3 - L18 | 0.063 [0.053, 0.074] | 7.1e-15 | 2.8e-14 | **supported** |
| L3 - L24 | 0.116 [0.099, 0.134] | 7.1e-15 | 2.8e-14 | **supported** |
| L6 - L18 | 0.034 [0.026, 0.042] | 8.1e-10 | 8.1e-10 | **supported** |
| L6 - L24 | 0.087 [0.071, 0.103] | 3.6e-14 | 7.1e-14 | **supported** |

## H4: cer, predicted lower

| comparison | diff [95% CI] | p | p Holm | decision |
|---|---|---|---|---|
| L18 - L3 | -0.003 [-0.052, 0.049] | 0.69 | 1 | **not supported** |
| L24 - L3 | 0.075 [0.011, 0.146] | 0.01 | 0.031 | **contradicted** |
| L18 - L6 | 0.001 [-0.050, 0.053] | 0.54 | 1 | **not supported** |
| L24 - L6 | 0.079 [0.012, 0.153] | 0.0015 | 0.0059 | **contradicted** |

## H5: cer, predicted lower

| comparison | diff [95% CI] | p | p Holm | decision |
|---|---|---|---|---|
| L3 - floor | 0.033 [-0.029, 0.090] | 0.024 | 0.094 | **not supported** |
| L6 - floor | 0.029 [-0.036, 0.092] | 0.49 | 0.49 | **not supported** |
| L9 - floor | 0.023 [-0.041, 0.086] | 0.19 | 0.39 | **not supported** |
| L12 - floor | 0.085 [0.018, 0.150] | 0.00078 | 0.0039 | **contradicted** |
| L18 - floor | 0.030 [-0.035, 0.094] | 0.12 | 0.36 | **not supported** |
| L24 - floor | 0.108 [0.035, 0.181] | 0.00042 | 0.0025 | **contradicted** |

## identity: spk_sim_other, predicted two-sided

| comparison | diff [95% CI] | p | p Holm | decision |
|---|---|---|---|---|
| L3 - floor | 0.066 [0.048, 0.085] | 2.9e-09 | 1.7e-08 | **above floor** |
| L6 - floor | 0.037 [0.019, 0.056] | 0.00044 | 0.0013 | **above floor** |
| L9 - floor | 0.034 [0.019, 0.050] | 0.00013 | 0.00051 | **above floor** |
| L12 - floor | -0.018 [-0.031, -0.005] | 0.0067 | 0.013 | **undetermined (seed 43)** |
| L18 - floor | 0.003 [-0.012, 0.018] | 0.67 | 0.67 | **no difference shown** |
| L24 - floor | -0.050 [-0.064, -0.036] | 5.9e-08 | 2.9e-07 | **below floor** |

## Trade-off (needs both H3 and H4 for the pair)

| pair | H3 | H4 | trade-off |
|---|---|---|---|
| L3 / L18 | supported | not supported | **not supported** |
| L3 / L24 | supported | contradicted | **not supported** |
| L6 / L18 | supported | not supported | **not supported** |
| L6 / L24 | supported | contradicted | **not supported** |
