# spk_margin of the DTW layers, severe test clips: exploratory

**Exploratory: added after seeing the validation table (Amendment 8).** H3 stays registered on `spk_sim_other`, and no decision is taken here. 308 clips, 48 speakers, mean [95% CI], speaker-clustered bootstrap.

| system | spk_sim_other | spk_margin | share of floor→copysynth | share of floor→clean |
|---|---|---|---|---|
| floor (distorted input) | 0.206 [0.194, 0.218] | 0.092 [0.080, 0.103] | – | – |
| layer 3 | 0.273 [0.254, 0.291] | 0.104 [0.087, 0.121] | 0.05 [-0.01, 0.10] | 0.04 [-0.01, 0.10] |
| layer 6 | 0.244 [0.225, 0.262] | 0.084 [0.067, 0.100] | -0.03 [-0.09, 0.03] | -0.03 [-0.08, 0.03] |
| layer 9 | 0.241 [0.224, 0.257] | 0.077 [0.061, 0.092] | -0.06 [-0.11, -0.00] | -0.05 [-0.10, -0.00] |
| layer 12 | 0.188 [0.173, 0.203] | 0.048 [0.032, 0.064] | -0.16 [-0.23, -0.11] | -0.15 [-0.21, -0.10] |
| layer 18 | 0.209 [0.193, 0.225] | 0.055 [0.040, 0.069] | -0.14 [-0.20, -0.08] | -0.13 [-0.18, -0.08] |
| layer 24 | 0.157 [0.141, 0.171] | 0.028 [0.012, 0.045] | -0.24 [-0.31, -0.17] | -0.22 [-0.28, -0.16] |
| copysynth (distorted timeline) | 0.556 [0.532, 0.580] | 0.360 [0.335, 0.385] | – | 0.92 [0.91, 0.93] |
| clean clips | 0.583 [0.559, 0.607] | 0.383 [0.357, 0.409] | – | – |

## H3 pairs, shallow minus deep

| comparison | spk_margin diff [95% CI] | p Holm | spk_sim_other diff [95% CI], for reference |
|---|---|---|---|
| L3 - L18 | 0.049 [0.040, 0.059] | 3e-13 | 0.063 [0.053, 0.074] |
| L3 - L24 | 0.076 [0.062, 0.091] | 2.8e-13 | 0.116 [0.099, 0.134] |
| L6 - L18 | 0.029 [0.023, 0.035] | 1.7e-11 | 0.034 [0.026, 0.042] |
| L6 - L24 | 0.055 [0.045, 0.067] | 3.6e-13 | 0.087 [0.071, 0.103] |

## layer minus floor

| comparison | spk_margin diff [95% CI] | p Holm | spk_sim_other diff [95% CI], for reference |
|---|---|---|---|
| L3 - floor | 0.012 [-0.004, 0.029] | 0.39 | 0.066 [0.048, 0.085] |
| L6 - floor | -0.008 [-0.024, 0.008] | 0.39 | 0.037 [0.019, 0.056] |
| L9 - floor | -0.015 [-0.029, -0.001] | 0.18 | 0.034 [0.019, 0.050] |
| L12 - floor | -0.044 [-0.058, -0.031] | 1e-06 | -0.018 [-0.031, -0.005] |
| L18 - floor | -0.037 [-0.051, -0.023] | 0.00012 | 0.003 [-0.012, 0.018] |
| L24 - floor | -0.064 [-0.079, -0.049] | 7.5e-09 | -0.050 [-0.064, -0.036] |
