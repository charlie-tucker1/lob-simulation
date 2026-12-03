# Clock controllers on the long scorecard (tables of 2026-12-01 23:25:23)

Four clock settings per model on the same starts, sampler seed 0. Floors: 1.0 = a second real sample. Clock: simulated / real
market time of the block's 400 messages (1 = real; below 1 = too fast). Everything is read from `results.json`.

## The table for a slide

Long-rollout scorecard, main set (14 stocks, 859 starts, sampler seed 0): distance from real in floors and the clock (simulated / real time of the
block) after 0 / 2,000 / 4,000 / 8,000 generated messages. Last column: the 400-message scorecard (17 stocks, its own windows, floor `real_next400`),
mean of sampler seeds 0 and 1. `-` = that label does not exist. Pace controller: K = 250, gain 0.05, bound 0.1, start value per model (next table).

| model | setting | floors 0 | 2,000 | 4,000 | 8,000 | clock 0 | 2,000 | 4,000 | 8,000 | 400-message floors |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 7.6M, window 128 (`ladder_M_5d_2p`) | as trained | 1.77 | 2.47 | 2.72 | 3.18 | 0.46 | 0.25 | 0.22 | 0.21 | 2.493 |
| 7.6M, window 128 (`ladder_M_5d_2p`) | constant tilt | 1.64 | 2.54 | 2.94 | 3.46 | 1.39 | 3.30 | 5.03 | 4.73 | 2.370 |
| 7.6M, window 128 (`ladder_M_5d_2p`) | pace controller | 1.69 | 2.35 | 2.54 | 2.83 | 1.14 | 1.13 | 1.07 | 1.19 | 2.325 |
| 7.6M, window 512 (`ctx512_M_5d_2p`) | as trained | 1.73 | 2.62 | 2.84 | 3.05 | 0.39 | 0.09 | 0.07 | 0.06 | 2.329 |
| 7.6M, window 512 (`ctx512_M_5d_2p`) | constant tilt | 1.56 | 2.52 | 2.78 | 3.33 | 1.15 | 2.12 | 2.78 | 2.83 | 2.151 |
| 7.6M, window 512 (`ctx512_M_5d_2p`) | pace controller | 1.56 | 2.43 | 2.65 | 2.91 | 1.08 | 1.25 | 1.13 | 1.11 | 2.155 |
| 7.6M, window 2,048 (`ctx2048_M_5d_2p`) | as trained | 1.64 | 2.38 | 2.67 | 3.13 | 0.45 | 0.17 | 0.13 | 0.15 | 2.226 |
| 7.6M, window 2,048 (`ctx2048_M_5d_2p`) | constant tilt | 1.48 | 2.37 | 2.83 | 3.63 | 1.13 | 2.91 | 5.54 | 10.55 | 2.054 |
| 7.6M, window 2,048 (`ctx2048_M_5d_2p`) | pace controller | 1.52 | 2.25 | 2.52 | 2.91 | 1.07 | 1.19 | 1.16 | 1.21 | 2.065 |
| 31M, window 128 (`ladder_L_5d_2p`) | as trained | 1.62 | 2.37 | 2.63 | 3.03 | 0.57 | 0.25 | 0.20 | 0.15 | 2.242 |
| 31M, window 128 (`ladder_L_5d_2p`) | constant tilt | 1.52 | 2.24 | 2.49 | 3.09 | 1.38 | 1.79 | 2.11 | 2.14 | 2.132 |
| 31M, window 128 (`ladder_L_5d_2p`) | pace controller | 1.58 | 2.20 | 2.45 | 2.76 | 1.17 | 1.12 | 1.13 | 1.16 | 2.132 |
| 31M, window 2,048 (`ctx2048_L_5d_2p`) | as trained | 1.55 | 2.57 | 2.99 | 3.71 | 0.41 | 0.06 | 0.03 | 0.02 | 2.106 |
| 31M, window 2,048 (`ctx2048_L_5d_2p`) | constant tilt | - | - | - | - | - | - | - | - | 1.983 |
| 31M, window 2,048 (`ctx2048_L_5d_2p`) | pace controller | 1.45 | 2.19 | 2.59 | 3.16 | 1.23 | 1.20 | 1.15 | 1.21 | 1.965 |
| 31M, window 2,048 (`std_L_c2048_dec8`) | as trained | 1.52 | 2.61 | 3.18 | 3.49 | 0.45 | 0.05 | 0.04 | 0.05 | 1.993 |
| 31M, window 2,048 (`std_L_c2048_dec8`) | constant tilt | - | - | - | - | - | - | - | - | 1.874 |
| 31M, window 2,048 (`std_L_c2048_dec8`) | pace controller | 1.41 | 2.21 | 2.57 | 2.88 | 1.12 | 1.07 | 1.19 | 1.21 | 1.873 |
| 216M, window 128 (`ladder_XXL_5d_2p`) | as trained | 1.69 | 2.46 | 2.66 | 2.83 | 0.54 | 0.19 | 0.15 | 0.12 | 2.232 |
| 216M, window 128 (`ladder_XXL_5d_2p`) | constant tilt | 1.55 | 2.31 | 2.62 | 3.29 | 1.39 | 1.83 | 2.91 | 4.17 | 2.058 |
| 216M, window 128 (`ladder_XXL_5d_2p`) | pace controller | 1.56 | 2.27 | 2.50 | 2.72 | 1.19 | 1.13 | 1.05 | 1.02 | 2.065 |
| 413M, window 128 (`ladder_H_5d_2p`) | as trained | 1.67 | 2.49 | 2.76 | 3.01 | 0.53 | 0.12 | 0.07 | 0.05 | 2.293 |
| 413M, window 128 (`ladder_H_5d_2p`) | constant tilt | - | - | - | - | - | - | - | - | 2.068 |
| 413M, window 128 (`ladder_H_5d_2p`) | pace controller | 1.56 | 2.10 | 2.33 | 2.60 | 1.14 | 0.97 | 0.91 | 0.95 | 2.086 |

Start value of the pace controller per model, chosen on train-day rollouts (2019-10-30; `data/sim14/pace/<run>.json`): the candidate whose first block of
400 messages is closest to the real clock.

| model | run | start value | candidates tried | their first-block clock | train-day starts | start context |
|---|---|---:|---:|---|---:|---:|
| 7.6M, window 128 | `ladder_M_5d_2p` | 0.048 | 3 | 0.042: 0.91, 0.048: 1.06, 0.056: 1.11 | 289 | 64 |
| 7.6M, window 512 | `ctx512_M_5d_2p` | 0.048 | 8 | 0.024: 0.80, 0.03: 0.74, 0.036: 0.80, 0.042: 0.92, 0.048: 0.97, 0.054: 1.04, 0.06: 1.19, 0.066: 1.33 | 289 | 256 |
| 7.6M, window 2,048 | `ctx2048_M_5d_2p` | 0.042 | 8 | 0.024: 0.84, 0.03: 0.87, 0.036: 0.93, 0.042: 0.99, 0.048: 1.10, 0.054: 1.09, 0.06: 1.30, 0.066: 1.40 | 289 | 1024 |
| 31M, window 128 | `ladder_L_5d_2p` | 0.037 | 4 | 0.029: 0.88, 0.033: 0.97, 0.037: 1.02, 0.044: 1.09 | 210 | 64 |
| 31M, window 2,048 | `ctx2048_L_5d_2p` | 0.066 | 8 | 0.024: 0.58, 0.03: 0.74, 0.036: 0.83, 0.042: 0.85, 0.048: 0.93, 0.054: 0.97, 0.06: 0.98, 0.066: 1.00 | 289 | 1024 | (choice at the edge of the grid)
| 31M, window 2,048 | `std_L_c2048_dec8` | 0.054 | 8 | 0.024: 0.74, 0.03: 0.76, 0.036: 0.80, 0.042: 0.85, 0.048: 1.06, 0.054: 1.02, 0.06: 1.12, 0.066: 1.22 | 289 | 1024 |
| 216M, window 128 | `ladder_XXL_5d_2p` | 0.048 | 4 | 0.036: 0.94, 0.042: 0.90, 0.048: 1.00, 0.056: 1.08 | 150 | 64 |
| 413M, window 128 | `ladder_H_5d_2p` | 0.054 | 8 | 0.024: 0.68, 0.03: 0.74, 0.036: 0.81, 0.042: 0.94, 0.048: 0.88, 0.054: 1.01, 0.06: 1.05, 0.066: 1.14 | 289 | 64 |

## 7.6M, window 128 (`ladder_M_5d_2p`)

### main set (14 stocks, 859 starts)

Distance from real, in floors:

| setting | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| as trained | 1.77 | 2.47 | 2.72 | 3.18 |
| constant tilt | 1.64 | 2.54 | 2.94 | 3.46 |
| governor (mean octave), as it was | 1.72 | 2.38 | 2.57 | 2.90 |
| governor, horizon 128 (train-day choice) | 1.73 | 2.36 | 2.55 | 2.84 |
| pace controller (elapsed time) | 1.69 | 2.35 | 2.54 | 2.83 |

Simulated / real market time of the block:

| setting | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| as trained | 0.46 | 0.25 | 0.22 | 0.21 |
| constant tilt | 1.39 | 3.30 | 5.03 | 4.73 |
| governor (mean octave), as it was | 0.64 | 0.69 | 0.74 | 0.62 |
| governor, horizon 128 (train-day choice) | 0.68 | 0.94 | 0.87 | 0.96 |
| pace controller (elapsed time) | 1.14 | 1.13 | 1.07 | 1.19 |

The same clock ratio of single stocks: the fastest to the slowest stock of the set:

| setting | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| as trained | 0.22 to 0.84 | 0.08 to 1.80 | 0.06 to 2.08 | 0.05 to 1.04 |
| constant tilt | 0.78 to 4.37 | 0.36 to 40.54 | 0.31 to 69.54 | 0.27 to 96.01 |
| governor (mean octave), as it was | 0.38 to 0.97 | 0.40 to 1.38 | 0.26 to 1.42 | 0.32 to 1.24 |
| governor, horizon 128 (train-day choice) | 0.49 to 0.90 | 0.53 to 2.02 | 0.33 to 2.53 | 0.36 to 3.73 |
| pace controller (elapsed time) | 0.66 to 2.65 | 0.58 to 1.99 | 0.66 to 1.68 | 0.74 to 2.13 |

Floors from the 20 statistics that do not read the clock:

| setting | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| as trained | 1.66 | 2.38 | 2.65 | 3.20 |
| constant tilt | 1.65 | 2.61 | 3.01 | 3.59 |
| governor (mean octave), as it was | 1.68 | 2.44 | 2.63 | 3.01 |
| governor, horizon 128 (train-day choice) | 1.70 | 2.44 | 2.62 | 2.96 |
| pace controller (elapsed time) | 1.69 | 2.42 | 2.60 | 2.94 |

Book rows with an empty side (of 343,600) / blocks with the simulated clock past 16:00 (of 859) / starts without a block (rollout stopped):

| setting | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| as trained | 0 / 0 / 0 | 0 / 1 / 0 | 0 / 1 / 0 | 0 / 1 / 0 |
| constant tilt | 0 / 0 / 0 | 0 / 4 / 0 | 1,830 / 31 / 0 | 23,505 / 156 / 0 |
| governor (mean octave), as it was | 0 / 0 / 0 | 0 / 1 / 0 | 0 / 1 / 0 | 1 / 4 / 0 |
| governor, horizon 128 (train-day choice) | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 1 / 0 |
| pace controller (elapsed time) | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 400 / 1 / 0 |

### deep set (11 stocks, 393 starts)

Distance from real, in floors:

| setting | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| as trained | 1.70 | 2.13 | 2.39 | 2.76 | 3.17 | 3.47 |
| constant tilt | 1.55 | 2.19 | 2.60 | 2.98 | 3.22 | 3.56 |
| governor (mean octave), as it was | 1.63 | 2.05 | 2.24 | 2.56 | 2.76 | 2.98 |
| governor, horizon 128 (train-day choice) | 1.62 | 2.06 | 2.28 | 2.46 | 2.74 | 2.92 |
| pace controller (elapsed time) | 1.62 | 2.07 | 2.25 | 2.50 | 2.65 | 2.87 |

Simulated / real market time of the block:

| setting | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| as trained | 0.45 | 0.24 | 0.20 | 0.18 | 0.19 | 0.21 |
| constant tilt | 1.33 | 2.95 | 4.34 | 4.04 | 5.14 | 3.93 |
| governor (mean octave), as it was | 0.64 | 0.77 | 0.73 | 0.67 | 0.66 | 0.51 |
| governor, horizon 128 (train-day choice) | 0.71 | 0.99 | 0.98 | 0.99 | 1.07 | 0.73 |
| pace controller (elapsed time) | 1.06 | 1.09 | 1.00 | 1.02 | 1.07 | 1.02 |

The same clock ratio of single stocks: the fastest to the slowest stock of the set:

| setting | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| as trained | 0.26 to 1.12 | 0.08 to 0.92 | 0.04 to 1.71 | 0.05 to 1.21 | 0.07 to 2.66 | 0.05 to 2.74 |
| constant tilt | 0.60 to 4.70 | 0.35 to 39.22 | 0.21 to 77.41 | 0.36 to 69.36 | 0.28 to 91.17 | 0.15 to 56.54 |
| governor (mean octave), as it was | 0.37 to 0.95 | 0.34 to 1.57 | 0.28 to 1.79 | 0.32 to 1.47 | 0.21 to 1.54 | 0.21 to 1.26 |
| governor, horizon 128 (train-day choice) | 0.43 to 1.04 | 0.53 to 2.65 | 0.55 to 2.99 | 0.54 to 3.88 | 0.39 to 4.57 | 0.28 to 2.00 |
| pace controller (elapsed time) | 0.66 to 2.03 | 0.69 to 1.60 | 0.49 to 1.70 | 0.52 to 2.30 | 0.71 to 2.79 | 0.37 to 2.03 |

Floors from the 20 statistics that do not read the clock:

| setting | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| as trained | 1.62 | 2.06 | 2.30 | 2.76 | 3.22 | 3.64 |
| constant tilt | 1.55 | 2.24 | 2.64 | 3.07 | 3.34 | 3.78 |
| governor (mean octave), as it was | 1.60 | 2.08 | 2.26 | 2.66 | 2.87 | 3.15 |
| governor, horizon 128 (train-day choice) | 1.60 | 2.12 | 2.32 | 2.54 | 2.85 | 3.11 |
| pace controller (elapsed time) | 1.63 | 2.11 | 2.28 | 2.59 | 2.76 | 3.08 |

Book rows with an empty side (of 157,200) / blocks with the simulated clock past 16:00 (of 393) / starts without a block (rollout stopped):

| setting | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| as trained | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| constant tilt | 0 / 0 / 0 | 0 / 1 / 0 | 460 / 10 / 0 | 9,305 / 58 / 0 | 20,274 / 96 / 0 | 29,395 / 120 / 1 |
| governor (mean octave), as it was | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 1 / 0 | 0 / 1 / 0 | 0 / 1 / 0 |
| governor, horizon 128 (train-day choice) | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 1 / 0 |
| pace controller (elapsed time) | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 108 / 1 / 0 |

Depth 0, main set, the statistic `log_inter_arrival_time` alone (mean L1 over the 14 stocks; the floor's is the second real sample's), and stopped rollouts:

| setting | L1 of log_inter_arrival_time at depth 0 | in floors of that statistic | at 8,000 | stopped rollouts |
|---|---:|---:|---:|---:|
| as trained | 0.134 | 3.71 | 0.183 | 0 |
| constant tilt | 0.111 | 3.07 | 0.255 | 1 |
| governor (mean octave), as it was | 0.110 | 3.04 | 0.147 | 0 |
| governor, horizon 128 (train-day choice) | 0.112 | 3.10 | 0.143 | 0 |
| pace controller (elapsed time) | 0.102 | 2.83 | 0.151 | 0 |

## 7.6M, window 512 (`ctx512_M_5d_2p`)

### main set (14 stocks, 859 starts)

Distance from real, in floors:

| setting | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| as trained | 1.73 | 2.62 | 2.84 | 3.05 |
| constant tilt | 1.56 | 2.52 | 2.78 | 3.33 |
| pace controller (elapsed time) | 1.56 | 2.43 | 2.65 | 2.91 |

Simulated / real market time of the block:

| setting | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| as trained | 0.39 | 0.09 | 0.07 | 0.06 |
| constant tilt | 1.15 | 2.12 | 2.78 | 2.83 |
| pace controller (elapsed time) | 1.08 | 1.25 | 1.13 | 1.11 |

The same clock ratio of single stocks: the fastest to the slowest stock of the set:

| setting | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| as trained | 0.24 to 0.59 | 0.00 to 0.27 | 0.00 to 0.30 | 0.00 to 0.26 |
| constant tilt | 0.62 to 2.66 | 0.16 to 23.78 | 0.12 to 51.39 | 0.04 to 21.97 |
| pace controller (elapsed time) | 0.63 to 1.97 | 0.88 to 2.67 | 0.69 to 2.37 | 0.47 to 1.92 |

Floors from the 20 statistics that do not read the clock:

| setting | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| as trained | 1.60 | 2.40 | 2.60 | 2.86 |
| constant tilt | 1.55 | 2.54 | 2.81 | 3.39 |
| pace controller (elapsed time) | 1.53 | 2.44 | 2.69 | 2.98 |

Book rows with an empty side (of 343,600) / blocks with the simulated clock past 16:00 (of 859) / starts without a block (rollout stopped):

| setting | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| as trained | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| constant tilt | 0 / 0 / 0 | 0 / 3 / 0 | 163 / 12 / 0 | 3,455 / 95 / 0 |
| pace controller (elapsed time) | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 2 / 0 |

### deep set (11 stocks, 393 starts)

Distance from real, in floors:

| setting | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| as trained | 1.61 | 2.27 | 2.46 | 2.66 | 2.84 | 3.11 |
| constant tilt | 1.49 | 2.17 | 2.43 | 2.84 | 3.27 | 3.75 |
| pace controller (elapsed time) | 1.48 | 2.10 | 2.34 | 2.59 | 2.78 | 3.02 |

Simulated / real market time of the block:

| setting | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| as trained | 0.40 | 0.09 | 0.07 | 0.07 | 0.07 | 0.05 |
| constant tilt | 1.13 | 1.92 | 2.63 | 2.95 | 1.29 | 1.10 |
| pace controller (elapsed time) | 1.09 | 1.07 | 1.09 | 1.04 | 1.04 | 1.02 |

The same clock ratio of single stocks: the fastest to the slowest stock of the set:

| setting | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| as trained | 0.26 to 0.58 | 0.00 to 0.29 | 0.00 to 0.29 | 0.00 to 0.25 | 0.00 to 0.68 | 0.00 to 0.25 |
| constant tilt | 0.83 to 2.10 | 0.19 to 16.38 | 0.11 to 55.60 | 0.05 to 28.07 | 0.04 to 26.32 | 0.05 to 19.32 |
| pace controller (elapsed time) | 0.67 to 1.75 | 0.71 to 1.74 | 0.75 to 1.57 | 0.37 to 2.28 | 0.34 to 2.07 | 0.39 to 2.29 |

Floors from the 20 statistics that do not read the clock:

| setting | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| as trained | 1.52 | 2.07 | 2.24 | 2.50 | 2.67 | 3.05 |
| constant tilt | 1.50 | 2.18 | 2.42 | 2.88 | 3.36 | 3.96 |
| pace controller (elapsed time) | 1.48 | 2.10 | 2.33 | 2.63 | 2.89 | 3.21 |

Book rows with an empty side (of 157,200) / blocks with the simulated clock past 16:00 (of 393) / starts without a block (rollout stopped):

| setting | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| as trained | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| constant tilt | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 4 / 0 | 577 / 36 / 0 | 1,784 / 71 / 0 | 3,269 / 92 / 0 |
| pace controller (elapsed time) | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

Depth 0, main set, the statistic `log_inter_arrival_time` alone (mean L1 over the 14 stocks; the floor's is the second real sample's), and stopped rollouts:

| setting | L1 of log_inter_arrival_time at depth 0 | in floors of that statistic | at 8,000 | stopped rollouts |
|---|---:|---:|---:|---:|
| as trained | 0.140 | 3.86 | 0.282 | 0 |
| constant tilt | 0.095 | 2.62 | 0.294 | 0 |
| pace controller (elapsed time) | 0.092 | 2.55 | 0.186 | 0 |

## 7.6M, window 2,048 (`ctx2048_M_5d_2p`)

### main set (14 stocks, 859 starts)

Distance from real, in floors:

| setting | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| as trained | 1.64 | 2.38 | 2.67 | 3.13 |
| constant tilt | 1.48 | 2.37 | 2.83 | 3.63 |
| pace controller (elapsed time) | 1.52 | 2.25 | 2.52 | 2.91 |

Simulated / real market time of the block:

| setting | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| as trained | 0.45 | 0.17 | 0.13 | 0.15 |
| constant tilt | 1.13 | 2.91 | 5.54 | 10.55 |
| pace controller (elapsed time) | 1.07 | 1.19 | 1.16 | 1.21 |

The same clock ratio of single stocks: the fastest to the slowest stock of the set:

| setting | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| as trained | 0.25 to 0.67 | 0.06 to 0.55 | 0.02 to 0.72 | 0.03 to 0.53 |
| constant tilt | 0.70 to 2.43 | 1.19 to 13.89 | 1.48 to 34.94 | 2.26 to 59.52 |
| pace controller (elapsed time) | 0.76 to 2.00 | 0.75 to 2.65 | 0.73 to 1.94 | 0.91 to 1.60 |

Floors from the 20 statistics that do not read the clock:

| setting | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| as trained | 1.53 | 2.21 | 2.52 | 3.10 |
| constant tilt | 1.48 | 2.41 | 2.85 | 3.65 |
| pace controller (elapsed time) | 1.51 | 2.28 | 2.55 | 3.02 |

Book rows with an empty side (of 343,600) / blocks with the simulated clock past 16:00 (of 859) / starts without a block (rollout stopped):

| setting | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| as trained | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| constant tilt | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 3 / 0 | 0 / 63 / 0 |
| pace controller (elapsed time) | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 2 / 0 |

### deep set (11 stocks, 393 starts)

Distance from real, in floors:

| setting | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| as trained | 1.55 | 2.01 | 2.31 | 2.66 | 3.04 | 3.38 |
| constant tilt | 1.42 | 2.05 | 2.54 | 3.20 | 3.60 | 3.92 |
| pace controller (elapsed time) | 1.47 | 1.98 | 2.23 | 2.55 | 2.84 | 3.18 |

Simulated / real market time of the block:

| setting | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| as trained | 0.45 | 0.17 | 0.16 | 0.18 | 0.21 | 0.23 |
| constant tilt | 1.07 | 2.90 | 5.52 | 10.72 | 7.67 | 5.29 |
| pace controller (elapsed time) | 1.02 | 1.33 | 1.14 | 1.25 | 1.45 | 1.23 |

The same clock ratio of single stocks: the fastest to the slowest stock of the set:

| setting | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| as trained | 0.26 to 0.63 | 0.05 to 0.67 | 0.06 to 0.50 | 0.06 to 0.52 | 0.06 to 0.54 | 0.08 to 0.80 |
| constant tilt | 0.78 to 2.57 | 1.25 to 12.62 | 1.25 to 35.54 | 1.58 to 65.53 | 3.16 to 82.45 | 0.46 to 50.72 |
| pace controller (elapsed time) | 0.66 to 1.72 | 0.78 to 2.98 | 0.59 to 2.01 | 0.63 to 3.50 | 0.81 to 3.39 | 0.70 to 1.84 |

Floors from the 20 statistics that do not read the clock:

| setting | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| as trained | 1.47 | 1.89 | 2.18 | 2.63 | 3.09 | 3.57 |
| constant tilt | 1.42 | 2.09 | 2.52 | 3.20 | 3.68 | 4.09 |
| pace controller (elapsed time) | 1.47 | 2.01 | 2.23 | 2.64 | 2.99 | 3.43 |

Book rows with an empty side (of 157,200) / blocks with the simulated clock past 16:00 (of 393) / starts without a block (rollout stopped):

| setting | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| as trained | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| constant tilt | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 1 / 0 | 0 / 24 / 0 | 0 / 76 / 0 | 0 / 111 / 0 |
| pace controller (elapsed time) | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

Depth 0, main set, the statistic `log_inter_arrival_time` alone (mean L1 over the 14 stocks; the floor's is the second real sample's), and stopped rollouts:

| setting | L1 of log_inter_arrival_time at depth 0 | in floors of that statistic | at 8,000 | stopped rollouts |
|---|---:|---:|---:|---:|
| as trained | 0.118 | 3.27 | 0.177 | 0 |
| constant tilt | 0.087 | 2.41 | 0.384 | 0 |
| pace controller (elapsed time) | 0.083 | 2.29 | 0.153 | 0 |

## 31M, window 128 (`ladder_L_5d_2p`)

### main set (14 stocks, 859 starts)

Distance from real, in floors:

| setting | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| as trained | 1.62 | 2.37 | 2.63 | 3.03 |
| constant tilt | 1.52 | 2.24 | 2.49 | 3.09 |
| governor (mean octave), as it was | 1.61 | 2.18 | 2.35 | 2.65 |
| governor, horizon 128 (train-day choice) | 1.58 | 2.15 | 2.37 | 2.64 |
| pace controller (elapsed time) | 1.58 | 2.20 | 2.45 | 2.76 |

Simulated / real market time of the block:

| setting | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| as trained | 0.57 | 0.25 | 0.20 | 0.15 |
| constant tilt | 1.38 | 1.79 | 2.11 | 2.14 |
| governor (mean octave), as it was | 0.66 | 0.67 | 0.55 | 0.52 |
| governor, horizon 128 (train-day choice) | 0.71 | 0.83 | 0.85 | 0.79 |
| pace controller (elapsed time) | 1.17 | 1.12 | 1.13 | 1.16 |

The same clock ratio of single stocks: the fastest to the slowest stock of the set:

| setting | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| as trained | 0.34 to 0.86 | 0.05 to 1.05 | 0.02 to 1.36 | 0.01 to 0.85 |
| constant tilt | 0.67 to 2.96 | 0.23 to 14.65 | 0.17 to 52.18 | 0.13 to 13.37 |
| governor (mean octave), as it was | 0.39 to 0.97 | 0.36 to 1.25 | 0.19 to 1.11 | 0.10 to 1.09 |
| governor, horizon 128 (train-day choice) | 0.47 to 1.02 | 0.23 to 1.98 | 0.19 to 2.10 | 0.22 to 1.74 |
| pace controller (elapsed time) | 0.76 to 1.89 | 0.51 to 2.14 | 0.60 to 1.60 | 0.51 to 2.35 |

Floors from the 20 statistics that do not read the clock:

| setting | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| as trained | 1.55 | 2.30 | 2.59 | 3.05 |
| constant tilt | 1.53 | 2.29 | 2.54 | 3.24 |
| governor (mean octave), as it was | 1.59 | 2.21 | 2.38 | 2.74 |
| governor, horizon 128 (train-day choice) | 1.56 | 2.18 | 2.41 | 2.72 |
| pace controller (elapsed time) | 1.58 | 2.26 | 2.51 | 2.90 |

Book rows with an empty side (of 343,600) / blocks with the simulated clock past 16:00 (of 859) / starts without a block (rollout stopped):

| setting | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| as trained | 0 / 0 / 0 | 0 / 1 / 0 | 0 / 1 / 0 | 0 / 1 / 0 |
| constant tilt | 0 / 0 / 0 | 0 / 3 / 0 | 689 / 35 / 0 | 15,989 / 112 / 0 |
| governor (mean octave), as it was | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| governor, horizon 128 (train-day choice) | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 1 / 0 |
| pace controller (elapsed time) | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 31 / 2 / 0 |

### deep set (11 stocks, 393 starts)

Distance from real, in floors:

| setting | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| as trained | 1.58 | 2.01 | 2.26 | 2.67 | 2.94 | 3.14 |
| constant tilt | 1.49 | 1.91 | 2.20 | 2.62 | 3.01 | 3.41 |
| governor (mean octave), as it was | 1.54 | 1.85 | 2.00 | 2.22 | 2.43 | 2.74 |
| governor, horizon 128 (train-day choice) | 1.48 | 1.83 | 2.00 | 2.25 | 2.47 | 2.79 |
| pace controller (elapsed time) | 1.50 | 1.88 | 2.15 | 2.39 | 2.61 | 2.94 |

Simulated / real market time of the block:

| setting | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| as trained | 0.57 | 0.26 | 0.23 | 0.14 | 0.16 | 0.15 |
| constant tilt | 1.21 | 1.61 | 1.88 | 1.47 | 2.37 | 2.25 |
| governor (mean octave), as it was | 0.66 | 0.70 | 0.66 | 0.57 | 0.61 | 0.49 |
| governor, horizon 128 (train-day choice) | 0.69 | 1.03 | 0.94 | 0.90 | 0.93 | 0.73 |
| pace controller (elapsed time) | 1.10 | 1.07 | 1.16 | 1.12 | 1.05 | 1.06 |

The same clock ratio of single stocks: the fastest to the slowest stock of the set:

| setting | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| as trained | 0.37 to 0.82 | 0.04 to 0.99 | 0.02 to 1.74 | 0.02 to 0.53 | 0.01 to 0.64 | 0.04 to 0.68 |
| constant tilt | 0.68 to 1.49 | 0.28 to 12.93 | 0.12 to 56.52 | 0.05 to 19.07 | 0.18 to 21.31 | 0.11 to 23.05 |
| governor (mean octave), as it was | 0.41 to 0.94 | 0.39 to 1.49 | 0.35 to 1.00 | 0.32 to 1.08 | 0.24 to 1.34 | 0.11 to 0.99 |
| governor, horizon 128 (train-day choice) | 0.45 to 1.02 | 0.63 to 2.15 | 0.55 to 2.00 | 0.53 to 2.15 | 0.20 to 3.94 | 0.30 to 1.41 |
| pace controller (elapsed time) | 0.67 to 1.60 | 0.70 to 1.91 | 0.67 to 1.89 | 0.58 to 3.10 | 0.71 to 1.63 | 0.49 to 2.46 |

Floors from the 20 statistics that do not read the clock:

| setting | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| as trained | 1.53 | 1.96 | 2.20 | 2.65 | 3.00 | 3.28 |
| constant tilt | 1.50 | 1.94 | 2.21 | 2.74 | 3.15 | 3.63 |
| governor (mean octave), as it was | 1.53 | 1.86 | 2.00 | 2.28 | 2.50 | 2.89 |
| governor, horizon 128 (train-day choice) | 1.46 | 1.85 | 2.00 | 2.31 | 2.56 | 2.99 |
| pace controller (elapsed time) | 1.51 | 1.92 | 2.18 | 2.51 | 2.73 | 3.17 |

Book rows with an empty side (of 157,200) / blocks with the simulated clock past 16:00 (of 393) / starts without a block (rollout stopped):

| setting | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| as trained | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 117 / 1 / 0 |
| constant tilt | 0 / 0 / 0 | 0 / 2 / 0 | 514 / 14 / 0 | 6,175 / 45 / 0 | 12,446 / 62 / 0 | 15,648 / 69 / 0 |
| governor (mean octave), as it was | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| governor, horizon 128 (train-day choice) | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 1 / 0 |
| pace controller (elapsed time) | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

Depth 0, main set, the statistic `log_inter_arrival_time` alone (mean L1 over the 14 stocks; the floor's is the second real sample's), and stopped rollouts:

| setting | L1 of log_inter_arrival_time at depth 0 | in floors of that statistic | at 8,000 | stopped rollouts |
|---|---:|---:|---:|---:|
| as trained | 0.107 | 2.96 | 0.184 | 0 |
| constant tilt | 0.093 | 2.57 | 0.196 | 0 |
| governor (mean octave), as it was | 0.102 | 2.83 | 0.146 | 0 |
| governor, horizon 128 (train-day choice) | 0.098 | 2.71 | 0.146 | 0 |
| pace controller (elapsed time) | 0.090 | 2.49 | 0.144 | 0 |

## 31M, window 2,048 (`ctx2048_L_5d_2p`)

### main set (14 stocks, 859 starts)

Distance from real, in floors:

| setting | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| as trained | 1.55 | 2.57 | 2.99 | 3.71 |
| pace controller (elapsed time) | 1.45 | 2.19 | 2.59 | 3.16 |

Simulated / real market time of the block:

| setting | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| as trained | 0.41 | 0.06 | 0.03 | 0.02 |
| pace controller (elapsed time) | 1.23 | 1.20 | 1.15 | 1.21 |

The same clock ratio of single stocks: the fastest to the slowest stock of the set:

| setting | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| as trained | 0.21 to 0.60 | 0.02 to 0.18 | 0.00 to 0.12 | 0.00 to 0.11 |
| pace controller (elapsed time) | 0.70 to 2.70 | 0.66 to 1.90 | 0.78 to 2.00 | 0.94 to 1.51 |

Floors from the 20 statistics that do not read the clock:

| setting | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| as trained | 1.44 | 2.33 | 2.78 | 3.60 |
| pace controller (elapsed time) | 1.45 | 2.24 | 2.65 | 3.31 |

Book rows with an empty side (of 343,600) / blocks with the simulated clock past 16:00 (of 859) / starts without a block (rollout stopped):

| setting | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| as trained | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| pace controller (elapsed time) | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 1 / 0 |

### deep set (11 stocks, 393 starts)

Distance from real, in floors:

| setting | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| as trained | 1.48 | 2.17 | 2.58 | 3.12 | 3.60 | 4.15 |
| pace controller (elapsed time) | 1.37 | 1.87 | 2.29 | 2.80 | 3.19 | 3.61 |

Simulated / real market time of the block:

| setting | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| as trained | 0.41 | 0.07 | 0.04 | 0.02 | 0.03 | 0.04 |
| pace controller (elapsed time) | 1.17 | 1.29 | 1.27 | 1.21 | 1.33 | 1.08 |

The same clock ratio of single stocks: the fastest to the slowest stock of the set:

| setting | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| as trained | 0.22 to 0.63 | 0.03 to 0.20 | 0.01 to 0.20 | 0.00 to 0.12 | 0.01 to 0.16 | 0.01 to 0.20 |
| pace controller (elapsed time) | 0.73 to 2.18 | 0.79 to 2.39 | 0.74 to 2.62 | 0.77 to 2.57 | 0.69 to 4.07 | 0.73 to 2.04 |

Floors from the 20 statistics that do not read the clock:

| setting | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| as trained | 1.39 | 1.97 | 2.37 | 3.02 | 3.65 | 4.41 |
| pace controller (elapsed time) | 1.37 | 1.91 | 2.31 | 2.94 | 3.39 | 3.95 |

Book rows with an empty side (of 157,200) / blocks with the simulated clock past 16:00 (of 393) / starts without a block (rollout stopped):

| setting | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| as trained | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| pace controller (elapsed time) | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

Depth 0, main set, the statistic `log_inter_arrival_time` alone (mean L1 over the 14 stocks; the floor's is the second real sample's), and stopped rollouts:

| setting | L1 of log_inter_arrival_time at depth 0 | in floors of that statistic | at 8,000 | stopped rollouts |
|---|---:|---:|---:|---:|
| as trained | 0.116 | 3.20 | 0.246 | 0 |
| pace controller (elapsed time) | 0.087 | 2.40 | 0.148 | 0 |

## 31M, window 2,048 (`std_L_c2048_dec8`)

### main set (14 stocks, 859 starts)

Distance from real, in floors:

| setting | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| as trained | 1.52 | 2.61 | 3.18 | 3.49 |
| pace controller (elapsed time) | 1.41 | 2.21 | 2.57 | 2.88 |

Simulated / real market time of the block:

| setting | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| as trained | 0.45 | 0.05 | 0.04 | 0.05 |
| pace controller (elapsed time) | 1.12 | 1.07 | 1.19 | 1.21 |

The same clock ratio of single stocks: the fastest to the slowest stock of the set:

| setting | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| as trained | 0.18 to 0.85 | 0.01 to 0.46 | 0.00 to 0.52 | 0.00 to 0.46 |
| pace controller (elapsed time) | 0.63 to 2.21 | 0.51 to 2.49 | 0.79 to 2.08 | 0.87 to 1.84 |

Floors from the 20 statistics that do not read the clock:

| setting | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| as trained | 1.41 | 2.35 | 3.01 | 3.43 |
| pace controller (elapsed time) | 1.38 | 2.24 | 2.62 | 2.99 |

Book rows with an empty side (of 343,600) / blocks with the simulated clock past 16:00 (of 859) / starts without a block (rollout stopped):

| setting | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| as trained | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| pace controller (elapsed time) | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 2 / 0 |

### deep set (11 stocks, 393 starts)

Distance from real, in floors:

| setting | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| as trained | 1.45 | 2.29 | 2.77 | 3.04 | 3.19 | 3.32 |
| pace controller (elapsed time) | 1.38 | 1.93 | 2.26 | 2.64 | 2.85 | 3.12 |

Simulated / real market time of the block:

| setting | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| as trained | 0.46 | 0.05 | 0.03 | 0.03 | 0.10 | 0.09 |
| pace controller (elapsed time) | 1.09 | 0.87 | 1.19 | 1.22 | 1.23 | 1.16 |

The same clock ratio of single stocks: the fastest to the slowest stock of the set:

| setting | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| as trained | 0.27 to 0.77 | 0.01 to 0.43 | 0.00 to 0.50 | 0.00 to 0.45 | 0.00 to 2.23 | 0.01 to 2.46 |
| pace controller (elapsed time) | 0.63 to 1.62 | 0.25 to 2.08 | 0.80 to 2.10 | 0.88 to 1.90 | 0.86 to 3.17 | 0.87 to 1.98 |

Floors from the 20 statistics that do not read the clock:

| setting | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| as trained | 1.37 | 2.07 | 2.60 | 2.98 | 3.23 | 3.42 |
| pace controller (elapsed time) | 1.38 | 1.92 | 2.27 | 2.75 | 2.99 | 3.37 |

Book rows with an empty side (of 157,200) / blocks with the simulated clock past 16:00 (of 393) / starts without a block (rollout stopped):

| setting | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| as trained | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| pace controller (elapsed time) | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

Depth 0, main set, the statistic `log_inter_arrival_time` alone (mean L1 over the 14 stocks; the floor's is the second real sample's), and stopped rollouts:

| setting | L1 of log_inter_arrival_time at depth 0 | in floors of that statistic | at 8,000 | stopped rollouts |
|---|---:|---:|---:|---:|
| as trained | 0.120 | 3.31 | 0.213 | 0 |
| pace controller (elapsed time) | 0.078 | 2.17 | 0.157 | 0 |

## 216M, window 128 (`ladder_XXL_5d_2p`)

### main set (14 stocks, 859 starts)

Distance from real, in floors:

| setting | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| as trained | 1.69 | 2.46 | 2.66 | 2.83 |
| constant tilt | 1.55 | 2.31 | 2.62 | 3.29 |
| governor (mean octave), as it was | 1.58 | 2.24 | 2.46 | 2.66 |
| governor, horizon 128 (train-day choice) | 1.60 | 2.30 | 2.46 | 2.69 |
| pace controller (elapsed time) | 1.56 | 2.27 | 2.50 | 2.72 |

Simulated / real market time of the block:

| setting | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| as trained | 0.54 | 0.19 | 0.15 | 0.12 |
| constant tilt | 1.39 | 1.83 | 2.91 | 4.17 |
| governor (mean octave), as it was | 0.69 | 0.67 | 0.66 | 0.66 |
| governor, horizon 128 (train-day choice) | 0.77 | 0.89 | 0.85 | 0.82 |
| pace controller (elapsed time) | 1.19 | 1.13 | 1.05 | 1.02 |

The same clock ratio of single stocks: the fastest to the slowest stock of the set:

| setting | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| as trained | 0.31 to 1.04 | 0.03 to 0.49 | 0.03 to 0.63 | 0.03 to 0.69 |
| constant tilt | 0.83 to 3.16 | 0.11 to 7.71 | 0.10 to 30.29 | 0.11 to 306.63 |
| governor (mean octave), as it was | 0.47 to 0.96 | 0.39 to 1.04 | 0.32 to 1.36 | 0.32 to 1.28 |
| governor, horizon 128 (train-day choice) | 0.54 to 1.13 | 0.43 to 1.87 | 0.40 to 1.74 | 0.35 to 1.70 |
| pace controller (elapsed time) | 0.76 to 1.71 | 0.42 to 2.38 | 0.33 to 2.39 | 0.36 to 1.76 |

Floors from the 20 statistics that do not read the clock:

| setting | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| as trained | 1.62 | 2.37 | 2.56 | 2.73 |
| constant tilt | 1.55 | 2.37 | 2.68 | 3.39 |
| governor (mean octave), as it was | 1.56 | 2.28 | 2.50 | 2.74 |
| governor, horizon 128 (train-day choice) | 1.57 | 2.35 | 2.50 | 2.78 |
| pace controller (elapsed time) | 1.55 | 2.33 | 2.55 | 2.82 |

Book rows with an empty side (of 343,600) / blocks with the simulated clock past 16:00 (of 859) / starts without a block (rollout stopped):

| setting | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| as trained | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| constant tilt | 0 / 0 / 0 | 92 / 3 / 0 | 1,700 / 25 / 0 | 14,321 / 142 / 0 |
| governor (mean octave), as it was | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 1 / 0 |
| governor, horizon 128 (train-day choice) | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 394 / 1 / 0 |
| pace controller (elapsed time) | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 8 / 1 / 0 |

### deep set (11 stocks, 393 starts)

Distance from real, in floors:

| setting | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| as trained | 1.60 | 2.09 | 2.28 | 2.42 | 2.50 | 2.68 |
| constant tilt | 1.49 | 1.97 | 2.25 | 2.78 | 3.26 | 3.65 |
| governor (mean octave), as it was | 1.52 | 1.92 | 2.16 | 2.32 | 2.40 | 2.67 |
| governor, horizon 128 (train-day choice) | 1.58 | 1.96 | 2.16 | 2.33 | 2.42 | 2.58 |
| pace controller (elapsed time) | 1.52 | 1.94 | 2.18 | 2.41 | 2.54 | 2.66 |

Simulated / real market time of the block:

| setting | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| as trained | 0.56 | 0.21 | 0.16 | 0.13 | 0.12 | 0.11 |
| constant tilt | 1.30 | 1.46 | 2.46 | 2.83 | 4.84 | 4.87 |
| governor (mean octave), as it was | 0.66 | 0.65 | 0.66 | 0.64 | 0.68 | 0.52 |
| governor, horizon 128 (train-day choice) | 0.71 | 0.85 | 0.77 | 0.80 | 0.97 | 0.77 |
| pace controller (elapsed time) | 1.12 | 1.13 | 1.01 | 0.89 | 1.06 | 0.98 |

The same clock ratio of single stocks: the fastest to the slowest stock of the set:

| setting | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| as trained | 0.30 to 0.98 | 0.02 to 0.76 | 0.02 to 0.92 | 0.03 to 0.80 | 0.03 to 0.81 | 0.01 to 0.60 |
| constant tilt | 0.81 to 2.89 | 0.08 to 7.56 | 0.13 to 34.10 | 0.13 to 253.69 | 0.17 to 642.83 | 0.08 to 675.30 |
| governor (mean octave), as it was | 0.45 to 0.94 | 0.41 to 1.06 | 0.34 to 1.26 | 0.27 to 1.32 | 0.33 to 1.39 | 0.24 to 0.96 |
| governor, horizon 128 (train-day choice) | 0.44 to 1.16 | 0.46 to 2.24 | 0.16 to 1.66 | 0.35 to 1.90 | 0.44 to 3.63 | 0.29 to 3.13 |
| pace controller (elapsed time) | 0.79 to 1.60 | 0.38 to 1.93 | 0.47 to 2.79 | 0.34 to 1.96 | 0.26 to 2.47 | 0.38 to 2.23 |

Floors from the 20 statistics that do not read the clock:

| setting | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| as trained | 1.56 | 1.99 | 2.15 | 2.32 | 2.43 | 2.66 |
| constant tilt | 1.50 | 1.99 | 2.28 | 2.84 | 3.39 | 3.86 |
| governor (mean octave), as it was | 1.51 | 1.93 | 2.15 | 2.37 | 2.48 | 2.82 |
| governor, horizon 128 (train-day choice) | 1.54 | 1.98 | 2.18 | 2.40 | 2.50 | 2.70 |
| pace controller (elapsed time) | 1.51 | 1.96 | 2.20 | 2.49 | 2.64 | 2.82 |

Book rows with an empty side (of 157,200) / blocks with the simulated clock past 16:00 (of 393) / starts without a block (rollout stopped):

| setting | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| as trained | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| constant tilt | 0 / 0 / 0 | 92 / 2 / 0 | 315 / 4 / 0 | 4,945 / 55 / 0 | 15,094 / 99 / 0 | 21,912 / 119 / 1 |
| governor (mean octave), as it was | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 1 / 0 | 0 / 1 / 0 | 0 / 1 / 0 |
| governor, horizon 128 (train-day choice) | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 1 / 0 |
| pace controller (elapsed time) | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

Depth 0, main set, the statistic `log_inter_arrival_time` alone (mean L1 over the 14 stocks; the floor's is the second real sample's), and stopped rollouts:

| setting | L1 of log_inter_arrival_time at depth 0 | in floors of that statistic | at 8,000 | stopped rollouts |
|---|---:|---:|---:|---:|
| as trained | 0.118 | 3.25 | 0.199 | 0 |
| constant tilt | 0.096 | 2.66 | 0.236 | 1 |
| governor (mean octave), as it was | 0.096 | 2.67 | 0.146 | 0 |
| governor, horizon 128 (train-day choice) | 0.098 | 2.71 | 0.147 | 0 |
| pace controller (elapsed time) | 0.093 | 2.57 | 0.146 | 0 |

## 413M, window 128 (`ladder_H_5d_2p`)

### main set (14 stocks, 859 starts)

Distance from real, in floors:

| setting | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| as trained | 1.67 | 2.49 | 2.76 | 3.01 |
| pace controller (elapsed time) | 1.56 | 2.10 | 2.33 | 2.60 |

Simulated / real market time of the block:

| setting | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| as trained | 0.53 | 0.12 | 0.07 | 0.05 |
| pace controller (elapsed time) | 1.14 | 0.97 | 0.91 | 0.95 |

The same clock ratio of single stocks: the fastest to the slowest stock of the set:

| setting | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| as trained | 0.36 to 0.80 | 0.01 to 0.39 | 0.01 to 0.29 | 0.01 to 0.32 |
| pace controller (elapsed time) | 0.73 to 1.88 | 0.48 to 1.42 | 0.29 to 1.58 | 0.45 to 1.65 |

Floors from the 20 statistics that do not read the clock:

| setting | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| as trained | 1.58 | 2.35 | 2.62 | 2.89 |
| pace controller (elapsed time) | 1.55 | 2.13 | 2.39 | 2.68 |

Book rows with an empty side (of 343,600) / blocks with the simulated clock past 16:00 (of 859) / starts without a block (rollout stopped):

| setting | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| as trained | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| pace controller (elapsed time) | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 618 / 5 / 0 |

### deep set (11 stocks, 393 starts)

Distance from real, in floors:

| setting | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| as trained | 1.57 | 2.10 | 2.38 | 2.64 | 2.81 | 3.06 |
| pace controller (elapsed time) | 1.51 | 1.80 | 2.05 | 2.23 | 2.43 | 2.64 |

Simulated / real market time of the block:

| setting | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| as trained | 0.49 | 0.14 | 0.06 | 0.05 | 0.04 | 0.03 |
| pace controller (elapsed time) | 1.21 | 0.97 | 0.80 | 0.92 | 0.91 | 0.75 |

The same clock ratio of single stocks: the fastest to the slowest stock of the set:

| setting | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| as trained | 0.35 to 0.79 | 0.01 to 0.44 | 0.01 to 0.32 | 0.02 to 0.40 | 0.01 to 0.16 | 0.00 to 0.09 |
| pace controller (elapsed time) | 0.88 to 1.74 | 0.60 to 1.41 | 0.32 to 1.34 | 0.52 to 1.98 | 0.54 to 1.77 | 0.19 to 1.15 |

Floors from the 20 statistics that do not read the clock:

| setting | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| as trained | 1.51 | 1.98 | 2.22 | 2.53 | 2.70 | 3.02 |
| pace controller (elapsed time) | 1.51 | 1.82 | 2.06 | 2.30 | 2.52 | 2.81 |

Book rows with an empty side (of 157,200) / blocks with the simulated clock past 16:00 (of 393) / starts without a block (rollout stopped):

| setting | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| as trained | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| pace controller (elapsed time) | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 1 / 0 | 0 / 1 / 0 | 0 / 2 / 0 |

Depth 0, main set, the statistic `log_inter_arrival_time` alone (mean L1 over the 14 stocks; the floor's is the second real sample's), and stopped rollouts:

| setting | L1 of log_inter_arrival_time at depth 0 | in floors of that statistic | at 8,000 | stopped rollouts |
|---|---:|---:|---:|---:|
| as trained | 0.122 | 3.38 | 0.208 | 0 |
| pace controller (elapsed time) | 0.097 | 2.67 | 0.133 | 0 |

## Train day 2019-10-30: the settings tried (INTC, AAPL, AMZN, SPY; no validation-day number was used to choose)

Block ratio = simulated / real time of blocks of 400 messages, geometric mean over the four stocks of the ratio of medians over starts.
`worst` = the largest |log ratio| over all blocks to 8,400 (0 = the real clock everywhere; 0.69 = a factor 2). Gap L1 = half the L1 between the
simulated and real histograms of the gaps by octave, first block. Sorted by `worst`.

| run and name | setting | 0 | 2,000 | 4,000 | 8,000 | worst | worst of one stock | gap L1 first block | stopped / past 16h / one-sided / at bound |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| ctx2048_L_5d_2p_b0_seed0 b066 | `K=250,gain=0.05,b0=0.066` | 1.00 | - | - | - | 0.00 | 0.32 | 0.054 | 0 / 0 / 0 / 41 |
| ladder_H_5d_2p_b0_seed0 b054 | `K=250,gain=0.05,b0=0.054` | 1.01 | - | - | - | 0.01 | 0.31 | 0.069 | 0 / 0 / 0 / 46 |
| ctx2048_M_5d_2p_b0_seed0 b042 | `K=250,gain=0.05,b0=0.042` | 0.99 | - | - | - | 0.01 | 0.12 | 0.056 | 0 / 0 / 0 / 25 |
| ctx2048_L_5d_2p_b0_seed0 b060 | `K=250,gain=0.05,b0=0.06` | 0.98 | - | - | - | 0.02 | 0.18 | 0.057 | 0 / 0 / 0 / 49 |
| std_L_c2048_dec8_b0_seed0 b054 | `K=250,gain=0.05,b0=0.054` | 1.02 | - | - | - | 0.02 | 0.46 | 0.073 | 0 / 0 / 0 / 38 |
| ctx2048_L_5d_2p_b0_seed0 b054 | `K=250,gain=0.05,b0=0.054` | 0.97 | - | - | - | 0.03 | 0.21 | 0.053 | 0 / 0 / 0 / 49 |
| ctx512_M_5d_2p_b0_seed0 b048 | `K=250,gain=0.05,b0=0.048` | 0.97 | - | - | - | 0.04 | 0.39 | 0.070 | 0 / 0 / 0 / 23 |
| ctx512_M_5d_2p_b0_seed0 b054 | `K=250,gain=0.05,b0=0.054` | 1.04 | - | - | - | 0.04 | 0.29 | 0.073 | 0 / 0 / 0 / 32 |
| ladder_H_5d_2p_b0_seed0 b060 | `K=250,gain=0.05,b0=0.06` | 1.05 | - | - | - | 0.05 | 0.28 | 0.062 | 0 / 0 / 0 / 40 |
| std_L_c2048_dec8_b0_seed0 b048 | `K=250,gain=0.05,b0=0.048` | 1.06 | - | - | - | 0.06 | 0.41 | 0.074 | 0 / 0 / 0 / 33 |
| ladder_H_5d_2p_b0_seed0 b042 | `K=250,gain=0.05,b0=0.042` | 0.94 | - | - | - | 0.06 | 0.20 | 0.064 | 0 / 0 / 0 / 32 |
| ctx2048_L_5d_2p_b0_seed0 b048 | `K=250,gain=0.05,b0=0.048` | 0.93 | - | - | - | 0.07 | 0.26 | 0.055 | 0 / 0 / 0 / 40 |
| ctx2048_M_5d_2p_b0_seed0 b036 | `K=250,gain=0.05,b0=0.036` | 0.93 | - | - | - | 0.07 | 0.16 | 0.061 | 0 / 0 / 0 / 15 |
| ctx512_M_5d_2p_b0_seed0 b042 | `K=250,gain=0.05,b0=0.042` | 0.92 | - | - | - | 0.08 | 0.30 | 0.073 | 0 / 0 / 0 / 21 |
| ctx2048_M_5d_2p_b0_seed0 b054 | `K=250,gain=0.05,b0=0.054` | 1.09 | - | - | - | 0.09 | 0.24 | 0.062 | 0 / 0 / 0 / 31 |
| ctx2048_M_5d_2p_b0_seed0 b048 | `K=250,gain=0.05,b0=0.048` | 1.10 | - | - | - | 0.10 | 0.24 | 0.063 | 0 / 0 / 0 / 17 |
| std_L_c2048_dec8_b0_seed0 b060 | `K=250,gain=0.05,b0=0.06` | 1.12 | - | - | - | 0.11 | 0.46 | 0.071 | 0 / 0 / 0 / 49 |
| ladder_H_5d_2p_b0_seed0 b066 | `K=250,gain=0.05,b0=0.066` | 1.14 | - | - | - | 0.13 | 0.45 | 0.070 | 0 / 0 / 0 / 41 |
| ladder_H_5d_2p_b0_seed0 b048 | `K=250,gain=0.05,b0=0.048` | 0.88 | - | - | - | 0.13 | 0.33 | 0.071 | 0 / 0 / 0 / 38 |
| ctx2048_M_5d_2p_b0_seed0 b030 | `K=250,gain=0.05,b0=0.03` | 0.87 | - | - | - | 0.14 | 0.21 | 0.067 | 0 / 0 / 0 / 25 |
| ctx2048_L_5d_2p_b0_seed0 b042 | `K=250,gain=0.05,b0=0.042` | 0.85 | - | - | - | 0.16 | 0.29 | 0.052 | 0 / 0 / 0 / 28 |
| std_L_c2048_dec8_b0_seed0 b042 | `K=250,gain=0.05,b0=0.042` | 0.85 | - | - | - | 0.16 | 0.41 | 0.076 | 0 / 0 / 0 / 33 |
| ctx512_M_5d_2p_b0_seed0 b060 | `K=250,gain=0.05,b0=0.06` | 1.19 | - | - | - | 0.18 | 0.31 | 0.068 | 0 / 0 / 0 / 32 |
| ctx2048_M_5d_2p_b0_seed0 b024 | `K=250,gain=0.05,b0=0.024` | 0.84 | - | - | - | 0.18 | 0.31 | 0.064 | 0 / 0 / 0 / 16 |
| ctx2048_L_5d_2p_b0_seed0 b036 | `K=250,gain=0.05,b0=0.036` | 0.83 | - | - | - | 0.19 | 0.39 | 0.062 | 0 / 0 / 0 / 27 |
| ladder_M_5d_2p_tune5_seed0 r250a42 | `K=250,gain=0.03,b0=0.042` | 0.84 | 1.09 | 1.02 | 1.00 | 0.20 | 0.60 | 0.077 | 0 / 1 / 0 / 19 |
| std_L_c2048_dec8_b0_seed0 b066 | `K=250,gain=0.05,b0=0.066` | 1.22 | - | - | - | 0.20 | 0.45 | 0.061 | 0 / 0 / 0 / 40 |
| ladder_H_5d_2p_b0_seed0 b036 | `K=250,gain=0.05,b0=0.036` | 0.81 | - | - | - | 0.21 | 0.44 | 0.081 | 0 / 0 / 0 / 41 |
| std_L_c2048_dec8_b0_seed0 b036 | `K=250,gain=0.05,b0=0.036` | 0.80 | - | - | - | 0.22 | 0.46 | 0.080 | 0 / 0 / 0 / 28 |
| ctx512_M_5d_2p_b0_seed0 b036 | `K=250,gain=0.05,b0=0.036` | 0.80 | - | - | - | 0.22 | 0.58 | 0.074 | 0 / 0 / 0 / 19 |
| ctx512_M_5d_2p_b0_seed0 b024 | `K=250,gain=0.05,b0=0.024` | 0.80 | - | - | - | 0.22 | 0.37 | 0.095 | 0 / 0 / 0 / 21 |
| ladder_M_5d_2p_tune6_seed0 p250b42 | `K=250,gain=0.05,kp=0.02,b0=0.042` | 0.99 | 1.02 | 1.19 | 0.97 | 0.24 | 0.41 | 0.071 | 0 / 0 / 0 / 39 |
| ladder_M_5d_2p_tune5_seed0 r250b48 | `K=250,gain=0.05,b0=0.048` | 1.06 | 1.23 | 1.16 | 0.93 | 0.25 | 0.55 | 0.075 | 0 / 0 / 0 / 26 |
| ladder_M_5d_2p_tune5_seed0 r250b56 | `K=250,gain=0.05,b0=0.056` | 1.11 | 0.95 | 1.12 | 0.96 | 0.25 | 0.55 | 0.075 | 0 / 0 / 0 / 27 |
| ladder_L_5d_2p_tune1_seed0 r250b29 | `K=250,gain=0.05,b0=0.029` | 0.88 | 0.85 | 1.30 | 0.95 | 0.26 | 0.43 | 0.060 | 0 / 0 / 0 / 25 |
| ladder_L_5d_2p_tune1_seed0 r250b33 | `K=250,gain=0.05,b0=0.033` | 0.97 | 1.07 | 1.18 | 1.02 | 0.26 | 0.61 | 0.056 | 0 / 0 / 0 / 15 |
| ladder_M_5d_2p_tune6_seed0 r250c42 | `K=250,gain=0.1,b0=0.042` | 0.99 | 1.00 | 1.16 | 0.95 | 0.26 | 0.61 | 0.075 | 0 / 1 / 0 / 71 |
| ladder_M_5d_2p_tune5_seed0 r250b42 | `K=250,gain=0.05,b0=0.042` | 0.91 | 1.10 | 0.87 | 0.99 | 0.26 | 0.65 | 0.074 | 0 / 0 / 0 / 21 |
| ladder_L_5d_2p_tune1_seed0 r250b37 | `K=250,gain=0.05,b0=0.037` | 1.02 | 0.93 | 1.08 | 0.92 | 0.27 | 0.53 | 0.060 | 0 / 0 / 0 / 21 |
| ctx2048_M_5d_2p_b0_seed0 b060 | `K=250,gain=0.05,b0=0.06` | 1.30 | - | - | - | 0.27 | 0.50 | 0.073 | 0 / 0 / 0 / 19 |
| std_L_c2048_dec8_b0_seed0 b030 | `K=250,gain=0.05,b0=0.03` | 0.76 | - | - | - | 0.27 | 0.49 | 0.084 | 0 / 0 / 0 / 34 |
| ladder_XXL_5d_2p_tune1_seed0 r250b36 | `K=250,gain=0.05,b0=0.036` | 0.94 | 0.97 | 0.90 | 0.88 | 0.28 | 0.86 | 0.064 | 0 / 0 / 0 / 27 |
| ctx512_M_5d_2p_b0_seed0 b066 | `K=250,gain=0.05,b0=0.066` | 1.33 | - | - | - | 0.29 | 0.47 | 0.064 | 0 / 0 / 0 / 22 |
| ladder_M_5d_2p_tune4_seed0 g128 | `gov=1,horizon=128` | 0.75 | 0.95 | 1.05 | 0.84 | 0.29 | 1.17 | 0.087 | 0 / 1 / 0 / 22 |
| ctx2048_L_5d_2p_b0_seed0 b030 | `K=250,gain=0.05,b0=0.03` | 0.74 | - | - | - | 0.30 | 0.64 | 0.066 | 0 / 0 / 0 / 28 |
| ladder_L_5d_2p_tune1_seed0 r250b44 | `K=250,gain=0.05,b0=0.044` | 1.09 | 1.15 | 1.28 | 0.91 | 0.30 | 0.64 | 0.050 | 0 / 0 / 0 / 30 |
| std_L_c2048_dec8_b0_seed0 b024 | `K=250,gain=0.05,b0=0.024` | 0.74 | - | - | - | 0.30 | 0.47 | 0.087 | 0 / 0 / 0 / 34 |
| ladder_H_5d_2p_b0_seed0 b030 | `K=250,gain=0.05,b0=0.03` | 0.74 | - | - | - | 0.30 | 0.68 | 0.094 | 0 / 0 / 0 / 39 |
| ctx512_M_5d_2p_b0_seed0 b030 | `K=250,gain=0.05,b0=0.03` | 0.74 | - | - | - | 0.31 | 0.71 | 0.084 | 0 / 0 / 0 / 17 |
| ladder_M_5d_2p_tune5_seed0 r500b42 | `K=500,gain=0.05,b0=0.042` | 0.85 | 0.88 | 0.99 | 1.08 | 0.32 | 0.73 | 0.078 | 0 / 1 / 0 / 16 |
| ladder_M_5d_2p_tune1_seed0 r500a | `K=500,gain=0.02,b0=0.056` | 1.31 | 0.97 | 0.85 | 0.83 | 0.33 | 0.94 | 0.091 | 0 / 1 / 0 / 1 |
| ladder_M_5d_2p_tune1_seed0 r250b | `K=250,gain=0.05,b0=0.056` | 1.31 | 0.98 | 0.92 | 1.02 | 0.34 | 0.76 | 0.078 | 0 / 0 / 0 / 14 |
| ctx2048_M_5d_2p_b0_seed0 b066 | `K=250,gain=0.05,b0=0.066` | 1.40 | - | - | - | 0.34 | 0.53 | 0.075 | 0 / 0 / 0 / 19 |
| ladder_M_5d_2p_tune1_seed0 r500b | `K=500,gain=0.05,b0=0.056` | 1.27 | 1.15 | 0.70 | 0.93 | 0.35 | 1.12 | 0.077 | 0 / 0 / 0 / 17 |
| ladder_XXL_5d_2p_tune1_seed0 r250b48 | `K=250,gain=0.05,b0=0.048` | 1.00 | 1.04 | 1.03 | 0.70 | 0.36 | 0.94 | 0.056 | 0 / 0 / 0 / 32 |
| ladder_XXL_5d_2p_tune1_seed0 r250b42 | `K=250,gain=0.05,b0=0.042` | 0.90 | 0.69 | 0.84 | 0.92 | 0.36 | 0.74 | 0.056 | 0 / 0 / 0 / 31 |
| ladder_M_5d_2p_tune1_seed0 r1000b | `K=1000,gain=0.05,b0=0.056` | 1.31 | 0.91 | 0.95 | 0.68 | 0.38 | 1.12 | 0.082 | 0 / 1 / 0 / 6 |
| ladder_H_5d_2p_b0_seed0 b024 | `K=250,gain=0.05,b0=0.024` | 0.68 | - | - | - | 0.38 | 0.57 | 0.083 | 0 / 0 / 0 / 23 |
| ladder_M_5d_2p_tune1_seed0 r1000a | `K=1000,gain=0.02,b0=0.056` | 1.34 | 1.01 | 1.02 | 0.81 | 0.38 | 0.95 | 0.089 | 0 / 0 / 0 / 1 |
| ladder_L_5d_2p_tune1_seed0 g128 | `gov=1,horizon=128` | 0.68 | 0.85 | 0.81 | 0.79 | 0.39 | 0.81 | 0.068 | 0 / 0 / 0 / 22 |
| ladder_M_5d_2p_tune3_seed0 p500r | `K=500,gain=0.05,kp=0.02,b0=0.056` | 1.26 | 1.28 | 1.11 | 0.75 | 0.40 | 0.59 | 0.080 | 0 / 1 / 0 / 8 |
| ladder_M_5d_2p_tune6_seed0 g128 | `gov=1,horizon=128` | 0.67 | 0.91 | 1.07 | 0.92 | 0.41 | 0.82 | 0.092 | 0 / 3 / 0 / 37 |
| ladder_M_5d_2p_tune1_seed0 r250c | `K=250,gain=0.1,b0=0.056` | 1.11 | 1.26 | 0.92 | 0.86 | 0.41 | 0.86 | 0.079 | 0 / 0 / 0 / 31 |
| ladder_XXL_5d_2p_tune1_seed0 tilt | `tilt=0.056` | 1.11 | 1.09 | 1.16 | 1.30 | 0.41 | 2.04 | 0.062 | 0 / 3 / 1 / 0 |
| ladder_M_5d_2p_tune6_seed0 r1000a42 | `K=1000,gain=0.02,b0=0.042` | 0.85 | 0.92 | 1.10 | 0.88 | 0.44 | 1.05 | 0.076 | 0 / 1 / 0 / 2 |
| ladder_M_5d_2p_tune5_seed0 r500a42 | `K=500,gain=0.02,b0=0.042` | 0.85 | 1.06 | 1.18 | 0.73 | 0.44 | 0.97 | 0.075 | 0 / 0 / 0 / 7 |
| ladder_L_5d_2p_tune1_seed0 tilt | `tilt=0.044` | 1.22 | 1.12 | 1.29 | 1.34 | 0.45 | 1.39 | 0.051 | 0 / 9 / 3 / 0 |
| ladder_M_5d_2p_tune3_seed0 w500r | `K=500,gain=0.05,b0=0.056,w=0.5` | 1.26 | 1.08 | 0.95 | 0.64 | 0.45 | 0.96 | 0.075 | 0 / 0 / 0 / 11 |
| ladder_XXL_5d_2p_tune1_seed0 r250b56 | `K=250,gain=0.05,b0=0.056` | 1.08 | 0.90 | 1.02 | 0.63 | 0.46 | 0.59 | 0.057 | 0 / 0 / 0 / 34 |
| ladder_M_5d_2p_tune4_seed0 e100c | `K=100,gain=0.1,b0=0.056,exp=1` | 0.96 | 0.75 | 0.71 | 0.73 | 0.47 | 1.10 | 0.079 | 0 / 0 / 0 / 35 |
| ladder_M_5d_2p_tune6_seed0 g64 | `gov=1` | 0.69 | 0.75 | 0.80 | 0.62 | 0.48 | 1.21 | 0.090 | 0 / 0 / 0 / 46 |
| ladder_M_5d_2p_tune2_seed0 e250d | `K=250,gain=0.2,b0=0.056,exp=1` | 0.87 | 0.64 | 0.76 | 0.80 | 0.49 | 1.13 | 0.089 | 0 / 0 / 0 / 33 |
| ladder_M_5d_2p_tune6_seed0 g256 | `gov=1,horizon=256` | 0.61 | 1.09 | 1.40 | 0.99 | 0.49 | 1.22 | 0.099 | 0 / 1 / 0 / 20 |
| ladder_L_5d_2p_tune1_seed0 g64 | `gov=1` | 0.64 | 0.72 | 0.72 | 0.61 | 0.50 | 0.96 | 0.071 | 0 / 0 / 0 / 38 |
| ladder_M_5d_2p_tune1_seed0 r500c | `K=500,gain=0.1,b0=0.056` | 1.32 | 0.96 | 1.00 | 1.09 | 0.50 | 0.95 | 0.078 | 0 / 0 / 0 / 23 |
| ladder_M_5d_2p_tune1_seed0 r250a | `K=250,gain=0.02,b0=0.056` | 1.23 | 1.49 | 1.20 | 1.06 | 0.52 | 0.83 | 0.078 | 0 / 0 / 0 / 6 |
| ladder_M_5d_2p_tune3_seed0 p500g | `K=500,gain=0.05,kp=0.05,b0=0.056,exp=1` | 1.09 | 0.78 | 0.64 | 0.65 | 0.53 | 1.23 | 0.074 | 0 / 1 / 0 / 5 |
| ladder_M_5d_2p_tune2_seed0 e250a | `K=250,gain=0.02,b0=0.056,exp=1` | 1.17 | 0.73 | 0.63 | 0.68 | 0.53 | 1.15 | 0.085 | 0 / 0 / 0 / 3 |
| ladder_M_5d_2p_tune4_seed0 e100d | `K=100,gain=0.2,b0=0.056,exp=1` | 0.87 | 0.71 | 0.63 | 0.59 | 0.54 | 0.99 | 0.090 | 0 / 0 / 0 / 48 |
| ladder_M_5d_2p_tune1_seed0 gov | `gov=1` | 0.72 | 0.85 | 0.76 | 0.63 | 0.54 | 1.47 | 0.083 | 0 / 0 / 0 / 22 |
| ctx2048_L_5d_2p_b0_seed0 b024 | `K=250,gain=0.05,b0=0.024` | 0.58 | - | - | - | 0.55 | 0.88 | 0.075 | 0 / 0 / 0 / 29 |
| ladder_XXL_5d_2p_tune1_seed0 g128 | `gov=1,horizon=128` | 0.74 | 0.72 | 0.86 | 0.61 | 0.57 | 1.01 | 0.062 | 0 / 0 / 0 / 18 |
| ladder_M_5d_2p_tune4_seed0 h500c | `K=500,gain=0.1,b0=0.03,exp=1` | 0.69 | 0.64 | 0.59 | 0.76 | 0.58 | 1.90 | 0.091 | 0 / 1 / 0 / 12 |
| ladder_M_5d_2p_tune3_seed0 p500e | `K=500,gain=0.05,kp=0.02,b0=0.056,exp=1` | 1.16 | 0.81 | 0.72 | 0.55 | 0.60 | 1.36 | 0.068 | 0 / 0 / 0 / 7 |
| ladder_M_5d_2p_tune2_seed0 e250c | `K=250,gain=0.1,b0=0.056,exp=1` | 1.00 | 0.77 | 0.70 | 0.54 | 0.61 | 1.24 | 0.090 | 0 / 0 / 0 / 17 |
| ladder_M_5d_2p_tune3_seed0 p500f | `K=500,gain=0.1,kp=0.02,b0=0.056,exp=1` | 1.21 | 0.60 | 0.67 | 0.60 | 0.61 | 1.53 | 0.078 | 0 / 1 / 0 / 13 |
| ladder_M_5d_2p_tune2_seed0 e250b | `K=250,gain=0.05,b0=0.056,exp=1` | 1.21 | 0.77 | 0.69 | 0.73 | 0.63 | 1.18 | 0.079 | 0 / 0 / 0 / 5 |
| ladder_M_5d_2p_tune2_seed0 e500d | `K=500,gain=0.2,b0=0.056,exp=1` | 1.15 | 0.89 | 0.72 | 0.58 | 0.63 | 1.57 | 0.074 | 0 / 0 / 0 / 28 |
| ladder_M_5d_2p_tune3_seed0 w500z | `K=500,gain=0.05,b0=0.056,exp=1,w=0` | 1.30 | 0.64 | 0.79 | 0.53 | 0.64 | 1.35 | 0.081 | 0 / 0 / 0 / 5 |
| ladder_M_5d_2p_tune2_seed0 e500c | `K=500,gain=0.1,b0=0.056,exp=1` | 1.22 | 0.58 | 0.71 | 0.70 | 0.67 | 1.59 | 0.082 | 0 / 0 / 0 / 11 |
| ladder_M_5d_2p_tune2_seed0 e500b | `K=500,gain=0.05,b0=0.056,exp=1` | 1.35 | 0.60 | 0.68 | 0.56 | 0.67 | 1.63 | 0.079 | 0 / 0 / 0 / 4 |
| ladder_M_5d_2p_tune4_seed0 h500b | `K=500,gain=0.05,b0=0.03,exp=1` | 0.69 | 0.78 | 0.64 | 0.54 | 0.67 | 1.63 | 0.091 | 0 / 0 / 0 / 4 |
| ladder_M_5d_2p_tune2_seed0 e1000b | `K=1000,gain=0.05,b0=0.056,exp=1` | 1.25 | 0.65 | 0.59 | 0.51 | 0.68 | 1.67 | 0.079 | 0 / 0 / 0 / 2 |
| ladder_M_5d_2p_tune3_seed0 w500e | `K=500,gain=0.05,b0=0.056,exp=1,w=0.5` | 1.25 | 0.56 | 0.64 | 0.51 | 0.68 | 1.26 | 0.077 | 0 / 1 / 0 / 3 |
| ladder_M_5d_2p_tune1_seed0 r1000c | `K=1000,gain=0.1,b0=0.056` | 1.22 | 0.92 | 1.02 | 0.66 | 0.69 | 1.70 | 0.083 | 0 / 0 / 0 / 16 |
| ladder_M_5d_2p_tune4_seed0 e250e | `K=250,gain=0.5,b0=0.056,exp=1` | 0.90 | 0.73 | 0.61 | 0.63 | 0.70 | 1.54 | 0.097 | 0 / 0 / 0 / 55 |
| ladder_M_5d_2p_tune2_seed0 e500a | `K=500,gain=0.02,b0=0.056,exp=1` | 1.26 | 0.57 | 0.65 | 0.75 | 0.72 | 1.61 | 0.084 | 0 / 0 / 0 / 2 |
| ladder_M_5d_2p_tune3_seed0 w500f | `K=500,gain=0.1,b0=0.056,exp=1,w=0.5` | 1.25 | 0.55 | 0.71 | 0.54 | 0.73 | 2.13 | 0.077 | 0 / 0 / 0 / 10 |
| ladder_XXL_5d_2p_tune1_seed0 g64 | `gov=1` | 0.65 | 0.54 | 0.53 | 0.49 | 0.75 | 1.63 | 0.068 | 0 / 0 / 0 / 26 |
| ladder_M_5d_2p_tune2_seed0 e1000a | `K=1000,gain=0.02,b0=0.056,exp=1` | 1.32 | 0.88 | 0.71 | 0.52 | 0.76 | 1.86 | 0.085 | 0 / 0 / 0 / 1 |
| ladder_M_5d_2p_tune3_seed0 z500s | `K=500,gain=0.1` | 0.44 | 0.94 | 0.82 | 0.88 | 0.83 | 1.09 | 0.138 | 0 / 0 / 0 / 15 |
| ladder_M_5d_2p_tune2_seed0 e1000c | `K=1000,gain=0.1,b0=0.056,exp=1` | 1.25 | 0.73 | 0.44 | 0.44 | 0.83 | 1.81 | 0.079 | 0 / 0 / 0 / 14 |
| ladder_M_5d_2p_tune4_seed0 tilt3 | `tilt=0.03` | 0.66 | 0.44 | 0.64 | 0.66 | 0.85 | 1.99 | 0.095 | 0 / 0 / 0 / 0 |
| ladder_M_5d_2p_tune4_seed0 g32 | `gov=1,horizon=32` | 0.59 | 0.54 | 0.49 | 0.42 | 0.87 | 1.64 | 0.081 | 0 / 0 / 0 / 29 |
| ladder_M_5d_2p_tune3_seed0 z500f | `K=500,gain=0.1,exp=1` | 0.42 | 0.60 | 0.70 | 0.51 | 0.88 | 1.48 | 0.139 | 0 / 0 / 0 / 10 |
| ladder_M_5d_2p_tune3_seed0 z500r | `K=500,gain=0.05` | 0.43 | 0.83 | 1.13 | 0.71 | 0.96 | 1.18 | 0.145 | 0 / 0 / 0 / 12 |
| ladder_M_5d_2p_tune4_seed0 e500e | `K=500,gain=0.5,b0=0.056,exp=1` | 1.03 | 0.37 | 0.57 | 0.65 | 0.99 | 2.21 | 0.081 | 0 / 0 / 0 / 53 |
| ladder_M_5d_2p_tune4_seed0 e2000b | `K=2000,gain=0.05,b0=0.056,exp=1` | 1.27 | 0.94 | 0.37 | 0.60 | 1.00 | 2.64 | 0.084 | 0 / 0 / 0 / 0 |
| ladder_M_5d_2p_tune4_seed0 e2000c | `K=2000,gain=0.1,b0=0.056,exp=1` | 1.32 | 0.64 | 0.37 | 0.34 | 1.07 | 2.07 | 0.085 | 0 / 1 / 0 / 10 |
| ladder_M_5d_2p_tune3_seed0 z500e | `K=500,gain=0.05,exp=1` | 0.38 | 0.94 | 0.63 | 0.57 | 1.13 | 1.46 | 0.149 | 0 / 0 / 0 / 8 |
| ladder_M_5d_2p_tune1_seed0 tilt | `tilt=0.056` | 1.23 | 1.62 | 2.67 | 3.46 | 1.38 | 4.53 | 0.085 | 0 / 12 / 5 / 0 |
| ladder_M_5d_2p_tune2_seed0 e1000d | `K=1000,gain=0.2,b0=0.056,exp=1` | 1.22 | 0.74 | 0.45 | 0.34 | 1.42 | 3.48 | 0.082 | 0 / 0 / 0 / 26 |
| ladder_M_5d_2p_tune4_seed0 e2000d | `K=2000,gain=0.2,b0=0.056,exp=1` | 1.23 | 0.37 | 0.46 | 0.35 | 1.62 | 3.49 | 0.081 | 0 / 0 / 0 / 14 |
| ladder_L_5d_2p_tune1_seed0 asis | `none` | 0.59 | 0.28 | 0.18 | 0.12 | 2.17 | 3.04 | 0.091 | 0 / 0 / 0 / 0 |
| ladder_M_5d_2p_tune1_seed0 asis | `none` | 0.39 | 0.14 | 0.12 | 0.11 | 2.26 | 2.70 | 0.146 | 0 / 0 / 0 / 0 |
| ladder_XXL_5d_2p_tune1_seed0 asis | `none` | 0.52 | 0.16 | 0.13 | 0.10 | 2.56 | 2.90 | 0.109 | 0 / 0 / 0 / 0 |

## The 400-message scorecard (17 stocks, its own windows and floor `real_next400`) with a controller

| label | scored by | stocks | floors | simulated / real time of the 400 rows |
|---|---|---:|---:|---:|
| `ctx2048_L_5d_2p_seed0` | the 400-message scorecard (data/sim12) | 17 | 2.110 | - |
| `ctx2048_L_5d_2p_seed1` | the 400-message scorecard (data/sim12) | 17 | 2.101 | - |
| `ctx2048_L_5d_2p_tiltfit_seed0` | the 400-message scorecard (data/sim12) | 17 | 1.987 | - |
| `ctx2048_L_5d_2p_tiltfit_seed1` | the 400-message scorecard (data/sim12) | 17 | 1.979 | - |
| `ctx2048_L_5d_2p_pace_seed0` | this task (sim/scores_gov) | 17 | 1.959 | 1.25 |
| `ctx2048_L_5d_2p_pace_seed1` | this task (sim/scores_gov) | 17 | 1.971 | 1.23 |
| `ctx2048_M_5d_2p_seed0` | the 400-message scorecard (data/sim12) | 17 | 2.220 | - |
| `ctx2048_M_5d_2p_seed1` | the 400-message scorecard (data/sim12) | 17 | 2.231 | - |
| `ctx2048_M_5d_2p_tiltfit_seed0` | the 400-message scorecard (data/sim12) | 17 | 2.036 | - |
| `ctx2048_M_5d_2p_tiltfit_seed1` | the 400-message scorecard (data/sim12) | 17 | 2.072 | - |
| `ctx2048_M_5d_2p_pace_seed0` | this task (sim/scores_gov) | 17 | 2.081 | 1.03 |
| `ctx2048_M_5d_2p_pace_seed1` | this task (sim/scores_gov) | 17 | 2.048 | 1.06 |
| `ctx512_M_5d_2p_seed0` | the 400-message scorecard (data/sim12) | 17 | 2.326 | - |
| `ctx512_M_5d_2p_seed1` | the 400-message scorecard (data/sim12) | 17 | 2.332 | - |
| `ctx512_M_5d_2p_tiltfit_seed0` | the 400-message scorecard (data/sim12) | 17 | 2.141 | - |
| `ctx512_M_5d_2p_tiltfit_seed1` | the 400-message scorecard (data/sim12) | 17 | 2.161 | - |
| `ctx512_M_5d_2p_pace_seed0` | this task (sim/scores_gov) | 17 | 2.153 | 1.13 |
| `ctx512_M_5d_2p_pace_seed1` | this task (sim/scores_gov) | 17 | 2.156 | 1.10 |
| `ladder_H_5d_2p_seed0` | the 400-message scorecard (data/sim12) | 17 | 2.276 | - |
| `ladder_H_5d_2p_seed1` | the 400-message scorecard (data/sim12) | 17 | 2.310 | - |
| `ladder_H_5d_2p_tiltfit_seed0` | the 400-message scorecard (data/sim12) | 17 | 2.078 | - |
| `ladder_H_5d_2p_tiltfit_seed1` | the 400-message scorecard (data/sim12) | 17 | 2.057 | - |
| `ladder_H_5d_2p_pace_seed0` | this task (sim/scores_gov) | 17 | 2.096 | 1.17 |
| `ladder_H_5d_2p_pace_seed1` | this task (sim/scores_gov) | 17 | 2.076 | 1.16 |
| `ladder_L_5d_2p_seed0` | the 400-message scorecard (data/sim12) | 17 | 2.250 | - |
| `ladder_L_5d_2p_seed0` | this task (sim/scores_gov) | 17 | 2.249 | 0.59 |
| `ladder_L_5d_2p_seed1` | the 400-message scorecard (data/sim12) | 17 | 2.234 | - |
| `ladder_L_5d_2p_seed1` | this task (sim/scores_gov) | 17 | 2.235 | 0.57 |
| `ladder_L_5d_2p_tiltfit_seed0` | the 400-message scorecard (data/sim12) | 17 | 2.130 | - |
| `ladder_L_5d_2p_tiltfit_seed1` | the 400-message scorecard (data/sim12) | 17 | 2.135 | - |
| `ladder_L_5d_2p_pace_seed0` | this task (sim/scores_gov) | 17 | 2.126 | 1.15 |
| `ladder_L_5d_2p_pace_seed1` | this task (sim/scores_gov) | 17 | 2.138 | 1.15 |
| `ladder_M_5d_2p_seed0` | the 400-message scorecard (data/sim12) | 17 | 2.477 | - |
| `ladder_M_5d_2p_seed1` | the 400-message scorecard (data/sim12) | 17 | 2.510 | - |
| `ladder_M_5d_2p_tiltfit_seed0` | the 400-message scorecard (data/sim12) | 17 | 2.359 | - |
| `ladder_M_5d_2p_tiltfit_seed1` | the 400-message scorecard (data/sim12) | 17 | 2.382 | - |
| `ladder_M_5d_2p_pace_seed0` | this task (sim/scores_gov) | 17 | 2.326 | 1.26 |
| `ladder_M_5d_2p_pace_seed1` | this task (sim/scores_gov) | 17 | 2.323 | 1.27 |
| `ladder_XXL_5d_2p_seed0` | the 400-message scorecard (data/sim12) | 17 | 2.234 | - |
| `ladder_XXL_5d_2p_seed1` | the 400-message scorecard (data/sim12) | 17 | 2.229 | - |
| `ladder_XXL_5d_2p_tiltfit_seed0` | the 400-message scorecard (data/sim12) | 17 | 2.059 | - |
| `ladder_XXL_5d_2p_tiltfit_seed1` | the 400-message scorecard (data/sim12) | 17 | 2.057 | - |
| `ladder_XXL_5d_2p_pace_seed0` | this task (sim/scores_gov) | 17 | 2.032 | 1.21 |
| `ladder_XXL_5d_2p_pace_seed1` | this task (sim/scores_gov) | 17 | 2.097 | 1.16 |
| `std_L_c2048_dec8_seed0` | the 400-message scorecard (data/sim12) | 17 | 2.007 | - |
| `std_L_c2048_dec8_seed0` | this task (sim/scores_gov) | 17 | 2.007 | 0.43 |
| `std_L_c2048_dec8_seed1` | the 400-message scorecard (data/sim12) | 17 | 1.979 | - |
| `std_L_c2048_dec8_seed1` | this task (sim/scores_gov) | 17 | 1.977 | 0.46 |
| `std_L_c2048_dec8_tiltfit_seed0` | the 400-message scorecard (data/sim12) | 17 | 1.885 | - |
| `std_L_c2048_dec8_tiltfit_seed1` | the 400-message scorecard (data/sim12) | 17 | 1.863 | - |
| `std_L_c2048_dec8_pace_seed0` | this task (sim/scores_gov) | 17 | 1.867 | 1.10 |
| `std_L_c2048_dec8_pace_seed1` | this task (sim/scores_gov) | 17 | 1.879 | 1.09 |
