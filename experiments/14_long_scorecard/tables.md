# Long-rollout scorecard: tables (from results.json of 2026-12-01 23:25:07)

## Set `main`: 14 stocks, 859 starts, depths 0, 2,000, 4,000, 8,000

Stocks (starts): INTC 71, CSCO 50, MSFT 100, AAPL 100, AMZN 42, SPY 100, QQQ 100, NIO 74, TLT 52, C 58, ROKU 41, ADBE 27, COG 20, VIAC 24

Distance from real **in floors** (1.0 = a second real sample), by messages already generated:

| label | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| `ctx2048_L_5d_2p_pace_seed0` | 1.45 | 2.19 | 2.59 | 3.16 |
| `ctx2048_L_5d_2p_seed0` | 1.55 | 2.57 | 2.99 | 3.71 |
| `ctx2048_M_5d_2p_pace_seed0` | 1.52 | 2.25 | 2.52 | 2.91 |
| `ctx2048_M_5d_2p_seed0` | 1.64 | 2.38 | 2.67 | 3.13 |
| `ctx2048_M_5d_2p_tiltfit_seed0` | 1.48 | 2.37 | 2.83 | 3.63 |
| `ctx512_M_5d_2p_pace_seed0` | 1.56 | 2.43 | 2.65 | 2.91 |
| `ctx512_M_5d_2p_seed0` | 1.73 | 2.62 | 2.84 | 3.05 |
| `ctx512_M_5d_2p_tiltfit_seed0` | 1.56 | 2.52 | 2.78 | 3.33 |
| `ladder_H_5d_2p_pace_seed0` | 1.56 | 2.10 | 2.33 | 2.60 |
| `ladder_H_5d_2p_seed0` | 1.67 | 2.49 | 2.76 | 3.01 |
| `ladder_L_5d_2p_gov128_seed0` | 1.58 | 2.15 | 2.37 | 2.64 |
| `ladder_L_5d_2p_gov_seed0` | 1.61 | 2.18 | 2.35 | 2.65 |
| `ladder_L_5d_2p_pace_seed0` | 1.58 | 2.20 | 2.45 | 2.76 |
| `ladder_L_5d_2p_seed0` | 1.62 | 2.37 | 2.63 | 3.03 |
| `ladder_L_5d_2p_tiltfit_seed0` | 1.52 | 2.24 | 2.49 | 3.09 |
| `ladder_M_5d_2p_gov128_seed0` | 1.73 | 2.36 | 2.55 | 2.84 |
| `ladder_M_5d_2p_gov_seed0` | 1.72 | 2.38 | 2.57 | 2.90 |
| `ladder_M_5d_2p_pace_seed0` | 1.69 | 2.35 | 2.54 | 2.83 |
| `ladder_M_5d_2p_seed0` | 1.77 | 2.47 | 2.72 | 3.18 |
| `ladder_M_5d_2p_seed1` | 1.78 | 2.48 | 2.73 | 3.12 |
| `ladder_M_5d_2p_tiltfit_seed0` | 1.64 | 2.54 | 2.94 | 3.46 |
| `ladder_XL_5d_2p_s1_seed0` | 1.69 | 2.55 | 2.93 | 3.38 |
| `ladder_XL_5d_2p_seed0` | 1.70 | 2.61 | 3.05 | 3.48 |
| `ladder_XXL_5d_2p_gov128_seed0` | 1.60 | 2.30 | 2.46 | 2.69 |
| `ladder_XXL_5d_2p_gov_seed0` | 1.58 | 2.24 | 2.46 | 2.66 |
| `ladder_XXL_5d_2p_pace_seed0` | 1.56 | 2.27 | 2.50 | 2.72 |
| `ladder_XXL_5d_2p_seed0` | 1.69 | 2.46 | 2.66 | 2.83 |
| `ladder_XXL_5d_2p_tiltfit_seed0` | 1.55 | 2.31 | 2.62 | 3.29 |
| `real_as_generated` | 0.00 | 0.00 | 0.00 | 0.00 |
| `real_shift400` | 1.01 | 1.01 | 1.00 | 1.01 |
| `std_L_c2048_dec8_pace_seed0` | 1.41 | 2.21 | 2.57 | 2.88 |
| `std_L_c2048_dec8_seed0` | 1.52 | 2.61 | 3.18 | 3.49 |

The same from the 20 statistics that do not read the clock (without log_inter_arrival_time, log_time_to_cancel, vol_per_min):

| label | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| `ctx2048_L_5d_2p_pace_seed0` | 1.45 | 2.24 | 2.65 | 3.31 |
| `ctx2048_L_5d_2p_seed0` | 1.44 | 2.33 | 2.78 | 3.60 |
| `ctx2048_M_5d_2p_pace_seed0` | 1.51 | 2.28 | 2.55 | 3.02 |
| `ctx2048_M_5d_2p_seed0` | 1.53 | 2.21 | 2.52 | 3.10 |
| `ctx2048_M_5d_2p_tiltfit_seed0` | 1.48 | 2.41 | 2.85 | 3.65 |
| `ctx512_M_5d_2p_pace_seed0` | 1.53 | 2.44 | 2.69 | 2.98 |
| `ctx512_M_5d_2p_seed0` | 1.60 | 2.40 | 2.60 | 2.86 |
| `ctx512_M_5d_2p_tiltfit_seed0` | 1.55 | 2.54 | 2.81 | 3.39 |
| `ladder_H_5d_2p_pace_seed0` | 1.55 | 2.13 | 2.39 | 2.68 |
| `ladder_H_5d_2p_seed0` | 1.58 | 2.35 | 2.62 | 2.89 |
| `ladder_L_5d_2p_gov128_seed0` | 1.56 | 2.18 | 2.41 | 2.72 |
| `ladder_L_5d_2p_gov_seed0` | 1.59 | 2.21 | 2.38 | 2.74 |
| `ladder_L_5d_2p_pace_seed0` | 1.58 | 2.26 | 2.51 | 2.90 |
| `ladder_L_5d_2p_seed0` | 1.55 | 2.30 | 2.59 | 3.05 |
| `ladder_L_5d_2p_tiltfit_seed0` | 1.53 | 2.29 | 2.54 | 3.24 |
| `ladder_M_5d_2p_gov128_seed0` | 1.70 | 2.44 | 2.62 | 2.96 |
| `ladder_M_5d_2p_gov_seed0` | 1.68 | 2.44 | 2.63 | 3.01 |
| `ladder_M_5d_2p_pace_seed0` | 1.69 | 2.42 | 2.60 | 2.94 |
| `ladder_M_5d_2p_seed0` | 1.66 | 2.38 | 2.65 | 3.20 |
| `ladder_M_5d_2p_seed1` | 1.66 | 2.39 | 2.69 | 3.14 |
| `ladder_M_5d_2p_tiltfit_seed0` | 1.65 | 2.61 | 3.01 | 3.59 |
| `ladder_XL_5d_2p_s1_seed0` | 1.59 | 2.40 | 2.83 | 3.38 |
| `ladder_XL_5d_2p_seed0` | 1.58 | 2.43 | 2.88 | 3.35 |
| `ladder_XXL_5d_2p_gov128_seed0` | 1.57 | 2.35 | 2.50 | 2.78 |
| `ladder_XXL_5d_2p_gov_seed0` | 1.56 | 2.28 | 2.50 | 2.74 |
| `ladder_XXL_5d_2p_pace_seed0` | 1.55 | 2.33 | 2.55 | 2.82 |
| `ladder_XXL_5d_2p_seed0` | 1.62 | 2.37 | 2.56 | 2.73 |
| `ladder_XXL_5d_2p_tiltfit_seed0` | 1.55 | 2.37 | 2.68 | 3.39 |
| `real_as_generated` | 0.00 | 0.00 | 0.00 | 0.00 |
| `real_shift400` | 1.00 | 1.01 | 1.01 | 1.00 |
| `std_L_c2048_dec8_pace_seed0` | 1.38 | 2.24 | 2.62 | 2.99 |
| `std_L_c2048_dec8_seed0` | 1.41 | 2.35 | 3.01 | 3.43 |

Book rows with an empty side (of 859 x 400 per depth) / blocks whose simulated clock is past 16:00 (of 859); labels with none are left out:

| label | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| `ctx2048_L_5d_2p_pace_seed0` | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 1 |
| `ctx2048_M_5d_2p_pace_seed0` | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 2 |
| `ctx2048_M_5d_2p_tiltfit_seed0` | 0 / 0 | 0 / 0 | 0 / 3 | 0 / 63 |
| `ctx512_M_5d_2p_pace_seed0` | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 2 |
| `ctx512_M_5d_2p_tiltfit_seed0` | 0 / 0 | 0 / 3 | 163 / 12 | 3455 / 95 |
| `ladder_H_5d_2p_pace_seed0` | 0 / 0 | 0 / 0 | 0 / 0 | 618 / 5 |
| `ladder_L_5d_2p_gov128_seed0` | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 1 |
| `ladder_L_5d_2p_pace_seed0` | 0 / 0 | 0 / 0 | 0 / 0 | 31 / 2 |
| `ladder_L_5d_2p_seed0` | 0 / 0 | 0 / 1 | 0 / 1 | 0 / 1 |
| `ladder_L_5d_2p_tiltfit_seed0` | 0 / 0 | 0 / 3 | 689 / 35 | 15989 / 112 |
| `ladder_M_5d_2p_gov128_seed0` | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 1 |
| `ladder_M_5d_2p_gov_seed0` | 0 / 0 | 0 / 1 | 0 / 1 | 1 / 4 |
| `ladder_M_5d_2p_pace_seed0` | 0 / 0 | 0 / 0 | 0 / 0 | 400 / 1 |
| `ladder_M_5d_2p_seed0` | 0 / 0 | 0 / 1 | 0 / 1 | 0 / 1 |
| `ladder_M_5d_2p_seed1` | 0 / 0 | 0 / 0 | 0 / 1 | 0 / 2 |
| `ladder_M_5d_2p_tiltfit_seed0` | 0 / 0 | 0 / 4 | 1830 / 31 | 23505 / 156 |
| `ladder_XL_5d_2p_s1_seed0` | 0 / 0 | 0 / 0 | 0 / 1 | 0 / 2 |
| `ladder_XXL_5d_2p_gov128_seed0` | 0 / 0 | 0 / 0 | 0 / 0 | 394 / 1 |
| `ladder_XXL_5d_2p_gov_seed0` | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 1 |
| `ladder_XXL_5d_2p_pace_seed0` | 0 / 0 | 0 / 0 | 0 / 0 | 8 / 1 |
| `ladder_XXL_5d_2p_tiltfit_seed0` | 0 / 0 | 92 / 3 | 1700 / 25 | 14321 / 142 |
| `std_L_c2048_dec8_pace_seed0` | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 2 |

The floor itself (mean L1 of the second real sample, mean over the set's stocks) and a model's raw mean L1 for scale:

| | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| floor (real_floor) | 0.0995 | 0.0942 | 0.0939 | 0.0962 |
| `ctx2048_L_5d_2p_pace_seed0` mean L1 | 0.1405 | 0.2004 | 0.2332 | 0.2836 |
| `ctx2048_L_5d_2p_seed0` mean L1 | 0.1495 | 0.2320 | 0.2672 | 0.3332 |
| `ctx2048_M_5d_2p_pace_seed0` mean L1 | 0.1470 | 0.2048 | 0.2280 | 0.2610 |
| `ctx2048_M_5d_2p_seed0` mean L1 | 0.1566 | 0.2157 | 0.2401 | 0.2820 |
| `ctx2048_M_5d_2p_tiltfit_seed0` mean L1 | 0.1435 | 0.2171 | 0.2574 | 0.3267 |
| `ctx512_M_5d_2p_pace_seed0` mean L1 | 0.1507 | 0.2200 | 0.2375 | 0.2620 |
| `ctx512_M_5d_2p_seed0` mean L1 | 0.1664 | 0.2374 | 0.2557 | 0.2811 |
| `ctx512_M_5d_2p_tiltfit_seed0` mean L1 | 0.1507 | 0.2291 | 0.2515 | 0.3049 |
| `ladder_H_5d_2p_pace_seed0` mean L1 | 0.1497 | 0.1931 | 0.2128 | 0.2398 |
| `ladder_H_5d_2p_seed0` mean L1 | 0.1593 | 0.2276 | 0.2498 | 0.2768 |
| `ladder_L_5d_2p_gov128_seed0` mean L1 | 0.1525 | 0.1987 | 0.2182 | 0.2441 |
| `ladder_L_5d_2p_gov_seed0` mean L1 | 0.1552 | 0.2007 | 0.2169 | 0.2465 |
| `ladder_L_5d_2p_pace_seed0` mean L1 | 0.1525 | 0.2023 | 0.2232 | 0.2524 |
| `ladder_L_5d_2p_seed0` mean L1 | 0.1551 | 0.2180 | 0.2413 | 0.2789 |
| `ladder_L_5d_2p_tiltfit_seed0` mean L1 | 0.1460 | 0.2043 | 0.2274 | 0.2841 |
| `ladder_M_5d_2p_gov128_seed0` mean L1 | 0.1650 | 0.2124 | 0.2279 | 0.2591 |
| `ladder_M_5d_2p_gov_seed0` mean L1 | 0.1652 | 0.2147 | 0.2322 | 0.2638 |
| `ladder_M_5d_2p_pace_seed0` mean L1 | 0.1616 | 0.2131 | 0.2287 | 0.2607 |
| `ladder_M_5d_2p_seed0` mean L1 | 0.1674 | 0.2227 | 0.2427 | 0.2824 |
| `ladder_M_5d_2p_seed1` mean L1 | 0.1686 | 0.2231 | 0.2442 | 0.2791 |
| `ladder_M_5d_2p_tiltfit_seed0` mean L1 | 0.1585 | 0.2270 | 0.2611 | 0.3154 |
| `ladder_XL_5d_2p_s1_seed0` mean L1 | 0.1622 | 0.2329 | 0.2664 | 0.3082 |
| `ladder_XL_5d_2p_seed0` mean L1 | 0.1621 | 0.2383 | 0.2784 | 0.3211 |
| `ladder_XXL_5d_2p_gov128_seed0` mean L1 | 0.1520 | 0.2099 | 0.2230 | 0.2465 |
| `ladder_XXL_5d_2p_gov_seed0` mean L1 | 0.1515 | 0.2042 | 0.2245 | 0.2442 |
| `ladder_XXL_5d_2p_pace_seed0` mean L1 | 0.1496 | 0.2067 | 0.2268 | 0.2491 |
| `ladder_XXL_5d_2p_seed0` mean L1 | 0.1620 | 0.2242 | 0.2422 | 0.2604 |
| `ladder_XXL_5d_2p_tiltfit_seed0` mean L1 | 0.1476 | 0.2114 | 0.2405 | 0.3067 |
| `real_as_generated` mean L1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `real_shift400` mean L1 | 0.0999 | 0.0950 | 0.0943 | 0.0968 |
| `std_L_c2048_dec8_pace_seed0` mean L1 | 0.1363 | 0.1996 | 0.2298 | 0.2576 |
| `std_L_c2048_dec8_seed0` mean L1 | 0.1460 | 0.2295 | 0.2736 | 0.3046 |

Simulated / real market time of the block's 400 messages (geometric mean over stocks of the ratio of medians over starts; 1 = the real clock):

| label | 0 | 2,000 | 4,000 | 8,000 |
|---|---:|---:|---:|---:|
| `ctx2048_L_5d_2p_pace_seed0` | 1.23 | 1.20 | 1.15 | 1.21 |
| `ctx2048_L_5d_2p_seed0` | 0.41 | 0.06 | 0.03 | 0.02 |
| `ctx2048_M_5d_2p_pace_seed0` | 1.07 | 1.19 | 1.16 | 1.21 |
| `ctx2048_M_5d_2p_seed0` | 0.45 | 0.17 | 0.13 | 0.15 |
| `ctx2048_M_5d_2p_tiltfit_seed0` | 1.13 | 2.91 | 5.54 | 10.55 |
| `ctx512_M_5d_2p_pace_seed0` | 1.08 | 1.25 | 1.13 | 1.11 |
| `ctx512_M_5d_2p_seed0` | 0.39 | 0.09 | 0.07 | 0.06 |
| `ctx512_M_5d_2p_tiltfit_seed0` | 1.15 | 2.12 | 2.78 | 2.83 |
| `ladder_H_5d_2p_pace_seed0` | 1.14 | 0.97 | 0.91 | 0.95 |
| `ladder_H_5d_2p_seed0` | 0.53 | 0.12 | 0.07 | 0.05 |
| `ladder_L_5d_2p_gov128_seed0` | 0.71 | 0.83 | 0.85 | 0.79 |
| `ladder_L_5d_2p_gov_seed0` | 0.66 | 0.67 | 0.55 | 0.52 |
| `ladder_L_5d_2p_pace_seed0` | 1.17 | 1.12 | 1.13 | 1.16 |
| `ladder_L_5d_2p_seed0` | 0.57 | 0.25 | 0.20 | 0.15 |
| `ladder_L_5d_2p_tiltfit_seed0` | 1.38 | 1.79 | 2.11 | 2.14 |
| `ladder_M_5d_2p_gov128_seed0` | 0.68 | 0.94 | 0.87 | 0.96 |
| `ladder_M_5d_2p_gov_seed0` | 0.64 | 0.69 | 0.74 | 0.62 |
| `ladder_M_5d_2p_pace_seed0` | 1.14 | 1.13 | 1.07 | 1.19 |
| `ladder_M_5d_2p_seed0` | 0.46 | 0.25 | 0.22 | 0.21 |
| `ladder_M_5d_2p_seed1` | 0.45 | 0.24 | 0.24 | 0.24 |
| `ladder_M_5d_2p_tiltfit_seed0` | 1.39 | 3.30 | 5.03 | 4.73 |
| `ladder_XL_5d_2p_s1_seed0` | 0.49 | 0.12 | 0.08 | 0.09 |
| `ladder_XL_5d_2p_seed0` | 0.41 | 0.07 | 0.05 | 0.03 |
| `ladder_XXL_5d_2p_gov128_seed0` | 0.77 | 0.89 | 0.85 | 0.82 |
| `ladder_XXL_5d_2p_gov_seed0` | 0.69 | 0.67 | 0.66 | 0.66 |
| `ladder_XXL_5d_2p_pace_seed0` | 1.19 | 1.13 | 1.05 | 1.02 |
| `ladder_XXL_5d_2p_seed0` | 0.54 | 0.19 | 0.15 | 0.12 |
| `ladder_XXL_5d_2p_tiltfit_seed0` | 1.39 | 1.83 | 2.91 | 4.17 |
| `real_as_generated` | 1.00 | 1.00 | 1.00 | 1.00 |
| `real_shift400` | 1.01 | 1.00 | 1.00 | 0.98 |
| `std_L_c2048_dec8_pace_seed0` | 1.12 | 1.07 | 1.19 | 1.21 |
| `std_L_c2048_dec8_seed0` | 0.45 | 0.05 | 0.04 | 0.05 |

## Set `deep`: 11 stocks, 393 starts, depths 0, 2,000, 4,000, 8,000, 12,000, 16,000

Stocks (starts): INTC 35, CSCO 25, MSFT 50, AAPL 50, AMZN 21, SPY 50, QQQ 50, NIO 37, TLT 26, C 29, ROKU 20

Distance from real **in floors** (1.0 = a second real sample), by messages already generated:

| label | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| `ctx2048_L_5d_2p_pace_seed0` | 1.37 | 1.87 | 2.29 | 2.80 | 3.19 | 3.61 |
| `ctx2048_L_5d_2p_seed0` | 1.48 | 2.17 | 2.58 | 3.12 | 3.60 | 4.15 |
| `ctx2048_M_5d_2p_pace_seed0` | 1.47 | 1.98 | 2.23 | 2.55 | 2.84 | 3.18 |
| `ctx2048_M_5d_2p_seed0` | 1.55 | 2.01 | 2.31 | 2.66 | 3.04 | 3.38 |
| `ctx2048_M_5d_2p_tiltfit_seed0` | 1.42 | 2.05 | 2.54 | 3.20 | 3.60 | 3.92 |
| `ctx512_M_5d_2p_pace_seed0` | 1.48 | 2.10 | 2.34 | 2.59 | 2.78 | 3.02 |
| `ctx512_M_5d_2p_seed0` | 1.61 | 2.27 | 2.46 | 2.66 | 2.84 | 3.11 |
| `ctx512_M_5d_2p_tiltfit_seed0` | 1.49 | 2.17 | 2.43 | 2.84 | 3.27 | 3.75 |
| `ladder_H_5d_2p_pace_seed0` | 1.51 | 1.80 | 2.05 | 2.23 | 2.43 | 2.64 |
| `ladder_H_5d_2p_seed0` | 1.57 | 2.10 | 2.38 | 2.64 | 2.81 | 3.06 |
| `ladder_L_5d_2p_gov128_seed0` | 1.48 | 1.83 | 2.00 | 2.25 | 2.47 | 2.79 |
| `ladder_L_5d_2p_gov_seed0` | 1.54 | 1.85 | 2.00 | 2.22 | 2.43 | 2.74 |
| `ladder_L_5d_2p_pace_seed0` | 1.50 | 1.88 | 2.15 | 2.39 | 2.61 | 2.94 |
| `ladder_L_5d_2p_seed0` | 1.58 | 2.01 | 2.26 | 2.67 | 2.94 | 3.14 |
| `ladder_L_5d_2p_tiltfit_seed0` | 1.49 | 1.91 | 2.20 | 2.62 | 3.01 | 3.41 |
| `ladder_M_5d_2p_gov128_seed0` | 1.62 | 2.06 | 2.28 | 2.46 | 2.74 | 2.92 |
| `ladder_M_5d_2p_gov_seed0` | 1.63 | 2.05 | 2.24 | 2.56 | 2.76 | 2.98 |
| `ladder_M_5d_2p_pace_seed0` | 1.62 | 2.07 | 2.25 | 2.50 | 2.65 | 2.87 |
| `ladder_M_5d_2p_seed0` | 1.70 | 2.13 | 2.39 | 2.76 | 3.17 | 3.47 |
| `ladder_M_5d_2p_seed1` | 1.69 | 2.10 | 2.36 | 2.77 | 3.05 | 3.33 |
| `ladder_M_5d_2p_tiltfit_seed0` | 1.55 | 2.19 | 2.60 | 2.98 | 3.22 | 3.56 |
| `ladder_XL_5d_2p_s1_seed0` | 1.62 | 2.14 | 2.52 | 2.87 | 3.15 | 3.49 |
| `ladder_XL_5d_2p_seed0` | 1.63 | 2.24 | 2.57 | 2.94 | 3.24 | 3.47 |
| `ladder_XXL_5d_2p_gov128_seed0` | 1.58 | 1.96 | 2.16 | 2.33 | 2.42 | 2.58 |
| `ladder_XXL_5d_2p_gov_seed0` | 1.52 | 1.92 | 2.16 | 2.32 | 2.40 | 2.67 |
| `ladder_XXL_5d_2p_pace_seed0` | 1.52 | 1.94 | 2.18 | 2.41 | 2.54 | 2.66 |
| `ladder_XXL_5d_2p_seed0` | 1.60 | 2.09 | 2.28 | 2.42 | 2.50 | 2.68 |
| `ladder_XXL_5d_2p_tiltfit_seed0` | 1.49 | 1.97 | 2.25 | 2.78 | 3.26 | 3.65 |
| `real_as_generated` | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| `real_shift400` | 1.01 | 1.01 | 1.01 | 1.02 | 1.00 | 1.02 |
| `std_L_c2048_dec8_pace_seed0` | 1.38 | 1.93 | 2.26 | 2.64 | 2.85 | 3.12 |
| `std_L_c2048_dec8_seed0` | 1.45 | 2.29 | 2.77 | 3.04 | 3.19 | 3.32 |

The same from the 20 statistics that do not read the clock (without log_inter_arrival_time, log_time_to_cancel, vol_per_min):

| label | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| `ctx2048_L_5d_2p_pace_seed0` | 1.37 | 1.91 | 2.31 | 2.94 | 3.39 | 3.95 |
| `ctx2048_L_5d_2p_seed0` | 1.39 | 1.97 | 2.37 | 3.02 | 3.65 | 4.41 |
| `ctx2048_M_5d_2p_pace_seed0` | 1.47 | 2.01 | 2.23 | 2.64 | 2.99 | 3.43 |
| `ctx2048_M_5d_2p_seed0` | 1.47 | 1.89 | 2.18 | 2.63 | 3.09 | 3.57 |
| `ctx2048_M_5d_2p_tiltfit_seed0` | 1.42 | 2.09 | 2.52 | 3.20 | 3.68 | 4.09 |
| `ctx512_M_5d_2p_pace_seed0` | 1.48 | 2.10 | 2.33 | 2.63 | 2.89 | 3.21 |
| `ctx512_M_5d_2p_seed0` | 1.52 | 2.07 | 2.24 | 2.50 | 2.67 | 3.05 |
| `ctx512_M_5d_2p_tiltfit_seed0` | 1.50 | 2.18 | 2.42 | 2.88 | 3.36 | 3.96 |
| `ladder_H_5d_2p_pace_seed0` | 1.51 | 1.82 | 2.06 | 2.30 | 2.52 | 2.81 |
| `ladder_H_5d_2p_seed0` | 1.51 | 1.98 | 2.22 | 2.53 | 2.70 | 3.02 |
| `ladder_L_5d_2p_gov128_seed0` | 1.46 | 1.85 | 2.00 | 2.31 | 2.56 | 2.99 |
| `ladder_L_5d_2p_gov_seed0` | 1.53 | 1.86 | 2.00 | 2.28 | 2.50 | 2.89 |
| `ladder_L_5d_2p_pace_seed0` | 1.51 | 1.92 | 2.18 | 2.51 | 2.73 | 3.17 |
| `ladder_L_5d_2p_seed0` | 1.53 | 1.96 | 2.20 | 2.65 | 3.00 | 3.28 |
| `ladder_L_5d_2p_tiltfit_seed0` | 1.50 | 1.94 | 2.21 | 2.74 | 3.15 | 3.63 |
| `ladder_M_5d_2p_gov128_seed0` | 1.60 | 2.12 | 2.32 | 2.54 | 2.85 | 3.11 |
| `ladder_M_5d_2p_gov_seed0` | 1.60 | 2.08 | 2.26 | 2.66 | 2.87 | 3.15 |
| `ladder_M_5d_2p_pace_seed0` | 1.63 | 2.11 | 2.28 | 2.59 | 2.76 | 3.08 |
| `ladder_M_5d_2p_seed0` | 1.62 | 2.06 | 2.30 | 2.76 | 3.22 | 3.64 |
| `ladder_M_5d_2p_seed1` | 1.59 | 2.01 | 2.29 | 2.77 | 3.10 | 3.49 |
| `ladder_M_5d_2p_tiltfit_seed0` | 1.55 | 2.24 | 2.64 | 3.07 | 3.34 | 3.78 |
| `ladder_XL_5d_2p_s1_seed0` | 1.54 | 2.00 | 2.40 | 2.83 | 3.18 | 3.64 |
| `ladder_XL_5d_2p_seed0` | 1.52 | 2.05 | 2.39 | 2.81 | 3.14 | 3.47 |
| `ladder_XXL_5d_2p_gov128_seed0` | 1.54 | 1.98 | 2.18 | 2.40 | 2.50 | 2.70 |
| `ladder_XXL_5d_2p_gov_seed0` | 1.51 | 1.93 | 2.15 | 2.37 | 2.48 | 2.82 |
| `ladder_XXL_5d_2p_pace_seed0` | 1.51 | 1.96 | 2.20 | 2.49 | 2.64 | 2.82 |
| `ladder_XXL_5d_2p_seed0` | 1.56 | 1.99 | 2.15 | 2.32 | 2.43 | 2.66 |
| `ladder_XXL_5d_2p_tiltfit_seed0` | 1.50 | 1.99 | 2.28 | 2.84 | 3.39 | 3.86 |
| `real_as_generated` | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| `real_shift400` | 1.02 | 1.02 | 1.01 | 1.03 | 1.00 | 1.02 |
| `std_L_c2048_dec8_pace_seed0` | 1.38 | 1.92 | 2.27 | 2.75 | 2.99 | 3.37 |
| `std_L_c2048_dec8_seed0` | 1.37 | 2.07 | 2.60 | 2.98 | 3.23 | 3.42 |

Starts without a block at that depth (their rollout was stopped by the sampler; the label is scored on the others):

| label | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| `ladder_M_5d_2p_tiltfit_seed0` | 0 | 0 | 0 | 0 | 0 | 1 |
| `ladder_XXL_5d_2p_tiltfit_seed0` | 0 | 0 | 0 | 0 | 0 | 1 |

Book rows with an empty side (of 393 x 400 per depth) / blocks whose simulated clock is past 16:00 (of 393); labels with none are left out:

| label | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| `ctx2048_M_5d_2p_tiltfit_seed0` | 0 / 0 | 0 / 0 | 0 / 1 | 0 / 24 | 0 / 76 | 0 / 111 |
| `ctx512_M_5d_2p_tiltfit_seed0` | 0 / 0 | 0 / 0 | 0 / 4 | 577 / 36 | 1784 / 71 | 3269 / 92 |
| `ladder_H_5d_2p_pace_seed0` | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 1 | 0 / 1 | 0 / 2 |
| `ladder_L_5d_2p_gov128_seed0` | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 1 |
| `ladder_L_5d_2p_seed0` | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 117 / 1 |
| `ladder_L_5d_2p_tiltfit_seed0` | 0 / 0 | 0 / 2 | 514 / 14 | 6175 / 45 | 12446 / 62 | 15648 / 69 |
| `ladder_M_5d_2p_gov128_seed0` | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 1 |
| `ladder_M_5d_2p_gov_seed0` | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 1 | 0 / 1 | 0 / 1 |
| `ladder_M_5d_2p_pace_seed0` | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 108 / 1 |
| `ladder_M_5d_2p_seed1` | 0 / 0 | 0 / 0 | 0 / 1 | 0 / 2 | 255 / 3 | 575 / 3 |
| `ladder_M_5d_2p_tiltfit_seed0` | 0 / 0 | 0 / 1 | 460 / 10 | 9305 / 58 | 20274 / 96 | 29395 / 120 |
| `ladder_XL_5d_2p_s1_seed0` | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 1 | 0 / 3 | 0 / 3 |
| `ladder_XXL_5d_2p_gov128_seed0` | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 1 |
| `ladder_XXL_5d_2p_gov_seed0` | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 1 | 0 / 1 | 0 / 1 |
| `ladder_XXL_5d_2p_tiltfit_seed0` | 0 / 0 | 92 / 2 | 315 / 4 | 4945 / 55 | 15094 / 99 | 21912 / 119 |

The floor itself (mean L1 of the second real sample, mean over the set's stocks) and a model's raw mean L1 for scale:

| | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| floor (real_floor) | 0.1111 | 0.1107 | 0.1093 | 0.1106 | 0.1099 | 0.1104 |
| `ctx2048_L_5d_2p_pace_seed0` mean L1 | 0.1517 | 0.2046 | 0.2392 | 0.2905 | 0.3282 | 0.3593 |
| `ctx2048_L_5d_2p_seed0` mean L1 | 0.1624 | 0.2341 | 0.2660 | 0.3216 | 0.3685 | 0.4136 |
| `ctx2048_M_5d_2p_pace_seed0` mean L1 | 0.1617 | 0.2152 | 0.2345 | 0.2669 | 0.2929 | 0.3176 |
| `ctx2048_M_5d_2p_seed0` mean L1 | 0.1704 | 0.2180 | 0.2410 | 0.2767 | 0.3125 | 0.3363 |
| `ctx2048_M_5d_2p_tiltfit_seed0` mean L1 | 0.1561 | 0.2245 | 0.2698 | 0.3396 | 0.3792 | 0.4048 |
| `ctx512_M_5d_2p_pace_seed0` mean L1 | 0.1630 | 0.2273 | 0.2428 | 0.2715 | 0.2891 | 0.3069 |
| `ctx512_M_5d_2p_seed0` mean L1 | 0.1777 | 0.2461 | 0.2602 | 0.2863 | 0.3015 | 0.3225 |
| `ctx512_M_5d_2p_tiltfit_seed0` mean L1 | 0.1640 | 0.2349 | 0.2537 | 0.2950 | 0.3415 | 0.3817 |
| `ladder_H_5d_2p_pace_seed0` mean L1 | 0.1653 | 0.1970 | 0.2152 | 0.2355 | 0.2588 | 0.2745 |
| `ladder_H_5d_2p_seed0` mean L1 | 0.1710 | 0.2276 | 0.2495 | 0.2776 | 0.2993 | 0.3190 |
| `ladder_L_5d_2p_gov128_seed0` mean L1 | 0.1623 | 0.2003 | 0.2116 | 0.2385 | 0.2593 | 0.2871 |
| `ladder_L_5d_2p_gov_seed0` mean L1 | 0.1697 | 0.2020 | 0.2115 | 0.2347 | 0.2555 | 0.2818 |
| `ladder_L_5d_2p_pace_seed0` mean L1 | 0.1636 | 0.2054 | 0.2244 | 0.2486 | 0.2701 | 0.2952 |
| `ladder_L_5d_2p_seed0` mean L1 | 0.1726 | 0.2190 | 0.2372 | 0.2799 | 0.3102 | 0.3235 |
| `ladder_L_5d_2p_tiltfit_seed0` mean L1 | 0.1632 | 0.2099 | 0.2329 | 0.2773 | 0.3149 | 0.3462 |
| `ladder_M_5d_2p_gov128_seed0` mean L1 | 0.1768 | 0.2221 | 0.2373 | 0.2594 | 0.2881 | 0.2998 |
| `ladder_M_5d_2p_gov_seed0` mean L1 | 0.1770 | 0.2223 | 0.2344 | 0.2675 | 0.2876 | 0.3033 |
| `ladder_M_5d_2p_pace_seed0` mean L1 | 0.1777 | 0.2235 | 0.2340 | 0.2621 | 0.2790 | 0.2905 |
| `ladder_M_5d_2p_seed0` mean L1 | 0.1848 | 0.2304 | 0.2479 | 0.2838 | 0.3255 | 0.3474 |
| `ladder_M_5d_2p_seed1` mean L1 | 0.1826 | 0.2274 | 0.2466 | 0.2863 | 0.3145 | 0.3362 |
| `ladder_M_5d_2p_tiltfit_seed0` mean L1 | 0.1694 | 0.2348 | 0.2689 | 0.3097 | 0.3356 | 0.3637 |
| `ladder_XL_5d_2p_s1_seed0` mean L1 | 0.1763 | 0.2322 | 0.2648 | 0.3019 | 0.3304 | 0.3591 |
| `ladder_XL_5d_2p_seed0` mean L1 | 0.1795 | 0.2428 | 0.2715 | 0.3126 | 0.3447 | 0.3637 |
| `ladder_XXL_5d_2p_gov128_seed0` mean L1 | 0.1712 | 0.2132 | 0.2286 | 0.2451 | 0.2553 | 0.2686 |
| `ladder_XXL_5d_2p_gov_seed0` mean L1 | 0.1667 | 0.2084 | 0.2278 | 0.2453 | 0.2535 | 0.2782 |
| `ladder_XXL_5d_2p_pace_seed0` mean L1 | 0.1661 | 0.2106 | 0.2286 | 0.2531 | 0.2679 | 0.2760 |
| `ladder_XXL_5d_2p_seed0` mean L1 | 0.1754 | 0.2268 | 0.2405 | 0.2567 | 0.2680 | 0.2835 |
| `ladder_XXL_5d_2p_tiltfit_seed0` mean L1 | 0.1622 | 0.2143 | 0.2382 | 0.2951 | 0.3465 | 0.3798 |
| `real_as_generated` mean L1 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `real_shift400` mean L1 | 0.1124 | 0.1116 | 0.1101 | 0.1130 | 0.1100 | 0.1123 |
| `std_L_c2048_dec8_pace_seed0` mean L1 | 0.1514 | 0.2077 | 0.2350 | 0.2723 | 0.2931 | 0.3161 |
| `std_L_c2048_dec8_seed0` mean L1 | 0.1587 | 0.2413 | 0.2798 | 0.3080 | 0.3258 | 0.3345 |

Simulated / real market time of the block's 400 messages (geometric mean over stocks of the ratio of medians over starts; 1 = the real clock):

| label | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---:|---:|---:|---:|---:|---:|
| `ctx2048_L_5d_2p_pace_seed0` | 1.17 | 1.29 | 1.27 | 1.21 | 1.33 | 1.08 |
| `ctx2048_L_5d_2p_seed0` | 0.41 | 0.07 | 0.04 | 0.02 | 0.03 | 0.04 |
| `ctx2048_M_5d_2p_pace_seed0` | 1.02 | 1.33 | 1.14 | 1.25 | 1.45 | 1.23 |
| `ctx2048_M_5d_2p_seed0` | 0.45 | 0.17 | 0.16 | 0.18 | 0.21 | 0.23 |
| `ctx2048_M_5d_2p_tiltfit_seed0` | 1.07 | 2.90 | 5.52 | 10.72 | 7.67 | 5.29 |
| `ctx512_M_5d_2p_pace_seed0` | 1.09 | 1.07 | 1.09 | 1.04 | 1.04 | 1.02 |
| `ctx512_M_5d_2p_seed0` | 0.40 | 0.09 | 0.07 | 0.07 | 0.07 | 0.05 |
| `ctx512_M_5d_2p_tiltfit_seed0` | 1.13 | 1.92 | 2.63 | 2.95 | 1.29 | 1.10 |
| `ladder_H_5d_2p_pace_seed0` | 1.21 | 0.97 | 0.80 | 0.92 | 0.91 | 0.75 |
| `ladder_H_5d_2p_seed0` | 0.49 | 0.14 | 0.06 | 0.05 | 0.04 | 0.03 |
| `ladder_L_5d_2p_gov128_seed0` | 0.69 | 1.03 | 0.94 | 0.90 | 0.93 | 0.73 |
| `ladder_L_5d_2p_gov_seed0` | 0.66 | 0.70 | 0.66 | 0.57 | 0.61 | 0.49 |
| `ladder_L_5d_2p_pace_seed0` | 1.10 | 1.07 | 1.16 | 1.12 | 1.05 | 1.06 |
| `ladder_L_5d_2p_seed0` | 0.57 | 0.26 | 0.23 | 0.14 | 0.16 | 0.15 |
| `ladder_L_5d_2p_tiltfit_seed0` | 1.21 | 1.61 | 1.88 | 1.47 | 2.37 | 2.25 |
| `ladder_M_5d_2p_gov128_seed0` | 0.71 | 0.99 | 0.98 | 0.99 | 1.07 | 0.73 |
| `ladder_M_5d_2p_gov_seed0` | 0.64 | 0.77 | 0.73 | 0.67 | 0.66 | 0.51 |
| `ladder_M_5d_2p_pace_seed0` | 1.06 | 1.09 | 1.00 | 1.02 | 1.07 | 1.02 |
| `ladder_M_5d_2p_seed0` | 0.45 | 0.24 | 0.20 | 0.18 | 0.19 | 0.21 |
| `ladder_M_5d_2p_seed1` | 0.51 | 0.25 | 0.23 | 0.21 | 0.20 | 0.17 |
| `ladder_M_5d_2p_tiltfit_seed0` | 1.33 | 2.95 | 4.34 | 4.04 | 5.14 | 3.93 |
| `ladder_XL_5d_2p_s1_seed0` | 0.49 | 0.11 | 0.09 | 0.07 | 0.06 | 0.06 |
| `ladder_XL_5d_2p_seed0` | 0.38 | 0.07 | 0.04 | 0.03 | 0.04 | 0.03 |
| `ladder_XXL_5d_2p_gov128_seed0` | 0.71 | 0.85 | 0.77 | 0.80 | 0.97 | 0.77 |
| `ladder_XXL_5d_2p_gov_seed0` | 0.66 | 0.65 | 0.66 | 0.64 | 0.68 | 0.52 |
| `ladder_XXL_5d_2p_pace_seed0` | 1.12 | 1.13 | 1.01 | 0.89 | 1.06 | 0.98 |
| `ladder_XXL_5d_2p_seed0` | 0.56 | 0.21 | 0.16 | 0.13 | 0.12 | 0.11 |
| `ladder_XXL_5d_2p_tiltfit_seed0` | 1.30 | 1.46 | 2.46 | 2.83 | 4.84 | 4.87 |
| `real_as_generated` | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| `real_shift400` | 0.95 | 1.04 | 1.00 | 0.97 | 1.08 | 0.92 |
| `std_L_c2048_dec8_pace_seed0` | 1.09 | 0.87 | 1.19 | 1.22 | 1.23 | 1.16 |
| `std_L_c2048_dec8_seed0` | 0.46 | 0.05 | 0.03 | 0.03 | 0.10 | 0.09 |

## Checks

```
{
 "anchor_ladder_M_5d_2p_seed0": {
  "real_files_equal_to_the_400_message_scorecards": [
   600,
   800
  ],
  "stocks": {
   "INTC": {
    "l1_mean_here": 0.1068205068436399,
    "l1_mean_400_message_scorecard": 0.1068205068436399,
    "n_windows": 200,
    "statistics_compared": 23,
    "largest_difference_of_any_l1_or_w1": 0.0,
    "all_equal_exactly": true,
    "file_of_the_400_message_scorecard": "data/sim12/scores/ladder_M_5d_2p_seed0/scores.json"
   },
   "AMZN": {
    "l1_mean_here": 0.22214261766264126,
    "l1_mean_400_message_scorecard": 0.22214261766264126,
    "n_windows": 200,
    "statistics_compared": 23,
    "largest_difference_of_any_l1_or_w1": 0.0,
    "all_equal_exactly": true,
    "file_of_the_400_message_scorecard": "data/sim12/sym/AMZN/scores/ladder_M_5d_2p_seed0/scores.json"
   }
  }
 },
 "anchor_floor_against_real_next400": {
  "real_files_equal_to_the_400_message_scorecards": [
   600,
   800
  ],
  "stocks": {
   "INTC": {
    "l1_mean_here": 0.055488378071616384,
    "l1_mean_400_message_scorecard": 0.055488378071616384,
    "n_windows": 200,
    "statistics_compared": 23,
    "largest_difference_of_any_l1_or_w1": 0.0,
    "all_equal_exactly": true,
    "file_of_the_400_message_scorecard": "data/sim12/scores/real_next400/scores.json"
   },
   "AMZN": {
    "l1_mean_here": 0.07720281006184253,
    "l1_mean_400_message_scorecard": 0.07720281006184253,
    "n_windows": 200,
    "statistics_compared": 23,
    "largest_difference_of_any_l1_or_w1": 0.0,
    "all_equal_exactly": true,
    "file_of_the_400_message_scorecard": "data/sim12/sym/AMZN/scores/real_next400/scores.json"
   }
  }
 },
 "real_as_generated": {
  "main": {
   "0": {
    "floors": 0.0,
    "largest_l1_of_a_stock": 0.0,
    "floors_smallest_and_largest_stock": [
     0.0,
     0.0
    ],
    "time_ratio": 1.0
   },
   "2000": {
    "floors": 0.0,
    "largest_l1_of_a_stock": 0.0,
    "floors_smallest_and_largest_stock": [
     0.0,
     0.0
    ],
    "time_ratio": 1.0
   },
   "4000": {
    "floors": 0.0,
    "largest_l1_of_a_stock": 0.0,
    "floors_smallest_and_largest_stock": [
     0.0,
     0.0
    ],
    "time_ratio": 1.0
   },
   "8000": {
    "floors": 0.0,
    "largest_l1_of_a_stock": 0.0,
    "floors_smallest_and_largest_stock": [
     0.0,
     0.0
    ],
    "time_ratio": 1.0
   }
  },
  "deep": {
   "0": {
    "floors": 0.0,
    "largest_l1_of_a_stock": 0.0,
    "floors_smallest_and_largest_stock": [
     0.0,
     0.0
    ],
    "time_ratio": 1.0
   },
   "2000": {
    "floors": 0.0,
    "largest_l1_of_a_stock": 0.0,
    "floors_smallest_and_largest_stock": [
     0.0,
     0.0
    ],
    "time_ratio": 1.0
   },
   "4000": {
    "floors": 0.0,
    "largest_l1_of_a_stock": 0.0,
    "floors_smallest_and_largest_stock": [
     0.0,
     0.0
    ],
    "time_ratio": 1.0
   },
   "8000": {
    "floors": 0.0,
    "largest_l1_of_a_stock": 0.0,
    "floors_smallest_and_largest_stock": [
     0.0,
     0.0
    ],
    "time_ratio": 1.0
   },
   "12000": {
    "floors": 0.0,
    "largest_l1_of_a_stock": 0.0,
    "floors_smallest_and_largest_stock": [
     0.0,
     0.0
    ],
    "time_ratio": 1.0
   },
   "16000": {
    "floors": 0.0,
    "largest_l1_of_a_stock": 0.0,
    "floors_smallest_and_largest_stock": [
     0.0,
     0.0
    ],
    "time_ratio": 1.0
   }
  }
 },
 "real_shift400": {
  "main": {
   "0": {
    "floors": 1.0053,
    "largest_l1_of_a_stock": 0.14949042292037226,
    "floors_smallest_and_largest_stock": [
     0.9619,
     1.0404
    ],
    "time_ratio": 1.0074805990612719
   },
   "2000": {
    "floors": 1.0079,
    "largest_l1_of_a_stock": 0.1425957505640084,
    "floors_smallest_and_largest_stock": [
     0.9253,
     1.0596
    ],
    "time_ratio": 0.9992942078889322
   },
   "4000": {
    "floors": 1.005,
    "largest_l1_of_a_stock": 0.14288708309116885,
    "floors_smallest_and_largest_stock": [
     0.9409,
     1.0508
    ],
    "time_ratio": 1.0002188427266008
   },
   "8000": {
    "floors": 1.0079,
    "largest_l1_of_a_stock": 0.1397883672193085,
    "floors_smallest_and_largest_stock": [
     0.9517,
     1.0472
    ],
    "time_ratio": 0.9839123046041299
   }
  },
  "deep": {
   "0": {
    "floors": 1.0109,
    "largest_l1_of_a_stock": 0.18409629726796065,
    "floors_smallest_and_largest_stock": [
     0.9632,
     1.0724
    ],
    "time_ratio": 0.9502492702166373
   },
   "2000": {
    "floors": 1.0129,
    "largest_l1_of_a_stock": 0.16218687880101412,
    "floors_smallest_and_largest_stock": [
     0.9751,
     1.074
    ],
    "time_ratio": 1.0401657687864079
   },
   "4000": {
    "floors": 1.0096,
    "largest_l1_of_a_stock": 0.1973019133931333,
    "floors_smallest_and_largest_stock": [
     0.9694,
     1.0541
    ],
    "time_ratio": 0.9952642148349855
   },
   "8000": {
    "floors": 1.0238,
    "largest_l1_of_a_stock": 0.18000368887437704,
    "floors_smallest_and_largest_stock": [
     0.9527,
     1.069
    ],
    "time_ratio": 0.9656473373546505
   },
   "12000": {
    "floors": 0.9995,
    "largest_l1_of_a_stock": 0.1775824480041387,
    "floors_smallest_and_largest_stock": [
     0.953,
     1.0299
    ],
    "time_ratio": 1.0777754235736294
   },
   "16000": {
    "floors": 1.0195,
    "largest_l1_of_a_stock": 0.18345078337612195,
    "floors_smallest_and_largest_stock": [
     0.965,
     1.087
    ],
    "time_ratio": 0.9176666790232603
   }
  }
 },
 "sampler_batch_of_several_stocks_equals_generate2": {
  "checkpoint": "data/hf_ckpt/ladder_M_5d_2p.pt",
  "messages": 200,
  "time_tilt": 0.0,
  "rollouts": {
   "COG start 1": {
    "equal": true,
    "first_differing_message": null
   },
   "VIAC start 1": {
    "equal": true,
    "first_differing_message": null
   },
   "COG start 2": {
    "equal": true,
    "first_differing_message": null
   },
   "VIAC start 2": {
    "equal": true,
    "first_differing_message": null
   }
  },
  "stopped_rollouts": 0,
  "all_equal": true,
  "seconds": 2.8,
  "script": "check_sampler_long.py",
  "when": "20
```

