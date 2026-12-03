# The three rulers, as measured

Made by `rulers/analyze.py` from the result files under `results/`. The rules are in `PREREG.md`.

Simulators: 44 (40 transformer variants from runs long, noprefix, run1, seed2, small; 20 in the course spec's grid). With a LOB-Bench distance: 42 (the two brackets generate no messages, so LOB-Bench has nothing to score; their stored 1.0 is a placeholder and is shown as n/a). With a cost figure: 44.

**The `returns` repair (2026-12-01, Charlie's decision, made after the scores were seen).** The score files now carry `returns` scored as a discrete statistic (`rulers/returns_fix/`); each changed file keeps its original as `scores.before-returns-fix.json`. Every column below, including those labelled "as registered" or "as stored", is computed on the repaired files, so the "repaired" columns now repeat them. The registered test computed on the files as they stood at registration is in `runs/before-returns-fix/summary.md` and is quoted as the registered result.

Cost figures: test day 2020-01-30, 72 moments, tau [1.0, 10.0, 60.0] s, R = 2 rollouts per moment, seed 20261110; the figure is the mean absolute error, cost_sim − cost_real in bps of the arrival mid, over every priced moment, tau and rollout (bias = the signed mean). The two brackets are deterministic and are priced once per moment. Rollouts that fell short of the last tau: 297.

Not comparable as filed (independent check of 2026-12-01): `tf-s800-T0.8-C100` 144 rollouts stopped before the last tau (277 of 432 draws priced); `tf-s4000-T0.8-C50` 81 rollouts stopped before the last tau (339 of 432 draws priced); `tf-s3200-T0.8-C100` 51 rollouts stopped before the last tau (414 of 432 draws priced); `tf-s4000-T0.8-C100` 18 rollouts stopped before the last tau (401 of 432 draws priced); `tf-s3200-T0.8-C50` 3 rollouts stopped before the last tau (423 of 432 draws priced). A stopped rollout is priced on its last generated row and an unpriced draw is left out, so these simulators' figures hold fewer 60 s draws than the others' (or none), and 60 s is the horizon with the largest errors. Their cost figure, and any ranking or correlation that includes them, carries this caveat. `docs/SPEC.md` S-10 asked for this count to be 0.

## Points

| Simulator | Bits per message (1b, validation) | Bits (1a, checkpoint) | LOB-Bench mean L1 | In floor units | Mean abs. cost error (bps) | Cost bias (bps) | Draws priced | Invalid samples |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `tf-long-s3200-T1.0-C100` | 7.207 | 7.201 | 0.1827 | 1.82 | 4.57 | -0.11 | 432 of 432 | 1.91 % |
| `tf-long-s6400-T1.0-C100` | 6.986 | 7.005 | 0.1790 | 1.77 | 3.00 | 0.07 | 432 of 432 | 1.13 % |
| `tf-long-s9600-T1.0-C100` | 6.880 | 6.941 | 0.2051 | 2.10 | 3.28 | 0.68 | 432 of 432 | 0.94 % |
| `tf-long-s12800-T1.0-C100` | 6.862 | 6.929 | 0.2099 | 2.04 | 3.35 | 0.44 | 432 of 432 | 1.78 % |
| `tf-long-s16000-T1.0-C100` | 6.876 | 6.922 | 0.1896 | 1.90 | 3.48 | 0.97 | 432 of 432 | 1.10 % |
| `noprefix-s800-T1.0-C100` | 8.675 | 8.432 | 0.2853 | 2.97 | 4.03 | 1.37 | 432 of 432 | 1.63 % |
| `noprefix-s1600-T1.0-C100` | 7.717 | 7.656 | 0.2515 | 2.60 | 3.09 | 0.90 | 432 of 432 | 1.09 % |
| `noprefix-s2400-T1.0-C100` | 7.362 | 7.298 | 0.2771 | 2.93 | 4.40 | 3.30 | 432 of 432 | 1.17 % |
| `noprefix-s3200-T1.0-C100` | 7.142 | 7.155 | 0.3065 | 2.99 | 4.87 | 3.22 | 432 of 432 | 0.74 % |
| `noprefix-s4000-T1.0-C100` | 7.009 | 7.051 | 0.2573 | 2.80 | 4.75 | 3.57 | 432 of 432 | 0.67 % |
| `tf-s800-T0.8-C50` | 8.576 | 8.434 | 0.2751 | 2.85 | 3.46 | 1.80 | 431 of 432 | 0.74 % |
| `tf-s800-T0.8-C100` | 8.941 | 8.434 | 0.3144 | 3.50 | 3.77 | 2.96 | 277 of 432 | 0.64 % |
| `tf-s800-T1.0-C50` | 8.393 | 8.434 | 0.2365 | 2.41 | 3.01 | 0.18 | 432 of 432 | 1.65 % |
| `tf-s800-T1.0-C100` | 8.717 | 8.434 | 0.2585 | 2.70 | 3.67 | 1.57 | 432 of 432 | 1.73 % |
| `tf-s1600-T0.8-C50` | 7.795 | 7.734 | 0.2563 | 2.66 | 2.93 | 0.71 | 432 of 432 | 0.37 % |
| `tf-s1600-T0.8-C100` | 7.918 | 7.734 | 0.2692 | 2.89 | 3.73 | 2.29 | 432 of 432 | 0.28 % |
| `tf-s1600-T1.0-C50` | 7.634 | 7.734 | 0.2505 | 2.60 | 2.92 | 0.24 | 432 of 432 | 0.84 % |
| `tf-s1600-T1.0-C100` | 7.723 | 7.734 | 0.2485 | 2.64 | 3.11 | 0.82 | 432 of 432 | 0.69 % |
| `tf-s2400-T0.8-C50` | 7.382 | 7.352 | 0.2289 | 2.48 | 3.60 | 1.70 | 432 of 432 | 0.62 % |
| `tf-s2400-T0.8-C100` | 7.507 | 7.352 | 0.2486 | 2.66 | 3.17 | 0.87 | 432 of 432 | 0.55 % |
| `tf-s2400-T1.0-C50` | 7.233 | 7.352 | 0.2541 | 2.78 | 4.81 | 2.82 | 432 of 432 | 1.12 % |
| `tf-s2400-T1.0-C100` | 7.361 | 7.352 | 0.2430 | 2.75 | 3.35 | 1.12 | 432 of 432 | 1.19 % |
| `tf-s3200-T0.8-C50` | 7.216 | 7.171 | 0.2461 | 2.72 | 5.43 | 3.26 | 423 of 432 | 0.88 % |
| `tf-s3200-T0.8-C100` | 7.362 | 7.171 | 0.2321 | 2.52 | 6.43 | 1.32 | 414 of 432 | 1.28 % |
| `tf-s3200-T1.0-C50` | 7.056 | 7.171 | 0.2319 | 2.46 | 5.07 | 2.96 | 432 of 432 | 1.11 % |
| `tf-s3200-T1.0-C100` | 7.173 | 7.171 | 0.2152 | 2.18 | 4.89 | 1.13 | 432 of 432 | 1.15 % |
| `tf-s4000-T0.8-C50` | 7.151 | 7.089 | 0.2542 | 2.88 | 4.08 | 2.77 | 339 of 432 | 0.75 % |
| `tf-s4000-T0.8-C100` | 7.261 | 7.089 | 0.2567 | 2.82 | 4.35 | 2.43 | 401 of 432 | 0.95 % |
| `tf-s4000-T1.0-C50` | 6.963 | 7.089 | 0.2172 | 2.32 | 6.18 | 4.26 | 432 of 432 | 1.33 % |
| `tf-s4000-T1.0-C100` | 7.057 | 7.089 | 0.2106 | 2.25 | 4.38 | 2.29 | 432 of 432 | 1.46 % |
| `tf-seed2-s800-T1.0-C100` | 8.530 | 8.288 | 0.2951 | 3.18 | 4.02 | 2.73 | 431 of 432 | 2.01 % |
| `tf-seed2-s1600-T1.0-C100` | 7.709 | 7.705 | 0.2543 | 2.68 | 4.51 | 2.77 | 432 of 432 | 1.21 % |
| `tf-seed2-s2400-T1.0-C100` | 7.455 | 7.390 | 0.2412 | 2.55 | 5.77 | 4.29 | 431 of 432 | 0.91 % |
| `tf-seed2-s3200-T1.0-C100` | 7.169 | 7.204 | 0.2317 | 2.46 | 3.35 | 1.30 | 432 of 432 | 0.93 % |
| `tf-seed2-s4000-T1.0-C100` | 7.048 | 7.069 | 0.2343 | 2.41 | 3.64 | 1.26 | 432 of 432 | 0.77 % |
| `tf-small-s800-T1.0-C100` | 9.624 | 9.319 | 0.2931 | 3.16 | 4.12 | 2.62 | 431 of 432 | 1.47 % |
| `tf-small-s1600-T1.0-C100` | 9.263 | 8.955 | 0.2688 | 2.86 | 3.17 | 0.96 | 432 of 432 | 1.39 % |
| `tf-small-s2400-T1.0-C100` | 9.039 | 8.684 | 0.2907 | 3.11 | 2.99 | 0.84 | 432 of 432 | 1.49 % |
| `tf-small-s3200-T1.0-C100` | 8.755 | 8.475 | 0.2727 | 2.84 | 3.74 | 2.41 | 431 of 432 | 1.90 % |
| `tf-small-s4000-T1.0-C100` | 8.603 | 8.304 | 0.2639 | 2.77 | 3.57 | 1.57 | 432 of 432 | 1.52 % |
| `fully-refills` | n/a | n/a | n/a | n/a | 2.82 | -1.51 | 216 of 216 | n/a |
| `never-refills` | n/a | n/a | n/a | n/a | 2.47 | -0.55 | 216 of 216 | n/a |
| `zi` | n/a | n/a | 0.2956 | 2.94 | 3.52 | 1.65 | 432 of 432 | n/a |
| `zi-opp` | n/a | n/a | 0.1846 | 1.50 | 3.40 | -0.75 | 432 of 432 | n/a |

For reading the LOB-Bench column: two real days differ from each other by a mean L1 of 0.1696 (median of the 10 day pairs of the noise floor; from 0.1178 to 0.2380).

## Rank correlations (Spearman, 95 % bootstrap interval)

| Pair | Population | rho | Interval | Points | Clusters |
|---|---|---:|---|---:|---:|
| bits (1b) against LOB-Bench | all transformer variants | +0.72 | +0.47 to +0.87 | 40 |  |
| bits (1b) against LOB-Bench | all, checkpoints resampled whole | +0.72 | +0.48 to +0.87 | 40 | 25 |
| bits (1b) against LOB-Bench | spec grid | +0.68 | +0.24 to +0.90 | 20 |  |
| bits (1b) against LOB-Bench | spec grid, checkpoints resampled whole | +0.68 | +0.31 to +0.87 | 20 | 5 |
| bits (1b) against cost error | all transformer variants | -0.27 | -0.54 to +0.02 | 40 |  |
| bits (1b) against cost error | all, checkpoints resampled whole | -0.27 | -0.54 to +0.17 | 40 | 25 |
| bits (1b) against cost error | spec grid | -0.66 | -0.84 to -0.30 | 20 |  |
| bits (1b) against cost error | spec grid, checkpoints resampled whole | -0.66 | -0.85 to +0.33 | 20 | 5 |
| LOB-Bench against cost error | all transformer variants | +0.00 | -0.29 to +0.33 | 40 |  |
| LOB-Bench against cost error | all, checkpoints resampled whole | +0.00 | -0.32 to +0.46 | 40 | 25 |
| LOB-Bench against cost error | spec grid | -0.36 | -0.61 to +0.09 | 20 |  |
| LOB-Bench against cost error | spec grid, checkpoints resampled whole | -0.36 | -0.61 to +0.54 | 20 | 5 |
| LOB-Bench against cost error | with baselines | +0.03 | -0.25 to +0.32 | 42 |  |
| bits (1a) against LOB-Bench | all transformer variants | +0.67 | +0.40 to +0.85 | 40 |  |
| bits (1a) against LOB-Bench | all, checkpoints resampled whole | +0.67 | +0.40 to +0.83 | 40 | 25 |
| bits (1a) against LOB-Bench | spec grid | +0.56 | +0.11 to +0.88 | 20 |  |
| bits (1a) against LOB-Bench | spec grid, checkpoints resampled whole | +0.56 | +0.03 to +0.79 | 20 | 5 |
| bits (1b, test day; secondary) against LOB-Bench | all transformer variants | +0.74 | +0.49 to +0.89 | 40 |  |
| bits (1b, test day; secondary) against LOB-Bench | all, checkpoints resampled whole | +0.74 | +0.51 to +0.88 | 40 | 25 |
| bits (1b, test day; secondary) against LOB-Bench | spec grid | +0.71 | +0.28 to +0.94 | 20 |  |
| bits (1b, test day; secondary) against LOB-Bench | spec grid, checkpoints resampled whole | +0.71 | +0.30 to +0.95 | 20 | 5 |

"With baselines" adds the two zero-intelligence tables to the transformer variants; the brackets have no LOB-Bench distance and enter no correlation.

## Cost error by size bucket and tau (mean absolute error, bps; bias in brackets)

Size bucket = the real order's size over the resting level-1 queue just before it. Moments per bucket: ≤ 50 %: 25; 50–100 %: 47; > 100 %: 0. A bucket with no moment is reported as empty, never merged.

| Simulator | ≤ 50 %, tau 1 s | ≤ 50 %, tau 10 s | ≤ 50 %, tau 60 s | 50–100 %, tau 1 s | 50–100 %, tau 10 s | 50–100 %, tau 60 s |
|---|---:|---:|---:|---:|---:|---:|
| `fully-refills` | 0.99 (-0.75) | 1.89 (-1.28) | 4.13 (+0.26) | 1.80 (-1.55) | 1.94 (-1.49) | 5.46 (-2.94) |
| `never-refills` | 0.99 (-0.75) | 1.89 (-1.28) | 4.13 (+0.26) | 0.83 (-0.09) | 1.72 (-0.03) | 5.08 (-1.48) |
| `zi` | 1.06 (+0.21) | 2.99 (+1.77) | 8.13 (+6.44) | 0.89 (+0.15) | 2.43 (+1.19) | 6.37 (+1.76) |
| `zi-opp` | 0.98 (-0.14) | 2.81 (-0.69) | 6.54 (+1.66) | 1.29 (-0.52) | 2.61 (-0.87) | 6.22 (-2.48) |
| `tf-long-s3200-T1.0-C100` | 1.33 (+0.74) | 3.23 (+0.18) | 9.36 (+3.19) | 1.50 (+0.36) | 3.24 (+0.24) | 8.86 (-3.30) |
| `tf-long-s6400-T1.0-C100` | 1.13 (+0.36) | 2.13 (-0.00) | 4.19 (+0.93) | 1.29 (+0.18) | 2.42 (+0.36) | 6.10 (-0.93) |
| `tf-long-s9600-T1.0-C100` | 1.00 (+0.55) | 2.72 (+0.83) | 5.95 (+2.53) | 1.28 (+0.29) | 2.27 (+0.72) | 6.39 (+0.06) |
| `tf-long-s12800-T1.0-C100` | 1.34 (+0.46) | 2.64 (+0.02) | 5.49 (+1.45) | 1.20 (+0.30) | 2.91 (+1.11) | 6.25 (-0.44) |
| `tf-long-s16000-T1.0-C100` | 0.97 (+0.67) | 2.35 (+0.58) | 5.88 (+3.74) | 1.09 (+0.32) | 2.60 (+1.05) | 7.40 (+0.45) |
| `noprefix-s800-T1.0-C100` | 1.77 (+1.32) | 3.11 (+1.58) | 6.30 (+3.08) | 1.59 (+0.51) | 3.75 (+1.83) | 7.24 (+0.78) |
| `noprefix-s1600-T1.0-C100` | 1.43 (+0.91) | 3.17 (+1.64) | 6.39 (+3.06) | 1.35 (+0.71) | 2.47 (+1.26) | 4.56 (-0.83) |
| `noprefix-s2400-T1.0-C100` | 1.62 (+1.30) | 3.57 (+2.78) | 8.29 (+6.69) | 1.75 (+1.12) | 3.62 (+2.87) | 7.68 (+5.45) |
| `noprefix-s3200-T1.0-C100` | 1.74 (+1.42) | 3.94 (+3.27) | 7.95 (+6.53) | 2.02 (+1.49) | 4.63 (+3.77) | 8.49 (+3.57) |
| `noprefix-s4000-T1.0-C100` | 1.00 (+0.68) | 3.29 (+2.62) | 12.19 (+10.71) | 1.50 (+0.87) | 3.06 (+2.20) | 8.52 (+5.89) |
| `tf-s800-T0.8-C50` | 1.20 (+0.56) | 2.96 (+1.55) | 6.42 (+4.98) | 1.07 (+0.37) | 2.72 (+1.61) | 6.49 (+2.51) |
| `tf-s800-T0.8-C100` | 1.44 (+1.04) | 5.87 (+5.03) | n/a | 1.63 (+1.01) | 6.31 (+5.08) | n/a |
| `tf-s800-T1.0-C50` | 1.05 (+0.10) | 2.19 (+0.12) | 5.14 (+2.03) | 1.09 (+0.08) | 2.32 (+0.39) | 5.97 (-0.85) |
| `tf-s800-T1.0-C100` | 1.11 (+0.41) | 3.08 (+1.37) | 8.28 (+6.48) | 1.29 (+0.21) | 2.51 (+0.96) | 6.43 (+1.65) |
| `tf-s1600-T0.8-C50` | 1.15 (+0.64) | 2.55 (+0.78) | 5.29 (+2.75) | 1.09 (+0.29) | 2.24 (+0.93) | 5.38 (-0.17) |
| `tf-s1600-T0.8-C100` | 1.36 (+0.65) | 2.80 (+2.13) | 7.57 (+6.90) | 1.24 (+0.48) | 2.50 (+1.61) | 7.18 (+3.27) |
| `tf-s1600-T1.0-C50` | 1.06 (+0.34) | 2.56 (+0.55) | 5.07 (+1.90) | 1.15 (+0.36) | 2.15 (+0.52) | 5.49 (-1.27) |
| `tf-s1600-T1.0-C100` | 1.16 (+0.46) | 2.77 (+0.52) | 5.09 (+3.09) | 1.25 (+0.35) | 2.51 (+1.27) | 5.73 (-0.02) |
| `tf-s2400-T0.8-C50` | 1.31 (+0.93) | 2.86 (+1.40) | 6.87 (+4.37) | 1.50 (+0.70) | 2.85 (+1.55) | 6.33 (+2.00) |
| `tf-s2400-T0.8-C100` | 1.14 (+0.53) | 2.28 (+0.76) | 5.86 (+3.79) | 1.17 (+0.32) | 2.48 (+0.71) | 6.00 (+0.26) |
| `tf-s2400-T1.0-C50` | 1.67 (+1.35) | 4.18 (+2.53) | 9.18 (+7.18) | 1.48 (+0.79) | 3.33 (+1.64) | 9.30 (+4.67) |
| `tf-s2400-T1.0-C100` | 1.28 (+0.60) | 2.86 (+1.16) | 5.68 (+3.38) | 1.40 (+0.40) | 2.92 (+1.42) | 5.86 (+0.61) |
| `tf-s3200-T0.8-C50` | 1.51 (+1.13) | 3.59 (+2.39) | 12.72 (+8.77) | 1.59 (+1.08) | 4.34 (+2.96) | 10.00 (+4.65) |
| `tf-s3200-T0.8-C100` | 1.74 (+0.91) | 4.57 (+1.83) | 15.72 (+0.95) | 1.43 (+0.28) | 4.75 (+1.65) | 12.87 (+2.33) |
| `tf-s3200-T1.0-C50` | 1.41 (+1.09) | 3.14 (+2.10) | 11.35 (+9.79) | 1.55 (+0.78) | 3.24 (+1.90) | 10.03 (+4.03) |
| `tf-s3200-T1.0-C100` | 1.45 (+0.89) | 3.37 (+0.40) | 8.57 (+0.84) | 1.38 (+0.61) | 3.59 (+1.64) | 10.36 (+1.79) |
| `tf-s4000-T0.8-C50` | 1.71 (+1.06) | 4.71 (+3.67) | 5.33 (-1.20) | 1.47 (+0.89) | 4.10 (+3.25) | 13.00 (+9.46) |
| `tf-s4000-T0.8-C100` | 1.63 (+1.17) | 4.09 (+2.26) | 7.88 (+3.50) | 1.35 (+0.77) | 3.74 (+2.38) | 9.03 (+4.94) |
| `tf-s4000-T1.0-C50` | 1.56 (+1.23) | 3.66 (+2.68) | 15.95 (+13.18) | 1.48 (+0.80) | 3.37 (+1.68) | 12.29 (+8.03) |
| `tf-s4000-T1.0-C100` | 1.68 (+0.99) | 3.25 (+1.66) | 7.71 (+5.83) | 1.38 (+0.51) | 2.95 (+1.49) | 9.06 (+4.02) |
| `tf-seed2-s800-T1.0-C100` | 1.12 (+0.60) | 2.71 (+1.19) | 8.58 (+7.45) | 1.36 (+0.57) | 2.53 (+1.55) | 8.03 (+5.56) |
| `tf-seed2-s1600-T1.0-C100` | 1.97 (+1.40) | 3.72 (+2.25) | 9.60 (+7.57) | 1.70 (+0.87) | 3.32 (+2.38) | 7.59 (+3.51) |
| `tf-seed2-s2400-T1.0-C100` | 1.31 (+0.85) | 3.04 (+2.55) | 13.52 (+11.33) | 1.60 (+0.55) | 3.25 (+2.32) | 12.26 (+9.05) |
| `tf-seed2-s3200-T1.0-C100` | 1.07 (+0.74) | 2.65 (+0.82) | 6.90 (+4.83) | 1.23 (+0.38) | 2.56 (+1.12) | 5.96 (+1.05) |
| `tf-seed2-s4000-T1.0-C100` | 1.09 (+0.34) | 2.57 (+0.62) | 6.94 (+5.07) | 1.34 (+0.52) | 2.55 (+1.13) | 7.18 (+0.93) |
| `tf-small-s800-T1.0-C100` | 0.99 (+0.17) | 2.59 (+1.49) | 8.87 (+7.08) | 1.02 (+0.20) | 2.58 (+1.84) | 8.74 (+5.38) |
| `tf-small-s1600-T1.0-C100` | 1.04 (+0.08) | 2.62 (+0.85) | 5.53 (+3.22) | 1.22 (+0.39) | 2.58 (+1.14) | 5.89 (+0.68) |
| `tf-small-s2400-T1.0-C100` | 0.96 (+0.58) | 2.26 (+0.61) | 5.93 (+3.74) | 0.97 (+0.21) | 2.16 (+0.75) | 5.73 (+0.30) |
| `tf-small-s3200-T1.0-C100` | 1.20 (+0.50) | 2.77 (+1.74) | 8.01 (+7.14) | 1.28 (+0.37) | 2.55 (+1.65) | 7.04 (+4.06) |
| `tf-small-s4000-T1.0-C100` | 1.03 (+0.43) | 2.56 (+1.10) | 7.86 (+5.96) | 1.14 (+0.14) | 2.53 (+0.86) | 6.65 (+2.23) |

## Temperature 0.8 against 1.0 (pairs of the spec grid that differ in nothing else)

Pairs: 10. Bits per message higher at 0.8 in 10; LOB-Bench distance higher at 0.8 in 9; the two rulers move in the same direction in 9.

| Step | Context | Bits, 0.8 minus 1.0 | LOB-Bench L1, 0.8 minus 1.0 |
|---:|---:|---:|---:|
| 800 | 50 | +0.183 | +0.0386 |
| 800 | 100 | +0.223 | +0.0559 |
| 1600 | 50 | +0.161 | +0.0059 |
| 1600 | 100 | +0.196 | +0.0207 |
| 2400 | 50 | +0.149 | -0.0253 |
| 2400 | 100 | +0.146 | +0.0056 |
| 3200 | 50 | +0.159 | +0.0142 |
| 3200 | 100 | +0.189 | +0.0169 |
| 4000 | 50 | +0.188 | +0.0369 |
| 4000 | 100 | +0.204 | +0.0461 |

## Seed noise (`seed2` minus `run1`, temperature 1.0, context 100)

| Step | Bits (1b) | LOB-Bench L1 | Cost error (bps) |
|---:|---:|---:|---:|
| 800 | -0.188 | 0.0367 | 0.35 |
| 1600 | -0.013 | 0.0058 | 1.40 |
| 2400 | 0.094 | -0.0018 | 2.43 |
| 3200 | -0.004 | 0.0164 | -1.54 |
| 4000 | -0.009 | 0.0237 | -0.74 |

Largest absolute difference: bits 0.188, LOB-Bench L1 0.0367, cost 2.43.

Check of the codelength code against the training code: 30 variants at the trained context, largest relative difference 2.2e-07.

## Sensitivity: the `returns` statistic (added 2026-11-24, after the scores were seen)

Not part of the registered analysis above; see the addendum in `PREREG.md`. LOB-Bench bins a continuous statistic with numpy's Freedman-Diaconis rule on the pooled real and generated values. When the interquartile range of the pooled values is zero the rule gives one bin, both samples fall in one group and the stored L1 is about zero whatever the samples look like. For the project's `returns` statistic (mid-price change in ticks over 100 messages, mostly exactly zero) that happens for the simulators below, and for 9 of the 10 real-against-real day pairs that define its noise floor. "Exact" is the same L1 with every value that occurs as its own group; where the rule did give bins, exact and stored agree.

Real against real, exact: median 0.1381, from 0.0324 to 0.2084 over 10 day pairs (the stored floor median is 0.00005).

| Simulator | Bins the rule gave | `returns` L1 as stored | Exact | Mean L1 as registered | Mean L1, `returns` repaired | Mean L1 without `returns` | Floor units as stored | Floor units, repaired |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `tf-long-s3200-T1.0-C100` | 161 | 0.19457 | 0.1946 | 0.1827 | 0.1827 | 0.1822 | 1.82 | 1.82 |
| `tf-long-s6400-T1.0-C100` | 272 | 0.24412 | 0.2441 | 0.1790 | 0.1790 | 0.1761 | 1.77 | 1.77 |
| `tf-long-s9600-T1.0-C100` | 161 | 0.26458 | 0.2646 | 0.2051 | 0.2051 | 0.2024 | 2.10 | 2.10 |
| `tf-long-s12800-T1.0-C100` | 198 | 0.18342 | 0.1834 | 0.2099 | 0.2099 | 0.2111 | 2.04 | 2.04 |
| `tf-long-s16000-T1.0-C100` | 148 | 0.21887 | 0.2189 | 0.1896 | 0.1896 | 0.1883 | 1.90 | 1.90 |
| `noprefix-s800-T1.0-C100` | 173 | 0.25337 | 0.2534 | 0.2853 | 0.2853 | 0.2867 | 2.97 | 2.97 |
| `noprefix-s1600-T1.0-C100` | 296 | 0.23082 | 0.2308 | 0.2515 | 0.2515 | 0.2525 | 2.60 | 2.60 |
| `noprefix-s2400-T1.0-C100` | 185 | 0.35942 | 0.3594 | 0.2771 | 0.2771 | 0.2733 | 2.93 | 2.93 |
| `noprefix-s3200-T1.0-C100` | 161 | 0.32220 | 0.3222 | 0.3065 | 0.3065 | 0.3057 | 2.99 | 2.99 |
| `noprefix-s4000-T1.0-C100` | 148 | 0.34542 | 0.3454 | 0.2573 | 0.2573 | 0.2533 | 2.80 | 2.80 |
| `tf-s800-T0.8-C50` | 1 | 0.34112 | 0.3411 | 0.2751 | 0.2751 | 0.2721 | 2.85 | 2.85 |
| `tf-s800-T0.8-C100` | 272 | 0.30222 | 0.3022 | 0.3144 | 0.3144 | 0.3149 | 3.50 | 3.50 |
| `tf-s800-T1.0-C50` | 1 | 0.34018 | 0.3402 | 0.2365 | 0.2365 | 0.2318 | 2.41 | 2.41 |
| `tf-s800-T1.0-C100` | 1 | 0.30508 | 0.3051 | 0.2585 | 0.2585 | 0.2563 | 2.70 | 2.70 |
| `tf-s1600-T0.8-C50` | 272 | 0.31698 | 0.3170 | 0.2563 | 0.2563 | 0.2536 | 2.66 | 2.66 |
| `tf-s1600-T0.8-C100` | 272 | 0.32825 | 0.3282 | 0.2692 | 0.2692 | 0.2665 | 2.89 | 2.89 |
| `tf-s1600-T1.0-C50` | 296 | 0.28853 | 0.2885 | 0.2505 | 0.2505 | 0.2487 | 2.60 | 2.60 |
| `tf-s1600-T1.0-C100` | 296 | 0.28673 | 0.2867 | 0.2485 | 0.2485 | 0.2468 | 2.64 | 2.64 |
| `tf-s2400-T0.8-C50` | 370 | 0.27857 | 0.2786 | 0.2289 | 0.2289 | 0.2266 | 2.48 | 2.48 |
| `tf-s2400-T0.8-C100` | 296 | 0.27603 | 0.2760 | 0.2486 | 0.2486 | 0.2474 | 2.66 | 2.66 |
| `tf-s2400-T1.0-C50` | 173 | 0.33257 | 0.3326 | 0.2541 | 0.2541 | 0.2506 | 2.78 | 2.78 |
| `tf-s2400-T1.0-C100` | 185 | 0.31140 | 0.3114 | 0.2430 | 0.2430 | 0.2399 | 2.75 | 2.75 |
| `tf-s3200-T0.8-C50` | 296 | 0.31307 | 0.3131 | 0.2461 | 0.2461 | 0.2430 | 2.72 | 2.72 |
| `tf-s3200-T0.8-C100` | 161 | 0.27407 | 0.2741 | 0.2321 | 0.2321 | 0.2302 | 2.52 | 2.52 |
| `tf-s3200-T1.0-C50` | 173 | 0.31893 | 0.3189 | 0.2319 | 0.2319 | 0.2280 | 2.46 | 2.46 |
| `tf-s3200-T1.0-C100` | 161 | 0.28942 | 0.2894 | 0.2152 | 0.2152 | 0.2119 | 2.18 | 2.18 |
| `tf-s4000-T0.8-C50` | 148 | 0.31820 | 0.3182 | 0.2542 | 0.2542 | 0.2513 | 2.88 | 2.88 |
| `tf-s4000-T0.8-C100` | 370 | 0.33168 | 0.3317 | 0.2567 | 0.2567 | 0.2533 | 2.82 | 2.82 |
| `tf-s4000-T1.0-C50` | 222 | 0.32615 | 0.3261 | 0.2172 | 0.2172 | 0.2123 | 2.32 | 2.32 |
| `tf-s4000-T1.0-C100` | 185 | 0.32287 | 0.3229 | 0.2106 | 0.2106 | 0.2054 | 2.25 | 2.25 |
| `tf-seed2-s800-T1.0-C100` | 173 | 0.29398 | 0.2940 | 0.2951 | 0.2951 | 0.2952 | 3.18 | 3.18 |
| `tf-seed2-s1600-T1.0-C100` | 148 | 0.28013 | 0.2801 | 0.2543 | 0.2543 | 0.2532 | 2.68 | 2.68 |
| `tf-seed2-s2400-T1.0-C100` | 173 | 0.30308 | 0.3031 | 0.2412 | 0.2412 | 0.2384 | 2.55 | 2.55 |
| `tf-seed2-s3200-T1.0-C100` | 161 | 0.27575 | 0.2757 | 0.2317 | 0.2317 | 0.2297 | 2.46 | 2.46 |
| `tf-seed2-s4000-T1.0-C100` | 296 | 0.25178 | 0.2518 | 0.2343 | 0.2343 | 0.2335 | 2.41 | 2.41 |
| `tf-small-s800-T1.0-C100` | 370 | 0.29182 | 0.2918 | 0.2931 | 0.2931 | 0.2931 | 3.16 | 3.16 |
| `tf-small-s1600-T1.0-C100` | 1 | 0.31157 | 0.3116 | 0.2688 | 0.2688 | 0.2668 | 2.86 | 2.86 |
| `tf-small-s2400-T1.0-C100` | 1 | 0.33753 | 0.3375 | 0.2907 | 0.2907 | 0.2885 | 3.11 | 3.11 |
| `tf-small-s3200-T1.0-C100` | 272 | 0.28222 | 0.2822 | 0.2727 | 0.2727 | 0.2723 | 2.84 | 2.84 |
| `tf-small-s4000-T1.0-C100` | 296 | 0.30745 | 0.3074 | 0.2639 | 0.2639 | 0.2620 | 2.77 | 2.77 |
| `zi` | 1 | 0.29187 | 0.2919 | 0.2956 | 0.2956 | 0.2958 | 2.94 | 2.94 |
| `zi-opp` | 1 | 0.21725 | 0.2172 | 0.1846 | 0.1846 | 0.1831 | 1.50 | 1.50 |

Simulators whose stored score collapsed: 7 (`tf-s800-T0.8-C50`, `tf-s800-T1.0-C100`, `tf-s800-T1.0-C50`, `tf-small-s1600-T1.0-C100`, `tf-small-s2400-T1.0-C100`, `zi`, `zi-opp`). Among the other 35, the largest difference between exact and stored is 0.0e+00.

| Pair | Population | rho | Interval | Points | Clusters |
|---|---|---:|---|---:|---:|
| bits (1b) against LOB-Bench, `returns` repaired | all transformer variants | +0.72 | +0.47 to +0.87 | 40 |  |
| bits (1b) against LOB-Bench, `returns` repaired | all, checkpoints resampled whole | +0.72 | +0.48 to +0.87 | 40 | 25 |
| bits (1b) against LOB-Bench, `returns` repaired | spec grid | +0.68 | +0.24 to +0.90 | 20 |  |
| bits (1b) against LOB-Bench, `returns` repaired | spec grid, checkpoints resampled whole | +0.68 | +0.31 to +0.87 | 20 | 5 |
| bits (1a) against LOB-Bench, `returns` repaired | all transformer variants | +0.67 | +0.40 to +0.85 | 40 |  |
| bits (1a) against LOB-Bench, `returns` repaired | all, checkpoints resampled whole | +0.67 | +0.40 to +0.83 | 40 | 25 |
| bits (1a) against LOB-Bench, `returns` repaired | spec grid | +0.56 | +0.11 to +0.88 | 20 |  |
| bits (1a) against LOB-Bench, `returns` repaired | spec grid, checkpoints resampled whole | +0.56 | +0.03 to +0.79 | 20 | 5 |
| LOB-Bench against cost error, `returns` repaired | all transformer variants | +0.00 | -0.29 to +0.33 | 40 |  |
| LOB-Bench against cost error, `returns` repaired | all, checkpoints resampled whole | +0.00 | -0.32 to +0.46 | 40 | 25 |
| LOB-Bench against cost error, `returns` repaired | spec grid | -0.36 | -0.61 to +0.09 | 20 |  |
| LOB-Bench against cost error, `returns` repaired | spec grid, checkpoints resampled whole | -0.36 | -0.61 to +0.54 | 20 | 5 |
| LOB-Bench against cost error, `returns` repaired | with baselines | +0.03 | -0.25 to +0.32 | 42 |  |
| bits (1b) against LOB-Bench, `returns` left out | all transformer variants | +0.73 | +0.48 to +0.88 | 40 |  |
| bits (1b) against LOB-Bench, `returns` left out | all, checkpoints resampled whole | +0.73 | +0.49 to +0.87 | 40 | 25 |
| bits (1b) against LOB-Bench, `returns` left out | spec grid | +0.69 | +0.26 to +0.90 | 20 |  |
| bits (1b) against LOB-Bench, `returns` left out | spec grid, checkpoints resampled whole | +0.69 | +0.31 to +0.87 | 20 | 5 |
| bits (1a) against LOB-Bench, `returns` left out | all transformer variants | +0.68 | +0.42 to +0.86 | 40 |  |
| bits (1a) against LOB-Bench, `returns` left out | all, checkpoints resampled whole | +0.68 | +0.41 to +0.83 | 40 | 25 |
| bits (1a) against LOB-Bench, `returns` left out | spec grid | +0.58 | +0.12 to +0.89 | 20 |  |
| bits (1a) against LOB-Bench, `returns` left out | spec grid, checkpoints resampled whole | +0.58 | +0.03 to +0.79 | 20 | 5 |
| LOB-Bench against cost error, `returns` left out | all transformer variants | -0.02 | -0.31 to +0.32 | 40 |  |
| LOB-Bench against cost error, `returns` left out | all, checkpoints resampled whole | -0.02 | -0.34 to +0.45 | 40 | 25 |
| LOB-Bench against cost error, `returns` left out | spec grid | -0.38 | -0.63 to +0.07 | 20 |  |
| LOB-Bench against cost error, `returns` left out | spec grid, checkpoints resampled whole | -0.38 | -0.63 to +0.54 | 20 | 5 |
| LOB-Bench against cost error, `returns` left out | with baselines | +0.01 | -0.27 to +0.30 | 42 |  |

Temperature pairs with `returns` repaired: 10; LOB-Bench distance higher at 0.8 in 9; the two rulers move in the same direction in 9. Seed noise of the repaired mean L1: 0.0367.

## Exploratory (not in the list of `PREREG.md`; looked at 2026-11-24, after the scores were seen)

Descriptions without intervals. Every run except the seed pair is one training run.

Rank correlation of bits (1b) with the LOB-Bench mean L1 when one training run is left out:

| Run left out | Variants left | rho, score as registered | rho, `returns` repaired |
|---|---:|---:|---:|
| `long` | 35 | +0.63 | +0.63 |
| `noprefix` | 35 | +0.86 | +0.86 |
| `run1` | 20 | +0.68 | +0.68 |
| `seed2` | 35 | +0.71 | +0.71 |
| `small` | 35 | +0.66 | +0.66 |

Inside one training run (temperature 1.0, context 100, checkpoints in order of training step):

| Run | Bits (1b) per checkpoint | LOB-Bench mean L1 per checkpoint, as registered | rho over the checkpoints |
|---|---|---|---:|
| `long` | 7.207, 6.986, 6.880, 6.862, 6.876 | 0.1827, 0.1790, 0.2051, 0.2099, 0.1896 | -0.80 |
| `noprefix` | 8.675, 7.717, 7.362, 7.142, 7.009 | 0.2853, 0.2515, 0.2771, 0.3065, 0.2573 | +0.00 |
| `run1` | 8.717, 7.723, 7.361, 7.173, 7.057 | 0.2585, 0.2485, 0.2430, 0.2152, 0.2106 | +1.00 |
| `seed2` | 8.530, 7.709, 7.455, 7.169, 7.048 | 0.2951, 0.2543, 0.2412, 0.2317, 0.2343 | +0.90 |
| `small` | 9.624, 9.263, 9.039, 8.755, 8.603 | 0.2931, 0.2688, 0.2907, 0.2727, 0.2639 | +0.70 |

Where the zero-intelligence baselines sit among the transformer variants:

- Score as registered: the 40 variants span 0.1790 to 0.3144 (best: `tf-long-s6400-T1.0-C100`); `zi` is at 0.2956 and 38 variants are closer to real than it; `zi-opp` is at 0.1846 and 2 variants are closer to real than it; 14 variants are no further from the test day than the two most different real days are from each other.
- Score `returns` repaired: the 40 variants span 0.1790 to 0.3144 (best: `tf-long-s6400-T1.0-C100`); `zi` is at 0.2956 and 38 variants are closer to real than it; `zi-opp` is at 0.1846 and 2 variants are closer to real than it; 14 variants are no further from the test day than the two most different real days are from each other.

The spread in the exported books (share of book rows with a spread of one tick): real test-day windows 91.2 %; the 40 transformer variants 19.3 % to 67.2 %; `zi` 25.9 %; `zi-opp` 92.0 %. Rank correlation of that share with the mean L1: -0.80; with bits (1b): -0.45.

Which of the 23 statistics move with the mean (L1 of each statistic over the transformer variants, as stored):

| Statistic | rho with the mean L1 | rho with bits (1b) | Lowest variant | Highest variant | `zi` | `zi-opp` | Real against real, median |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ask_cancellation_depth` | +0.86 | +0.50 | 0.201 | 0.536 | 0.497 | 0.105 | 0.143 |
| `bid_cancellation_depth` | +0.83 | +0.45 | 0.210 | 0.504 | 0.483 | 0.074 | 0.114 |
| `limit_ask_order_depth` | +0.82 | +0.45 | 0.163 | 0.554 | 0.483 | 0.156 | 0.138 |
| `limit_bid_order_depth` | +0.81 | +0.46 | 0.170 | 0.536 | 0.483 | 0.130 | 0.130 |
| `spread` | +0.80 | +0.45 | 0.240 | 0.719 | 0.653 | 0.020 | 0.031 |
| `ofi` | +0.71 | +0.54 | 0.049 | 0.284 | 0.067 | 0.078 | 0.099 |
| `ofi_stay` | +0.71 | +0.54 | 0.048 | 0.285 | 0.068 | 0.077 | 0.098 |
| `ask_cancellation_levels` | +0.54 | +0.69 | 0.027 | 0.232 | 0.073 | 0.074 | 0.077 |
| `log_time_to_cancel` | +0.51 | +0.67 | 0.141 | 0.354 | 0.470 | 0.472 | 0.116 |
| `bid_cancellation_levels` | +0.46 | +0.54 | 0.023 | 0.261 | 0.039 | 0.039 | 0.076 |
| `returns` | +0.45 | +0.17 | 0.183 | 0.359 | 0.292 | 0.217 | 0.138 |
| `ask_volume_touch` | +0.45 | +0.56 | 0.123 | 0.500 | 0.554 | 0.361 | 0.292 |
| `orderbook_imbalance` | +0.44 | +0.51 | 0.048 | 0.144 | 0.107 | 0.102 | 0.098 |
| `vol_per_min` | +0.43 | +0.29 | 0.110 | 0.341 | 0.289 | 0.288 | 0.172 |
| `bid_volume` | +0.43 | +0.25 | 0.091 | 0.226 | 0.144 | 0.130 | 0.642 |
| `bid_volume_touch` | +0.39 | +0.53 | 0.115 | 0.416 | 0.541 | 0.345 | 0.254 |
| `limit_bid_order_levels` | +0.31 | +0.34 | 0.025 | 0.167 | 0.055 | 0.123 | 0.070 |
| `limit_ask_order_levels` | +0.20 | +0.21 | 0.021 | 0.197 | 0.083 | 0.146 | 0.073 |
| `ofi_up` | +0.17 | -0.09 | 0.103 | 0.393 | 0.237 | 0.229 | 0.330 |
| `ofi_down` | +0.17 | -0.07 | 0.140 | 0.468 | 0.291 | 0.198 | 0.245 |
| `log_inter_arrival_time` | +0.10 | +0.37 | 0.693 | 0.841 | 0.742 | 0.741 | 0.084 |
| `message_type_mix` | -0.01 | +0.10 | 0.002 | 0.052 | 0.019 | 0.016 | 0.008 |
| `ask_volume` | -0.07 | -0.07 | 0.089 | 0.204 | 0.128 | 0.123 | 0.610 |
