# The three rulers, as measured

Made by `rulers/analyze.py` from the result files under `results/`. The rules are in `PREREG.md`.

Simulators with a LOB-Bench score: 44 (40 transformer variants from runs long, noprefix, run1, seed2, small; 20 in the course spec's grid). With a cost figure: 0.

## Points

| Simulator | Bits per message (1b, validation) | Bits (1a, checkpoint) | LOB-Bench mean L1 | In floor units | Mean abs. cost error (bps) | Invalid samples |
|---|---:|---:|---:|---:|---:|---:|
| `tf-long-s3200-T1.0-C100` | 7.207 | 7.201 | 0.1827 | 170.95 | n/a | 1.91 % |
| `tf-long-s6400-T1.0-C100` | 6.986 | 7.005 | 0.1790 | 213.97 | n/a | 1.13 % |
| `tf-long-s9600-T1.0-C100` | 6.880 | 6.941 | 0.2051 | 232.09 | n/a | 0.94 % |
| `tf-long-s12800-T1.0-C100` | 6.862 | 6.929 | 0.2099 | 161.48 | n/a | 1.78 % |
| `tf-long-s16000-T1.0-C100` | 6.876 | 6.922 | 0.1896 | 192.15 | n/a | 1.10 % |
| `noprefix-s800-T1.0-C100` | 8.675 | 8.432 | 0.2853 | 223.20 | n/a | 1.63 % |
| `noprefix-s1600-T1.0-C100` | 7.717 | 7.656 | 0.2515 | 203.23 | n/a | 1.09 % |
| `noprefix-s2400-T1.0-C100` | 7.362 | 7.298 | 0.2771 | 315.36 | n/a | 1.17 % |
| `noprefix-s3200-T1.0-C100` | 7.142 | 7.155 | 0.3065 | 283.06 | n/a | 0.74 % |
| `noprefix-s4000-T1.0-C100` | 7.009 | 7.051 | 0.2573 | 303.06 | n/a | 0.67 % |
| `tf-s800-T0.8-C50` | 8.576 | 8.434 | 0.2602 | 2.79 | n/a | 0.74 % |
| `tf-s800-T0.8-C100` | 8.941 | 8.434 | 0.3144 | 266.20 | n/a | 0.64 % |
| `tf-s800-T1.0-C50` | 8.393 | 8.434 | 0.2217 | 2.35 | n/a | 1.65 % |
| `tf-s800-T1.0-C100` | 8.717 | 8.434 | 0.2452 | 2.65 | n/a | 1.73 % |
| `tf-s1600-T0.8-C50` | 7.795 | 7.734 | 0.2563 | 278.19 | n/a | 0.37 % |
| `tf-s1600-T0.8-C100` | 7.918 | 7.734 | 0.2692 | 288.22 | n/a | 0.28 % |
| `tf-s1600-T1.0-C50` | 7.634 | 7.734 | 0.2505 | 253.41 | n/a | 0.84 % |
| `tf-s1600-T1.0-C100` | 7.723 | 7.734 | 0.2485 | 251.88 | n/a | 0.69 % |
| `tf-s2400-T0.8-C50` | 7.382 | 7.352 | 0.2289 | 244.63 | n/a | 0.62 % |
| `tf-s2400-T0.8-C100` | 7.507 | 7.352 | 0.2486 | 242.60 | n/a | 0.55 % |
| `tf-s2400-T1.0-C50` | 7.233 | 7.352 | 0.2541 | 291.86 | n/a | 1.12 % |
| `tf-s2400-T1.0-C100` | 7.361 | 7.352 | 0.2430 | 273.44 | n/a | 1.19 % |
| `tf-s3200-T0.8-C50` | 7.216 | 7.171 | 0.2461 | 274.86 | n/a | 0.88 % |
| `tf-s3200-T0.8-C100` | 7.362 | 7.171 | 0.2321 | 240.76 | n/a | 1.28 % |
| `tf-s3200-T1.0-C50` | 7.056 | 7.171 | 0.2319 | 279.69 | n/a | 1.11 % |
| `tf-s3200-T1.0-C100` | 7.173 | 7.171 | 0.2152 | 253.75 | n/a | 1.15 % |
| `tf-s4000-T0.8-C50` | 7.151 | 7.089 | 0.2542 | 279.47 | n/a | 0.75 % |
| `tf-s4000-T0.8-C100` | 7.261 | 7.089 | 0.2567 | 291.14 | n/a | 0.95 % |
| `tf-s4000-T1.0-C50` | 6.963 | 7.089 | 0.2172 | 285.82 | n/a | 1.33 % |
| `tf-s4000-T1.0-C100` | 7.057 | 7.089 | 0.2106 | 282.90 | n/a | 1.46 % |
| `tf-seed2-s800-T1.0-C100` | 8.530 | 8.288 | 0.2951 | 258.72 | n/a | 2.01 % |
| `tf-seed2-s1600-T1.0-C100` | 7.709 | 7.705 | 0.2543 | 246.19 | n/a | 1.21 % |
| `tf-seed2-s2400-T1.0-C100` | 7.455 | 7.390 | 0.2412 | 266.01 | n/a | 0.91 % |
| `tf-seed2-s3200-T1.0-C100` | 7.169 | 7.204 | 0.2317 | 242.16 | n/a | 0.93 % |
| `tf-seed2-s4000-T1.0-C100` | 7.048 | 7.069 | 0.2343 | 221.27 | n/a | 0.77 % |
| `tf-small-s800-T1.0-C100` | 9.624 | 9.319 | 0.2931 | 256.82 | n/a | 1.47 % |
| `tf-small-s1600-T1.0-C100` | 9.263 | 8.955 | 0.2552 | 2.81 | n/a | 1.39 % |
| `tf-small-s2400-T1.0-C100` | 9.039 | 8.684 | 0.2760 | 3.05 | n/a | 1.49 % |
| `tf-small-s3200-T1.0-C100` | 8.755 | 8.475 | 0.2727 | 248.15 | n/a | 1.90 % |
| `tf-small-s4000-T1.0-C100` | 8.603 | 8.304 | 0.2639 | 270.03 | n/a | 1.52 % |
| `fully-refills` | n/a | n/a | 1.0000 | n/a | n/a | n/a |
| `never-refills` | n/a | n/a | 1.0000 | n/a | n/a | n/a |
| `zi` | n/a | n/a | 0.2830 | 2.89 | n/a | n/a |
| `zi-opp` | n/a | n/a | 0.1752 | 1.49 | n/a | n/a |

For reading the LOB-Bench column: two real days differ from each other by a mean L1 of 0.1669 (median of the 10 day pairs of the noise floor; from 0.1164 to 0.2302).

## Rank correlations (Spearman, 95 % bootstrap interval)

| Pair | Population | rho | Interval | Points | Clusters |
|---|---|---:|---|---:|---:|
| bits (1b) against LOB-Bench | all transformer variants | +0.66 | +0.37 to +0.84 | 40 |  |
| bits (1b) against LOB-Bench | all, checkpoints resampled whole | +0.66 | +0.41 to +0.83 | 40 | 25 |
| bits (1b) against LOB-Bench | spec grid | +0.52 | +0.00 to +0.83 | 20 |  |
| bits (1b) against LOB-Bench | spec grid, checkpoints resampled whole | +0.52 | +0.21 to +0.78 | 20 | 5 |
| bits (1b) against cost error | all transformer variants | n/a | n/a | 0 |  |
| bits (1b) against cost error | all, checkpoints resampled whole | n/a | n/a | 0 |  |
| bits (1b) against cost error | spec grid | n/a | n/a | 0 |  |
| bits (1b) against cost error | spec grid, checkpoints resampled whole | n/a | n/a | 0 |  |
| LOB-Bench against cost error | all transformer variants | n/a | n/a | 0 |  |
| LOB-Bench against cost error | all, checkpoints resampled whole | n/a | n/a | 0 |  |
| LOB-Bench against cost error | spec grid | n/a | n/a | 0 |  |
| LOB-Bench against cost error | spec grid, checkpoints resampled whole | n/a | n/a | 0 |  |
| LOB-Bench against cost error | with baselines | n/a | n/a | 0 |  |
| bits (1a) against LOB-Bench | all transformer variants | +0.60 | +0.30 to +0.81 | 40 |  |
| bits (1a) against LOB-Bench | all, checkpoints resampled whole | +0.60 | +0.33 to +0.80 | 40 | 25 |
| bits (1a) against LOB-Bench | spec grid | +0.39 | -0.14 to +0.83 | 20 |  |
| bits (1a) against LOB-Bench | spec grid, checkpoints resampled whole | +0.39 | -0.01 to +0.70 | 20 | 5 |
| bits (1b, test day; secondary) against LOB-Bench | all transformer variants | +0.68 | +0.40 to +0.86 | 40 |  |
| bits (1b, test day; secondary) against LOB-Bench | all, checkpoints resampled whole | +0.68 | +0.44 to +0.85 | 40 | 25 |
| bits (1b, test day; secondary) against LOB-Bench | spec grid | +0.56 | -0.00 to +0.90 | 20 |  |
| bits (1b, test day; secondary) against LOB-Bench | spec grid, checkpoints resampled whole | +0.56 | +0.24 to +0.86 | 20 | 5 |

## Temperature 0.8 against 1.0 (pairs of the spec grid that differ in nothing else)

Pairs: 10. Bits per message higher at 0.8 in 10; LOB-Bench distance higher at 0.8 in 9; the two rulers move in the same direction in 9.

| Step | Context | Bits, 0.8 minus 1.0 | LOB-Bench L1, 0.8 minus 1.0 |
|---:|---:|---:|---:|
| 800 | 50 | +0.183 | +0.0386 |
| 800 | 100 | +0.223 | +0.0692 |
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
| 800 | -0.188 | 0.0499 | n/a |
| 1600 | -0.013 | 0.0058 | n/a |
| 2400 | 0.094 | -0.0018 | n/a |
| 3200 | -0.004 | 0.0164 | n/a |
| 4000 | -0.009 | 0.0237 | n/a |

Largest absolute difference: bits 0.188, LOB-Bench L1 0.0499, cost n/a.

Check of the codelength code against the training code: 30 variants at the trained context, largest relative difference 2.2e-07.

## Sensitivity: the `returns` statistic (added 2026-11-24, after the scores were seen)

Not part of the registered analysis above; see the addendum in `PREREG.md`. LOB-Bench bins a continuous statistic with numpy's Freedman-Diaconis rule on the pooled real and generated values. When the interquartile range of the pooled values is zero the rule gives one bin, both samples fall in one group and the stored L1 is about zero whatever the samples look like. For the project's `returns` statistic (mid-price change in ticks over 100 messages, mostly exactly zero) that happens for the simulators below, and for 9 of the 10 real-against-real day pairs that define its noise floor. "Exact" is the same L1 with every value that occurs as its own group; where the rule did give bins, exact and stored agree.

Real against real, exact: median 0.1381, from 0.0324 to 0.2084 over 10 day pairs (the stored floor median is 0.00005).

| Simulator | Bins the rule gave | `returns` L1 as stored | Exact | Mean L1 as registered | Mean L1, `returns` repaired | Mean L1 without `returns` | Floor units as stored | Floor units, repaired |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `tf-long-s3200-T1.0-C100` | 161 | 0.19457 | 0.1946 | 0.1827 | 0.1827 | 0.1822 | 170.95 | 1.82 |
| `tf-long-s6400-T1.0-C100` | 272 | 0.24412 | 0.2441 | 0.1790 | 0.1790 | 0.1761 | 213.97 | 1.77 |
| `tf-long-s9600-T1.0-C100` | 161 | 0.26458 | 0.2646 | 0.2051 | 0.2051 | 0.2024 | 232.09 | 2.10 |
| `tf-long-s12800-T1.0-C100` | 198 | 0.18342 | 0.1834 | 0.2099 | 0.2099 | 0.2111 | 161.48 | 2.04 |
| `tf-long-s16000-T1.0-C100` | 148 | 0.21887 | 0.2189 | 0.1896 | 0.1896 | 0.1883 | 192.15 | 1.90 |
| `noprefix-s800-T1.0-C100` | 173 | 0.25337 | 0.2534 | 0.2853 | 0.2853 | 0.2867 | 223.20 | 2.97 |
| `noprefix-s1600-T1.0-C100` | 296 | 0.23082 | 0.2308 | 0.2515 | 0.2515 | 0.2525 | 203.23 | 2.60 |
| `noprefix-s2400-T1.0-C100` | 185 | 0.35942 | 0.3594 | 0.2771 | 0.2771 | 0.2733 | 315.36 | 2.93 |
| `noprefix-s3200-T1.0-C100` | 161 | 0.32220 | 0.3222 | 0.3065 | 0.3065 | 0.3057 | 283.06 | 2.99 |
| `noprefix-s4000-T1.0-C100` | 148 | 0.34542 | 0.3454 | 0.2573 | 0.2573 | 0.2533 | 303.06 | 2.80 |
| `tf-s800-T0.8-C50` | 1 | 0.00005 | 0.3411 | 0.2602 | 0.2751 | 0.2721 | 2.79 | 2.85 |
| `tf-s800-T0.8-C100` | 272 | 0.30222 | 0.3022 | 0.3144 | 0.3144 | 0.3149 | 266.20 | 3.50 |
| `tf-s800-T1.0-C50` | 1 | 0.00005 | 0.3402 | 0.2217 | 0.2365 | 0.2318 | 2.35 | 2.41 |
| `tf-s800-T1.0-C100` | 1 | 0.00005 | 0.3051 | 0.2452 | 0.2585 | 0.2563 | 2.65 | 2.70 |
| `tf-s1600-T0.8-C50` | 272 | 0.31698 | 0.3170 | 0.2563 | 0.2563 | 0.2536 | 278.19 | 2.66 |
| `tf-s1600-T0.8-C100` | 272 | 0.32825 | 0.3282 | 0.2692 | 0.2692 | 0.2665 | 288.22 | 2.89 |
| `tf-s1600-T1.0-C50` | 296 | 0.28853 | 0.2885 | 0.2505 | 0.2505 | 0.2487 | 253.41 | 2.60 |
| `tf-s1600-T1.0-C100` | 296 | 0.28673 | 0.2867 | 0.2485 | 0.2485 | 0.2468 | 251.88 | 2.64 |
| `tf-s2400-T0.8-C50` | 370 | 0.27857 | 0.2786 | 0.2289 | 0.2289 | 0.2266 | 244.63 | 2.48 |
| `tf-s2400-T0.8-C100` | 296 | 0.27603 | 0.2760 | 0.2486 | 0.2486 | 0.2474 | 242.60 | 2.66 |
| `tf-s2400-T1.0-C50` | 173 | 0.33257 | 0.3326 | 0.2541 | 0.2541 | 0.2506 | 291.86 | 2.78 |
| `tf-s2400-T1.0-C100` | 185 | 0.31140 | 0.3114 | 0.2430 | 0.2430 | 0.2399 | 273.44 | 2.75 |
| `tf-s3200-T0.8-C50` | 296 | 0.31307 | 0.3131 | 0.2461 | 0.2461 | 0.2430 | 274.86 | 2.72 |
| `tf-s3200-T0.8-C100` | 161 | 0.27407 | 0.2741 | 0.2321 | 0.2321 | 0.2302 | 240.76 | 2.52 |
| `tf-s3200-T1.0-C50` | 173 | 0.31893 | 0.3189 | 0.2319 | 0.2319 | 0.2280 | 279.69 | 2.46 |
| `tf-s3200-T1.0-C100` | 161 | 0.28942 | 0.2894 | 0.2152 | 0.2152 | 0.2119 | 253.75 | 2.18 |
| `tf-s4000-T0.8-C50` | 148 | 0.31820 | 0.3182 | 0.2542 | 0.2542 | 0.2513 | 279.47 | 2.88 |
| `tf-s4000-T0.8-C100` | 370 | 0.33168 | 0.3317 | 0.2567 | 0.2567 | 0.2533 | 291.14 | 2.82 |
| `tf-s4000-T1.0-C50` | 222 | 0.32615 | 0.3261 | 0.2172 | 0.2172 | 0.2123 | 285.82 | 2.32 |
| `tf-s4000-T1.0-C100` | 185 | 0.32287 | 0.3229 | 0.2106 | 0.2106 | 0.2054 | 282.90 | 2.25 |
| `tf-seed2-s800-T1.0-C100` | 173 | 0.29398 | 0.2940 | 0.2951 | 0.2951 | 0.2952 | 258.72 | 3.18 |
| `tf-seed2-s1600-T1.0-C100` | 148 | 0.28013 | 0.2801 | 0.2543 | 0.2543 | 0.2532 | 246.19 | 2.68 |
| `tf-seed2-s2400-T1.0-C100` | 173 | 0.30308 | 0.3031 | 0.2412 | 0.2412 | 0.2384 | 266.01 | 2.55 |
| `tf-seed2-s3200-T1.0-C100` | 161 | 0.27575 | 0.2757 | 0.2317 | 0.2317 | 0.2297 | 242.16 | 2.46 |
| `tf-seed2-s4000-T1.0-C100` | 296 | 0.25178 | 0.2518 | 0.2343 | 0.2343 | 0.2335 | 221.27 | 2.41 |
| `tf-small-s800-T1.0-C100` | 370 | 0.29182 | 0.2918 | 0.2931 | 0.2931 | 0.2931 | 256.82 | 3.16 |
| `tf-small-s1600-T1.0-C100` | 1 | 0.00005 | 0.3116 | 0.2552 | 0.2688 | 0.2668 | 2.81 | 2.86 |
| `tf-small-s2400-T1.0-C100` | 1 | 0.00005 | 0.3375 | 0.2760 | 0.2907 | 0.2885 | 3.05 | 3.11 |
| `tf-small-s3200-T1.0-C100` | 272 | 0.28222 | 0.2822 | 0.2727 | 0.2727 | 0.2723 | 248.15 | 2.84 |
| `tf-small-s4000-T1.0-C100` | 296 | 0.30745 | 0.3074 | 0.2639 | 0.2639 | 0.2620 | 270.03 | 2.77 |
| `zi` | 1 | 0.00005 | 0.2919 | 0.2830 | 0.2956 | 0.2958 | 2.89 | 2.94 |
| `zi-opp` | 1 | 0.00007 | 0.2172 | 0.1752 | 0.1846 | 0.1831 | 1.49 | 1.50 |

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
| bits (1b) against LOB-Bench, `returns` left out | all transformer variants | +0.73 | +0.48 to +0.88 | 40 |  |
| bits (1b) against LOB-Bench, `returns` left out | all, checkpoints resampled whole | +0.73 | +0.49 to +0.87 | 40 | 25 |
| bits (1b) against LOB-Bench, `returns` left out | spec grid | +0.69 | +0.26 to +0.90 | 20 |  |
| bits (1b) against LOB-Bench, `returns` left out | spec grid, checkpoints resampled whole | +0.69 | +0.31 to +0.87 | 20 | 5 |
| bits (1a) against LOB-Bench, `returns` left out | all transformer variants | +0.68 | +0.42 to +0.86 | 40 |  |
| bits (1a) against LOB-Bench, `returns` left out | all, checkpoints resampled whole | +0.68 | +0.41 to +0.83 | 40 | 25 |
| bits (1a) against LOB-Bench, `returns` left out | spec grid | +0.58 | +0.12 to +0.89 | 20 |  |
| bits (1a) against LOB-Bench, `returns` left out | spec grid, checkpoints resampled whole | +0.58 | +0.03 to +0.79 | 20 | 5 |

Temperature pairs with `returns` repaired: 10; LOB-Bench distance higher at 0.8 in 9; the two rulers move in the same direction in 9. Seed noise of the repaired mean L1: 0.0367.

## Exploratory (not in the list of `PREREG.md`; looked at 2026-11-24, after the scores were seen)

Descriptions without intervals. Every run except the seed pair is one training run.

Rank correlation of bits (1b) with the LOB-Bench mean L1 when one training run is left out:

| Run left out | Variants left | rho, score as registered | rho, `returns` repaired |
|---|---:|---:|---:|
| `long` | 35 | +0.53 | +0.63 |
| `noprefix` | 35 | +0.80 | +0.86 |
| `run1` | 20 | +0.64 | +0.68 |
| `seed2` | 35 | +0.64 | +0.71 |
| `small` | 35 | +0.59 | +0.66 |

Inside one training run (temperature 1.0, context 100, checkpoints in order of training step):

| Run | Bits (1b) per checkpoint | LOB-Bench mean L1 per checkpoint, as registered | rho over the checkpoints |
|---|---|---|---:|
| `long` | 7.207, 6.986, 6.880, 6.862, 6.876 | 0.1827, 0.1790, 0.2051, 0.2099, 0.1896 | -0.80 |
| `noprefix` | 8.675, 7.717, 7.362, 7.142, 7.009 | 0.2853, 0.2515, 0.2771, 0.3065, 0.2573 | +0.00 |
| `run1` | 8.717, 7.723, 7.361, 7.173, 7.057 | 0.2452, 0.2485, 0.2430, 0.2152, 0.2106 | +0.90 |
| `seed2` | 8.530, 7.709, 7.455, 7.169, 7.048 | 0.2951, 0.2543, 0.2412, 0.2317, 0.2343 | +0.90 |
| `small` | 9.624, 9.263, 9.039, 8.755, 8.603 | 0.2931, 0.2552, 0.2760, 0.2727, 0.2639 | +0.40 |

Where the zero-intelligence baselines sit among the transformer variants:

- Score as registered: the 40 variants span 0.1790 to 0.3144 (best: `tf-long-s6400-T1.0-C100`); `zi` is at 0.2830 and 35 variants are closer to real than it; `zi-opp` is at 0.1752 and 0 variants are closer to real than it; 10 variants are no further from the test day than the two most different real days are from each other.
- Score `returns` repaired: the 40 variants span 0.1790 to 0.3144 (best: `tf-long-s6400-T1.0-C100`); `zi` is at 0.2956 and 38 variants are closer to real than it; `zi-opp` is at 0.1846 and 2 variants are closer to real than it; 14 variants are no further from the test day than the two most different real days are from each other.

The spread in the exported books (share of book rows with a spread of one tick): real test-day windows 91.2 %; the 40 transformer variants 19.3 % to 67.2 %; `zi` 25.9 %; `zi-opp` 92.0 %. Rank correlation of that share with the mean L1: -0.81; with bits (1b): -0.45.

Which of the 23 statistics move with the mean (L1 of each statistic over the transformer variants, as stored):

| Statistic | rho with the mean L1 | rho with bits (1b) | Lowest variant | Highest variant | `zi` | `zi-opp` | Real against real, median |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ask_cancellation_depth` | +0.87 | +0.50 | 0.201 | 0.536 | 0.497 | 0.105 | 0.143 |
| `bid_cancellation_depth` | +0.85 | +0.45 | 0.210 | 0.504 | 0.483 | 0.074 | 0.114 |
| `limit_ask_order_depth` | +0.84 | +0.45 | 0.163 | 0.554 | 0.483 | 0.156 | 0.138 |
| `limit_bid_order_depth` | +0.82 | +0.46 | 0.170 | 0.536 | 0.483 | 0.130 | 0.130 |
| `spread` | +0.81 | +0.45 | 0.240 | 0.719 | 0.653 | 0.020 | 0.031 |
| `ofi` | +0.69 | +0.54 | 0.049 | 0.284 | 0.067 | 0.078 | 0.099 |
| `ofi_stay` | +0.69 | +0.54 | 0.048 | 0.285 | 0.068 | 0.077 | 0.098 |
| `ask_cancellation_levels` | +0.51 | +0.69 | 0.027 | 0.232 | 0.073 | 0.074 | 0.077 |
| `log_time_to_cancel` | +0.47 | +0.67 | 0.141 | 0.354 | 0.470 | 0.472 | 0.116 |
| `vol_per_min` | +0.47 | +0.29 | 0.110 | 0.341 | 0.289 | 0.288 | 0.172 |
| `bid_volume` | +0.45 | +0.25 | 0.091 | 0.226 | 0.144 | 0.130 | 0.642 |
| `bid_cancellation_levels` | +0.45 | +0.54 | 0.023 | 0.261 | 0.039 | 0.039 | 0.076 |
| `orderbook_imbalance` | +0.39 | +0.51 | 0.048 | 0.144 | 0.107 | 0.102 | 0.098 |
| `ask_volume_touch` | +0.37 | +0.56 | 0.123 | 0.500 | 0.554 | 0.361 | 0.292 |
| `limit_bid_order_levels` | +0.35 | +0.34 | 0.025 | 0.167 | 0.055 | 0.123 | 0.070 |
| `bid_volume_touch` | +0.34 | +0.53 | 0.115 | 0.416 | 0.541 | 0.345 | 0.254 |
| `returns` | +0.30 | -0.23 | 0.000 | 0.359 | 0.000 | 0.000 | 0.000 |
| `ofi_down` | +0.23 | -0.07 | 0.140 | 0.468 | 0.291 | 0.198 | 0.245 |
| `limit_ask_order_levels` | +0.22 | +0.21 | 0.021 | 0.197 | 0.083 | 0.146 | 0.073 |
| `ofi_up` | +0.14 | -0.09 | 0.103 | 0.393 | 0.237 | 0.229 | 0.330 |
| `log_inter_arrival_time` | +0.08 | +0.37 | 0.693 | 0.841 | 0.742 | 0.741 | 0.084 |
| `message_type_mix` | -0.04 | +0.10 | 0.002 | 0.052 | 0.019 | 0.016 | 0.008 |
| `ask_volume` | -0.10 | -0.07 | 0.089 | 0.204 | 0.128 | 0.123 | 0.610 |
