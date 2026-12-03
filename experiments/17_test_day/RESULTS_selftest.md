# Experiment 17: SELF-TEST of t17_table.py on the existing validation-day scores (not a result of this experiment)

Made 2026-12-01 21:46:50 by `t17_table.py` from `data/test17/selftest/`; every number is in `results_selftest.json`. Scores are in floors (lower is better; 1.00 = as close to the real continuation as a second real sample of the same stock and day).

## 1. The day

Stocks with windows: 17 of 17.

| stock | starts, this day | starts, validation | rows 09:45 to 15:45, this day | validation | floor mean L1, this day | validation | real continuation through the converter, mean L1 | seconds spanned by 400 rows (median) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| INTC | 200 | 200 | 662733 | 662733 | 0.0555 | 0.0555 | 0.0002 | 8.9 |
| CSCO | 200 | 200 | 464964 | 464964 | 0.0517 | 0.0517 |  | 12.5 |
| MSFT | 200 | 200 | 1062727 | 1062727 | 0.0542 | 0.0542 |  | 7.0 |
| AAPL | 200 | 200 | 1328247 | 1328247 | 0.0568 | 0.0568 |  | 6.0 |
| AMZN | 200 | 200 | 422201 | 422201 | 0.0772 | 0.0772 |  | 19.5 |
| BKNG | 93 | 93 | 84371 | 84371 | 0.1125 | 0.1125 |  | 87.4 |
| SPY | 200 | 200 | 1843041 | 1843041 | 0.0508 | 0.0508 |  | 3.8 |
| QQQ | 200 | 200 | 1968069 | 1968069 | 0.0526 | 0.0526 |  | 3.3 |
| SIRI | 60 | 60 | 54428 | 54428 | 0.1199 | 0.1199 |  | 149.1 |
| NIO | 200 | 200 | 715770 | 715770 | 0.0600 | 0.0600 |  | 8.9 |
| TLT | 200 | 200 | 487728 | 487728 | 0.0505 | 0.0505 |  | 13.9 |
| C | 200 | 200 | 535901 | 535901 | 0.0459 | 0.0459 |  | 15.5 |
| ROKU | 200 | 200 | 397584 | 397584 | 0.0713 | 0.0713 |  | 21.4 |
| ADBE | 200 | 200 | 271732 | 271732 | 0.0605 | 0.0605 |  | 28.8 |
| COG | 200 | 200 | 191523 | 191523 | 0.0532 | 0.0532 |  | 42.4 |
| PTON | 132 | 132 | 119146 | 119146 | 0.0742 | 0.0742 |  | 68.8 |
| VIAC | 200 | 200 | 224234 | 224234 | 0.0573 | 0.0573 |  | 37.3 |

Mean of the floor's mean L1 over the stocks: 0.0649 this day, 0.0649 on the validation day (same stocks).

## 2. Every registered model

| model | validation, as trained | this day, as trained (seeds) | seed gap | validation, repaired | this day, repaired (seeds) | seed gap | tilt | INTC bits per message: validation, this day |
|---|---:|---|---:|---:|---|---:|---:|---|
| `ladder_M_5d_2p` | 2.493 | 2.493 (2.477, 2.510) | 0.032 | 2.370 | 2.370 (2.359, 2.382) | 0.023 |  |  |
| `ladder_L_5d_2p` | 2.242 | 2.242 (2.250, 2.234) | 0.015 | 2.132 | 2.132 (2.130, 2.135) | 0.005 |  | 23.4556, 23.4556 |
| `ladder_XL_5d_2p` | 2.348 | 2.348 (2.328, 2.367) | 0.039 | 2.116 | 2.116 (2.115, 2.117) | 0.002 |  |  |
| `ladder_XXL_5d_2p` | 2.232 | 2.232 (2.234, 2.229) | 0.006 | 2.058 | 2.058 (2.059, 2.057) | 0.002 |  |  |
| `ladder_H_5d_2p` | 2.293 | 2.293 (2.276, 2.310) | 0.035 | 2.068 | 2.068 (2.078, 2.057) | 0.021 |  |  |
| `ctx2048_M_5d_2p` | 2.226 | 2.226 (2.220, 2.231) | 0.010 | 2.054 | 2.054 (2.036, 2.072) | 0.036 |  |  |
| `ctx2048_L_5d_2p` | 2.106 | 2.106 (2.110, 2.101) | 0.009 | 1.983 | 1.983 (1.987, 1.979) | 0.008 |  | 23.1617, 23.1617 |
| `data_L_panel_eqsteps` | 2.686 | 2.686 (2.676, 2.697) | 0.021 | 2.541 | 2.541 (2.530, 2.553) | 0.023 |  |  |
| `dbn_L_old3d` | 2.349 | 2.349 (2.353, 2.344) | 0.009 | 2.180 | 2.180 (2.182, 2.177) | 0.005 |  |  |
| `dbn_L_dec3d` | 2.228 | 2.228 (2.227, 2.228) | 0.001 | 2.129 | 2.129 (2.138, 2.120) | 0.018 |  | 22.957, 22.957 |
| `std_L_c2048_dec8` (conditional) |  | not evaluated | |  | not evaluated | | | |
| `std_XXL_c2048_13d` (conditional) |  | not evaluated | |  | not evaluated | | | |
| `std_XXL_c8192_13d` (conditional) |  | not evaluated | |  | not evaluated | | | |

Validation scores are the existing ones (`data/sim12`), by the same formula over the same stocks.

## 3. The registered questions, by the registered rule

- (a) as trained: L 2.242, XL 2.348, XXL 2.232, H 2.293; range 0.116; thresholds 0.120 to 0.120; no pair differs by the rule: FLAT.
- (a) repaired: L 2.132, XL 2.116, XXL 2.058, H 2.068; range 0.075; thresholds 0.040 to 0.043; pairs that differ by the rule: ladder_L_5d_2p minus ladder_XXL_5d_2p = +0.075 (threshold 0.040); ladder_L_5d_2p minus ladder_H_5d_2p = +0.065 (threshold 0.043); ladder_XL_5d_2p minus ladder_XXL_5d_2p = +0.058 (threshold 0.040); ladder_XL_5d_2p minus ladder_H_5d_2p = +0.048 (threshold 0.043): NOT flat.
- (b) 7.6 M, as trained: `ctx2048_M_5d_2p` 2.226 against `ladder_M_5d_2p` 2.493; difference -0.268, threshold 0.120: `ctx2048_M_5d_2p` is better by the rule.
- (b) 7.6 M, repaired: `ctx2048_M_5d_2p` 2.054 against `ladder_M_5d_2p` 2.370; difference -0.316, threshold 0.073: `ctx2048_M_5d_2p` is better by the rule.
- (b) 31 M, as trained: `ctx2048_L_5d_2p` 2.106 against `ladder_L_5d_2p` 2.242; difference -0.136, threshold 0.120: `ctx2048_L_5d_2p` is better by the rule.
- (b) 31 M, repaired: `ctx2048_L_5d_2p` 1.983 against `ladder_L_5d_2p` 2.132; difference -0.150, threshold 0.040: `ctx2048_L_5d_2p` is better by the rule.
- (c) as trained: `ladder_L_5d_2p` 2.242 against `data_L_panel_eqsteps` 2.686; difference -0.445, threshold 0.120: `ladder_L_5d_2p` is better by the rule.
- (c) repaired: `ladder_L_5d_2p` 2.132 against `data_L_panel_eqsteps` 2.541; difference -0.409, threshold 0.045: `ladder_L_5d_2p` is better by the rule.
- (d) as trained: `dbn_L_dec3d` 2.228 against `dbn_L_old3d` 2.349; difference -0.121, threshold 0.120: `dbn_L_dec3d` is better by the rule.
- (d) repaired: `dbn_L_dec3d` 2.129 against `dbn_L_old3d` 2.180; difference -0.051, threshold 0.040: `dbn_L_dec3d` is better by the rule.
- (e) main list, 10 models: the repair improves the score by the rule in 8; the repaired score is lower in 10; mean of (as trained minus repaired) +0.157 floors. Per model: `ladder_M_5d_2p` +0.123 (threshold 0.120, passes); `ladder_L_5d_2p` +0.109 (threshold 0.120); `ladder_XL_5d_2p` +0.232 (threshold 0.120, passes); `ladder_XXL_5d_2p` +0.174 (threshold 0.120, passes); `ladder_H_5d_2p` +0.225 (threshold 0.120, passes); `ctx2048_M_5d_2p` +0.172 (threshold 0.120, passes); `ctx2048_L_5d_2p` +0.123 (threshold 0.120, passes); `data_L_panel_eqsteps` +0.145 (threshold 0.120, passes); `dbn_L_old3d` +0.169 (threshold 0.120, passes); `dbn_L_dec3d` +0.099 (threshold 0.120).

## 4. What the rollouts recorded

0 model labels scored. Every one records the registered checkpoint, the registered tilt (0 as trained), the day, no window with a shortened start, no forced add and no stock that failed in scoring.
