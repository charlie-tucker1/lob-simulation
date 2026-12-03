# Experiment 17: the test day 2020-01-30

Made 2026-12-01 23:16:07 by `t17_table.py` from `data/test17/test/`; every number is in `results.json`. Scores are in floors (lower is better; 1.00 = as close to the real continuation as a second real sample of the same stock and day).

## 1. The day

Stocks with windows: 17 of 17.

| stock | starts, this day | starts, validation | rows 09:45 to 15:45, this day | validation | floor mean L1, this day | validation | real continuation through the converter, mean L1 | seconds spanned by 400 rows (median) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| INTC | 200 | 200 | 1517200 | 662733 | 0.0512 | 0.0555 | 0.0002 | 4.8 |
| CSCO | 200 | 200 | 1024178 | 464964 | 0.0581 | 0.0517 | 0.0001 | 7.3 |
| MSFT | 200 | 200 | 1601919 | 1062727 | 0.0556 | 0.0542 | 0.0001 | 4.9 |
| AAPL | 200 | 200 | 1831538 | 1328247 | 0.0522 | 0.0568 | 0.0002 | 4.1 |
| AMZN | 200 | 200 | 459757 | 422201 | 0.0731 | 0.0772 | 0.0004 | 18.0 |
| BKNG | 200 | 93 | 269405 | 84371 | 0.1003 | 0.1125 | 0.0006 | 24.4 |
| SPY | 200 | 200 | 3958776 | 1843041 | 0.0506 | 0.0508 | 0.0002 | 2.1 |
| QQQ | 200 | 200 | 3897606 | 1968069 | 0.0409 | 0.0526 | 0.0002 | 1.8 |
| SIRI | 171 | 60 | 154220 | 54428 | 0.0777 | 0.1199 | 0.0000 | 48.6 |
| NIO | 122 | 200 | 110055 | 715770 | 0.0663 | 0.0600 | 0.0001 | 60.1 |
| TLT | 200 | 200 | 1300379 | 487728 | 0.0570 | 0.0505 | 0.0003 | 5.9 |
| C | 200 | 200 | 698582 | 535901 | 0.0436 | 0.0459 | 0.0001 | 11.5 |
| ROKU | 200 | 200 | 373243 | 397584 | 0.0733 | 0.0713 | 0.0003 | 21.1 |
| ADBE | 200 | 200 | 367440 | 271732 | 0.0576 | 0.0605 | 0.0004 | 21.1 |
| COG | 200 | 200 | 220384 | 191523 | 0.0549 | 0.0532 | 0.0001 | 33.5 |
| PTON | 85 | 132 | 76824 | 119146 | 0.0803 | 0.0742 | 0.0002 | 100.9 |
| VIAC | 200 | 200 | 449935 | 224234 | 0.0539 | 0.0573 | 0.0001 | 17.7 |

Mean of the floor's mean L1 over the stocks: 0.0616 this day, 0.0649 on the validation day (same stocks).

## 2. Every registered model

| model | validation, as trained | this day, as trained (seeds) | seed gap | validation, repaired | this day, repaired (seeds) | seed gap | tilt | INTC bits per message: validation, this day |
|---|---:|---|---:|---:|---|---:|---:|---|
| `ladder_M_5d_2p` | 2.493 | 2.514 (2.517, 2.511) | 0.007 | 2.370 | 2.404 (2.398, 2.411) | 0.013 | 0.056 | 23.9415, 23.5816 |
| `ladder_L_5d_2p` | 2.242 | 2.289 (2.281, 2.297) | 0.016 | 2.132 | 2.250 (2.241, 2.259) | 0.018 | 0.044 | 23.4556, 23.1813 |
| `ladder_XL_5d_2p` | 2.348 | 2.324 (2.313, 2.335) | 0.022 | 2.116 | 2.232 (2.206, 2.258) | 0.052 | 0.069 | 23.2916, 22.9183 |
| `ladder_XXL_5d_2p` | 2.232 | 2.236 (2.239, 2.233) | 0.006 | 2.058 | 2.202 (2.188, 2.215) | 0.027 | 0.056 | 23.1888, 22.8389 |
| `ladder_H_5d_2p` | 2.293 | 2.290 (2.299, 2.281) | 0.019 | 2.068 | 2.213 (2.213, 2.214) | 0.002 | 0.061 | 23.0922, 22.781 |
| `ctx2048_M_5d_2p` | 2.226 | 2.259 (2.261, 2.257) | 0.004 | 2.054 | 2.136 (2.141, 2.131) | 0.010 | 0.05 | 23.7838, 23.373 |
| `ctx2048_L_5d_2p` | 2.106 | 2.167 (2.161, 2.172) | 0.011 | 1.983 | 2.104 (2.115, 2.093) | 0.022 | 0.074 | 23.1617, 22.8429 |
| `data_L_panel_eqsteps` | 2.686 | 2.637 (2.636, 2.639) | 0.003 | 2.541 | 2.608 (2.601, 2.614) over 16 stocks, without CSCO; validation over the same 2.598 | 0.013 | 0.046 | 24.3401, 23.457 |
| `dbn_L_old3d` | 2.349 | 2.341 (2.352, 2.330) | 0.022 | 2.180 | 2.289 (2.297, 2.280) | 0.017 | 0.049 | 23.5952, 23.1525 |
| `dbn_L_dec3d` | 2.228 | 2.472 (2.452, 2.492) | 0.041 | 2.129 | 2.410 (2.417, 2.404) | 0.013 | 0.045 | 22.957, 22.9819 |
| `std_L_c2048_dec8` (conditional) | 1.993 | 2.115 (2.127, 2.104) | 0.023 | 1.874 | 2.091 (2.117, 2.064) | 0.053 | 0.058 | 22.7185, 22.6598 |
| `std_XXL_c2048_13d` (conditional) |  | not evaluated | |  | not evaluated | | | |
| `std_XXL_c8192_13d` (conditional) |  | not evaluated | |  | not evaluated | | | |

Validation scores are the existing ones (`data/sim12`), by the same formula over the same stocks.

## 3. The registered questions, by the registered rule

- (a) as trained: L 2.289, XL 2.324, XXL 2.236, H 2.290; range 0.088; thresholds 0.120 to 0.120; no pair differs by the rule: FLAT.
- (a) repaired: L 2.250, XL 2.232, XXL 2.202, H 2.213; range 0.048; thresholds 0.040 to 0.104; no pair differs by the rule: FLAT.
- (b) 7.6 M, as trained: `ctx2048_M_5d_2p` 2.259 against `ladder_M_5d_2p` 2.514; difference -0.255, threshold 0.120: `ctx2048_M_5d_2p` is better by the rule.
- (b) 7.6 M, repaired: `ctx2048_M_5d_2p` 2.136 against `ladder_M_5d_2p` 2.404; difference -0.268, threshold 0.040: `ctx2048_M_5d_2p` is better by the rule.
- (b) 31 M, as trained: `ctx2048_L_5d_2p` 2.167 against `ladder_L_5d_2p` 2.289; difference -0.122, threshold 0.120: `ctx2048_L_5d_2p` is better by the rule.
- (b) 31 M, repaired: `ctx2048_L_5d_2p` 2.104 against `ladder_L_5d_2p` 2.250; difference -0.146, threshold 0.044: `ctx2048_L_5d_2p` is better by the rule.
- (c) as trained: `ladder_L_5d_2p` 2.289 against `data_L_panel_eqsteps` 2.637; difference -0.348, threshold 0.120: `ladder_L_5d_2p` is better by the rule.
- (c) repaired (over 16 stocks, without CSCO): `ladder_L_5d_2p` 2.278 against `data_L_panel_eqsteps` 2.608; difference -0.330, threshold 0.049: `ladder_L_5d_2p` is better by the rule.
- (d) as trained: `dbn_L_dec3d` 2.472 against `dbn_L_old3d` 2.341; difference +0.131, threshold 0.120: `dbn_L_old3d` is better by the rule.
- (d) repaired: `dbn_L_dec3d` 2.410 against `dbn_L_old3d` 2.289; difference +0.121, threshold 0.040: `dbn_L_old3d` is better by the rule.
- (e) main list, 10 models: the repair improves the score by the rule in 1; the repaired score is lower in 10; mean of (as trained minus repaired) +0.071 floors. Per model: `ladder_M_5d_2p` +0.110 (threshold 0.120); `ladder_L_5d_2p` +0.039 (threshold 0.120); `ladder_XL_5d_2p` +0.092 (threshold 0.120); `ladder_XXL_5d_2p` +0.034 (threshold 0.120); `ladder_H_5d_2p` +0.077 (threshold 0.120); `ctx2048_M_5d_2p` +0.122 (threshold 0.120, passes); `ctx2048_L_5d_2p` +0.062 (threshold 0.120); `data_L_panel_eqsteps` +0.060 (threshold 0.120; over 16 stocks, without CSCO); `dbn_L_old3d` +0.052 (threshold 0.120); `dbn_L_dec3d` +0.062 (threshold 0.120); `std_L_c2048_dec8` +0.025 (threshold 0.120).

## 4. What the rollouts recorded

44 model labels scored. Notes:
- `ladder_L_5d_2p_seed0`: forced adds 1
- `ladder_XL_5d_2p_seed0`: forced adds 2
- `ladder_XL_5d_2p_seed1`: forced adds 2
- `ladder_XL_5d_2p_tiltfit_seed1`: forced adds 1
- `ladder_XXL_5d_2p_seed0`: forced adds 2
- `ladder_XXL_5d_2p_seed1`: forced adds 6
- `ladder_XXL_5d_2p_tiltfit_seed0`: forced adds 1
- `ladder_XXL_5d_2p_tiltfit_seed1`: forced adds 5
- `ladder_H_5d_2p_seed0`: forced adds 1
- `ladder_H_5d_2p_seed1`: forced adds 5
- `ladder_H_5d_2p_tiltfit_seed0`: forced adds 2
- `ladder_H_5d_2p_tiltfit_seed1`: forced adds 1
- `ctx2048_L_5d_2p_tiltfit_seed1`: forced adds 1
- `data_L_panel_eqsteps_seed0`: forced adds 1
- `data_L_panel_eqsteps_tiltfit_seed0`: forced adds 1
- `data_L_panel_eqsteps_tiltfit_seed1`: forced adds 2
- `std_L_c2048_dec8_tiltfit_seed0`: forced adds 1
- `std_L_c2048_dec8_tiltfit_seed1`: forced adds 1
