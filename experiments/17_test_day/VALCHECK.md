# Experiment 17: the proof on the validation day 2019-12-30

Made 2026-12-01 21:15:11 by `t17_valcheck.py`. This folder's whole path (raw file -> pack -> starts -> bundles -> sampling -> conversion -> scoring), run in the cloud on the validation day, against what the scorecard already has.

## 1. Pack, starts, real rows (compared in the cloud, `compare.json`)

- the pack of the 17 stocks made from the raw file: SHA-256 equal to the existing bundle's: True; every column of every stream equal: True
- the vendor-view pack: SHA-256 equal: True; every stream equal: True
- the starts: every field of all 3085 windows of the 17 stocks equal to the existing bundle's (and to the vendor bundle's): True
- the score bundle's streams (17 stocks, seven columns): equal: True
- the score bundle's real rows: 11940 of 12340 csv files byte for byte equal; INTC: 400 message files differ in the order-id column only, ids one to one, 0 differ otherwise, 0 missing
- verdict of the cloud comparison: PASSED

## 2. The floor sample's files

- 16 stocks other than INTC: 5770 of 5770 csv files have the SHA-256 of the laptop's files: all equal
- INTC: 200 of 400 equal (its existing files carry the exchange's order ids; this path renumbers them; see the score below)

## 3. Scores of this path against the existing score files

| label | stocks scored | stocks with all 23 L1 and 23 W1 values exactly equal | largest absolute difference in a stock's mean L1 | floors: existing | floors: this path |
|---|---:|---:|---:|---:|---:|
| `ctx2048_L_5d_2p_seed0` | 17 | 17 of 17 | 0.00e+00 | 2.1098 | 2.1098 |
| `ctx2048_L_5d_2p_tiltfit_seed1` | 17 | 17 of 17 | 0.00e+00 | 1.9787 | 1.9787 |
| `dbn_L_dec3d_seed0` | 17 | 17 of 17 | 0.00e+00 | 2.2270 | 2.2270 |
| `dbn_L_dec3d_tiltfit_seed1` | 17 | 17 of 17 | 0.00e+00 | 2.1196 | 2.1196 |
| `ladder_L_5d_2p_seed0` | 17 | 4 of 17 | 1.51e-03 | 2.2496 | 2.2454 |
| `ladder_L_5d_2p_tiltfit_seed0` | 17 | 16 of 17 | 0.00e+00 | 2.1301 | 2.1301 |
| `real_as_generated` | 17 | 1 of 1 (16 without an existing score) | 0.00e+00 | none | 0.0036 |
| `real_next400` | 17 | 16 of 17 | 0.00e+00 | 1.0000 | 1.0000 |

## 4. Rollouts against the existing ones, array for array (compared in the cloud)

- `ctx2048_L_5d_2p_seed0`: identical rollouts in 17 of 17 stocks
- `ctx2048_L_5d_2p_tiltfit_seed1`: identical rollouts in 17 of 17 stocks
- `dbn_L_dec3d_seed0`: identical rollouts in 17 of 17 stocks
- `dbn_L_dec3d_tiltfit_seed1`: identical rollouts in 17 of 17 stocks
- `ladder_L_5d_2p_seed0`: identical in 3 of 17 stocks; differing: AAPL: 1 of 200 rollouts; ADBE: 2 of 200 rollouts; AMZN: 5 of 200 rollouts; C: 1 of 200 rollouts; CSCO: 5 of 200 rollouts; INTC: 1 of 200 rollouts; MSFT: 1 of 200 rollouts; NIO: 2 of 200 rollouts; PTON: 2 of 132 rollouts; QQQ: 7 of 200 rollouts; ROKU: 5 of 200 rollouts; SIRI: 1 of 60 rollouts; SPY: 1 of 200 rollouts; TLT: 1 of 200 rollouts
- `ladder_L_5d_2p_tiltfit_seed0`: identical rollouts in 17 of 17 stocks

## 5. Bits per message, INTC, whole validation day

- `ctx2048_L_5d_2p`: this path 23.1617, stored in the checkpoint by the training job 23.1617 (749,489 messages)
- `dbn_L_dec3d`: this path 22.957, stored in the checkpoint by the training job 22.957 (749,489 messages)
- `ladder_L_5d_2p`: this path 23.4556, stored in the checkpoint by the training job 23.4556 (749,489 messages)

