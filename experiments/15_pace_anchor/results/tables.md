# experiments/15_pace_anchor: tables

Made 2026-12-02 00:52:36 by collect.py from results/results.json. Missing cells: not measured (yet).

## Summary (main set of the long scorecard: 14 stocks, 859 starts; depths 0 / 2,000 / 4,000 / 8,000 messages already generated)

Bits: INTC whole validation day. Clock: simulated / real time of the block's 400 messages (1 = real). Floors: distance from real (1 = a second real sample). 400: the 400-message scorecard in floors (17 stocks, two sampler seeds).

| run | sampler | bits | clock | floors | 400 |
|---|---|---:|---|---|---:|
| reference (no anchor, no noise) | as trained | 23.784 | 0.45 / 0.17 / 0.13 / 0.15 | 1.64 / 2.38 / 2.67 / 3.13 | 2.23 |
| reference (no anchor, no noise) | + constant tilt fitted on a train day | 23.784 | 1.13 / 2.91 / 5.54 / 10.55 | 1.48 / 2.37 / 2.83 / 3.63 | - |
| A: anchor + pace noise (warp) | as trained | 23.812 | 0.46 / 0.20 / 0.19 / 0.22 | 1.58 / 2.28 / 2.51 / 2.96 | 2.15 |
| A: anchor + pace noise (warp) | + anchor governor (feedback through the anchor) | 23.812 | 1.15 / 1.29 / 1.37 / 1.39 | 1.48 / 2.16 / 2.37 / 2.60 | - |
| A2: anchor + pace noise (integer shift of every gap) | as trained | 23.803 | 0.50 / 0.32 / 0.29 / 0.27 | 1.56 / 2.32 / 2.55 / 2.76 | 2.11 |
| A2: anchor + pace noise (integer shift of every gap) | + constant tilt fitted on a train day | 23.803 | 1.17 / 1.33 / 1.40 / 1.56 | 1.47 / 2.30 / 2.54 / 2.86 | 2.02 |
| A2: anchor + pace noise (integer shift of every gap) | + anchor offset fitted on a train day | 23.803 | 1.19 / 1.74 / 1.66 / 1.67 | 1.46 / 2.18 / 2.49 / 2.90 | 1.99 |
| A2: anchor + pace noise (integer shift of every gap) | + anchor governor (feedback through the anchor) | 23.803 | 1.27 / 1.40 / 1.29 / 1.16 | 1.46 / 2.24 / 2.61 / 3.04 | - |
| B: anchor only | as trained | 23.758 | 0.42 / 0.16 / 0.14 / 0.12 | 1.57 / 2.32 / 2.53 / 2.68 | 2.18 |
| B: anchor only | + constant tilt fitted on a train day | 23.758 | 1.09 / 1.56 / 1.73 / 2.03 | 1.46 / 2.23 / 2.52 / 3.05 | 2.04 |
| B: anchor only | + anchor offset fitted on a train day | 23.758 | 1.22 / 1.56 / 1.27 / 1.15 | 1.51 / 2.27 / 2.63 / 3.07 | 2.08 |
| B: anchor only | + anchor governor (feedback through the anchor) | 23.758 | 1.19 / 1.12 / 0.94 / 0.97 | 1.56 / 2.36 / 2.82 / 3.43 | - |
| C: pace noise (warp) only | as trained | 23.801 | 0.42 / 0.21 / 0.20 / 0.37 | 1.62 / 2.44 / 2.87 / 3.45 | 2.19 |
| C: pace noise (warp) only | + constant tilt fitted on a train day | 23.801 | 1.12 / 1.79 / 3.10 / 4.33 | 1.49 / 2.46 / 3.16 / 3.98 | 2.05 |
| H (added): anchor + slow gaps censored | as trained | 23.875 | 0.43 / 0.19 / 0.19 / 0.17 | 1.60 / 2.47 / 2.66 / 2.97 | 2.22 |
| H (added): anchor + slow gaps censored | + constant tilt fitted on a train day | 23.875 | 1.15 / 1.74 / 1.92 / 2.36 | 1.52 / 2.36 / 2.72 / 3.25 | 2.05 |
| H (added): anchor + slow gaps censored | + anchor governor (feedback through the anchor) | 23.875 | 1.24 / 1.48 / 1.46 / 1.42 | 1.55 / 2.31 / 2.55 / 2.76 | - |
| H0 (added): slow gaps censored, no anchor | as trained | 23.866 | 0.49 / 0.17 / 0.22 / 0.24 | 1.63 / 2.54 / 2.83 / 3.24 | 2.20 |
| H0 (added): slow gaps censored, no anchor | + constant tilt fitted on a train day | 23.866 | 1.27 / 4.52 / 8.78 / 10.80 | 1.51 / 2.53 / 3.15 / 3.89 | 2.06 |
| H1 (added): anchor + every gap's length censored | as trained | 24.242 | 0.68 / 0.50 / 0.53 / 0.65 | 1.53 / 2.17 / 2.37 / 2.61 | 2.09 |
| H1 (added): anchor + every gap's length censored | + constant tilt fitted on a train day | 24.242 | 1.05 / 0.86 / 0.93 / 1.06 | 1.52 / 2.16 / 2.34 / 2.61 | 2.07 |
| H1 (added): anchor + every gap's length censored | + anchor offset fitted on a train day | 24.242 | 0.97 / 0.95 / 0.93 / 1.10 | 1.51 / 2.11 / 2.35 / 2.53 | 2.05 |
| H1 (added): anchor + every gap's length censored | + anchor governor (feedback through the anchor) | 24.242 | 1.17 / 1.84 / 3.77 / 3.13 | 1.49 / 2.17 / 2.51 / 3.03 | - |
| G (added): forward pace as a goal input; its bits are NOT a codelength | as trained | 23.738 | 0.50 / 0.35 / 0.29 / 0.26 | 1.54 / 2.17 / 2.38 / 2.58 | 2.08 |
| G (added): forward pace as a goal input; its bits are NOT a codelength | + anchor governor (feedback through the anchor) | 23.738 | 1.08 / 1.05 / 0.94 / 0.91 | 1.46 / 2.10 / 2.41 / 2.71 | - |
| A again, training seed 1 | as trained | 23.810 | 0.50 / 0.32 / 0.34 / 0.43 | 1.60 / 2.33 / 2.72 / 3.10 | 2.13 |
| H again, training seed 1 | as trained | 23.889 | 0.39 / 0.22 / 0.23 / 0.21 | 1.53 / 2.19 / 2.45 / 2.67 | 2.10 |

## Bits per message (validation day 2019-12-30; ideal codelength, frozen weights, bf16)

| run | INTC whole day | of which time group | time-octave slot | panel spans (kept weights) | parameters | training s |
|---|---:|---:|---:|---:|---:|---:|
| reference (no anchor, no noise) `ctx2048_M_5d_2p` | 23.784 | 18.890 | 2.957 | 16.229 | 7,566,838 | 6188 |
| A: anchor + pace noise (warp) `pace_A` | 23.812 | 18.901 | 2.965 | 16.271 | 7,571,190 | 6742 |
| A2: anchor + pace noise (integer shift of every gap) `pace_A2` | 23.803 | 18.913 | 2.980 | 16.298 | 7,571,190 | 6705 |
| B: anchor only `pace_B` | 23.758 | 18.880 | 2.951 | 16.230 | 7,571,190 | 6218 |
| C: pace noise (warp) only `pace_C` | 23.801 | 18.883 | 2.951 | 16.262 | 7,566,838 | 6957 |
| H (added): anchor + slow gaps censored `pace_H` | 23.875 | 18.937 | 2.998 | 16.377 | 7,571,190 | 6325 |
| H0 (added): slow gaps censored, no anchor `pace_H0` | 23.866 | 18.923 | 2.987 | 16.360 | 7,566,838 | 6248 |
| H1 (added): anchor + every gap's length censored `pace_H1` | 24.242 | 19.155 | 3.182 | 16.793 | 7,571,190 | 6354 |
| G (added): forward pace as a goal input; its bits are NOT a codelength `pace_G` | 23.738 | 18.875 | 2.946 | 16.240 | 7,571,190 | 6302 |
| A again, training seed 1 `pace_A_s1` | 23.810 | 18.898 | 2.965 | 16.292 | 7,571,190 | 6679 |
| H again, training seed 1 `pace_H_s1` | 23.889 | 18.934 | 2.990 | 16.366 | 7,571,190 | 6261 |
| the reference's recipe again, training seed 1 (no anchor, no noise) `pace_R_s1` | 23.777 | 18.893 | 2.959 | 16.223 | 7,566,838 | 6206 |
| B again, training seed 1 `pace_B_s1` | 23.768 | 18.886 | 2.956 | 16.248 | 7,571,190 | 6440 |
| H1 again, training seed 1 `pace_H1_s1` | 24.279 | 19.172 | 3.192 | 16.788 | 7,571,190 | 6443 |

## Long rollouts, main set: distance from real in floors, by messages already generated

| run | sampler | 0 | 2,000 | 4,000 | 8,000 |
|---|---|---:|---:|---:|---:|
| reference (no anchor, no noise) | as trained (existing scores of experiments/14_long_scorecard) | 1.64 | 2.38 | 2.67 | 3.13 |
| reference (no anchor, no noise) | as trained (as scored here) | 1.64 | 2.38 | 2.67 | 3.13 |
| reference (no anchor, no noise) | + constant tilt fitted on a train day (existing scores of experiments/14_long_scorecard) | 1.48 | 2.37 | 2.83 | 3.63 |
| A: anchor + pace noise (warp) | as trained | 1.58 | 2.28 | 2.51 | 2.96 |
| A: anchor + pace noise (warp) | + anchor governor (feedback through the anchor) | 1.48 | 2.16 | 2.37 | 2.60 |
| A2: anchor + pace noise (integer shift of every gap) | as trained | 1.56 | 2.32 | 2.55 | 2.76 |
| A2: anchor + pace noise (integer shift of every gap) | + constant tilt fitted on a train day | 1.47 | 2.30 | 2.54 | 2.86 |
| A2: anchor + pace noise (integer shift of every gap) | + anchor offset fitted on a train day | 1.46 | 2.18 | 2.49 | 2.90 |
| A2: anchor + pace noise (integer shift of every gap) | + anchor governor (feedback through the anchor) | 1.46 | 2.24 | 2.61 | 3.04 |
| B: anchor only | as trained | 1.57 | 2.32 | 2.53 | 2.68 |
| B: anchor only | + constant tilt fitted on a train day | 1.46 | 2.23 | 2.52 | 3.05 |
| B: anchor only | + anchor offset fitted on a train day | 1.51 | 2.27 | 2.63 | 3.07 |
| B: anchor only | + anchor governor (feedback through the anchor) | 1.56 | 2.36 | 2.82 | 3.43 |
| C: pace noise (warp) only | as trained | 1.62 | 2.44 | 2.87 | 3.45 |
| C: pace noise (warp) only | + constant tilt fitted on a train day | 1.49 | 2.46 | 3.16 | 3.98 |
| H (added): anchor + slow gaps censored | as trained | 1.60 | 2.47 | 2.66 | 2.97 |
| H (added): anchor + slow gaps censored | + constant tilt fitted on a train day | 1.52 | 2.36 | 2.72 | 3.25 |
| H (added): anchor + slow gaps censored | + anchor governor (feedback through the anchor) | 1.55 | 2.31 | 2.55 | 2.76 |
| H0 (added): slow gaps censored, no anchor | as trained | 1.63 | 2.54 | 2.83 | 3.24 |
| H0 (added): slow gaps censored, no anchor | + constant tilt fitted on a train day | 1.51 | 2.53 | 3.15 | 3.89 |
| H1 (added): anchor + every gap's length censored | as trained | 1.53 | 2.17 | 2.37 | 2.61 |
| H1 (added): anchor + every gap's length censored | + constant tilt fitted on a train day | 1.52 | 2.16 | 2.34 | 2.61 |
| H1 (added): anchor + every gap's length censored | + anchor offset fitted on a train day | 1.51 | 2.11 | 2.35 | 2.53 |
| H1 (added): anchor + every gap's length censored | + anchor governor (feedback through the anchor) | 1.49 | 2.17 | 2.51 | 3.03 |
| G (added): forward pace as a goal input; its bits are NOT a codelength | as trained | 1.54 | 2.17 | 2.38 | 2.58 |
| G (added): forward pace as a goal input; its bits are NOT a codelength | + anchor governor (feedback through the anchor) | 1.46 | 2.10 | 2.41 | 2.71 |
| A again, training seed 1 | as trained | 1.60 | 2.33 | 2.72 | 3.10 |
| H again, training seed 1 | as trained | 1.53 | 2.19 | 2.45 | 2.67 |

## Long rollouts, main set: simulated / real market time of the block's 400 messages, by messages already generated

| run | sampler | 0 | 2,000 | 4,000 | 8,000 |
|---|---|---:|---:|---:|---:|
| reference (no anchor, no noise) | as trained (existing scores of experiments/14_long_scorecard) | 0.45 | 0.17 | 0.13 | 0.15 |
| reference (no anchor, no noise) | as trained (as scored here) | 0.45 | 0.17 | 0.13 | 0.15 |
| reference (no anchor, no noise) | + constant tilt fitted on a train day (existing scores of experiments/14_long_scorecard) | 1.13 | 2.91 | 5.54 | 10.55 |
| A: anchor + pace noise (warp) | as trained | 0.46 | 0.20 | 0.19 | 0.22 |
| A: anchor + pace noise (warp) | + anchor governor (feedback through the anchor) | 1.15 | 1.29 | 1.37 | 1.39 |
| A2: anchor + pace noise (integer shift of every gap) | as trained | 0.50 | 0.32 | 0.29 | 0.27 |
| A2: anchor + pace noise (integer shift of every gap) | + constant tilt fitted on a train day | 1.17 | 1.33 | 1.40 | 1.56 |
| A2: anchor + pace noise (integer shift of every gap) | + anchor offset fitted on a train day | 1.19 | 1.74 | 1.66 | 1.67 |
| A2: anchor + pace noise (integer shift of every gap) | + anchor governor (feedback through the anchor) | 1.27 | 1.40 | 1.29 | 1.16 |
| B: anchor only | as trained | 0.42 | 0.16 | 0.14 | 0.12 |
| B: anchor only | + constant tilt fitted on a train day | 1.09 | 1.56 | 1.73 | 2.03 |
| B: anchor only | + anchor offset fitted on a train day | 1.22 | 1.56 | 1.27 | 1.15 |
| B: anchor only | + anchor governor (feedback through the anchor) | 1.19 | 1.12 | 0.94 | 0.97 |
| C: pace noise (warp) only | as trained | 0.42 | 0.21 | 0.20 | 0.37 |
| C: pace noise (warp) only | + constant tilt fitted on a train day | 1.12 | 1.79 | 3.10 | 4.33 |
| H (added): anchor + slow gaps censored | as trained | 0.43 | 0.19 | 0.19 | 0.17 |
| H (added): anchor + slow gaps censored | + constant tilt fitted on a train day | 1.15 | 1.74 | 1.92 | 2.36 |
| H (added): anchor + slow gaps censored | + anchor governor (feedback through the anchor) | 1.24 | 1.48 | 1.46 | 1.42 |
| H0 (added): slow gaps censored, no anchor | as trained | 0.49 | 0.17 | 0.22 | 0.24 |
| H0 (added): slow gaps censored, no anchor | + constant tilt fitted on a train day | 1.27 | 4.52 | 8.78 | 10.80 |
| H1 (added): anchor + every gap's length censored | as trained | 0.68 | 0.50 | 0.53 | 0.65 |
| H1 (added): anchor + every gap's length censored | + constant tilt fitted on a train day | 1.05 | 0.86 | 0.93 | 1.06 |
| H1 (added): anchor + every gap's length censored | + anchor offset fitted on a train day | 0.97 | 0.95 | 0.93 | 1.10 |
| H1 (added): anchor + every gap's length censored | + anchor governor (feedback through the anchor) | 1.17 | 1.84 | 3.77 | 3.13 |
| G (added): forward pace as a goal input; its bits are NOT a codelength | as trained | 0.50 | 0.35 | 0.29 | 0.26 |
| G (added): forward pace as a goal input; its bits are NOT a codelength | + anchor governor (feedback through the anchor) | 1.08 | 1.05 | 0.94 | 0.91 |
| A again, training seed 1 | as trained | 0.50 | 0.32 | 0.34 | 0.43 |
| H again, training seed 1 | as trained | 0.39 | 0.22 | 0.23 | 0.21 |

## Long rollouts, deep set: distance from real in floors, by messages already generated

| run | sampler | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---|---:|---:|---:|---:|---:|---:|
| reference (no anchor, no noise) | as trained (existing scores of experiments/14_long_scorecard) | 1.55 | 2.01 | 2.31 | 2.66 | 3.04 | 3.38 |
| reference (no anchor, no noise) | as trained (as scored here) | 1.55 | 2.01 | 2.31 | 2.66 | 3.04 | 3.38 |
| reference (no anchor, no noise) | + constant tilt fitted on a train day (existing scores of experiments/14_long_scorecard) | 1.42 | 2.05 | 2.54 | 3.20 | 3.60 | 3.92 |
| A: anchor + pace noise (warp) | as trained | 1.55 | 1.94 | 2.18 | 2.55 | 3.04 | 3.46 |
| A: anchor + pace noise (warp) | + anchor governor (feedback through the anchor) | 1.45 | 1.87 | 2.01 | 2.25 | 2.45 | 2.60 |
| A2: anchor + pace noise (integer shift of every gap) | as trained | 1.49 | 1.97 | 2.22 | 2.42 | 2.64 | 2.84 |
| A2: anchor + pace noise (integer shift of every gap) | + constant tilt fitted on a train day | 1.42 | 2.00 | 2.25 | 2.53 | 2.72 | 2.99 |
| A2: anchor + pace noise (integer shift of every gap) | + anchor offset fitted on a train day | 1.42 | 1.90 | 2.20 | 2.54 | 2.83 | 3.07 |
| A2: anchor + pace noise (integer shift of every gap) | + anchor governor (feedback through the anchor) | 1.43 | 1.92 | 2.26 | 2.66 | 2.93 | 3.21 |
| B: anchor only | as trained | 1.53 | 2.00 | 2.19 | 2.31 | 2.52 | 2.72 |
| B: anchor only | + constant tilt fitted on a train day | 1.43 | 1.96 | 2.18 | 2.72 | 3.17 | 3.61 |
| B: anchor only | + anchor offset fitted on a train day | 1.42 | 1.99 | 2.32 | 2.71 | 3.06 | 3.38 |
| B: anchor only | + anchor governor (feedback through the anchor) | 1.49 | 2.10 | 2.47 | 2.97 | 3.38 | 3.73 |
| C: pace noise (warp) only | as trained | 1.55 | 2.09 | 2.45 | 2.96 | 3.28 | 3.53 |
| C: pace noise (warp) only | + constant tilt fitted on a train day | 1.46 | 2.11 | 2.77 | 3.40 | 3.92 | 4.22 |
| H (added): anchor + slow gaps censored | as trained | 1.48 | 2.17 | 2.34 | 2.53 | 2.80 | 3.10 |
| H (added): anchor + slow gaps censored | + constant tilt fitted on a train day | 1.46 | 2.04 | 2.39 | 2.82 | 3.14 | 3.49 |
| H (added): anchor + slow gaps censored | + anchor governor (feedback through the anchor) | 1.49 | 1.99 | 2.20 | 2.36 | 2.50 | 2.65 |
| H0 (added): slow gaps censored, no anchor | as trained | 1.51 | 2.20 | 2.51 | 2.88 | 3.09 | 3.24 |
| H0 (added): slow gaps censored, no anchor | + constant tilt fitted on a train day | 1.42 | 2.17 | 2.79 | 3.40 | 3.67 | 3.85 |
| H1 (added): anchor + every gap's length censored | as trained | 1.46 | 1.88 | 2.07 | 2.26 | 2.39 | 2.68 |
| H1 (added): anchor + every gap's length censored | + constant tilt fitted on a train day | 1.47 | 1.85 | 2.06 | 2.26 | 2.48 | 2.85 |
| H1 (added): anchor + every gap's length censored | + anchor offset fitted on a train day | 1.45 | 1.88 | 2.06 | 2.21 | 2.42 | 2.73 |
| H1 (added): anchor + every gap's length censored | + anchor governor (feedback through the anchor) | 1.44 | 1.85 | 2.21 | 2.67 | 2.96 | 3.18 |
| G (added): forward pace as a goal input; its bits are NOT a codelength | as trained | 1.49 | 1.92 | 2.09 | 2.29 | 2.36 | 2.58 |
| G (added): forward pace as a goal input; its bits are NOT a codelength | + anchor governor (feedback through the anchor) | 1.40 | 1.86 | 2.09 | 2.37 | 2.62 | 2.90 |
| A again, training seed 1 | as trained | 1.50 | 2.01 | 2.35 | 2.71 | 2.96 | 3.26 |
| H again, training seed 1 | as trained | 1.49 | 1.89 | 2.13 | 2.35 | 2.54 | 2.75 |

## Long rollouts, deep set: simulated / real market time of the block's 400 messages, by messages already generated

| run | sampler | 0 | 2,000 | 4,000 | 8,000 | 12,000 | 16,000 |
|---|---|---:|---:|---:|---:|---:|---:|
| reference (no anchor, no noise) | as trained (existing scores of experiments/14_long_scorecard) | 0.45 | 0.17 | 0.16 | 0.18 | 0.21 | 0.23 |
| reference (no anchor, no noise) | as trained (as scored here) | 0.45 | 0.17 | 0.16 | 0.18 | 0.21 | 0.23 |
| reference (no anchor, no noise) | + constant tilt fitted on a train day (existing scores of experiments/14_long_scorecard) | 1.07 | 2.90 | 5.52 | 10.72 | 7.67 | 5.29 |
| A: anchor + pace noise (warp) | as trained | 0.42 | 0.22 | 0.19 | 0.23 | 0.21 | 0.24 |
| A: anchor + pace noise (warp) | + anchor governor (feedback through the anchor) | 1.18 | 1.21 | 1.43 | 1.17 | 1.04 | 1.37 |
| A2: anchor + pace noise (integer shift of every gap) | as trained | 0.53 | 0.34 | 0.29 | 0.25 | 0.34 | 0.32 |
| A2: anchor + pace noise (integer shift of every gap) | + constant tilt fitted on a train day | 1.08 | 1.39 | 1.35 | 1.51 | 1.58 | 1.72 |
| A2: anchor + pace noise (integer shift of every gap) | + anchor offset fitted on a train day | 1.22 | 1.77 | 1.60 | 1.45 | 1.77 | 1.62 |
| A2: anchor + pace noise (integer shift of every gap) | + anchor governor (feedback through the anchor) | 1.25 | 1.46 | 1.22 | 1.02 | 1.36 | 1.32 |
| B: anchor only | as trained | 0.41 | 0.19 | 0.16 | 0.14 | 0.14 | 0.11 |
| B: anchor only | + constant tilt fitted on a train day | 1.19 | 1.51 | 1.67 | 1.90 | 2.26 | 2.17 |
| B: anchor only | + anchor offset fitted on a train day | 1.19 | 1.46 | 1.34 | 1.16 | 1.52 | 1.18 |
| B: anchor only | + anchor governor (feedback through the anchor) | 1.12 | 0.91 | 0.84 | 0.87 | 1.06 | 0.62 |
| C: pace noise (warp) only | as trained | 0.41 | 0.23 | 0.24 | 0.39 | 0.62 | 0.64 |
| C: pace noise (warp) only | + constant tilt fitted on a train day | 1.21 | 1.78 | 3.30 | 4.23 | 6.17 | 5.83 |
| H (added): anchor + slow gaps censored | as trained | 0.43 | 0.19 | 0.16 | 0.17 | 0.18 | 0.14 |
| H (added): anchor + slow gaps censored | + constant tilt fitted on a train day | 1.18 | 1.68 | 1.97 | 2.30 | 2.73 | 2.46 |
| H (added): anchor + slow gaps censored | + anchor governor (feedback through the anchor) | 1.28 | 1.62 | 1.46 | 1.26 | 1.55 | 1.37 |
| H0 (added): slow gaps censored, no anchor | as trained | 0.53 | 0.17 | 0.23 | 0.19 | 0.25 | 0.21 |
| H0 (added): slow gaps censored, no anchor | + constant tilt fitted on a train day | 1.44 | 4.83 | 9.34 | 10.84 | 12.19 | 8.34 |
| H1 (added): anchor + every gap's length censored | as trained | 0.68 | 0.49 | 0.51 | 0.62 | 0.75 | 0.66 |
| H1 (added): anchor + every gap's length censored | + constant tilt fitted on a train day | 1.06 | 0.77 | 0.91 | 1.01 | 1.37 | 1.12 |
| H1 (added): anchor + every gap's length censored | + anchor offset fitted on a train day | 0.92 | 0.91 | 0.93 | 0.97 | 1.28 | 1.23 |
| H1 (added): anchor + every gap's length censored | + anchor governor (feedback through the anchor) | 1.20 | 2.08 | 4.99 | 4.21 | 4.06 | 3.80 |
| G (added): forward pace as a goal input; its bits are NOT a codelength | as trained | 0.48 | 0.37 | 0.29 | 0.25 | 0.23 | 0.23 |
| G (added): forward pace as a goal input; its bits are NOT a codelength | + anchor governor (feedback through the anchor) | 1.08 | 1.07 | 1.05 | 0.98 | 0.97 | 0.85 |
| A again, training seed 1 | as trained | 0.49 | 0.31 | 0.28 | 0.37 | 0.48 | 0.42 |
| H again, training seed 1 | as trained | 0.43 | 0.21 | 0.20 | 0.18 | 0.15 | 0.18 |

## Long rollouts: the clock as the sampler itself recorded it (main set; no scoring job needed)

| run | sampler | 0 | 2,000 | 4,000 | 8,000 | stopped rollouts |
|---|---|---:|---:|---:|---:|---:|
| reference (no anchor, no noise) | as trained | 0.45 | 0.17 | 0.13 | 0.15 | 0 |
| A: anchor + pace noise (warp) | as trained | 0.46 | 0.20 | 0.19 | 0.22 | 0 |
| A: anchor + pace noise (warp) | + anchor governor (feedback through the anchor) | 1.15 | 1.29 | 1.37 | 1.39 | 0 |
| A2: anchor + pace noise (integer shift of every gap) | as trained | 0.50 | 0.32 | 0.29 | 0.27 | 0 |
| A2: anchor + pace noise (integer shift of every gap) | + constant tilt fitted on a train day | 1.17 | 1.33 | 1.40 | 1.56 | 0 |
| A2: anchor + pace noise (integer shift of every gap) | + anchor offset fitted on a train day | 1.19 | 1.74 | 1.66 | 1.67 | 0 |
| A2: anchor + pace noise (integer shift of every gap) | + anchor governor (feedback through the anchor) | 1.27 | 1.40 | 1.29 | 1.16 | 0 |
| B: anchor only | as trained | 0.42 | 0.16 | 0.14 | 0.12 | 0 |
| B: anchor only | + constant tilt fitted on a train day | 1.09 | 1.56 | 1.73 | 2.03 | 0 |
| B: anchor only | + anchor offset fitted on a train day | 1.22 | 1.56 | 1.27 | 1.15 | 0 |
| B: anchor only | + anchor governor (feedback through the anchor) | 1.19 | 1.12 | 0.94 | 0.97 | 0 |
| C: pace noise (warp) only | as trained | 0.42 | 0.21 | 0.20 | 0.37 | 0 |
| C: pace noise (warp) only | + constant tilt fitted on a train day | 1.12 | 1.79 | 3.10 | 4.33 | 0 |
| H (added): anchor + slow gaps censored | as trained | 0.43 | 0.19 | 0.19 | 0.17 | 0 |
| H (added): anchor + slow gaps censored | + constant tilt fitted on a train day | 1.15 | 1.74 | 1.92 | 2.36 | 0 |
| H (added): anchor + slow gaps censored | + anchor governor (feedback through the anchor) | 1.24 | 1.48 | 1.46 | 1.42 | 0 |
| H0 (added): slow gaps censored, no anchor | as trained | 0.49 | 0.17 | 0.22 | 0.24 | 0 |
| H0 (added): slow gaps censored, no anchor | + constant tilt fitted on a train day | 1.27 | 4.52 | 8.78 | 10.80 | 0 |
| H1 (added): anchor + every gap's length censored | as trained | 0.68 | 0.50 | 0.53 | 0.65 | 0 |
| H1 (added): anchor + every gap's length censored | + constant tilt fitted on a train day | 1.05 | 0.86 | 0.93 | 1.06 | 0 |
| H1 (added): anchor + every gap's length censored | + anchor offset fitted on a train day | 0.97 | 0.95 | 0.93 | 1.10 | 0 |
| H1 (added): anchor + every gap's length censored | + anchor governor (feedback through the anchor) | 1.17 | 1.84 | 3.77 | 3.13 | 0 |
| G (added): forward pace as a goal input; its bits are NOT a codelength | as trained | 0.50 | 0.35 | 0.29 | 0.26 | 0 |
| G (added): forward pace as a goal input; its bits are NOT a codelength | + anchor governor (feedback through the anchor) | 1.08 | 1.05 | 0.94 | 0.91 | 0 |
| A again, training seed 1 | as trained | 0.50 | 0.32 | 0.34 | 0.43 | 0 |
| H again, training seed 1 | as trained | 0.39 | 0.22 | 0.23 | 0.21 | 0 |

## Long rollouts: the clock error split into HOW OFTEN and HOW LONG (main set, from the sampler's clock.json)

A slow gap is one of 1.05 ms or more; the slow gaps hold nearly all of a block's time. Per depth: simulated / real number of slow gaps in a block, and simulated / real mean length of a slow gap (geometric means over stocks; each stock's sums over its starts). Their product is about the block time summed over starts (third number; it is a ratio of SUMS, which a few very long gaps can carry, where the scorecard's time ratio is a ratio of medians).

| run | sampler | 0 | 2,000 | 4,000 | 8,000 |
|---|---|---|---|---|---|
| reference (no anchor, no noise) | as trained | often 0.78 x long 0.61 ~ 0.48 | often 0.66 x long 0.44 ~ 0.30 | often 0.65 x long 0.35 ~ 0.23 | often 0.70 x long 0.40 ~ 0.28 |
| A: anchor + pace noise (warp) | as trained | often 0.81 x long 0.65 ~ 0.53 | often 0.66 x long 0.45 ~ 0.30 | often 0.66 x long 0.51 ~ 0.34 | often 0.70 x long 0.58 ~ 0.41 |
| A: anchor + pace noise (warp) | + anchor governor (feedback through the anchor) | often 0.85 x long 1.77 ~ 1.49 | often 0.76 x long 4.00 ~ 3.04 | often 0.75 x long 5.20 ~ 3.88 | often 0.75 x long 4.66 ~ 3.50 |
| A2: anchor + pace noise (integer shift of every gap) | as trained | often 0.83 x long 0.67 ~ 0.56 | often 0.82 x long 0.48 ~ 0.40 | often 0.80 x long 0.55 ~ 0.44 | often 0.85 x long 0.57 ~ 0.48 |
| A2: anchor + pace noise (integer shift of every gap) | + constant tilt fitted on a train day | often 1.10 x long 1.16 ~ 1.27 | often 1.26 x long 1.35 ~ 1.70 | often 1.32 x long 1.27 ~ 1.68 | often 1.43 x long 1.21 ~ 1.72 |
| A2: anchor + pace noise (integer shift of every gap) | + anchor offset fitted on a train day | often 0.98 x long 1.50 ~ 1.47 | often 1.05 x long 2.14 ~ 2.23 | often 1.04 x long 2.18 ~ 2.25 | often 1.07 x long 2.26 ~ 2.41 |
| A2: anchor + pace noise (integer shift of every gap) | + anchor governor (feedback through the anchor) | often 0.96 x long 1.50 ~ 1.44 | often 1.00 x long 2.38 ~ 2.38 | often 1.03 x long 2.47 ~ 2.54 | often 1.09 x long 2.57 ~ 2.81 |
| B: anchor only | as trained | often 0.84 x long 0.60 ~ 0.50 | often 0.66 x long 0.32 ~ 0.22 | often 0.62 x long 0.36 ~ 0.22 | often 0.62 x long 0.37 ~ 0.23 |
| B: anchor only | + constant tilt fitted on a train day | often 1.18 x long 1.17 ~ 1.38 | often 1.32 x long 1.24 ~ 1.63 | often 1.42 x long 1.38 ~ 1.97 | often 1.59 x long 1.33 ~ 2.10 |
| B: anchor only | + anchor offset fitted on a train day | often 0.97 x long 1.57 ~ 1.52 | often 0.87 x long 3.03 ~ 2.63 | often 0.81 x long 3.37 ~ 2.71 | often 0.81 x long 3.31 ~ 2.67 |
| B: anchor only | + anchor governor (feedback through the anchor) | often 0.97 x long 1.54 ~ 1.50 | often 0.86 x long 2.57 ~ 2.20 | often 0.81 x long 2.38 ~ 1.93 | often 0.79 x long 2.79 ~ 2.20 |
| C: pace noise (warp) only | as trained | often 0.79 x long 0.61 ~ 0.48 | often 0.61 x long 0.53 ~ 0.33 | often 0.59 x long 1.10 ~ 0.65 | often 0.66 x long 2.07 ~ 1.36 |
| C: pace noise (warp) only | + constant tilt fitted on a train day | often 1.14 x long 1.18 ~ 1.34 | often 1.55 x long 1.81 ~ 2.79 | often 1.80 x long 3.23 ~ 5.80 | often 2.02 x long 4.50 ~ 9.06 |
| H (added): anchor + slow gaps censored | as trained | often 0.83 x long 0.62 ~ 0.51 | often 0.63 x long 0.59 ~ 0.37 | often 0.61 x long 0.62 ~ 0.38 | often 0.64 x long 0.53 ~ 0.34 |
| H (added): anchor + slow gaps censored | + constant tilt fitted on a train day | often 1.34 x long 0.96 ~ 1.28 | often 1.63 x long 1.19 ~ 1.93 | often 1.77 x long 1.12 ~ 1.98 | often 2.10 x long 1.08 ~ 2.26 |
| H (added): anchor + slow gaps censored | + anchor governor (feedback through the anchor) | often 0.85 x long 1.69 ~ 1.43 | often 0.72 x long 4.95 ~ 3.55 | often 0.74 x long 6.17 ~ 4.57 | often 0.77 x long 6.11 ~ 4.69 |
| H0 (added): slow gaps censored, no anchor | as trained | often 0.83 x long 0.69 ~ 0.57 | often 0.61 x long 0.59 ~ 0.36 | often 0.59 x long 1.02 ~ 0.61 | often 0.61 x long 1.39 ~ 0.85 |
| H0 (added): slow gaps censored, no anchor | + constant tilt fitted on a train day | often 1.29 x long 1.12 ~ 1.45 | often 1.73 x long 3.06 ~ 5.26 | often 1.92 x long 5.76 ~ 11.02 | often 2.11 x long 7.29 ~ 15.36 |
| H1 (added): anchor + every gap's length censored | as trained | often 0.94 x long 0.84 ~ 0.79 | often 0.91 x long 0.73 ~ 0.66 | often 0.93 x long 0.69 ~ 0.65 | often 1.04 x long 0.68 ~ 0.71 |
| H1 (added): anchor + every gap's length censored | + constant tilt fitted on a train day | often 1.18 x long 1.05 ~ 1.23 | often 1.23 x long 0.88 ~ 1.09 | often 1.30 x long 0.97 ~ 1.25 | often 1.39 x long 0.93 ~ 1.29 |
| H1 (added): anchor + every gap's length censored | + anchor offset fitted on a train day | often 0.95 x long 1.16 ~ 1.10 | often 1.00 x long 1.13 ~ 1.13 | often 1.00 x long 1.17 ~ 1.16 | often 1.10 x long 1.16 ~ 1.27 |
| H1 (added): anchor + every gap's length censored | + anchor governor (feedback through the anchor) | often 0.96 x long 1.69 ~ 1.63 | often 1.07 x long 8.40 ~ 8.94 | often 1.14 x long 9.44 ~ 10.75 | often 1.24 x long 8.33 ~ 10.27 |
| G (added): forward pace as a goal input; its bits are NOT a codelength | as trained | often 0.84 x long 0.66 ~ 0.56 | often 0.82 x long 0.55 ~ 0.45 | often 0.80 x long 0.54 ~ 0.43 | often 0.80 x long 0.44 ~ 0.36 |
| G (added): forward pace as a goal input; its bits are NOT a codelength | + anchor governor (feedback through the anchor) | often 0.98 x long 1.17 ~ 1.15 | often 0.94 x long 1.67 ~ 1.57 | often 0.98 x long 1.62 ~ 1.59 | often 1.00 x long 1.63 ~ 1.62 |
| A again, training seed 1 | as trained | often 0.85 x long 0.67 ~ 0.57 | often 0.77 x long 0.56 ~ 0.44 | often 0.79 x long 0.64 ~ 0.51 | often 0.89 x long 0.65 ~ 0.58 |
| H again, training seed 1 | as trained | often 0.83 x long 0.55 ~ 0.46 | often 0.71 x long 0.48 ~ 0.35 | often 0.68 x long 0.73 ~ 0.50 | often 0.68 x long 0.73 ~ 0.50 |

## The 400-message scorecard (17 stocks, sampler seeds 0 and 1), in floors of `real_next400`

| run | sampler | in floors: mean (smallest to largest stock) | stocks | seeds | mean L1 over stocks, per seed |
|---|---|---:|---:|---:|---|
| reference (no anchor, no noise) | as trained (existing scores of experiments/12_sim_scorecard) | 2.23 (1.61 to 2.77) | 17 | 2 | 0.1423, 0.1429 |
| reference (no anchor, no noise) | as trained (as scored here) | 2.23 (1.61 to 2.77) | 17 | 2 | 0.1423, 0.1429 |
| A: anchor + pace noise (warp) | as trained | 2.15 (1.33 to 2.62) | 17 | 2 | 0.1365, 0.1376 |
| A2: anchor + pace noise (integer shift of every gap) | as trained | 2.11 (1.33 to 2.67) | 17 | 2 | 0.1358, 0.1333 |
| A2: anchor + pace noise (integer shift of every gap) | + constant tilt fitted on a train day | 2.02 (1.30 to 2.55) | 17 | 2 | 0.1284, 0.1304 |
| A2: anchor + pace noise (integer shift of every gap) | + anchor offset fitted on a train day | 1.99 (1.22 to 2.69) | 17 | 2 | 0.1267, 0.1287 |
| B: anchor only | as trained | 2.18 (1.46 to 2.78) | 17 | 2 | 0.1378, 0.1403 |
| B: anchor only | + constant tilt fitted on a train day | 2.04 (1.36 to 2.59) | 17 | 2 | 0.1291, 0.1317 |
| B: anchor only | + anchor offset fitted on a train day | 2.08 (1.45 to 2.71) | 17 | 2 | 0.1340, 0.1322 |
| C: pace noise (warp) only | as trained | 2.19 (1.52 to 2.75) | 17 | 2 | 0.1399, 0.1405 |
| C: pace noise (warp) only | + constant tilt fitted on a train day | 2.05 (1.30 to 2.61) | 17 | 2 | 0.1307, 0.1321 |
| H (added): anchor + slow gaps censored | as trained | 2.22 (1.45 to 2.84) | 17 | 2 | 0.1412, 0.1413 |
| H (added): anchor + slow gaps censored | + constant tilt fitted on a train day | 2.05 (1.25 to 2.64) | 17 | 2 | 0.1303, 0.1314 |
| H0 (added): slow gaps censored, no anchor | as trained | 2.20 (1.57 to 2.67) | 17 | 2 | 0.1415, 0.1395 |
| H0 (added): slow gaps censored, no anchor | + constant tilt fitted on a train day | 2.06 (1.42 to 2.55) | 17 | 2 | 0.1306, 0.1338 |
| H1 (added): anchor + every gap's length censored | as trained | 2.09 (1.29 to 2.63) | 17 | 2 | 0.1325, 0.1343 |
| H1 (added): anchor + every gap's length censored | + constant tilt fitted on a train day | 2.07 (1.37 to 2.57) | 17 | 2 | 0.1337, 0.1330 |
| H1 (added): anchor + every gap's length censored | + anchor offset fitted on a train day | 2.05 (1.36 to 2.58) | 17 | 2 | 0.1315, 0.1319 |
| G (added): forward pace as a goal input; its bits are NOT a codelength | as trained | 2.08 (1.40 to 2.60) | 17 | 2 | 0.1332, 0.1337 |
| A again, training seed 1 | as trained | 2.13 (1.38 to 2.74) | 17 | 2 | 0.1359, 0.1354 |
| H again, training seed 1 | as trained | 2.10 (1.31 to 2.75) | 17 | 2 | 0.1346, 0.1341 |

## Train-day fits (2019-10-30; 100 windows each of INTC, AAPL, AMZN, SPY; 400 messages; the trace is (setting, simulated / real span))

| fit | value | trace |
|---|---:|---|
| `pace_A2` constant tilt | 0.042 | [(0.0, 0.504), (0.06, 1.331), (0.0423, 1.007)] |
| `pace_A2_anchor` anchor offset (codes) | -23 (slope -0.0305 log ratio per code) | [(0, 0.504), (-8, 0.615), (-28, 1.173), (-23, 0.952), (-24, 1.07)] |
| `pace_A_anchor` anchor offset (codes) | -18 (slope -0.0463 log ratio per code) | [(0, 0.444), (-8, 0.591), (-23, 1.327), (-18, 0.905)] |
| `pace_B` constant tilt | 0.056 | [(0.0, 0.365), (0.06, 1.091), (0.0552, 0.988)] |
| `pace_B_anchor` anchor offset (codes) | -31 (slope -0.0319 log ratio per code) | [(0, 0.365), (-8, 0.499), (-26, 0.802), (-33, 1.044), (-32, 1.078), (-31, 1.019)] |
| `pace_B_s1` constant tilt | 0.047 | [(0.0, 0.518), (0.06, 1.23), (0.0457, 0.969)] |
| `pace_C` constant tilt | 0.053 | [(0.0, 0.396), (0.06, 1.116), (0.0536, 1.005)] |
| `pace_G_anchor` anchor offset (codes) | -15 (slope -0.0504 log ratio per code) | [(0, 0.481), (-8, 0.723), (-14, 0.94), (-15, 1.057)] |
| `pace_H` constant tilt | 0.077 | [(0.0, 0.398), (0.06, 0.822), (0.0762, 0.979)] |
| `pace_H0` constant tilt | 0.064 | [(0.0, 0.422), (0.06, 0.956), (0.0633, 0.982)] |
| `pace_H1` constant tilt | 0.056 | [(0.0, 0.722), (0.06, 1.029), (0.0552, 0.986)] |
| `pace_H1_anchor` anchor offset (codes) | -7 (slope -0.0471 log ratio per code) | [(0, 0.722), (-8, 1.037), (-7, 1.024)] |
| `pace_H1_s1_anchor` anchor offset (codes) | -11 (slope -0.0445 log ratio per code) | [(0, 0.617), (-8, 0.874), (-11, 1.01)] |
| `pace_H_anchor` anchor offset (codes) | -19 (slope -0.0520 log ratio per code) | [(0, 0.398), (-8, 0.525), (-27, 1.57), (-19, 1.003)] |

## The dial: the anchor set by hand (8 codes = one octave = twice the message rate), same starts with the anchor as measured

Rates are messages per second of the 400-message block: geometric means over stocks of per-stock medians.

| label | anchor shift | depth | simulated rate | real rate | rate the held anchor names | simulated rate with the anchor as measured (same starts) | ratio of the two simulated rates | the dial asks for |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pace_A2_dn8_seed0` | -8 | 0 | 48.696 | 40.648 | 18.682 | 83.031 | 0.59 | 0.50 |
| `pace_A2_dn8_seed0` | -8 | 2,000 | 71.313 | 37.592 | 18.682 | 120.038 | 0.59 | 0.50 |
| `pace_A2_dn8_seed0` | -8 | 4,000 | 73.355 | 38.398 | 18.682 | 123.963 | 0.59 | 0.50 |
| `pace_A2_dn8_seed0` | -8 | 8,000 | 70.301 | 39.664 | 18.682 | 131.957 | 0.53 | 0.50 |
| `pace_A2_up8_seed0` | 8 | 0 | 77.533 | 40.648 | 74.729 | 83.031 | 0.93 | 2.00 |
| `pace_A2_up8_seed0` | 8 | 2,000 | 153.045 | 37.592 | 74.729 | 120.038 | 1.27 | 2.00 |
| `pace_A2_up8_seed0` | 8 | 4,000 | 151.735 | 38.398 | 74.729 | 123.963 | 1.22 | 2.00 |
| `pace_A2_up8_seed0` | 8 | 8,000 | 145.908 | 39.664 | 74.729 | 131.957 | 1.11 | 2.00 |
| `pace_A_dn8_seed0` | -8 | 0 | 58.703 | 40.648 | 18.682 | 82.680 | 0.71 | 0.50 |
| `pace_A_dn8_seed0` | -8 | 2,000 | 98.822 | 37.592 | 18.682 | 197.850 | 0.50 | 0.50 |
| `pace_A_dn8_seed0` | -8 | 4,000 | 91.211 | 38.398 | 18.682 | 177.241 | 0.51 | 0.50 |
| `pace_A_dn8_seed0` | -8 | 8,000 | 109.202 | 39.664 | 18.682 | 165.096 | 0.66 | 0.50 |
| `pace_A_up8_seed0` | 8 | 0 | 79.992 | 40.648 | 74.729 | 82.680 | 0.97 | 2.00 |
| `pace_A_up8_seed0` | 8 | 2,000 | 237.580 | 37.592 | 74.729 | 197.850 | 1.20 | 2.00 |
| `pace_A_up8_seed0` | 8 | 4,000 | 206.537 | 38.398 | 74.729 | 177.241 | 1.17 | 2.00 |
| `pace_A_up8_seed0` | 8 | 8,000 | 178.856 | 39.664 | 74.729 | 165.096 | 1.08 | 2.00 |
| `pace_B_dn8_seed0` | -8 | 0 | 69.013 | 40.648 | 18.682 | 90.514 | 0.76 | 0.50 |
| `pace_B_dn8_seed0` | -8 | 2,000 | 135.611 | 37.592 | 18.682 | 214.650 | 0.63 | 0.50 |
| `pace_B_dn8_seed0` | -8 | 4,000 | 175.115 | 38.398 | 18.682 | 244.162 | 0.72 | 0.50 |
| `pace_B_dn8_seed0` | -8 | 8,000 | 186.839 | 39.664 | 18.682 | 275.321 | 0.68 | 0.50 |
| `pace_B_up8_seed0` | 8 | 0 | 105.398 | 40.648 | 74.729 | 90.514 | 1.16 | 2.00 |
| `pace_B_up8_seed0` | 8 | 2,000 | 235.094 | 37.592 | 74.729 | 214.650 | 1.10 | 2.00 |
| `pace_B_up8_seed0` | 8 | 4,000 | 255.041 | 38.398 | 74.729 | 244.162 | 1.04 | 2.00 |
| `pace_B_up8_seed0` | 8 | 8,000 | 307.344 | 39.664 | 74.729 | 275.321 | 1.12 | 2.00 |
| `pace_G_dn8_seed0` | -8 | 0 | 48.547 | 40.648 | 18.336 | 77.880 | 0.62 | 0.50 |
| `pace_G_dn8_seed0` | -8 | 2,000 | 59.864 | 37.592 | 18.336 | 112.259 | 0.53 | 0.50 |
| `pace_G_dn8_seed0` | -8 | 4,000 | 60.639 | 38.398 | 18.336 | 112.075 | 0.54 | 0.50 |
| `pace_G_dn8_seed0` | -8 | 8,000 | 53.735 | 39.664 | 18.336 | 132.756 | 0.40 | 0.50 |
| `pace_G_up8_seed0` | 8 | 0 | 105.905 | 40.648 | 73.345 | 77.880 | 1.36 | 2.00 |
| `pace_G_up8_seed0` | 8 | 2,000 | 201.454 | 37.592 | 73.345 | 112.259 | 1.79 | 2.00 |
| `pace_G_up8_seed0` | 8 | 4,000 | 235.954 | 38.398 | 73.345 | 112.075 | 2.11 | 2.00 |
| `pace_G_up8_seed0` | 8 | 8,000 | 234.125 | 39.664 | 73.345 | 132.756 | 1.76 | 2.00 |
| `pace_H1_dn8_seed0` | -8 | 0 | 34.483 | 40.648 | 18.682 | 53.679 | 0.64 | 0.50 |
| `pace_H1_dn8_seed0` | -8 | 2,000 | 35.608 | 37.592 | 18.682 | 70.031 | 0.51 | 0.50 |
| `pace_H1_dn8_seed0` | -8 | 4,000 | 37.558 | 38.398 | 18.682 | 65.272 | 0.58 | 0.50 |
| `pace_H1_dn8_seed0` | -8 | 8,000 | 31.767 | 39.664 | 18.682 | 53.764 | 0.59 | 0.50 |
| `pace_H1_up8_seed0` | 8 | 0 | 36.792 | 40.648 | 74.729 | 53.679 | 0.69 | 2.00 |
| `pace_H1_up8_seed0` | 8 | 2,000 | 51.227 | 37.592 | 74.729 | 70.031 | 0.73 | 2.00 |
| `pace_H1_up8_seed0` | 8 | 4,000 | 59.263 | 38.398 | 74.729 | 65.272 | 0.91 | 2.00 |
| `pace_H1_up8_seed0` | 8 | 8,000 | 54.124 | 39.664 | 74.729 | 53.764 | 1.01 | 2.00 |
| `pace_H_dn8_seed0` | -8 | 0 | 60.424 | 40.648 | 18.682 | 81.839 | 0.74 | 0.50 |
| `pace_H_dn8_seed0` | -8 | 2,000 | 111.119 | 37.592 | 18.682 | 187.927 | 0.59 | 0.50 |
| `pace_H_dn8_seed0` | -8 | 4,000 | 98.654 | 38.398 | 18.682 | 198.831 | 0.50 | 0.50 |
| `pace_H_dn8_seed0` | -8 | 8,000 | 98.256 | 39.664 | 18.682 | 218.029 | 0.45 | 0.50 |
| `pace_H_up8_seed0` | 8 | 0 | 76.323 | 40.648 | 74.729 | 81.839 | 0.93 | 2.00 |
| `pace_H_up8_seed0` | 8 | 2,000 | 149.070 | 37.592 | 74.729 | 187.927 | 0.79 | 2.00 |
| `pace_H_up8_seed0` | 8 | 4,000 | 185.878 | 38.398 | 74.729 | 198.831 | 0.93 | 2.00 |
| `pace_H_up8_seed0` | 8 | 8,000 | 160.123 | 39.664 | 74.729 | 218.029 | 0.73 | 2.00 |
