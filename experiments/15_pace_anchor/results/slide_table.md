# As trained: reference, anchor only, anchor + pace noise, anchor + every gap length hidden

Made 2026-12-02 00:52:36 by collect.py. Validation day 2019-12-30; 7.6M parameters, window 2,048; long scorecard main set (14 stocks, 859 starts, sampler seed 0) at 0 / 2,000 / 4,000 / 8,000 generated messages; 400-message scorecard: 17 stocks, sampler seeds 0 and 1.

| model | training seed | bits per message (INTC) | clock: simulated / real time | floors (1 = real) | 400-message floors |
|---|---:|---:|---|---|---:|
| reference: no anchor, no noise | 0 | 23.784 | 0.45 / 0.17 / 0.13 / 0.15 | 1.64 / 2.38 / 2.67 / 3.13 | 2.23 |
| reference: no anchor, no noise | 1 | 23.777 | not sampled | not sampled | not sampled |
| B: anchor only | 0 | 23.758 | 0.42 / 0.16 / 0.14 / 0.12 | 1.57 / 2.32 / 2.53 / 2.68 | 2.18 |
| B: anchor only | 1 | 23.768 | not sampled | not sampled | not sampled |
| A: anchor + pace noise (warp) | 0 | 23.812 | 0.46 / 0.20 / 0.19 / 0.22 | 1.58 / 2.28 / 2.51 / 2.96 | 2.15 |
| A: anchor + pace noise (warp) | 1 | 23.810 | 0.50 / 0.32 / 0.34 / 0.43 | 1.60 / 2.33 / 2.72 / 3.10 | 2.13 |
| H1: anchor + every gap length hidden from the trunk | 0 | 24.242 | 0.68 / 0.50 / 0.53 / 0.65 | 1.53 / 2.17 / 2.37 / 2.61 | 2.09 |
| H1: anchor + every gap length hidden from the trunk | 1 | 24.279 | not sampled | not sampled | not sampled |

"Not sampled": the run is trained and its bits are measured, but its rollouts were not sampled before the work stopped.

The other model trained twice (H: anchor + slow gaps' lengths hidden from the trunk), same columns:

| model | training seed | bits per message (INTC) | clock | floors | 400-message floors |
|---|---:|---:|---|---|---:|
| H | 0 | 23.875 | 0.43 / 0.19 / 0.19 / 0.17 | 1.60 / 2.47 / 2.66 / 2.97 | 2.22 |
| H | 1 | 23.889 | 0.39 / 0.22 / 0.23 / 0.21 | 1.53 / 2.19 / 2.45 / 2.67 | 2.10 |
