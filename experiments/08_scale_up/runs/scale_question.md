| model | budget (steps) | tokens and positions | parameters | runs | total | time | type | side | price | size | ref | misc | seed spread of the total | INTC whole day |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S | 1x (1,988) | v1 (experiment 09) | 1,955,309 | 3 | 28.256 | 20.377 | 1.206 | 0.346 | 2.167 | 1.379 | 2.777 | 0.004 | 0.006 | 26.000 |
| S | 1x (1,988) | v2 pcl (experiment 09) | 2,058,870 | 3 | 27.565 | 20.371 | 1.201 | 0.342 | 1.620 | 1.374 | 2.653 | 0.004 | 0.035 | 25.801 |
| S | 1x (1,988) | v2 pcl + count positions | 2,042,486 | 3 | 27.505 | 20.344 | 1.193 | 0.339 | 1.610 | 1.372 | 2.643 | 0.004 | 0.019 | 25.762 |
| M | 1x (1,988) | v1 | 7,392,749 | 2 | 28.165 | 20.342 | 1.198 | 0.340 | 2.145 | 1.374 | 2.763 | 0.004 | 0.024 | 25.912 |
| M | 1x (1,988) | v2 pcl | 7,599,606 | 2 | 27.495 | 20.341 | 1.194 | 0.338 | 1.605 | 1.370 | 2.643 | 0.004 | 0.011 | 25.724 |
| M | 1x (1,988) | v2 pcl + count positions | 7,566,838 | 2 | 27.407 | 20.309 | 1.182 | 0.333 | 1.590 | 1.366 | 2.624 | 0.004 | 0.040 | 25.653 |
| M | 4x (7,953) | v1 | 7,392,749 | 1 | 27.559 | 20.202 | 1.152 | 0.312 | 1.997 | 1.308 | 2.585 | 0.003 | one run | 25.363 |
| M | 4x (7,953) | v2 pcl | 7,599,606 | 1 | 26.877 | 20.188 | 1.144 | 0.308 | 1.480 | 1.301 | 2.454 | 0.003 | one run | 25.162 |
| M | 4x (7,953) | v2 pcl + count positions | 7,566,838 | 1 | 26.821 | 20.171 | 1.138 | 0.302 | 1.475 | 1.306 | 2.426 | 0.003 | one run | 25.091 |

| comparison | rests on | total | time | type | side | price | size | ref | misc | total: each seed | seed spread of the total | beyond the seed spread |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| S 1x: v2 against v1 | 3 seed-paired difference(s) | -0.690 | -0.005 | -0.005 | -0.003 | -0.547 | -0.005 | -0.124 | -0.000 | -0.685, -0.708, -0.677 | 0.035 | yes |
| S 1x: count positions against the learned table, on v2 | 3 seed-paired difference(s) | -0.061 | -0.027 | -0.008 | -0.003 | -0.009 | -0.002 | -0.011 | -0.000 | -0.060, -0.037, -0.085 | 0.035 | yes |
| S 1x: v2 + count positions against v1 | 3 seed-paired difference(s) | -0.751 | -0.033 | -0.013 | -0.007 | -0.557 | -0.008 | -0.134 | -0.000 | -0.745, -0.746, -0.762 | 0.019 | yes |
| M 1x: v2 against v1 | 2 seed-paired difference(s) | -0.671 | -0.002 | -0.004 | -0.002 | -0.540 | -0.003 | -0.120 | +0.000 | -0.688, -0.654 | 0.024 | yes |
| M 1x: count positions against the learned table, on v2 | 2 seed-paired difference(s) | -0.088 | -0.032 | -0.013 | -0.005 | -0.014 | -0.004 | -0.019 | -0.000 | -0.102, -0.073 | 0.040 | yes |
| M 1x: v2 + count positions against v1 | 2 seed-paired difference(s) | -0.758 | -0.034 | -0.017 | -0.007 | -0.554 | -0.008 | -0.139 | -0.000 | -0.790, -0.727 | 0.040 | yes |
| M 4x: v2 against v1 | 1 seed-paired difference(s) | -0.683 | -0.015 | -0.009 | -0.004 | -0.517 | -0.007 | -0.131 | -0.000 | -0.682 | 0.024 (of the same arms at 1x) | one run against one run; larger than that spread |
| M 4x: count positions against the learned table, on v2 | 1 seed-paired difference(s) | -0.056 | -0.017 | -0.006 | -0.006 | -0.005 | +0.005 | -0.028 | -0.000 | -0.056 | 0.040 (of the same arms at 1x) | one run against one run; larger than that spread |
| M 4x: v2 + count positions against v1 | 1 seed-paired difference(s) | -0.738 | -0.031 | -0.014 | -0.010 | -0.522 | -0.002 | -0.159 | -0.000 | -0.739 | 0.040 (of the same arms at 1x) | one run against one run; larger than that spread |
| M v1: 4x against 1x | 1 seed-paired difference(s) | -0.618 | -0.140 | -0.046 | -0.027 | -0.156 | -0.068 | -0.180 | -0.001 | -0.618 | none measured | one run against one run |
| M v2 pcl: 4x against 1x | 1 seed-paired difference(s) | -0.613 | -0.154 | -0.051 | -0.031 | -0.122 | -0.068 | -0.186 | -0.001 | -0.613 | none measured | one run against one run |
| M v2 pcl + count positions: 4x against 1x | 1 seed-paired difference(s) | -0.566 | -0.131 | -0.042 | -0.028 | -0.113 | -0.059 | -0.193 | -0.001 | -0.566 | none measured | one run against one run |

| run | panel sample | INTC whole day | steps | training seconds (calls) | last check: validation minus train-day panel spans |
|---|---:|---:|---:|---:|---:|
| S 1x v1 seed 0 (experiment 09) | 28.2583 | 25.9998 | 1,988 | | |
| S 1x v1 seed 1 (experiment 09) | 28.2522 | 26.0074 | 1,988 | | |
| S 1x v1 seed 2 (experiment 09) | 28.2560 | 25.9927 | 1,988 | | |
| S 1x v2 seed 0 (experiment 09) | 27.5730 | 25.7911 | 1,988 | | |
| S 1x v2 seed 1 (experiment 09) | 27.5438 | 25.8034 | 1,988 | | |
| S 1x v2 seed 2 (experiment 09) | 27.5788 | 25.8088 | 1,988 | | |
| S 1x v2c seed 0 | 27.5130 | 25.7712 | 1,988 | 74 (1) | 0.346 |
| S 1x v2c seed 1 | 27.5065 | 25.7657 | 1,988 | 76 (1) | 0.336 |
| S 1x v2c seed 2 | 27.4942 | 25.7502 | 1,988 | 81 (1) | 0.341 |
| M 1x v1 seed 0 | 28.1773 | 25.9067 | 1,988 | 92 (1) | 0.651 |
| M 1x v1 seed 1 | 28.1537 | 25.9174 | 1,988 | 96 (1) | 0.625 |
| M 1x v2 seed 0 | 27.4893 | 25.7011 | 1,988 | 149 (1) | 0.366 |
| M 1x v2 seed 1 | 27.5001 | 25.7467 | 1,988 | 152 (1) | 0.365 |
| M 1x v2c seed 0 | 27.3870 | 25.6360 | 1,988 | 162 (1) | 0.375 |
| M 1x v2c seed 1 | 27.4272 | 25.6702 | 1,988 | 155 (1) | 0.374 |
| M 4x v1 seed 0 | 27.5592 | 25.3629 | 7,953 | 483 (3) | 0.992 |
| M 4x v2 seed 0 | 26.8767 | 25.1617 | 7,953 | 410 (3) | 0.705 |
| M 4x v2c seed 0 | 26.8207 | 25.0907 | 7,953 | 317 (2) | 0.745 |
