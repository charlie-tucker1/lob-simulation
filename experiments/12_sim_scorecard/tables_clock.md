# The clock repair on the scorecard (built by clock_table.py from results.json)

Validation day 2019-12-30, 17 symbols, sampler seeds 0, 1 averaged. L1 as the benchmark reports it; 'in floors' divides by the mean L1 of the symbol's second real sample; 'above the floor' subtracts that sample's L1 of the same statistic.

| label | what it is | symbols | mean L1 | in floors | log_inter_arrival_time: L1 above the floor | log_time_to_cancel: L1 above the floor | vol_per_min: L1 above the floor | span of 400 messages, generated / real | symbols within 0.67 to 1.5 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ladder_M_5d_2p` | unrepaired | 17 | 0.1579 | 2.49 | +0.121 | +0.212 | +0.119 | 0.46 | 2 |
| `ladder_M_5d_2p_longfit` | repaired: long-gap bias 0.86, fitted on the train day 2019-10-30 | 17 | 0.1562 | 2.46 | +0.131 | +0.149 | +0.043 | 1.43 | 12 |
| `ladder_M_5d_2p_tiltfit` | repaired: tilt 0.056, fitted on the train day 2019-10-30 | 17 | 0.1517 | 2.37 | +0.107 | +0.136 | +0.037 | 1.49 | 12 |
| `ladder_M_5d_2p_longORACLE` | ORACLE: long-gap bias 0.63, fitted on the validation day | 17 | 0.1564 | 2.45 | +0.116 | +0.156 | +0.052 | 1.11 | 14 |
| `ladder_M_5d_2p_tiltORACLE` | ORACLE: tilt 0.045, fitted on the validation day | 17 | 0.1495 | 2.34 | +0.101 | +0.138 | +0.042 | 1.19 | 14 |
| `M_v2c_4x` | reference: 24-stock model of the same size | 17 | 0.1597 | 2.49 | +0.106 | +0.161 | +0.059 | 0.78 | 11 |

## Against the unrepaired label

| label | symbols with a lower mean L1 | other 20 statistics closer to the floor / further | their mean change | largest worsening | largest improvement |
|---|---:|---:|---:|---|---|
| `ladder_M_5d_2p_longfit` | 10 of 17 | 1 / 19 | +0.0046 | ofi_stay +0.014 | orderbook_imbalance -0.003 |
| `ladder_M_5d_2p_tiltfit` | 13 of 17 | 6 / 14 | +0.0015 | ofi_stay +0.008 | limit_bid_order_levels -0.002 |
| `ladder_M_5d_2p_longORACLE` | 11 of 17 | 2 / 18 | +0.0048 | ofi_stay +0.013 | ask_cancellation_depth -0.001 |
| `ladder_M_5d_2p_tiltORACLE` | 14 of 17 | 13 / 7 | -0.0010 | ofi_up +0.007 | limit_bid_order_levels -0.004 |
| `M_v2c_4x` | 8 of 17 | 5 / 15 | +0.0084 | spread +0.053 | limit_ask_order_levels -0.007 |

## Per symbol: mean L1 (in floors), and the span ratio

| symbol | `ladder_M_5d_2p` | `ladder_M_5d_2p_longfit` | `ladder_M_5d_2p_tiltfit` | `ladder_M_5d_2p_longORACLE` | `ladder_M_5d_2p_tiltORACLE` | `M_v2c_4x` |
|---|---|---|---|---|---|---|
| INTC | 0.1117 (2.01), span 0.61 | 0.1103 (1.99), span 1.43 | 0.1084 (1.95), span 1.70 | 0.1113 (2.01), span 1.21 | 0.0990 (1.78), span 1.41 | 0.0980 (1.77), span 1.37 |
| CSCO | 0.0881 (1.71), span 0.49 | 0.0877 (1.70), span 1.18 | 0.0779 (1.51), span 1.22 | 0.0842 (1.63), span 1.05 | 0.0820 (1.59), span 0.97 | 0.0916 (1.77), span 0.91 |
| MSFT | 0.1372 (2.53), span 0.37 | 0.1256 (2.32), span 1.10 | 0.1171 (2.16), span 0.94 | 0.1250 (2.30), span 0.85 | 0.1135 (2.09), span 0.85 | 0.1192 (2.20), span 1.41 |
| AAPL | 0.1695 (2.99), span 0.39 | 0.1475 (2.60), span 1.46 | 0.1445 (2.55), span 1.15 | 0.1518 (2.67), span 0.96 | 0.1437 (2.53), span 0.94 | 0.1728 (3.05), span 1.20 |
| AMZN | 0.2216 (2.87), span 0.26 | 0.2210 (2.86), span 0.85 | 0.2159 (2.80), span 0.76 | 0.2255 (2.92), span 0.59 | 0.2133 (2.76), span 0.59 | 0.2143 (2.78), span 0.83 |
| BKNG | 0.2157 (1.92), span 1.18 | 0.2228 (1.98), span 3.22 | 0.2248 (2.00), span 4.14 | 0.2256 (2.01), span 2.68 | 0.2200 (1.96), span 3.47 | 0.2390 (2.12), span 1.06 |
| SPY | 0.1337 (2.63), span 0.44 | 0.1192 (2.35), span 1.43 | 0.1155 (2.27), span 1.36 | 0.1205 (2.37), span 0.99 | 0.1168 (2.30), span 1.08 | 0.1213 (2.39), span 0.86 |
| QQQ | 0.1363 (2.59), span 0.48 | 0.1217 (2.31), span 1.38 | 0.1263 (2.40), span 1.46 | 0.1352 (2.57), span 1.12 | 0.1266 (2.41), span 1.14 | 0.1466 (2.79), span 1.67 |
| SIRI | 0.1929 (1.61), span 0.40 | 0.1957 (1.63), span 1.27 | 0.2032 (1.69), span 1.41 | 0.2145 (1.79), span 1.04 | 0.1975 (1.65), span 1.20 | 0.2154 (1.80), span 0.32 |
| NIO | 0.1459 (2.43), span 0.87 | 0.1506 (2.51), span 3.62 | 0.1540 (2.57), span 4.16 | 0.1488 (2.48), span 2.44 | 0.1545 (2.58), span 3.45 | 0.1638 (2.73), span 1.32 |
| TLT | 0.1574 (3.12), span 0.45 | 0.1599 (3.17), span 1.63 | 0.1451 (2.88), span 1.70 | 0.1552 (3.08), span 1.20 | 0.1447 (2.87), span 1.24 | 0.1428 (2.83), span 0.56 |
| C | 0.1227 (2.67), span 0.38 | 0.1303 (2.84), span 1.22 | 0.1130 (2.46), span 1.22 | 0.1314 (2.87), span 0.90 | 0.1162 (2.53), span 0.94 | 0.1095 (2.39), span 0.75 |
| ROKU | 0.1943 (2.73), span 0.36 | 0.1916 (2.69), span 1.25 | 0.1835 (2.58), span 1.26 | 0.1851 (2.60), span 1.08 | 0.1844 (2.59), span 1.01 | 0.1868 (2.62), span 0.85 |
| ADBE | 0.1602 (2.65), span 0.47 | 0.1589 (2.63), span 1.52 | 0.1564 (2.58), span 1.43 | 0.1558 (2.57), span 1.21 | 0.1516 (2.51), span 1.28 | 0.1566 (2.59), span 0.82 |
| COG | 0.1031 (1.94), span 0.60 | 0.1089 (2.05), span 1.90 | 0.1059 (1.99), span 2.11 | 0.0981 (1.84), span 1.43 | 0.0998 (1.88), span 1.48 | 0.1035 (1.95), span 0.47 |
| PTON | 0.2169 (2.92), span 0.36 | 0.2131 (2.87), span 1.06 | 0.2131 (2.87), span 1.45 | 0.2120 (2.86), span 0.87 | 0.2077 (2.80), span 1.02 | 0.2551 (3.44), span 0.33 |
| VIAC | 0.1764 (3.08), span 0.31 | 0.1899 (3.31), span 0.89 | 0.1742 (3.04), span 0.93 | 0.1788 (3.12), span 0.68 | 0.1703 (2.97), span 0.79 | 0.1776 (3.10), span 0.26 |

## Every statistic: L1 above the floor, mean over the symbols

| statistic | `ladder_M_5d_2p` | `ladder_M_5d_2p_longfit` | `ladder_M_5d_2p_tiltfit` | `ladder_M_5d_2p_longORACLE` | `ladder_M_5d_2p_tiltORACLE` | `M_v2c_4x` |
|---|---:|---:|---:|---:|---:|---:|
| ask_cancellation_depth | +0.183 | +0.184 | +0.182 | +0.181 | +0.178 | +0.185 |
| ask_cancellation_levels | +0.080 | +0.085 | +0.078 | +0.084 | +0.077 | +0.084 |
| ask_volume | +0.036 | +0.039 | +0.037 | +0.037 | +0.037 | +0.048 |
| ask_volume_touch | +0.066 | +0.068 | +0.068 | +0.069 | +0.067 | +0.067 |
| bid_cancellation_depth | +0.173 | +0.175 | +0.171 | +0.176 | +0.170 | +0.184 |
| bid_cancellation_levels | +0.086 | +0.091 | +0.088 | +0.092 | +0.085 | +0.102 |
| bid_volume | +0.025 | +0.025 | +0.027 | +0.025 | +0.022 | +0.041 |
| bid_volume_touch | +0.070 | +0.074 | +0.072 | +0.074 | +0.069 | +0.083 |
| limit_ask_order_depth | +0.195 | +0.202 | +0.197 | +0.198 | +0.195 | +0.194 |
| limit_ask_order_levels | +0.097 | +0.104 | +0.095 | +0.100 | +0.093 | +0.090 |
| limit_bid_order_depth | +0.168 | +0.175 | +0.170 | +0.174 | +0.166 | +0.181 |
| limit_bid_order_levels | +0.090 | +0.096 | +0.088 | +0.095 | +0.086 | +0.097 |
| log_inter_arrival_time | +0.121 | +0.131 | +0.107 | +0.116 | +0.101 | +0.106 |
| log_time_to_cancel | +0.212 | +0.149 | +0.136 | +0.156 | +0.138 | +0.161 |
| message_type_mix | +0.025 | +0.028 | +0.026 | +0.026 | +0.025 | +0.021 |
| ofi | +0.055 | +0.068 | +0.063 | +0.067 | +0.057 | +0.053 |
| ofi_down | +0.064 | +0.068 | +0.066 | +0.075 | +0.060 | +0.079 |
| ofi_stay | +0.054 | +0.068 | +0.062 | +0.068 | +0.056 | +0.053 |
| ofi_up | +0.039 | +0.047 | +0.043 | +0.051 | +0.046 | +0.048 |
| orderbook_imbalance | +0.043 | +0.041 | +0.043 | +0.047 | +0.041 | +0.051 |
| returns | +0.080 | +0.081 | +0.080 | +0.084 | +0.077 | +0.083 |
| spread | +0.054 | +0.057 | +0.058 | +0.055 | +0.054 | +0.107 |
| vol_per_min | +0.119 | +0.043 | +0.037 | +0.052 | +0.042 | +0.059 |

# Diagnosis (diag_clock.py)

## a. Teacher forced on the validation day: is the predicted time gap calibrated?

Real stream fed in; the model's probability of each time octave, type summed out, averaged over the 400 real messages after every window start, against the real frequency. 'One-step draw': one gap drawn per message from the model and thrown away.

| model | symbol | P(gap >= 8.4 ms): predicted, real | P(gap >= 134 ms): predicted, real | P(gap >= 1.07 s): predicted, real | share above 10 ms: one-step draw, real | above 100 ms: one-step draw, real | mean gap ms: one-step draw, real |
|---|---|---|---|---|---|---|---|
| `ladder_M_5d_2p` | INTC | 0.2010, 0.1926 | 0.0715, 0.0656 | 0.0026, 0.0022 | 0.1953, 0.1861 | 0.0895, 0.0824 | 55.0, 31.0 |
| `ladder_M_5d_2p` | AAPL | 0.2141, 0.2114 | 0.0361, 0.0342 | 0.0002, 0.0001 | 0.2009, 0.2011 | 0.0546, 0.0513 | 17.9, 16.8 |
| `ladder_M_5d_2p` | C | 0.2304, 0.2318 | 0.0876, 0.0914 | 0.0039, 0.0039 | 0.2229, 0.2243 | 0.1082, 0.1117 | 42.7, 43.3 |
| `ladder_M_5d_2p` | AMZN | 0.3631, 0.3613 | 0.1444, 0.1288 | 0.0036, 0.0034 | 0.3530, 0.3505 | 0.1775, 0.1605 | 64.2, 56.7 |
| `ladder_M_5d_2p` | SPY | 0.1891, 0.1759 | 0.0279, 0.0207 | 0.0001, 0.0000 | 0.1789, 0.1651 | 0.0425, 0.0327 | 14.4, 11.7 |
| `M_v2c_4x` | INTC | 0.2115, 0.1926 | 0.0844, 0.0656 | 0.0036, 0.0022 | 0.2060, 0.1861 | 0.1030, 0.0824 | 41.8, 31.0 |
| `M_v2c_4x` | AAPL | 0.2179, 0.2114 | 0.0376, 0.0342 | 0.0002, 0.0001 | 0.2075, 0.2011 | 0.0558, 0.0513 | 18.7, 16.8 |
| `M_v2c_4x` | C | 0.2306, 0.2318 | 0.0892, 0.0914 | 0.0032, 0.0039 | 0.2241, 0.2243 | 0.1104, 0.1117 | 41.7, 43.3 |
| `M_v2c_4x` | AMZN | 0.3591, 0.3613 | 0.1609, 0.1288 | 0.0059, 0.0034 | 0.3520, 0.3505 | 0.1919, 0.1605 | 75.7, 56.7 |
| `M_v2c_4x` | SPY | 0.1960, 0.1759 | 0.0256, 0.0207 | 0.0001, 0.0000 | 0.1853, 0.1651 | 0.0399, 0.0327 | 14.0, 11.7 |

## b, c. Free-running rollouts against the real continuation of the same windows

Span = time the 400 generated messages cover; ratio of the medians over the windows. Quarters: messages 1 to 100 and 301 to 400.

| run (model, day, real messages in the window at the start, tilt, seed) | symbol | span ratio | share above 10 ms: generated, real | above 100 ms: generated, real | mean gap ms: generated, real | first quarter span, generated / real | last quarter |
|---|---|---:|---|---|---|---:|---:|
| `ladder_M_5d_2p 2019-12-30 context 64 tilt 0 seed 0` | INTC | 0.61 | 0.137, 0.186 | 0.051, 0.082 | 19.8, 31.0 | 0.91 | 0.27 |
| `ladder_M_5d_2p 2019-12-30 context 64 tilt 0 seed 0` | AAPL | 0.40 | 0.118, 0.201 | 0.023, 0.051 | 8.9, 16.8 | 0.55 | 0.21 |
| `ladder_M_5d_2p 2019-12-30 context 64 tilt 0 seed 0` | C | 0.40 | 0.147, 0.224 | 0.055, 0.112 | 21.7, 43.3 | 0.59 | 0.23 |
| `ladder_M_5d_2p 2019-10-30 context 64 tilt 0 seed 0` | INTC | 0.43 | 0.126, 0.187 | 0.043, 0.079 | 14.8, 28.7 | 0.67 | 0.22 |
| `ladder_M_5d_2p 2019-10-30 context 64 tilt 0 seed 0` | AAPL | 0.28 | 0.131, 0.288 | 0.032, 0.114 | 11.4, 35.5 | 0.47 | 0.11 |
| `ladder_M_5d_2p 2019-10-30 context 64 tilt 0 seed 0` | AMZN | 0.28 | 0.190, 0.342 | 0.067, 0.183 | 27.2, 80.0 | 0.51 | 0.14 |
| `ladder_M_5d_2p 2019-10-30 context 64 tilt 0 seed 0` | SPY | 0.36 | 0.085, 0.184 | 0.013, 0.041 | 6.1, 14.2 | 0.52 | 0.10 |
| `ladder_M_5d_2p 2019-10-30 context 64 tilt 0 seed 0` | CSCO | 0.53 | 0.159, 0.207 | 0.059, 0.097 | 22.4, 39.1 | 0.80 | 0.23 |
| `ladder_M_5d_2p 2019-10-30 context 64 tilt 0 seed 0` | MSFT | 0.43 | 0.118, 0.203 | 0.026, 0.068 | 9.6, 21.5 | 0.62 | 0.19 |
| `ladder_M_5d_2p 2019-10-30 context 64 tilt 0 seed 0` | QQQ | 0.52 | 0.106, 0.159 | 0.016, 0.036 | 6.7, 12.4 | 0.60 | 0.37 |
| `ladder_M_5d_2p 2019-10-30 context 64 tilt 0 seed 0` | SIRI | 0.56 | 0.244, 0.325 | 0.162, 0.240 | 146.2, 215.0 | 0.66 | 0.20 |
| `ladder_M_5d_2p 2019-10-30 context 64 tilt 0 seed 0` | BKNG | 0.94 | 0.374, 0.400 | 0.263, 0.299 | 464.9, 434.0 | 0.91 | 0.75 |
| `ladder_M_5d_2p 2019-12-30 context 127 tilt 0 seed 0` | INTC | 0.57 | 0.128, 0.186 | 0.047, 0.082 | 17.5, 31.0 | 0.84 | 0.29 |
| `ladder_M_5d_2p 2019-12-30 context 127 tilt 0 seed 0` | AAPL | 0.33 | 0.107, 0.201 | 0.022, 0.051 | 8.6, 16.8 | 0.53 | 0.13 |
| `ladder_M_5d_2p 2019-12-30 context 127 tilt 0 seed 0` | C | 0.44 | 0.149, 0.224 | 0.054, 0.112 | 21.0, 43.3 | 0.67 | 0.20 |
| `M_v2c_4x 2019-10-30 context 64 tilt 0 seed 0` | INTC | 0.98 | 0.191, 0.187 | 0.082, 0.079 | 28.8, 28.7 | 1.15 | 1.08 |
| `M_v2c_4x 2019-10-30 context 64 tilt 0 seed 0` | AAPL | 0.91 | 0.268, 0.288 | 0.100, 0.114 | 33.1, 35.5 | 0.93 | 0.86 |
| `M_v2c_4x 2019-10-30 context 64 tilt 0 seed 0` | AMZN | 0.67 | 0.281, 0.342 | 0.134, 0.183 | 53.5, 80.0 | 0.84 | 0.48 |
| `M_v2c_4x 2019-10-30 context 64 tilt 0 seed 0` | SPY | 0.77 | 0.155, 0.184 | 0.029, 0.041 | 10.8, 14.2 | 1.04 | 0.69 |
| `ladder_M_5d_2p 2019-12-30 context 32 tilt 0 seed 0` | INTC | 0.57 | 0.134, 0.186 | 0.051, 0.082 | 18.7, 31.0 | 0.93 | 0.36 |
| `ladder_M_5d_2p 2019-12-30 context 32 tilt 0 seed 0` | AAPL | 0.39 | 0.118, 0.201 | 0.022, 0.051 | 9.0, 16.8 | 0.57 | 0.22 |
| `ladder_M_5d_2p 2019-12-30 context 32 tilt 0 seed 0` | C | 0.39 | 0.145, 0.224 | 0.053, 0.112 | 21.6, 43.3 | 0.52 | 0.23 |
| `ladder_M_5d_2p 2019-10-30 context 64 tilt 0.056 seed 0` | CSCO | 1.20 | 0.246, 0.207 | 0.128, 0.097 | 72.7, 39.1 | 1.77 | 1.02 |
| `ladder_M_5d_2p 2019-10-30 context 64 tilt 0.056 seed 0` | MSFT | 0.85 | 0.186, 0.203 | 0.056, 0.068 | 19.3, 21.5 | 1.13 | 0.75 |
| `ladder_M_5d_2p 2019-10-30 context 64 tilt 0.056 seed 0` | QQQ | 1.41 | 0.197, 0.159 | 0.053, 0.036 | 18.9, 12.4 | 1.34 | 1.30 |
| `ladder_M_5d_2p 2019-10-30 context 64 tilt 0.056 seed 0` | SIRI | 2.33 | 0.462, 0.325 | 0.370, 0.240 | 609.5, 215.0 | 1.68 | 2.84 |
| `ladder_M_5d_2p 2019-10-30 context 64 tilt 0.056 seed 0` | BKNG | 2.97 | 0.533, 0.400 | 0.439, 0.299 | 1470.8, 434.0 | 2.34 | 3.28 |
| `ladder_M_5d_2p 2019-10-30 context 64 tilt 0 long_bias 0.86 seed 0` | CSCO | 1.25 | 0.256, 0.207 | 0.127, 0.097 | 51.6, 39.1 | 1.66 | 0.92 |
| `ladder_M_5d_2p 2019-10-30 context 64 tilt 0 long_bias 0.86 seed 0` | MSFT | 0.98 | 0.203, 0.203 | 0.064, 0.068 | 21.5, 21.5 | 1.36 | 0.41 |
| `ladder_M_5d_2p 2019-10-30 context 64 tilt 0 long_bias 0.86 seed 0` | QQQ | 1.31 | 0.194, 0.159 | 0.049, 0.036 | 17.4, 12.4 | 1.57 | 0.85 |
| `ladder_M_5d_2p 2019-10-30 context 64 tilt 0 long_bias 0.86 seed 0` | SIRI | 1.85 | 0.481, 0.325 | 0.371, 0.240 | 421.5, 215.0 | 1.44 | 1.83 |
| `ladder_M_5d_2p 2019-10-30 context 64 tilt 0 long_bias 0.86 seed 0` | BKNG | 2.19 | 0.578, 0.400 | 0.442, 0.299 | 1018.1, 434.0 | 1.65 | 2.15 |
| `ladder_M_5d_2p 2019-10-30 governor FIRST DESIGN (abandoned) seed 0` | INTC | 434.78 | 0.181, 0.187 | 0.097, 0.079 | 21119.7, 28.7 | 0.99 | 3.34 |
| `ladder_M_5d_2p 2019-10-30 governor FIRST DESIGN (abandoned) seed 0` | AAPL | 1.21 | 0.296, 0.288 | 0.127, 0.114 | 2940.7, 35.5 | 0.76 | 1.47 |
| `ladder_M_5d_2p 2019-10-30 governor FIRST DESIGN (abandoned) seed 0` | AMZN | 1.06 | 0.345, 0.342 | 0.178, 0.183 | 1795.9, 80.0 | 0.78 | 0.94 |
| `ladder_M_5d_2p 2019-10-30 governor FIRST DESIGN (abandoned) seed 0` | SPY | 2.47 | 0.173, 0.184 | 0.069, 0.041 | 9622.1, 14.2 | 1.01 | 2.00 |
| `ladder_M_5d_2p 2019-10-30 governor FIRST DESIGN (abandoned) seed 0` | CSCO | 349.04 | 0.220, 0.207 | 0.128, 0.097 | 20762.0, 39.1 | 1.08 | 8.50 |
| `ladder_M_5d_2p 2019-10-30 context 64 tilt 0 governor seed 0` | INTC | 0.45 | 0.137, 0.187 | 0.045, 0.079 | 25.4, 28.7 | 0.67 | 0.46 |
| `ladder_M_5d_2p 2019-10-30 context 64 tilt 0 governor seed 0` | AAPL | 0.62 | 0.228, 0.288 | 0.075, 0.114 | 26.3, 35.5 | 0.52 | 0.63 |
| `ladder_M_5d_2p 2019-10-30 context 64 tilt 0 governor seed 0` | AMZN | 0.68 | 0.301, 0.342 | 0.140, 0.183 | 71.9, 80.0 | 0.68 | 0.73 |
| `ladder_M_5d_2p 2019-10-30 context 64 tilt 0 governor seed 0` | SPY | 0.59 | 0.126, 0.184 | 0.022, 0.041 | 9.4, 14.2 | 0.64 | 0.54 |
| `ladder_M_5d_2p 2019-10-30 context 64 tilt 0 governor seed 0` | CSCO | 0.52 | 0.164, 0.207 | 0.061, 0.097 | 22.7, 39.1 | 0.61 | 0.48 |
| `ladder_M_5d_2p 2019-10-30 context 64 tilt 0 governor seed 0` | MSFT | 0.61 | 0.159, 0.203 | 0.043, 0.068 | 31.9, 21.5 | 0.60 | 0.61 |
| `ladder_M_5d_2p 2019-10-30 context 64 tilt 0 governor seed 0` | QQQ | 0.63 | 0.123, 0.159 | 0.020, 0.036 | 8.1, 12.4 | 0.60 | 0.64 |
| `ladder_M_5d_2p 2019-10-30 context 64 tilt 0 governor seed 0` | SIRI | 0.62 | 0.272, 0.325 | 0.178, 0.240 | 173.7, 215.0 | 0.64 | 0.40 |
| `ladder_M_5d_2p 2019-10-30 context 64 tilt 0 governor seed 0` | BKNG | 1.40 | 0.431, 0.400 | 0.320, 0.299 | 705.4, 434.0 | 1.11 | 1.40 |
| `ladder_M_5d_2p 2019-10-30 context 64 tilt 0 governor horizon 16 seed 0` | INTC | 0.31 | 0.113, 0.187 | 0.032, 0.079 | 11.5, 28.7 | 0.55 | 0.30 |
| `ladder_M_5d_2p 2019-10-30 context 64 tilt 0 governor horizon 16 seed 0` | AAPL | 0.55 | 0.218, 0.288 | 0.064, 0.114 | 22.7, 35.5 | 0.59 | 0.49 |
| `ladder_M_5d_2p 2019-10-30 context 64 tilt 0 governor horizon 16 seed 0` | SPY | 0.44 | 0.106, 0.184 | 0.013, 0.041 | 6.2, 14.2 | 0.63 | 0.41 |
| `ladder_M_5d_2p 2019-10-30 context 64 tilt 0 governor horizon 16 seed 0` | SIRI | 0.52 | 0.251, 0.325 | 0.159, 0.240 | 134.6, 215.0 | 0.51 | 0.40 |
| `ladder_M_5d_2p 2019-10-30 context 64 tilt 0 governor horizon 16 seed 0` | BKNG | 0.94 | 0.396, 0.400 | 0.276, 0.299 | 686.0, 434.0 | 0.98 | 1.07 |
| `ladder_M_5d_2p 2019-10-30 context 64 tilt 0 governor horizon 4 seed 0` | INTC | 0.25 | 0.095, 0.187 | 0.023, 0.079 | 8.5, 28.7 | 0.38 | 0.19 |
| `ladder_M_5d_2p 2019-10-30 context 64 tilt 0 governor horizon 4 seed 0` | AAPL | 0.44 | 0.195, 0.288 | 0.049, 0.114 | 24.8, 35.5 | 0.56 | 0.36 |
| `ladder_M_5d_2p 2019-10-30 context 64 tilt 0 governor horizon 4 seed 0` | SPY | 0.33 | 0.089, 0.184 | 0.011, 0.041 | 8.6, 14.2 | 0.54 | 0.25 |
| `ladder_M_5d_2p 2019-10-30 context 64 tilt 0 governor horizon 4 seed 0` | SIRI | 0.44 | 0.245, 0.325 | 0.151, 0.240 | 115.5, 215.0 | 0.55 | 0.30 |
| `ladder_M_5d_2p 2019-10-30 context 64 tilt 0 governor horizon 4 seed 0` | BKNG | 1.01 | 0.399, 0.400 | 0.276, 0.299 | 581.2, 434.0 | 0.85 | 0.86 |

Rollouts already on disk (validation day), span ratio over the symbols (geometric mean, smallest to largest):

- `ladder_M_5d_2p_seed0`: 0.47 (0.26 to 1.24), 17 symbols
- `ladder_M_5d_2p_seed1`: 0.45 (0.26 to 1.11), 17 symbols
- `M_v2c_4x_seed0`: 0.77 (0.25 to 1.63), 17 symbols
- `M_v2c_4x_seed1`: 0.78 (0.26 to 1.71), 17 symbols
- `S_v2_seed0`: 0.88 (0.25 to 2.18), 17 symbols
- `ladder_M_5d_2p_tiltfit_seed0`: 1.49 (0.77 to 4.54), 17 symbols
- `ladder_M_5d_2p_tiltfit_seed1`: 1.48 (0.76 to 4.27), 17 symbols
- `ladder_M_5d_2p_tiltORACLE_seed0`: 1.19 (0.59 to 3.50), 17 symbols
- `ladder_M_5d_2p_tiltORACLE_seed1`: 1.19 (0.58 to 3.49), 17 symbols
- `ladder_M_5d_2p_longfit_seed0`: 1.45 (0.79 to 3.40), 17 symbols
- `ladder_M_5d_2p_longfit_seed1`: 1.41 (0.88 to 3.84), 17 symbols
- `ladder_M_5d_2p_longORACLE_seed0`: 1.12 (0.61 to 2.59), 17 symbols
- `ladder_M_5d_2p_longORACLE_seed1`: 1.09 (0.56 to 2.77), 17 symbols

## Where the feedback runs

The model's own probability that the next gap is 8.4 ms or longer, averaged over the windows, by quarter of the rollout. free: everything sampled; real_gaps: the real time gaps fed in, the rest sampled; real_rest: the real messages, only the gaps sampled.

| run | symbol | model's P(gap >= 8.4 ms), quarters 1 to 4 | real frequency, quarters 1 to 4 | span ratio | share of executions (E), quarter 1 -> 4, real |
|---|---|---|---|---:|---|
| `ladder_M_5d_2p free` | INTC | 0.167, 0.143, 0.140, 0.123 | 0.182, 0.201, 0.193, 0.194 | 0.61 | 0.050 -> 0.052, 0.025 |
| `ladder_M_5d_2p free` | AAPL | 0.158, 0.131, 0.116, 0.106 | 0.212, 0.212, 0.208, 0.213 | 0.40 | 0.060 -> 0.098, 0.040 |
| `ladder_M_5d_2p free` | C | 0.179, 0.150, 0.155, 0.133 | 0.223, 0.238, 0.231, 0.235 | 0.40 | 0.026 -> 0.049, 0.012 |
| `ladder_M_5d_2p real_gaps` | INTC | 0.177, 0.193, 0.180, 0.181 | 0.182, 0.201, 0.193, 0.194 | 1.00 | 0.052 -> 0.071, 0.025 |
| `ladder_M_5d_2p real_gaps` | AAPL | 0.198, 0.197, 0.194, 0.203 | 0.212, 0.212, 0.208, 0.213 | 1.00 | 0.061 -> 0.091, 0.040 |
| `ladder_M_5d_2p real_gaps` | C | 0.202, 0.227, 0.223, 0.228 | 0.223, 0.238, 0.231, 0.235 | 1.00 | 0.025 -> 0.048, 0.012 |
| `ladder_M_5d_2p real_rest` | INTC | 0.190, 0.208, 0.204, 0.204 | 0.182, 0.201, 0.193, 0.194 | 1.02 | 0.027 -> 0.019, 0.025 |
| `ladder_M_5d_2p real_rest` | AAPL | 0.202, 0.200, 0.193, 0.199 | 0.212, 0.212, 0.208, 0.213 | 0.78 | 0.037 -> 0.041, 0.040 |
| `ladder_M_5d_2p real_rest` | C | 0.202, 0.214, 0.203, 0.210 | 0.223, 0.238, 0.231, 0.235 | 0.61 | 0.012 -> 0.012, 0.012 |
| `M_v2c_4x free` | INTC | 0.225, 0.199, 0.199, 0.205 | 0.182, 0.201, 0.193, 0.194 | 1.32 | 0.035 -> 0.039, 0.025 |
| `M_v2c_4x free` | AAPL | 0.243, 0.248, 0.239, 0.247 | 0.212, 0.212, 0.208, 0.213 | 1.23 | 0.049 -> 0.073, 0.040 |
| `ladder_M_5d_2p free tilt 0.056` | INTC | 0.209, 0.183, 0.184, 0.192 | 0.182, 0.201, 0.193, 0.194 | 1.67 | 0.046 -> 0.053, 0.025 |
| `ladder_M_5d_2p free tilt 0.056` | AAPL | 0.196, 0.191, 0.186, 0.187 | 0.212, 0.212, 0.208, 0.213 | 1.14 | 0.059 -> 0.089, 0.040 |
| `ladder_M_5d_2p free tilt 0.056` | C | 0.209, 0.198, 0.230, 0.207 | 0.223, 0.238, 0.231, 0.235 | 1.22 | 0.023 -> 0.047, 0.012 |

## The fit of the one number (fit_tilt.py)

tilt: the odds of every time octave against the one below are multiplied by exp(number). long_bias: the odds of a gap of 8.4 ms or more against a shorter one are multiplied by exp(number).

| fit | which number | where it was fitted | fitted value | measured: value -> span ratio (geometric mean over the symbols) |
|---|---|---|---:|---|
| `ladder_M_5d_2p 2019-12-30` (INTC, AAPL, AMZN, SPY) | tilt | ORACLE: fitted on the validation day itself | 0.045 | 0.0000 -> 0.438; 0.0600 -> 1.317; 0.0450 -> 0.995 |
| `ladder_M_5d_2p 2019-10-30` (INTC, AAPL, AMZN, SPY) | tilt | fitted on a train day; the validation day was not read | 0.056 | 0.0000 -> 0.323; 0.0600 -> 1.057; 0.0572 -> 1.064 |
| `ladder_M_5d_2p 2019-10-30 long_bias` (INTC, AAPL, AMZN, SPY) | long_bias | fitted on a train day; the validation day was not read | 0.860 | 0.0000 -> 0.323; 0.5000 -> 0.628; 0.8501 -> 0.989 |
| `ladder_M_5d_2p 2019-12-30 long_bias` (INTC, AAPL, AMZN, SPY) | long_bias | ORACLE: fitted on the validation day itself | 0.630 | 0.0000 -> 0.438; 0.5000 -> 0.866; 0.6057 -> 0.955; 0.6269 -> 0.990 |
| `ladder_L_5d_2p 2019-10-30` (INTC, AAPL, AMZN, SPY) | tilt | fitted on a train day; the validation day was not read | 0.044 | 0.0000 -> 0.507; 0.0600 -> 1.273; 0.0443 -> 1.024 |
| `M_v2c_4x 2019-10-30` (INTC, AAPL, AMZN, SPY) | tilt | fitted on a train day; the validation day was not read | 0.013 | 0.0000 -> 0.812; 0.0600 -> 2.189; 0.0126 -> 0.982 |
| `ladder_XL_5d_2p_s1 2019-10-30` (INTC, AAPL, AMZN, SPY) | tilt | fitted on a train day; the validation day was not read | 0.059 | 0.0000 -> 0.455; 0.0600 -> 1.018 |
| `ladder_XL_5d_2p 2019-10-30` (INTC, AAPL, AMZN, SPY) | tilt | fitted on a train day; the validation day was not read | 0.069 | 0.0000 -> 0.363; 0.0600 -> 0.866; 0.0699 -> 1.033 |
| `data_L_1d_eqsteps 2019-10-30` (INTC, AAPL, AMZN, SPY) | tilt | fitted on a train day; the validation day was not read | 0.056 | 0.0000 -> 0.510; 0.0600 -> 1.063; 0.0550 -> 0.987 |
| `data_L_panel_eqsteps 2019-10-30` (INTC, AAPL, AMZN, SPY) | tilt | fitted on a train day; the validation day was not read | 0.046 | 0.0000 -> 0.514; 0.0600 -> 1.247; 0.0451 -> 0.948 |
| `ctx2048_M_5d_2p 2019-10-30` (INTC, AAPL, AMZN, SPY) | tilt | fitted on a train day; the validation day was not read | 0.050 | 0.0000 -> 0.403; 0.0600 -> 1.183; 0.0506 -> 1.039 |
| `ctx512_M_5d_2p 2019-10-30` (INTC, AAPL, AMZN, SPY) | tilt | fitted on a train day; the validation day was not read | 0.053 | 0.0000 -> 0.352; 0.0600 -> 1.146; 0.0531 -> 1.013 |
| `ladder_XXL_5d_2p 2019-10-30` (INTC, AAPL, AMZN, SPY) | tilt | fitted on a train day; the validation day was not read | 0.056 | 0.0000 -> 0.441; 0.0600 -> 1.081; 0.0548 -> 0.969 |
| `ladder_H_5d_2p 2019-10-30` (INTC, AAPL, AMZN, SPY) | tilt | fitted on a train day; the validation day was not read | 0.061 | 0.0000 -> 0.400; 0.0600 -> 0.919; 0.0661 -> 1.069; 0.0635 -> 1.120 |
| `ctx2048_L_5d_2p 2019-10-30` (INTC, AAPL, AMZN, SPY) | tilt | fitted on a train day; the validation day was not read | 0.074 | 0.0000 -> 0.373; 0.0600 -> 0.840; 0.0729 -> 0.947; 0.0754 -> 1.039 |
| `ctx8192_M_5d_2p 2019-10-30` (INTC, AAPL, AMZN, SPY) | tilt | fitted on a train day; the validation day was not read | 0.038 | 0.0000 -> 0.568; 0.0600 -> 1.422; 0.0370 -> 0.971 |
| `ctx8192b8_M_5d_2p 2019-10-30` (INTC, AAPL, AMZN, SPY) | tilt | fitted on a train day; the validation day was not read | 0.035 | 0.0000 -> 0.592; 0.0600 -> 1.572; 0.0322 -> 0.898; 0.0344 -> 0.992 |
| `dbn_L_dec3d 2019-12-27` (INTC, AAPL, AMZN, SPY) | tilt | fitted on a train day; the validation day was not read | 0.045 | 0.0000 -> 0.429; 0.0600 -> 1.309; 0.0455 -> 1.031 |
| `dbn_L_old3d 2019-10-30` (INTC, AAPL, AMZN, SPY) | tilt | fitted on a train day; the validation day was not read | 0.049 | 0.0000 -> 0.454; 0.0600 -> 1.200; 0.0487 -> 0.975 |
| `std_L_c2048_dec8 2019-10-30` (INTC, AAPL, AMZN, SPY) | tilt | fitted on a train day; the validation day was not read | 0.058 | 0.0000 -> 0.367; 0.0600 -> 1.029 |
