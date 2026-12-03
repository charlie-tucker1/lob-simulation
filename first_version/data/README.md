# data/: manifests only

The raw Nasdaq files, the parsed days, the windows and the scoring folders are not in the repository. `manifests/`
records what they were on the author's machine, so that a rebuilt copy can be compared with them
(`./reproduce.sh` does the comparison).

| File | What it records |
|---|---|
| `manifests/raw.json` | the five raw files: URL, listed and received bytes, md5 and sha256 as computed |
| `manifests/lobster-<day>.json` | the itch-book export of INTC for the day: command, rows, bytes, sha256 |
| `manifests/trimmed-<day>.json` | rows dropped by the 09:45 to 15:45 trim and by the type filter, and rows kept |
| `manifests/segments-<day>.json` | the windows of the day: their start offsets and the sha256 of every window file |

## Days

| Raw file | Day | Role | Bytes | Rows kept | Windows |
|---|---|---|---:|---:|---:|
| `07302019.NASDAQ_ITCH50.gz` | 2019-07-30 | train | 3,662,140,094 | 691,654 | 200 |
| `08302019.NASDAQ_ITCH50.gz` | 2019-08-30 | train | 4,075,649,457 | 860,660 | 200 |
| `10302019.NASDAQ_ITCH50.gz` | 2019-10-30 | train | 3,872,931,242 | 862,534 | 200 |
| `12302019.NASDAQ_ITCH50.gz` | 2019-12-30 | validation | 3,524,013,057 | 662,733 | 200 |
| `01302020.NASDAQ_ITCH50.gz` | 2020-01-30 | test | 5,597,158,940 | 1,517,200 | 200 |

Bytes: `manifests/raw.json`, key `content_length_listed`. Rows kept (INTC, 09:45 to 15:45, event types 1 to 4):
`manifests/trimmed-<day>.json`, key `rows_final`. Windows: `manifests/segments-<day>.json`, key `N_seq`. For the test
day the last two numbers are from `reports/validate-2020-01-30.md` (line `CHECK V8`), because the three per-day
manifests of the test day are not included; `./reproduce.sh --day 01302020` writes them again.

A window is 500 consecutive rows (`L_seq`): 100 rows of context (`n_prefix`) and 400 scored rows (`n_scored`).
`manifests/segments-2019-12-30.json` is the definition of the 200 Intel validation-day windows. The second version's
scorecard scores its Intel rollouts on these same windows.

In the three `lobster-<day>.json` manifests that held absolute paths of the working machine, the paths were replaced by
paths relative to `first_version/`. Nothing else was changed.

## Layout after a rebuild

`raw/<MMDDYYYY>.NASDAQ_ITCH50.gz` · `lobster/<YYYY-MM-DD>/INTC_<date>_34200000_57600000_{message,orderbook}_10.csv`
(itch-book 0.2.1 export, 09:30 to 16:00) · `segments/<date>/{cond,real}/INTC_<date>_{message,orderbook}_real_id_<N>.csv`
(100 context rows and 400 scored rows per window) · `bench/<MODEL>/INTC/<PERIOD>/{data_real,data_gen,data_cond}`
(symbolic links assembled by `lobfid/bench.py`).
