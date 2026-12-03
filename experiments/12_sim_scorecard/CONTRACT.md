# The simulation scorecard: contract for generators

One scorecard for every model family: a generator continues 200 real starting points, writes
its rollouts as the files below, and one command scores them. This file is the definition of
the method. Sections 1 to 5 are the first form (one stock, INTC); section 6 extends it to the
17 stocks. `first_version/` is the one-stock first version of the project, at the root of
this repository; its `data/` folder is rebuilt by the reader (see the README of this folder).

## 1. What is scored

- Symbol INTC, day **2019-12-30** (validation). Never 2020-01-30.
- **200 windows**, the ones the segments of `first_version/` define for that day. Window `RRRRR`
  (00001 to 00200) is 500 consecutive LOBSTER rows of the day between 09:45 and 15:45:
  **100 real context rows, then 400 rows that you generate.** Your 400 rows are compared, pooled
  over the 200 windows, with the 400 real rows that followed.
- One rollout per window (`gen_id` 0). Temperature 1 and plain sampling unless your label says
  otherwise. State the sampler seed in the label (`..._seed0`, `..._seed1`): the gap between two
  seeds of one model is the noise bar.

## 2. Where generation starts

`experiments/12_sim_scorecard/starts.json` has one entry per window; load it with
`common.load_starts()` or plain `json`. The same point is given two ways.

**As segment files of the first version** (read only, never write there):
`first_version/data/segments/2019-12-30/cond/INTC_2019-12-30_{message,orderbook}_real_id_RRRRR.csv`
are the 100 context rows. The last orderbook row is the book you start from, the last time is
your clock. (`.../real/...` are the 400 real rows: the answer. Do not read them when generating.)

**As indices into the lobzip stream** of that symbol-day
(`s = common.real_stream()`, which is `book.relabel_ids(data.load_stream("INTC", "2019-12-30"))`,
749,489 messages from 04:00):

| field | meaning |
|---|---|
| `g0` | index of the FIRST MESSAGE YOU GENERATE. Messages `0 .. g0-1` are the real past |
| `t0_ns` | time of message `g0-1`, ns since midnight: your clock starts here |
| `c0` | index of the message of the first context row (the 100 rows are messages `c0 .. g0-1`) |
| `seg_row` | first context row among the day's 662,733 rows (09:45 to 15:45) |
| `split_replace` | see below; true in 11 windows |

**What you may condition on:** any real message of 2019-12-30 before the start of that window
(`s[:g0]`: more than the 100 rows is allowed; a book built from the whole past is what the
lobzip models need), and anything from the train days. Never a message at or after `g0` of
that window's own continuation.

One stream message is one LOBSTER row, except a replace (ITCH `U`), which is two rows: a delete
of the old order, then an add of the new one. In 11 windows the cut between context and
generation falls between those two rows. Then the whole replace is context (`g0` is the message
after it; the last context book row already shows the book after the replace), and the real
file's first row has no generated counterpart. Nothing for you to do.

## 3. The files you write

A folder of your choice (under `data/`, not inside `first_version/`) with, for each window, two csv
files without header, **exactly 400 rows each**:

```
INTC_2019-12-30_message_real_id_RRRRR_gen_id_0.csv
INTC_2019-12-30_orderbook_real_id_RRRRR_gen_id_0.csv
```

**Message file**, 6 columns, one row per event:

| column | content |
|---|---|
| time | seconds after midnight as text with 9 decimals (`35100.230987589`); never decreasing; first row not before `t0_ns` |
| event_type | 1 = add a limit order; 2 = cancel part of an order; 3 = delete a whole order; 4 = execution of a visible resting order. Nothing else (no hidden executions, type 5) |
| order_id | integer below 2^31. An add introduces an id; a cancel, delete or execution carries the id of the order it acts on. Orders that rested before the start: their id from the renumbered stream, or any id no add row of the file uses (the first version's exporter writes 0). Only `log_time_to_cancel` reads this column (it joins a cancel to the add of the same id inside the file) |
| size | shares: added, cancelled, deleted (all the order had left) or executed |
| price | dollars x 10,000 (a cent is 100): the order's limit price; for an execution at another price (ITCH `C`) the execution price |
| direction | +1 = a buy order (bid side), -1 = a sell order (ask side); for cancels, deletes and executions the side of the RESTING order |

**Orderbook file**, 40 integer columns: the book AFTER the message of the same row, 10 levels,
`ask price 1, ask size 1, bid price 1, bid size 1, ask price 2, ...`; prices in dollars x 10,000,
sizes in shares (all visible orders at the price). A missing level is price `9999999999` (ask)
or `-9999999999` (bid) with size 0. A replace is two message rows at one time, and BOTH of its
book rows show the book after the whole replace (the real files do the same). If row 400 is the
delete half of a replace, stop there.

**If your generator produces order-level messages in the lobzip stream form**, do not write the
csv yourself. Save `rollouts.npz` with `real_id` (W,) and the stream columns `ts, type, side,
price, size, order_id, old_order_id`, each (W, n) with n >= 400 messages generated after message
`g0-1` (ids continue the renumbered stream: an existing order by its id there, a new order by
any id that is not live), and run

```
cd experiments/12_sim_scorecard && python convert.py --npz <rollouts.npz> --out <folder>
```

It applies each rollout to the real book at `g0`, makes the rows and book rows and cuts at 400
rows. From Python: `lobster.rows_from_stream(cont, book_at_g0)` and
`lobster.write_pair(folder, real_id, msg[:400], books[:400])`; `lobster.DayBook(s).at(g0)` is
the real book at `g0`.

## 4. The one command

```
python experiments/12_sim_scorecard/score.py --gen <folder> --name <label>      # from the repository root
```

- Checks the folder first (200 x 2 files, 400 rows, 6 and 40 columns, event types, directions)
  and stops with a message if the benchmark's loader would misread it. It also counts, without
  stopping, crossed or one-sided book rows and clocks that run backwards.
- Writes `data/sim12/scores/<label>/scores.json`: for each of 23 statistics (the benchmark's 21
  defaults plus `message_type_mix` and `returns`) `l1`, `l1_ci`, `w1`, `w1_ci`, and under
  `aggregate` their means (`l1_mean`, `w1_mean`), medians and interquartile means. Lower is
  better; real rows scored against themselves give 0.
- Adds the short form to `experiments/12_sim_scorecard/results.json` under `scores.<label>`.
- CPU only, no GPU lock needed. `--windows 5` is a smoke test on the first 5 windows (10 s); its
  file is marked `"smoke": true` and is not a score.
- It reads `first_version/` (the real windows and the benchmark wrapper) and writes nothing there.

## 5. Reference labels

`real_as_generated` (the real continuation through the same converter: the zero point) and the
exact-token baselines are listed with their numbers in `results.json` and `tables.md`. Compare a
label with those, and read any difference smaller than the two-seed gap of a baseline as noise.

## 6. More symbols (everything above is unchanged and INTC stays the default)

The same contract holds per symbol for the 17 symbols of `symbols.json` (list A: nine panel
symbols; list B: eight outside the panel, two of them outside the whole-market training
universe). What changes for a symbol `SYM` other than INTC:

| | INTC | any other `SYM` |
|---|---|---|
| windows | `starts.json` | `starts/SYM.json`, same fields (`common.load_starts_of("SYM")`) |
| how many | 200 | `n_windows` of that file: 200 where the symbol has 180,000 rows between 09:45 and 15:45, fewer otherwise (BKNG 93, SIRI 60, PTON 132) |
| real past | `common.real_stream()` | `common.real_stream_of("SYM")` (panel: the stream cache; others: `data/sim12/packs`) |
| context and real rows | the segment files of `first_version/` | `data/sim12/sym/SYM/ref/{cond,real}/SYM_2019-12-30_{message,orderbook}_real_id_RRRRR.csv`, written by this experiment's converter |
| file names you write | `INTC_2019-12-30_..._real_id_RRRRR_gen_id_0.csv` | `SYM_2019-12-30_..._real_id_RRRRR_gen_id_0.csv` |
| convert | `convert.py --npz F --out DIR` | `convert.py --npz F --out DIR --symbol SYM` |
| score | `score.py --gen DIR --name LABEL` | `score.py --gen DIR --name LABEL --symbol SYM` |
| scores | `data/sim12/scores/LABEL/scores.json`, `results.json` `scores.LABEL` | `data/sim12/sym/SYM/scores/LABEL/scores.json`, `results.json` `by_symbol.SYM.scores.LABEL` |

Window rule for every symbol: the LOBSTER rows of the day between 09:45 and 15:45,
`n = min(200, rows // 900)` windows, window k starting at row `k * (rows // n)`; for INTC that
is exactly the 200 windows of the first version (checked by `make_starts.py`). Use one label for all symbols of a model;
`summarize.py` then writes `results.json` `summary.LABEL` (each symbol and the mean over them)
and `make_table_symbols.py` the tables (`tables_symbols.md`). Each symbol has its own floor
(`real_next400`) and its own baseline rows there: compare a label with those of the SAME symbol.
A schema v2 checkpoint needs none of this by hand:
`run_ckpt.py --ckpt F --name LABEL --symbols AB` samples and scores the whole list.
