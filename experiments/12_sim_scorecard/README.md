# 12 sim scorecard: how every model of the talk is judged

## Question

How close is a model's simulated order flow to what really happened, measured the same way for every
model? Bits per message (the training loss) cannot answer this, because they are measured one step ahead
on real data. This folder scores what a model generates on its own.

## What was done

**The day and the stocks.** Validation day 2019-12-30, 17 stocks (`symbols.json`).

| list | stocks | seen in training by |
|---|---|---|
| A, 9 stocks | INTC, CSCO, MSFT, AAPL, AMZN, BKNG, SPY, QQQ, SIRI | every model. They are 9 of the 24 stocks the small 24-stock models were trained on |
| B, 8 stocks | NIO, TLT, C, ROKU, ADBE, COG, PTON, VIAC | the whole-market models only (other days). The 24-stock models never saw them. PTON and VIAC are not in the whole-market training list either, so no model trained on them |

**Starting moments.** For each stock, take the rows of the day between 09:45 and 15:45 in LOBSTER form
(one row per message, two for a replace). `n = min(200, rows // 900)` windows are spread evenly: window
`k` starts at row `k * (rows // n)`. A window is 100 real rows of context, then 400 rows to generate, then
the 400 real rows after those. 14 stocks have 200 windows, BKNG 93, SIRI 60 and PTON 132: 3,085 in all
(`starts.json` for INTC, `starts/<SYM>.json` for the others, written by `make_starts.py`).

**Rollouts.** A rollout is one continuation of one starting moment. The matching engine holds the real
book at the start, built from the whole real day up to that message. The model's attention window holds
the last real messages before the start: half its window by default, so 64 for a window of 128, 256 for
512, 1,024 for 2,048, and 4,000 for the window of 8,192 (`results.json`, `samples.<label>.context_messages`).
The model then generates 400 messages at temperature 1 with nothing truncated (`lobzip/nn/api2.py`,
called by `sample.py` and `cloud_sample.py`). A draw that is impossible for the current book (no such
live order, more shares than the order has, or an add or replace that would lock or cross the book) is
thrown away and the message is drawn again. After 50 failed tries the message is forced to be a plain add
(`samples.<label>.repaired_messages_forced_add` counts these).

**From messages to LOB-Bench input.** `convert.py` applies each rollout to the real book at its start and
`lobster.py` writes two files per window, 400 rows each: a message file (time, event type, order id, size,
price, direction) and a book file (10 levels per side after each message). This is the format LOB-Bench
reads. `CONTRACT.md` is the exact definition of the files.

**Statistics.** LOB-Bench compares the generated rows with the 400 real rows that followed the same start,
pooled over the windows of a stock. 23 statistics: LOB-Bench's 21 defaults, and two added in
`first_version/lobbench_runner/custom_scores.py` (`message_type_mix` and `returns`). For each statistic the
score is the L1 distance between the two histograms (0 to 1). A stock's score is the mean L1 over the 23.

**The floor.** For each stock the 400 real rows after the scored 400 are scored as if a model had generated
them (label `real_next400`). That mean L1 is the stock's floor: the distance of a second real sample from
the real data. It is 0.046 to 0.120 depending on the stock (`tables_floors.md`), so raw distances are not
averaged. A model's score on a stock is its mean L1 divided by the stock's floor, and its score on the
scorecard is the plain mean of that ratio over the 17 stocks. A perfect simulator would sit at 1 floor.

**Seeds and the noise rule.** Every model is sampled twice (sampler seeds 0 and 1) and the two are
averaged; their difference is the sampler-seed gap. Two models are called different only if their scores
differ by more than twice the largest of their sampler-seed gaps and the training-seed gap. The
training-seed gap is 0.06 floors as trained and 0.02 with the clock repair (the two training seeds of the
94.8 million model, `ladder_XL_5d_2p` and `ladder_XL_5d_2p_s1`), so as trained a gap under 0.12 floors is
not called a difference. The rule is written in `experiments/17_test_day/PREREGISTRATION.md`, section 6.

**The clock repair ("tilt").** The time gap of a message is written in octaves (octave `k` is a gap of
2^(k-1) to 2^k nanoseconds). The repair adds `tilt * k` to the model's logit of octave `k` before the draw.
A positive tilt makes long gaps more likely and slows the simulated clock. It is one constant per model.
It is fitted on a training day (2019-10-30; 2019-12-27 for `dbn_L_dec3d`) on four stocks (INTC, AAPL, AMZN,
SPY, 100 windows each) so that the time spanned by 400 generated messages matches the real time
(`fit_tilt.py`, or `cloud_fit_tilt.py` on a remote machine). The fitted values are 0.035 to 0.075, and 0.013 for the 24-stock
model `M_v2c_4x` (`results.json`, `clock.tilt_fit` and `samples.<label>_tiltfit_seed0.time_tilt`; the tilt
column of `tables_floors.md`). The repair is a repair for the first 400 messages. Experiment 14 shows what it does
later in a rollout.

## Results

All numbers are floors on the 17 stocks, mean of two sampler seeds, from `tables_floors.md`, which
`floors_table.py` builds from `results.json`. Lower is better.

**How to look a model up.** In `results.json` a score is under `scores.<label>` for INTC and under
`by_symbol.<SYM>.scores.<label>` for the other stocks. A label is a model name, optional suffixes, and
`_seed<k>`.

| part of the label | meaning |
|---|---|
| `real_next400` | the floor of the stock |
| `real_as_generated` | the real continuation put through the converter: the zero point (INTC) |
| `S_v2`, `M_v2c_4x` | the 24-stock models, 2.1 and 7.6 million parameters |
| `ladder_<size>_5d_2p` | whole market, five days, two passes. Sizes M 7.6, L 31.2, XL 94.8, XXL 215.8, H 412.9 million parameters |
| `..._s1` | a second training seed of the same model |
| `data_L_panel_eqsteps`, `data_L_1d_eqsteps` | the 31.2 million model with the same number of training steps on the 24 stocks, and on all symbols of one day |
| `ctx<N>_<size>_5d_2p` | the model trained with a window of N messages (512, 2,048, 8,192) in place of 128 |
| `..._c64`, `..._c256` | rollouts started with 64 or 256 real messages in view in place of half a window |
| `dbn_L_old3d`, `dbn_L_dec3d` | experiment 13: the 31.2 million model on three older days, and on three December 2019 days |
| `std_L_c2048_dec8` | 31.2 million, window 2,048, trained on the eight December 2019 days |
| `std_XXL_c2048_13d_p50` | 215.8 million, window 2,048, five days plus the eight December days, the checkpoint saved at half of training (the run stopped at the compute budget and was not finished) |
| `..._tiltfit` | with the clock repair fitted on a training day |
| `..._tiltORACLE`, `..._longfit`, `..._longORACLE` | other forms of the repair, tried on the 7.6 million model only. ORACLE means fitted on the validation day itself: it is an upper bound, not a result |
| `fsq11_*` | models of experiment 11 (INTC only) |

**Size (slide 8).** Whole market, window 128.

| parameters | label | as trained | with the repair (`_tiltfit`) |
|---|---|---:|---:|
| 7.6 million | `ladder_M_5d_2p` | 2.49 | 2.37 |
| 31.2 million | `ladder_L_5d_2p` | 2.24 | 2.13 |
| 94.8 million | `ladder_XL_5d_2p` | 2.35 | 2.12 |
| 94.8 million, second training seed | `ladder_XL_5d_2p_s1` | 2.28 | 2.10 |
| 215.8 million | `ladder_XXL_5d_2p` | 2.23 | 2.06 |
| 412.9 million | `ladder_H_5d_2p` | 2.29 | 2.07 |
| 24 stocks, 7.6 million | `M_v2c_4x` | 2.49 | 2.51 |
| 24 stocks, 2.1 million | `S_v2` | 2.52 | not run |

From 7.6 to 31.2 million parameters the score falls from 2.49 to 2.24. From 31.2 to 412.9 million the
as-trained scores are level by the noise rule (2.23 to 2.35). The two sampler seeds of `ladder_M_5d_2p`
differ by 0.03, and the largest sampler-seed gap in this table is 0.045.

**Data (slide 9).** One size (31.2 million), the same number of training steps.

| training set | label | 17 stocks | 9 stocks in the panel | 8 stocks outside | with the repair |
|---|---|---:|---:|---:|---:|
| 24 stocks, five days | `data_L_panel_eqsteps` | 2.69 | 2.29 | 3.13 | 2.54 |
| all symbols, one day | `data_L_1d_eqsteps` | 2.30 | 2.07 | 2.56 | 2.18 |
| all symbols, five days | `ladder_L_5d_2p` | 2.24 | 2.05 | 2.46 | 2.13 |

The 24-stock model is worse than the one-day whole-market model on the stocks it trained on (2.29 against
2.07) and on the stocks it never saw (3.13 against 2.56). One day against five days of the whole market
(2.30 against 2.24) is level by the noise rule.

**Window (slide 10).**

| window | label | real messages in view at the start | as trained | with the repair |
|---:|---|---:|---:|---:|
| 128 | `ladder_M_5d_2p` | 64 | 2.49 | 2.37 |
| 512 | `ctx512_M_5d_2p` | 256 | 2.33 | 2.15 |
| 2,048 | `ctx2048_M_5d_2p` | 1,024 | 2.23 | 2.05 |
| 8,192 | `ctx8192_M_5d_2p` | 4,000 | 2.10 | 2.02 |
| 128, 31.2 million | `ladder_L_5d_2p` | 64 | 2.24 | 2.13 |
| 2,048, 31.2 million | `ctx2048_L_5d_2p` | 1,024 | 2.11 | 1.98 |

Started from the same 64 real messages, the 7.6 million models with windows of 128, 512 and 2,048 score
2.49, 2.39 (`ctx512_M_5d_2p_c64`) and 2.38 (`ctx2048_M_5d_2p_c64`). The 2,048 model started from 64, 256 and
1,024 real messages scores 2.38, 2.27 (`ctx2048_M_5d_2p_c256`) and 2.23. So part of the gain of a long
window is that its rollouts start from more real history. `ctx8192b8_M_5d_2p` is a second 8,192 run with
more windows per training step; it is not in the talk.

**Models added later (slide 15, validation-day half).** `std_L_c2048_dec8` 1.99 as trained and 1.87 with
the repair. `std_XXL_c2048_13d_p50` 1.93 and 1.89. `dbn_L_old3d` 2.35 and `dbn_L_dec3d` 2.23 as trained.
The test-day half of that slide is in `experiments/17_test_day/`.

**Intel alone (slide 14).** On INTC's 200 windows `ladder_M_5d_2p` has a mean L1 of 0.1117 and
`ladder_L_5d_2p` 0.0921, against a floor of 0.055488: 2.01 and 1.66 floors
(`python floors_table.py --stocks INTC`; `results.json`, `scores.<label>.l1_mean`).

**The clock (slide 11).** All from `results.json`, key `clock`, shown as tables in `tables_clock.md`.

- Fed real data, the 7.6 million whole-market model predicts a gap of 8.4 ms or longer 20.1 % of the time
  on INTC, and 19.3 % of the real gaps are that long (`clock.calibration.ladder_M_5d_2p.INTC`). The model is
  calibrated one step ahead on real data; the error appears on its own output.
- On its own output the 400 generated messages span 0.46 of the time the real continuation spans
  (geometric mean of the 17 stocks; 0.78 for the 24-stock model `M_v2c_4x`; `clock.table`). By blocks of 50
  messages the ratio falls from 0.75 to 0.17 for the whole-market model and from 0.99 to 0.64 for the
  24-stock model, and stays between 1.19 and 1.37 with the repair
  (`experiments/08_scale_up/figures/clock_drift.json`, built by `plot_clock.py` there from the rollouts).
- It is not the quiet validation day: on the training day 2019-10-30 the ratio on INTC is 0.43
  (`clock.rollouts`, entry `ladder_M_5d_2p 2019-10-30 context 64 tilt 0 seed 0`).
- With the repair the ratio over 400 messages is 1.49 (`clock.table`, `ladder_M_5d_2p_tiltfit`): it overshoots.
- A longer window does not remove the drift. In the last 250 messages of 4,000-message rollouts the model
  with the window of 512 covers 0.11, 0.11 and 0.20 of the real time on INTC, AAPL and SIRI, and the model
  with the window of 2,048 covers 0.15, 0.34 and 0.08 (48 windows per stock; `clock.long`, entries
  `ctx512_M_5d_2p ...` and `ctx2048_M_5d_2p ...`, last value of `by_block.ratio_of_medians`).

**Redrawn messages (slide 4).** Over the 17 runs of the 24-stock models on INTC sampled on the CPU
(1,360,000 messages), 1.5 to 2.1 % of draws were impossible for the current book and were drawn again
(`results.json`, `samples.<label>`: `rejected_draws / draws`; per label in the sampling table of `tables.md`).

**Checks of the method** (`results.json`).

- `check_converter.py`: the real stream of INTC through `lobster.py` equals the first version's LOBSTER
  files on all 662,733 rows of the day between 09:45 and 15:45, and on the 100,000 rows of the 200 windows
  (`converter_check`). `check_converter_symbols.py` does the same for the other stocks.
- `real_as_generated`: the real continuation through the rollout path scores 0.0002 mean L1 on INTC.
- `check_sampler.py`: fed real messages, the sampler's inputs equal the tokenizer's and its probabilities
  equal the decoder's (`sampler_check`).
- `compare_remote_score.py`: scores made on a remote machine equal the locally made scores on all 17
  stocks of one label (`remote_score_check`).

## Files

| file | what it is |
|---|---|
| `results.json` | every score of the scorecard (9.8 MB): per label and stock the 23 L1 and W1 values and the sampling counts, the clock measurements and the checks. Private paths and user names in its text fields were replaced; no number was changed |
| `tables_floors.md`, `floors_table.py` | every model in floors, and the floor of each stock |
| `tables_symbols.md`, `make_table_symbols.py`, `summarize.py` | per stock: price, spread, windows, floor, mean L1 of every label |
| `tables.md`, `make_table.py` | INTC: every label, every statistic, the sampling counts |
| `tables_clock.md`, `clock_table.py` | the clock repair on the 7.6 million model, and the clock diagnosis |
| `CONTRACT.md` | the definition of the method: windows, file formats, the scoring command |
| `symbols.json`, `starts.json`, `starts/` | the 17 stocks and their starting moments |
| `make_starts.py`, `make_pack.py` | write the starting moments and the real rows; cut the streams of the stocks outside the panel from the raw day file |
| `sample.py`, `convert.py`, `lobster.py`, `score.py`, `run_ckpt.py` | the local path: sample, convert, score one checkpoint |
| `cloud_sample.py`, `make_cloud_bundle.py`, `remote_score.py`, `make_score_bundle.py`, `pull_scores.py`, `ingest.py`, `compare_remote_score.py` | the remote path: the same steps on a machine that has only a bundle of code and data |
| `diag_clock.py`, `fit_tilt.py`, `cloud_fit_tilt.py`, `make_fit_bundle.py` | the clock measurements and the fit of the repair |
| `check_converter.py`, `check_converter_symbols.py`, `check_sampler.py` | the checks above |
| `common.py` | paths and helpers |

## Run

From the stored files, no data and no GPU (Python with numpy; run in this folder):

```
python floors_table.py                  # tables_floors.md: every number of the tables above
python floors_table.py --stocks INTC    # one stock
python make_table_symbols.py            # tables_symbols.md
python make_table.py                    # tables.md
python clock_table.py --base ladder_M_5d_2p \
    --entry ladder_M_5d_2p_longfit "repaired: long-gap bias 0.86, fitted on the train day 2019-10-30" \
    --entry ladder_M_5d_2p_tiltfit "repaired: tilt 0.056, fitted on the train day 2019-10-30" \
    --entry ladder_M_5d_2p_longORACLE "ORACLE: long-gap bias 0.63, fitted on the validation day" \
    --entry ladder_M_5d_2p_tiltORACLE "ORACLE: tilt 0.045, fitted on the validation day"      # tables_clock.md
```

Scoring a model again needs things that are not in this repository or not in this folder:

- a checkpoint (not stored) and the package `lobzip/`;
- the raw Nasdaq file of 2019-12-30, parsed into streams by `lobzip` (and of 2019-10-30 for the fit);
- LOB-Bench: a clone of `https://github.com/peernagy/lob_bench` at commit
  `276baf3039bf7630b555891b9d04ad49a92b3356` in `first_version/external/lob_bench`, and a Python that has
  its requirements (set `LOBBENCH_PYTHON` to that interpreter);
- the wrapper `first_version/lobbench_runner/run_scores.py` and `custom_scores.py`;
- INTC's real windows, `first_version/data/segments/2019-12-30/`, made by the first version's segment
  export. The other stocks' real rows are written by `make_starts.py` under `data/sim12/`.

`common.py` looks for the first version in `first_version/` at the repository root; set the environment
variable `LOBFID` to use another location.

```
python make_pack.py NIO TLT C ROKU ADBE COG PTON VIAC          # streams of the stocks outside the panel
python make_starts.py --symbols CSCO MSFT ...                   # windows and real rows
python run_ckpt.py --ckpt <file.pt> --name <label> --seed 0 --symbols AB [--time-tilt 0.056]    # sample and score, GPU
python fit_tilt.py --ckpt <file.pt> --tag <label> --date 2019-10-30                             # the repair's value
python diag_clock.py calib --ckpt <file.pt> --tag <label> --symbols INTC AAPL                   # the calibration check
```

The remote path does the same in three steps: `make_cloud_bundle.py` and `cloud_sample.py` (GPU),
`make_score_bundle.py` and `remote_score.py labels ...` (CPU), then
`pull_scores.py --from <folder>` registers the scores in `results.json`. Where the bundles and rollouts are
stored between the steps (`<bucket>` in the comments) is for the reader to configure.
