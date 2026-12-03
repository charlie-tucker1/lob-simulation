# 08 scale up: one model trained on every Nasdaq symbol, at five sizes

## Question

Does the model of the first small experiments improve when it is trained on the whole market instead
of 24 stocks, and when it is made larger? This folder holds the program that prepares the data,
trains and scores, the stored result of every training run, and the scripts that draw the figures
of the talk.

Terms. *Bits per message* is the ideal code length of a message under the model: the cross-entropy
of its 23 token slots in bits, plus the digits the tokenizer stores as they are. Lower is better. It
is measured one step ahead on real data, with frozen weights. *Window* is the number of past
messages the transformer can attend to. *Panel* is a fixed list of 24 liquid stocks.

## What was done

**Data** (slide 3). Nasdaq TotalView-ITCH day files. The symbol list is fixed from three days
(2019-07-30, 2019-08-30, 2019-10-30): every symbol with messages on all three, without Nasdaq's
test symbols, 8,607 symbols (`runs/hf/prep/u9000/universe.json`, key `n`). Counts per day are in
`runs/hf/prep/u9000/prep.json` under `days.<date>.symbols` and `days.<date>.messages`:

| Day | Role | Symbols | Messages |
|---|---|---:|---:|
| 2019-01-30 | train | 8,081 | 351,551,685 |
| 2019-03-27 | train | 8,206 | 407,162,837 |
| 2019-07-30 | train | 8,607 | 273,667,881 |
| 2019-08-30 | train | 8,607 | 303,306,770 |
| 2019-10-30 | train | 8,607 | 286,832,012 |
| 2019-12-30 | validation | 24 | 18,551,523 |
| 2020-01-30 | test | opened once, in `experiments/17_test_day` | |

The five training days hold 1,622,521,185 messages (key `train_messages` of every `ladder_*`
`result.json`). On the two earliest days 526 and 401 of the 8,607 symbols have no messages
(`days.<date>.absent`). No symbol failed conversion on any day (`days.<date>.failed` is empty).
Only the 24 panel symbols of the validation day were packed, because the check during training and
the bits below use the panel.

**Model sizes** (`SIZES` in `job.py`; parameter counts from the key `params` of the `result.json`
files, with token schema v2 and count positions):

| Size | Layers | Width | Heads | Parameters |
|---|---:|---:|---:|---:|
| S | 4 | 128 | 4 | 2,042,486 |
| M | 6 | 256 | 8 | 7,566,838 |
| L | 8 | 512 | 8 | 31,195,894 |
| XL | 12 | 768 | 12 | 94,835,190 |
| XXL | 16 | 1,024 | 16 | 215,779,574 |
| H | 20 | 1,280 | 20 | 412,903,414 |

The model is a causal transformer with one position per message and an autoregressive head that
writes the 23 slots of the next message (`lobzip/nn/model.py`). Each position holds the previous
message and the book before the next one: ten price levels per side, the spread, the 16 most recent
live orders, the front order at each best price, and the time of day (`lobzip/nn/tokens.py`,
function `fill_feat`). Positions are rotary and driven by the message count (`--pos count`).

**Training schedule** (`lobzip/scale/trainer.py`). AdamW (betas 0.9 and 0.95, weight decay 0.01 on
matrices), 2,000 warm-up steps in the whole-market runs, cosine decay to a tenth of the peak rate, gradient clipping at 1,
bf16 autocast. A step holds 16,384 messages (128 windows of 128 messages, or fewer and longer
windows). Every ladder run sees 3.25 billion messages, which is two passes over the five days.
There are 48 validation checks per run (24 for `ladder_M_5d_2p`) on the panel of the validation
day, and the weights of the best check are kept (`--keep best-panel`). Only the size and the peak learning rate change between
ladder runs.

**The program** `job.py` has six subcommands. Each can be run again and skips what is already done.

| Subcommand | What it does |
|---|---|
| `fetch` | downloads raw day files from Nasdaq and checks them against `raw_checksums.json` |
| `prep` | counts messages, fixes the symbol list, converts each day to packed streams |
| `pool` | tokenizes the packed streams into a memory-mapped training pool |
| `bench` | measures training speed and memory by size and batch (`runs/hf/bench/`) |
| `train` | trains one model; resumable; writes `config.json`, `progress.json`, `result.json` |
| `score` | bits per message of a finished run on the validation day |

## Results

All bits are on Intel's (INTC) whole validation day, 749,489 messages, key `val.all.total` of the
run's `result.json`.

**Size ladder** (slide 7; chart `figures/ladder_curves.png`).

| Run | Size | Parameters | Peak learning rate | Bits per message, INTC | Training time, hours |
|---|---|---:|---:|---:|---:|
| `ladder_M_5d_2p` | M | 7.6 million | 1e-3 | 23.94 | 1.8 |
| `ladder_L_5d_2p` | L | 31.2 million | 6e-4 | 23.46 | 2.7 |
| `ladder_XL_5d_2p` | XL | 94.8 million | 4e-4 | 23.29 | 5.0 |
| `ladder_XL_5d_2p_s1` (second training seed) | XL | 94.8 million | 4e-4 | 23.21 | 4.9 |
| `ladder_XXL_5d_2p` | XXL | 215.8 million | 3e-4 | 23.19 | 6.9 |
| `ladder_H_5d_2p` | H | 412.9 million | 2e-4 | 23.09 | 10.7 |

The learning rate is the key `lr` of `config.json`. Hours are `train_sec` / 3600 on one GPU. A larger model has lower bits at every size. The two
seeds of XL differ by 0.08, which is close to the size of one step above L.

The same M model trained on 24 stocks and three days needs 25.09 bits
(`runs/scale/q_M_v2c_4x_s0.json`, key `result.val.all.total`). That run saw 32.6 million messages,
about a hundredth of a ladder run, so the comparison mixes more data with more compute. The next
table separates them.

**Data against size** (slide 9). The L model, the same number of training steps, three training sets.

| Run | Training set | Messages | Times seen | Bits per message, INTC |
|---|---|---:|---:|---:|
| `data_L_panel_eqsteps` | 24 stocks, five days | 118,643,981 | 27.4 | 24.34 |
| `data_L_1d_eqsteps` | all symbols, one day (2019-10-30) | 286,832,012 | 11.3 | 23.92 |
| `ladder_L_5d_2p` | all symbols, five days | 1,622,521,185 | 2.0 | 23.46 |

Messages and times seen are the keys `train_messages` and `passes_over_data`. The 24-stock run
had its best check at step 94,898 of 198,061 and got worse after it: `best_val_subset` 16.55
against `final_val_subset` 16.68 (panel bits the model pays, key `curve`).

**Window** (slide 10). The model retrained with a longer window, same data, same messages seen.

| Run | Size | Window | Windows per step | Bits per message, INTC |
|---|---|---:|---:|---:|
| `ladder_M_5d_2p` | M | 128 | 128 | 23.94 |
| `ctx512_M_5d_2p` | M | 512 | 32 | 23.78 |
| `ctx2048_M_5d_2p` | M | 2,048 | 8 | 23.78 |
| `ctx8192_M_5d_2p` | M | 8,192 | 2 | 23.91 |
| `ladder_L_5d_2p` | L | 128 | 128 | 23.46 |
| `ctx2048_L_5d_2p` | L | 2,048 | 8 | 23.16 |
| `std_L_c2048_dec8` | L | 2,048 | 8 | 22.72 |

`std_L_c2048_dec8` was trained on eight December 2019 days from a vendor feed instead of the five
older days (see `experiments/13_dbn_days`). Bits do not follow the simulation score here: the
scorecard improves with every longer window (`figures/context_scorecard.json`) while bits at M are
level or worse beyond 512.

**Simulation quality** is measured in `experiments/12_sim_scorecard` and
`experiments/14_long_scorecard`, not here. This folder only draws their figures. The numbers each
figure shows are stored next to it as JSON.

**Awkward symbols** (slide 5). `awkward.py` picks 231 symbol-days of 2019-10-30 outside the panel
that the code was not written for: sub-dollar stocks, the highest-priced stocks, leveraged funds,
halted symbols, test symbols, warrants and units, odd round lots, the least active symbols
(`runs/awkward_sample.json`, key `class_sizes`). On each one the stream must come back exactly
through the book, the canonical form and the tokens. 231 of 231 pass every step, 30,695,446
messages (`runs/awkward_results.json`, keys `passed_every_step`, `messages`). For 24 of them the
book was also compared with an independent book: 24 clean, 1,723,900 rows
(`runs/awkward_lobster.json`). This run used token schema v1. The same 231 symbol-days were put
through schema v2, the tokenizer of the talk, in `experiments/09_tokenization/check`: 231 of 231.

## All runs under `runs/hf/runs/`

Every run trained with token schema v2, variant `pcl`, count positions. "5 days" is the five
training days above, "all" the 8,607 symbols. Messages seen is the key `messages_seen`. Bits are
`val.all.total`; a dash means the run has no `result.json`.

| Run | What it is | Size | Window | Training data | Messages seen | Bits, INTC | Slide |
|---|---|---|---:|---|---:|---:|---|
| `ladder_M_5d_2p` | size ladder | M | 128 | all, 5 days | 3.25 billion | 23.94 | 7, 8, 10 to 13 |
| `ladder_L_5d_2p` | size ladder | L | 128 | all, 5 days | 3.25 billion | 23.46 | 7 to 10, 12 |
| `ladder_XL_5d_2p` | size ladder | XL | 128 | all, 5 days | 3.25 billion | 23.29 | 7, 8, 12 |
| `ladder_XL_5d_2p_s1` | size ladder, second training seed | XL | 128 | all, 5 days | 3.25 billion | 23.21 | 7, 8 |
| `ladder_XXL_5d_2p` | size ladder | XXL | 128 | all, 5 days | 3.25 billion | 23.19 | 7, 8, 12 |
| `ladder_H_5d_2p` | size ladder | H | 128 | all, 5 days | 3.25 billion | 23.09 | 7, 8, 12 |
| `data_L_panel_eqsteps` | data test: 24 stocks | L | 128 | 24 stocks, 5 days | 3.25 billion | 24.34 | 9 |
| `data_L_1d_eqsteps` | data test: one day | L | 128 | all, 2019-10-30 | 3.25 billion | 23.92 | 9 |
| `ctx512_M_5d_2p` | window test | M | 512 | all, 5 days | 3.25 billion | 23.78 | 10 |
| `ctx2048_M_5d_2p` | window test | M | 2,048 | all, 5 days | 3.25 billion | 23.78 | 10 |
| `ctx8192_M_5d_2p` | window test, 2 windows per step | M | 8,192 | all, 5 days | 3.25 billion | 23.91 | 10 |
| `ctx8192b8_M_5d_2p` | the same with 8 windows per step and a quarter of the steps | M | 8,192 | all, 5 days | 3.25 billion | 23.97 | not shown |
| `ctx2048_L_5d_2p` | window test | L | 2,048 | all, 5 days | 3.25 billion | 23.16 | 10, 15, 17 |
| `std_L_c2048_dec8` | trained on 8 December 2019 vendor days (experiment 13) | L | 2,048 | all, 8 days | 3.25 billion | 22.72 | 10, 15 |
| `std_XXL_c2048_13d` | the largest long-window model; stopped at the compute budget | XXL | 2,048 | all, 13 days | unfinished | - | 16 |
| `std_XXL_c8192_13d` | its twin with the 8,192 window; stopped, not scored | XXL | 8,192 | all, 13 days | unfinished | - | not shown |
| `dbn_smoke_M_13d` | short trial of the 13-day pool; stopped at step 20,118 of 198,061 | M | 2,048 | all, 13 days | unfinished | - | not shown |
| `probe_XXL_lr1e-4` | learning-rate trial, 4,000 steps | XXL | 128 | all, 2019-10-30 | 65.5 million | 24.70 | not shown |
| `probe_XXL_lr2e-4` | learning-rate trial, 4,000 steps | XXL | 128 | all, 2019-10-30 | 65.5 million | 24.51 | not shown |
| `probe_XXL_lr4e-4` | learning-rate trial, 4,000 steps | XXL | 128 | all, 2019-10-30 | 65.5 million | 24.36 | not shown |
| `chaintest_S` | trial of the train-then-evaluate job | S | 128 | 24 stocks, 5 days | 30.0 million | 25.50 | not shown |
| `pace_A`, `pace_A2`, `pace_A_s1`, `pace_B`, `pace_C`, `pace_G`, `pace_H`, `pace_H0`, `pace_H1`, `pace_H_s1` | models with a pace input (experiment 15) | M | 2,048 | all, 5 days | 3.25 billion | 23.74 to 24.24 | 13, 16 |
| `pace_B_s1`, `pace_H1_s1`, `pace_R_s1` | second seeds of experiment 15, stopped after about a tenth of the steps | M | 2,048 | all, 5 days | unfinished | - | not shown |

The `pace_*` runs belong to `experiments/15_pace_anchor`, which describes each variant; their
`config.json` holds the extra switches (`anchor`, `pace_noise`, `censor`). The `std_*` and `dbn_*`
runs use the December 2019 vendor days of `experiments/13_dbn_days`; the day list is in
`runs/hf/prep/u9013/prep.json`.

**The half-trained 216 million model.** `std_XXL_c2048_13d` was planned for 253,932 steps on 13
days (the five older days and the eight December days). It stopped at the compute budget. No
whole-day bits exist for it. Stored here are `config.json`, `init.json` and a `progress.json`
copied while it was running: step 86,297 of 253,932 (the run went on after this copy), with 16 validation checks, the last at step 84,640
(panel `val_bpm` 14.61, the model's part of the bits only). The checkpoint saved at half of training was scored
on the simulation scorecard under the labels `std_XXL_c2048_13d_p50_*` (no stored file records its step) in
`experiments/12_sim_scorecard/results.json`. Its twin `std_XXL_c8192_13d` stopped at step 69,631
of 211,610 in the stored `progress.json` and was not scored.

## Figures

| Figure | Slide | Script | Reads |
|---|---|---|---|
| `figures/schematic.svg`, `.png` | 4 | `plot_schematic.py` | nothing (drawn from the code's structure) |
| `figures/ladder_curves.png`, `.json` | 7 | `plot_ladder.py` | `runs/hf/runs/ladder_*/result.json` |
| `figures/size_scorecard.png`, `.json` | 8 | `plot_size.py` | per-stock score files under `data/sim12/` (not in the repository) |
| `figures/context_scorecard.png`, `.json` | 10 | `plot_context.py` | the same score files |
| `figures/clock_drift.png`, `.json` | 11 | `plot_clock.py` | rollouts under `data/sim12/` and `experiments/12_sim_scorecard/diag_clock.py` |
| `figures/depth_scorecard.png`, `.json` | 12 | `plot_depth.py` | `experiments/14_long_scorecard/results.json` |
| `figures/clock_control.png`, `.json` | 13 | `plot_clock_control.py` | `experiments/14_long_scorecard/results.json` |

The chart of slide 7 shows the panel bits the model pays at each validation check (`val_bpm`),
without the digits stored raw, and on the 24-stock panel rather than Intel alone. That is why it
sits several bits below the table.

## Files

| File | What it is |
|---|---|
| `job.py` | the one program: fetch, prep, pool, bench, train, score |
| `awkward.py` | the awkward-symbol check |
| `scale_table.py` | builds `runs/scale_question.md` from the 24-stock runs |
| `plot_*.py`, `figures/` | the figures of the talk and the numbers drawn in each |
| `remote.sh` | what a remote job ran: install the pinned packages, then `job.py` |
| `remote_score.sh` | how the scorecard rollouts of experiment 12 were scored on a remote CPU machine |
| `requirements.txt`, `requirements.lock.txt`, `requirements-cu126.txt` | the pinned environment of the remote jobs |
| `raw_checksums.json` | SHA-256 of the raw day files |
| `assets/mpid_vocab.json` | the tokenizer's list of 71 market participant ids; `job.py` and the tests load it |
| `runs/hf/prep/` | data preparation records: `u9000` (the talk's data), `u24` (the panel), `u9013` (with the vendor days) |
| `runs/hf/bench/` | training speed and memory by size on two GPU types |
| `runs/hf/runs/<run>/` | `config.json`, `init.json` (hash of the initial weights), `progress.json` and `result.json` (validation curve and final bits) |
| `runs/scale/`, `runs/scale_question.md`, `.json` | the 24-stock runs: schema v1 against v2, at sizes S and M |
| `runs/awkward_*.json` | sample, results and book comparison of the awkward-symbol check |

Checkpoints, logs and training pools are not in the repository. In `runs/scale/*.json` the
checkpoint path was made relative; no number was changed.

## Run

From the repository root, with the environment of `requirements.txt`. No data and no GPU needed:

```
python experiments/08_scale_up/plot_ladder.py          # figures/ladder_curves.png and .json
python experiments/08_scale_up/plot_schematic.py       # figures/schematic.svg
python experiments/08_scale_up/plot_depth.py           # figures/depth_scorecard.png and .json
python experiments/08_scale_up/plot_clock_control.py   # figures/clock_control.png and .json
python -m pytest -q tests/test_scale_up.py             # job.py and the pool code on synthetic data
```

All four plot scripts reproduce the stored files byte for byte.

With the raw day files and a GPU. `<bucket>` is any folder that outlives the job (remote storage
is configured by the reader), `<work>` a fast local disk (the training pool of the five days is 326.4 GB, key `data_on` of
`runs/hf/runs/ladder_L_5d_2p/result.json`):

```
python experiments/08_scale_up/job.py fetch --bucket <bucket> --work <work> --days 2019-01-30 2019-03-27 2019-07-30 2019-08-30 2019-10-30 2019-12-30
python experiments/08_scale_up/job.py prep  --bucket <bucket> --work <work> --universe 9000
python experiments/08_scale_up/job.py train --bucket <bucket> --work <work> --universe 9000 \
    --name ladder_L_5d_2p --size L --schema v2 --variant pcl --pos count \
    --message-steps 3245042370 --batch 128 --lr 6e-4 --warmup 2000 --checks 48 --keep best-panel
python experiments/08_scale_up/job.py score --bucket <bucket> --work <work> --universe 9000 --run ladder_L_5d_2p
```

The other runs differ in the values stored in their `config.json`. `plot_size.py`,
`plot_context.py` and `plot_clock.py` need the rollouts and score files that experiment 12 writes
under `data/sim12/`. `awkward.py` needs the raw file of 2019-10-30. `scale_table.py` needs the score files of the
24-stock runs under `data/` and the per-run score files of experiment 09, which are not in the
repository; its output is stored in `runs/scale_question.md`.
