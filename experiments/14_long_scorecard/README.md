# 14 long scorecard: the same score later in a long rollout, and a controller for the clock

## Question

The scorecard of experiment 12 scores the first 400 generated messages, 8 to 16 seconds of an active
stock. What happens to a model's score after thousands of its own messages, and can the simulated clock be
held at real pace over that length?

## What was done

**The long test.** Validation day 2019-12-30. One long rollout per starting moment (a rollout is one
continuation of a real starting moment by the model, through the matching engine). The rollout is scored
in blocks of 400 rows with the 23 statistics of experiment 12, at four depths: after 0, 2,000, 4,000 and
8,000 generated messages. The block at depth `d` is compared with the real rows at the same place of the
real continuation. The floor of a stock at a depth is the mean L1 of the next 400 real rows, scored as if
generated (label `real_floor`). A model's score is its mean L1 divided by that floor, averaged over the
stocks.

**Starting moments** (`starts_long.json`, written by `make_long_starts.py`). Per stock the messages
between 09:45 and 15:45, `n = min(100, messages // 8,800)` starts spread evenly, so no real message is used
by two starts. A stock needs 20 starts. The main set is 14 stocks and 859 starts, rollouts of 8,400
messages. The deep set is 11 of those stocks and 393 starts (every second start), continued to 16,400
messages and scored also at 12,000 and 16,000. BKNG, SIRI and PTON have too few messages and are in
neither set. One sampler seed per model (two for `ladder_M_5d_2p`).

**Why these floors are on their own scale.** This test has 20 to 100 starts per stock in place of up to
200, and 14 stocks in place of 17. With fewer starts a second real sample is further from the first, so
the floor is larger (mean L1 0.0995 at depth 0, `tables.md`) and every model is fewer floors from real.
On the same 14 stocks the 400-message scorecard gives 2.55 floors for `ladder_M_5d_2p_seed0`, and this
test gives 1.77 at depth 0 (`results.json`, `checks.the_400_message_scorecard_on_the_same_stocks`).
Compare models and depths inside this test only. Main and deep numbers are also different samples.

**The clock.** For each block: the market time the simulated block spans over the time the real block
spans (median over starts per stock, geometric mean over stocks). 1 is real pace, below 1 is too fast.

**The controller.** The constant clock repair of experiment 12 adds `b * k` to the model's logit of time
octave `k`, with one fixed `b` per model. The controller gives every rollout its own `b` and updates it
after every generated message:

    e = ln(T_real / T_sim), kept within -2 and +2
    b = b + gain * e / K,   kept within -0.1 and +0.1

`T_sim` is the time the rollout's last `K` messages took (while fewer than `K` are generated, the real
messages before the start fill the window). `T_real` is the time the last `K` real messages before the
start took: the rollout's own real pace. So `b` goes up when the rollout ran faster than its real past and
down when it ran slower. Settings: `K = 250` messages, `gain = 0.05`, bound 0.1 (`pace_tools.py`; the rule
itself is in `cloud_sample_clock.py`, `sample_ctrl`). Octaves above 34 (gaps of 17 seconds and more) are
weighted as octave 34. `b` starts at a value chosen per model among the candidates tried on the training
day (the chosen values are 0.037 to 0.066; `tables_clock.md`, second table).

**How the settings were chosen.** On the training day 2019-10-30 only (INTC, AAPL, AMZN, SPY;
`starts_train.json`), from the clock alone, before any validation-day rollout with a controller existed. No
score entered the choice. `K` and `gain` were chosen once with the 7.6 million model. The start value of
each model is the grid value whose first block of 400 messages is closest to real pace
(`tables_clock.md`, second table and the section "Train day 2019-10-30").

## Results

Labels are those of experiment 12 with `_seed0`. `_tiltfit` is the constant repair, `_pace` the controller.
All numbers are from `tables.md` (built by `make_tables.py` from `results.json`) and from the first table
of `tables_clock.md` (also in `results_clock.json`, key `slide_table`).

**Every model gets worse the longer it runs (slide 12).** Main set, floors by messages already generated.

| model | label | 0 | 2,000 | 4,000 | 8,000 | clock at 8,000 |
|---|---|---:|---:|---:|---:|---:|
| 7.6 million | `ladder_M_5d_2p_seed0` | 1.77 | 2.47 | 2.72 | 3.18 | 0.21 |
| 31.2 million | `ladder_L_5d_2p_seed0` | 1.62 | 2.37 | 2.63 | 3.03 | 0.15 |
| 94.8 million | `ladder_XL_5d_2p_seed0` | 1.70 | 2.61 | 3.05 | 3.48 | 0.03 |
| 94.8 million, second training seed | `ladder_XL_5d_2p_s1_seed0` | 1.69 | 2.55 | 2.93 | 3.38 | 0.09 |
| 215.8 million | `ladder_XXL_5d_2p_seed0` | 1.69 | 2.46 | 2.66 | 2.83 | 0.12 |
| 412.9 million | `ladder_H_5d_2p_seed0` | 1.67 | 2.49 | 2.76 | 3.01 | 0.05 |
| 215.8 million, constant repair | `ladder_XXL_5d_2p_tiltfit_seed0` | 1.55 | 2.31 | 2.62 | 3.29 | 4.17 |

- The score goes from about 1.7 floors at the start to about 3 after 8,000 messages. Size gives no order
  at 8,000 messages. The two training seeds of the 94.8 million model differ by 0.10 there, and the two
  sampler seeds of the 7.6 million model by 0.06 (3.18 and 3.12).
- As trained the clocks run 5 to 30 times fast at 8,000 messages (0.21 to 0.03). With the constant repair
  they run 2 to 10 times slow (2.14 for `ladder_L_5d_2p_tiltfit_seed0` to 10.55 for
  `ctx2048_M_5d_2p_tiltfit_seed0`). The constant repair helps at the start and hurts later: 1.55 against
  1.69 at depth 0, 3.29 against 2.83 at 8,000 for the 215.8 million model.
- A long window does not help at depth: `ctx2048_L_5d_2p_seed0` is the worst as trained at 8,000 (3.71).
- The deep set (11 stocks, to 16,000 messages) shows the same rise (`tables.md`, set `deep`).

![floors by depth](figures/long_scorecard_main.png)

**The controller holds the clock (slide 13).** Main set. Score at 8,000 messages in floors, the clock of
the first and the last block, and the 400-message scorecard of experiment 12 (17 stocks, two sampler seeds).

| model | label | at 8,000: as trained | constant repair | controller | clock, controller: 0 to 8,000 | 400 messages: constant repair | controller |
|---|---|---:|---:|---:|---|---:|---:|
| 7.6 million | `ladder_M_5d_2p` | 3.18 | 3.46 | 2.83 | 1.14 to 1.19 | 2.370 | 2.325 |
| 7.6 million, window 512 | `ctx512_M_5d_2p` | 3.05 | 3.33 | 2.91 | 1.08 to 1.11 | 2.151 | 2.155 |
| 7.6 million, window 2,048 | `ctx2048_M_5d_2p` | 3.13 | 3.63 | 2.91 | 1.07 to 1.21 | 2.054 | 2.065 |
| 31.2 million | `ladder_L_5d_2p` | 3.03 | 3.09 | 2.76 | 1.17 to 1.16 | 2.132 | 2.132 |
| 31.2 million, window 2,048 | `ctx2048_L_5d_2p` | 3.71 | not run | 3.16 | 1.23 to 1.21 | 1.983 | 1.965 |
| 31.2 million, window 2,048, December days | `std_L_c2048_dec8` | 3.49 | not run | 2.88 | 1.12 to 1.21 | 1.874 | 1.873 |
| 215.8 million | `ladder_XXL_5d_2p` | 2.83 | 3.29 | 2.72 | 1.19 to 1.02 | 2.058 | 2.065 |
| 412.9 million | `ladder_H_5d_2p` | 3.01 | not run | 2.60 | 1.14 to 0.95 | 2.068 | 2.086 |

- For the 7.6 million model the clock is 0.46 falling to 0.21 as trained, 1.39 rising to 4.73 with the
  constant repair, and between 1.07 and 1.19 at the four depths with the controller.
- These clock values are the middle of 14 stocks. Single stocks range from 0.58 to 2.65 with the controller
  (`results.json`, `labels.ladder_M_5d_2p_pace_seed0.main.<depth>.per_stock.<SYM>.time_ratio`).
- Over 400 messages the controller is within 0.05 floors of the constant repair on all eight models.
- The controller is a feedback loop around the model, and it is told each rollout's real pace before the
  start. It is not a better model: with it the 7.6 million model still goes from 1.69 to 2.83 floors over
  8,000 messages. One sampler seed, validation day only. It was not run on the test day.
- `_gov` and `_gov128` in the tables are an earlier controller that steers the mean time octave. It is not
  in the talk.

![clock settings, 7.6 million model](figures/clock_control_ladder_M_5d_2p_main.png)

**Checks of the test** (`results.json`, key `checks`).

- On the 400-message scorecard's own windows this code path gives exactly that scorecard's score: INTC
  0.1068205068436399 and AMZN 0.22214261766264126 for `ladder_M_5d_2p_seed0`, all 23 statistics equal
  (`anchor_ladder_M_5d_2p_seed0`). The floor path agrees the same way (`anchor_floor_against_real_next400`).
  `check_blocks.py` compares the block files themselves.
- The real continuation put through the rollout path scores 0 at every depth, with clock 1.00
  (`real_as_generated`).
- A second real sample cut by the rollout path scores 1.00 to 1.02 floors at every depth (`real_shift400`).
- `check_sampler_long.py` and `check_sampler_clock.py`: the long samplers give the rollouts of the
  400-message sampler when the settings are the same.

## Files

| file | what it is |
|---|---|
| `results.json` | every score (2.7 MB): per label, set, depth and stock the floors, the clock ratio and the L1 of each statistic, the floors, the checks. One bookkeeping key about the remote jobs was left out of this copy; no score was changed |
| `tables.md`, `make_tables.py` | the tables of `results.json` |
| `results_clock.json`, `tables_clock.md`, `clock_tables.py` | the controller comparison: the table above, per model tables, the start values, the training-day tuning, the 400-message scorecard with a controller |
| `figures/` | `long_scorecard_main.png`, `long_scorecard_deep.png`, `long_clock_main.png` (`plot_long.py`), `clock_control_ladder_M_5d_2p_main.png`, `clock_control_ladder_H_5d_2p_main.png` (`plot_clock_control.py`), and the numbers drawn (`long_scorecard.json`, `clock_control.json`). The talk's own charts of slides 12 and 13 are in `experiments/08_scale_up/figures/` |
| `starts_long.json`, `make_long_starts.py` | the starting moments of the validation day |
| `starts_train.json`, `make_train_starts.py` | the starting moments of the training day, for the settings |
| `cloud_sample_long.py` | samples the long rollouts (GPU) |
| `cloud_sample_clock.py`, `pace_tools.py` | the same with a clock setting per rollout: the controller, its settings and the choice of the start value |
| `long_score.py` | cuts the rollouts into blocks and scores them with LOB-Bench |
| `pull_long.py`, `pull_gov400.py` | collect the scores into `results.json`; the 400-message scorecard with the controller |
| `check_blocks.py`, `check_sampler_long.py`, `check_sampler_clock.py` | the checks above |

## Run

From the stored files, no data and no GPU (run in this folder; the plots need matplotlib):

```
python make_tables.py           # tables.md from results.json
python plot_long.py             # figures/long_*.png and long_scorecard.json
python plot_clock_control.py    # figures/clock_control_<model>_{main,deep}.png and clock_control.json
```

`clock_tables.py` is the script that built `tables_clock.md` and `results_clock.json`. It also reads the
training-day tune files, which are not stored here, so running it would write those two files again
without the tuning tables.

Sampling and scoring need a checkpoint, a GPU, the stream packs of experiment 12 (`make_cloud_bundle.py`
and `make_fit_bundle.py` there) and its score bundle with LOB-Bench (`make_score_bundle.py` there):

```
python make_long_starts.py
python cloud_sample_long.py  --ckpt <file.pt> --pack-dir <packs> --starts starts_long.json --out <out> \
       --label <run>_seed0 --seed 0 [--time-tilt 0.056]
python cloud_sample_clock.py --ckpt <file.pt> --pack-dir <packs> --starts starts_long.json --out <out> \
       --label <run>_pace_seed0 --seed 0 --clock K=250,gain=0.05,b0=0.048
python cloud_sample_clock.py --ckpt <file.pt> --pack-dir <packs> --starts starts_train.json --out <out> \
       --label <run>_b0_seed0 --tune "$(python pace_tools.py spec)"        # the start-value candidates, training day
python long_score.py labels --in <out> --work <work> --scores <scores> real_floor <run>_seed0 ...   # inside the score bundle
python pull_long.py && python make_tables.py
```
