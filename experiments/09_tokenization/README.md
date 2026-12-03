# 09 tokenization: the exact tokenizer (schema v2, variant `pcl`)

## Question

The tokenizer is fixed before the large training runs. Which exact (lossless) way of writing a
message as small categorical choices gives the model the fewest bits per message, and do clock
inputs (volume time, dollar time) help?

Terms. A *slot* is one categorical choice with its own table of classes. A message uses only the
slots it needs; the others are empty and cost nothing. *Bits per message* is the cross-entropy of
the slots in bits plus the *raw* digits: digits the tokenizer stores as they are, charged at one bit
each. *Exact* means the slots and raw digits decode back to the identical message.

## The tokenizer

Defined in `lobzip/nn/tokens2.py` (schema v2) on top of `lobzip/nn/tokens.py` (schema v1). A
message is first written relative to the order book: a price as ticks from the best quote, an
existing order by where it rests. Then it becomes up to 23 slots, in this order. Message types are
Nasdaq's: A add, F add with a participant id, D delete, X partial cancel, E execution, C execution
at a different price, U replace.

| # | Slot | Group | Classes | Used by | What it encodes |
|---:|---|---|---:|---|---|
| 1 | `type` | type | 7 | all | the message type |
| 2 | `dt_oct` | time | 48 | all | the time gap in nanoseconds: 0, or its bit length (1 to 47) |
| 3 | `dt_m1` | time | 16 | all | the 4 bits below the leading one of the gap |
| 4 | `dt_m2` | time | 16 | all | the next 4 bits; the rest of the gap is raw |
| 5 | `side` | side | 2 | A F | buy or sell |
| 6 | `ptr` | which order | 17 | D X E C U | k < 16: the k-th most recently added order that is still live; 16: the order is named by position |
| 7 | `rside` | which order | 2 | by position | side of the order |
| 8 | `level` | which order | 64 | by position | price level counted from the best, 0 to 62; 63 is an escape |
| 9 | `lcache` | which order | 17 | `level` = 63 | the order rests at the k-th of the 16 most recently used prices of its side; 16 is a miss |
| 10 | `lesc` | which order | 16 | `lcache` miss | bit length of the level beyond 63; remainder raw |
| 11 | `rank` | which order | 66 | by position, queue longer than one | place in the queue: up to 31 from the front or from the back; 2 escapes |
| 12 | `resc` | which order | 16 | `rank` escape | bit length of the distance beyond 32; remainder raw |
| 13 | `szeq` | size | 2 | E C U | 1 if the size equals the shares the order had left |
| 14 | `size` | size | 322 | A F X, and E C U with `szeq` = 0 | 1 to 200 shares exactly, then 300 to 10,000 in hundreds, then escapes by bit length |
| 15 | `size_m` | size | 16 | `size` escape | the 4 bits below the leading one; remainder raw |
| 16 | `pmove` | price | 131 | U | new price minus the order's own old price, -64 to 64 ticks exactly; 2 escapes |
| 17 | `poff` | price | 255 | A F C | ticks from the best quote of the same side, -32 to 220 exactly; 2 classes for prices outside |
| 18 | `pcache` | price | 17 | A F outside the `poff` range | the price is the k-th of the 16 most recently used prices of its side; 16 is a miss |
| 19 | `pesc` | price | 40 | escapes of `pmove`, `poff`, `pcache` | bit length of the escaped distance; remainder raw |
| 20 | `pcents` | price | 100 | `pcache` miss | the cents of the price |
| 21 | `sub` | price | 2 | A F U C | 1 if the price has a part below one cent (then 7 raw bits) |
| 22 | `mpid` | other | 96 | F | the market participant id; one escape (then 32 raw bits) |
| 23 | `print` | other | 2 | C | whether the trade is printed |

By group: type 1, time 3, side 1, which order 7, size 3, price 6, other 2. The largest table is
`size` with 322 classes (`VOCAB` in `lobzip/nn/tokens2.py`). Schema v1 is the same without
`lcache`, `pmove`, `pcache` and `pcents` (19 slots). The variant name lists the additions that are
on: `p` = `pmove`, `c` = `pcache` and `pcents`, `l` = `lcache`.

**What is stored raw.** The bits of the time gap below its leading nine (the slots carry the bit
length and the next eight bits), and the remainders of escaped values. On the 96 symbol-days of the 24-stock panel (75,720,376 messages)
that is 9.318 raw bits per message for `pcl`, against 9.874 for v1 (`results.json`, key
`lossless_dev96`). Nearly all of it is the time gap: 9.305 of 9.431 raw bits on the validation
panel sample (`results.json`, key `by_arm.V2.raw_bpm_panel`). A message uses 7.29 slots on average
(key `lossless_dev96.variants.pcl.active_slots_per_message`).

## What was done

- **Exactness.** `s1_build_check.py` puts whole symbol-days through tokenizer and decoder and
  compares the result with the original stream. A second decoder, `tokens2.decode_serial`, is
  handed the slots one at a time and must itself say which slot comes next.
- **Awkward symbols.** `check/a_awkward_v2.py` does the same on the 231 awkward symbol-days of
  `experiments/08_scale_up` (sub-dollar stocks, four-digit prices, halted symbols, warrants). It
  also recounts the raw bits from the slots with separate code. This check was written
  independently of the tokenizer.
- **Comparison by training.** The same small model (S: 4 layers, width 128, about 2 million
  parameters) is trained with the same recipe and seeds on each variant ("arm"): 1,988 steps of 32
  windows of 128 messages on the 24 stocks of three training days. Scoring is bits per message on
  4,787,911 messages of the validation day 2019-12-30. The rules for calling a change useful were
  written before the first run (`runs/rules_as_written_before_first_gpu_run.md`): a threshold per
  test, and a difference counts only if every seed-paired difference has the same sign and the
  mean is larger than the spread between seeds.

| Arm | What it is |
|---|---|
| V0 | schema v1 |
| V1 | V0 + `pmove` (variant `p`) |
| V2 | V1 + `pcache` + `lcache` (variant `pcl`) |
| V3 | V2 + exact facts about the referenced order as inputs |
| V4 | V3 + 16 clock features as inputs (shares and dollars traded in the last second and minute, how full the current volume bar and dollar bar are, and others; `clocks.py`) |
| V5t, V5v, V5c | V4 with rotary positions driven by clock time, by traded volume, by the message count |
| bars | V2 with 32 positions of bar summaries in front of the window: time, volume, dollar or bits bars (`bars.py`) |

## Results

All from `results.json`; bits per message of the validation panel sample.

**Exactness.** All 96 symbol-days of the panel decode exactly with both decoders, for `p` and `pcl`
(key `lossless_dev96.variants`). All 231 awkward symbol-days, 30,695,446 messages, pass every step
for `pcl` and `p` (`check/runs/awkward_v2_after_fix_real_module.json`, key `passed_every_step`).
The first run of that check found streams that the two decoders lost when the best price was under
one cent. The decoders in `tokens2.py` were corrected and the stored file is the run after the
correction. The tokenizer itself did not change.

**Schema v2 against v1** (keys `by_arm.<arm>.panel.total.mean` and `paired_differences`).

| Arm | Seeds | Total | Change | Seed-paired differences |
|---|---:|---:|---:|---|
| V0 (v1) | 3 | 28.256 | | |
| V1 (`p`) | 3 | 27.886 | -0.369 against V0 | -0.359, -0.377, -0.371 |
| V2 (`pcl`) | 3 | 27.565 | -0.321 against V1 | -0.326, -0.331, -0.306 |
| V2 against V0 | | | -0.690 | -0.685, -0.708, -0.677 |

The gain is in the price bits (2.167 to 1.620) and the bits that name the order (2.777 to 2.653).
All three additions pass their thresholds (key `decision_rules`, tests 1 to 3).

At a larger model the gain is the same. With 7.4 million parameters and four times the training
steps, v2 `pcl` is 0.683 better than v1 (27.559 to 26.877, one run each;
`experiments/08_scale_up/runs/scale_question.md`, row "M 4x: v2 against v1"). Driving the positions
by the message count adds 0.056 more in that table. The whole-market runs use v2 `pcl` with count
positions.

**Inputs and clocks** (key `decision_rules`, tests 4 and 5; threshold 0.03 bits per message).

| Change | Effect on the total | Outcome by the rule written in advance |
|---|---:|---|
| exact facts of the referenced order (V3 against V2) | -0.013 (size bits -0.014) | negative: below the threshold |
| 16 clock features, volume and dollar bars among them (V4 against V3) | -0.005 | negative: below the threshold and inside seed noise |
| positions by traded volume (V5v against V4) | +0.009 | negative |
| positions by clock time (V5t against V4) | -0.084 | passes the threshold |
| positions by message count (V5c against V4), a control | -0.082 | |
| clock time against message count (V5t against V5c) | -0.002 | inside seed noise |
| bar positions on V2: bits, dollar, time, volume bars | -0.002, +0.014, -0.000, +0.002 | one run each; V2's own seeds span 0.035 |

The volume and dollar clocks moved nothing by the threshold set in advance. Positions by clock
time looked useful until the control was run: the same rotary positions driven by the plain
message count give the same gain. The gain belongs to rotary positions, not to the clock. The bar
figures are `per_run.B*` against `per_run.V2` at seed 0.

Caveats. All of this is one small model on 24 stocks. Two or three seeds per arm. Nothing here
was tested on simulation quality, only on bits.

## Files

| File | What it is |
|---|---|
| `common.py` | paths, the list of arms, the test-day guard |
| `s1_build_check.py` | builds the v2 tokens of whole symbol-days and proves each variant exact |
| `s2_order0.py` | bits of each variant under a model with no context (a check that needs no GPU) |
| `clocks.py` | the 16 clock features and the two clock coordinates |
| `bars.py`, `barmodel.py`, `gpu_bars.py` | the bar-position arms |
| `pool9.py`, `gpu_train.py`, `gpu_score.py` | training pool, training and scoring of one arm |
| `analyze.py` | collects the runs into `results.json` and `runs/tables.md` |
| `results.json` | every number above |
| `runs/tables.md` | the full tables: every arm, every field group, four whole-day symbols |
| `runs/rules_as_written_before_first_gpu_run.md` | the decision rules, written before the first run |
| `check/a_convert.py`, `check/a_awkward_v2.py`, `check/common_b.py` | the awkward-symbol check of schema v2 |
| `check/runs/awkward_v2_after_fix_real_module.json` | its result, per symbol-day |

The per-run score files (one per arm and seed) are not in the repository; `results.json` holds
their content. `analyze.py` reads those files, so it runs only after the arms are trained again.

## Run

The tokenizer has tests that need no data. From the repository root:

```
python -m pytest -q tests/test_nn_v2.py tests/test_nn_v2_stepper.py
```

With the processed streams of the 24-stock panel under `data/` (and a GPU for the last two lines):

```
python experiments/09_tokenization/s1_build_check.py dev96 4 p,pcl 2019-12-30 2019-10-30 2019-08-30 2019-07-30
python experiments/09_tokenization/check/a_convert.py            # needs the raw file of 2019-10-30
python experiments/09_tokenization/check/a_awkward_v2.py run 4
python experiments/09_tokenization/pool9.py build
python experiments/09_tokenization/gpu_train.py V2 0
python experiments/09_tokenization/gpu_score.py V2_s0
```

`pool9.py build` also reads the 24-stock training pool `data/scale/pools/train72`, which
`lobzip.scale.pool.build_pool` writes from the token caches of the panel.
