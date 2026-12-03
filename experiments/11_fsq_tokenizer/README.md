# 11 FSQ tokenizer: a learned message code, tried and not adopted

## Question

The tokenizer of the talk is written by hand (23 exact slots, `experiments/09_tokenization`). Would
a learned code do better: a few small integers per message, produced by a trained encoder with
finite scalar quantization (FSQ), predicted by the transformer, and decoded back to the exact
message? This was tried on 1 December 2026 at small scale. It is not in the final talk.

Terms. *Bits per message* is the ideal code length of a message under the model, in bits; lower
is better. *FSQ*: the encoder outputs a few numbers, each squashed and rounded to one of a few
integer levels; that tuple of digits is the code. Levels 8x5x5x5 give 1,000 possible codes.

## What was done

A message is sent in two parts (`lobzip/nn/fsq.py`, class `FsqModel`).

1. The **encoder** reads the message's 23 exact slots and gives the code.
2. The **prior** is the baseline's transformer over the history. It predicts the code digit by digit.
3. The **decoder** is the baseline's own slot head. It writes the 23 slots given the code and the
   book before the message, not the transformer's output.

Total bits = code bits + slot bits given the code + raw digits. The message is still exact: the
code only changes how the bits are split.

All runs use the S model (4 layers, width 128), the 24-stock panel on three training days, 1,988
steps of 32 windows of 128 messages, one training seed unless said. They are scored on 4,787,911
messages of the validation day 2019-12-30. Each trained model was also used as a simulator on 200
Intel windows of the validation day (400 generated messages, two sampler seeds) and scored with
the 23 statistics of `experiments/12_sim_scorecard`. That score is the mean L1 distance, not
divided by the floor, so it is not comparable with the floors quoted elsewhere.

Settings tried: three code sizes; the encoder trained together with the prior or fixed first
("second stage"); one digit per field group instead of digits that mix all slots; a code written
by hand (the message type and the size class of the time gap); two controls.

## Results

From `results.json`: bits are `runs.<run>.score_every4.panel.total`, the scorecard is
`gen_summary.rows` (`l1_mean`, the same rows as `extra_gen_summary.json`).

| Setting | Run | Bits per message | Against the baseline | Scorecard, mean L1 |
|---|---|---:|---:|---:|
| baseline: 23 slots from the transformer's output | `base_S_s0` | 27.574 | | 0.121 |
| control: decoder also sees the transformer's output, no code | `ctl_b0_S_s0` | 27.546 | -0.028 | not sampled |
| hand-made code (type, time-gap class), two training seeds | `hand_S_type_dtoct_s0`, `_s1` | 27.976, 27.955 | +0.402, +0.381 | 0.112, 0.127 |
| FSQ, one digit per field group, encoder fixed first | `fsq_S_f78855_eh_2st_s0` | 27.997 | +0.423 | 0.109 |
| control: no code, decoder sees only the book, no history | `ctl_a_S_s0` | 28.362 | +0.788 | 0.155 |
| FSQ 5x5x5 (125 codes), trained together | `fsq_S_555_so_eh_s0` | 29.194 | +1.620 | 0.144 |
| FSQ 8x5x5x5 (1,000 codes), trained together | `fsq_S_8555_so_eh_s0` | 29.569 | +1.995 | 0.156 |
| FSQ 8x8x8x5x5 (12,800 codes), trained together | `fsq_S_88855_so_eh_s0` | 30.143 | +2.569 | 0.176 |
| FSQ, one digit per field group, trained together | `fsq_S_f78855_eh_s0` | 29.710 | +2.136 | 0.163 |

What was found:

- **A code learned together with the prior makes the model worse, and worse the larger the code.**
  1.6 to 2.6 bits per message above the baseline, and a worse simulator (0.144 to 0.176 against
  0.121).
- **The book already holds most of what the history knows.** With no history and no code the
  decoder is 0.788 bits above the baseline. That is all a code could win back, so a code cannot
  beat the baseline in bits.
- **Two changes repair it**: fix the encoder before the prior is trained, and give each field
  group its own digit. The result is 0.42 bits above the baseline and level with it as a simulator
  (0.109 against 0.121; two training seeds of the hand-made code differ by 0.015).
- **A hand-written code does as well as the learned one** (27.96 to 27.98 bits against 28.00).
- **No compute is saved.** The transformer still runs once per message, the code adds small head
  calls, a training step takes 1.37 to 1.52 times as long, and the model has 3.3 million parameters
  against 2.1 million (key `speed.settings`).

Conclusion: not adopted. The learned tokenizer as first built is clearly worse. The repaired
version matches the baseline as a simulator, needs 0.4 more bits, saves nothing and adds nothing
over a code written by hand.

Checks stored in `results.json`: the stored baseline checkpoint scores the same with this
experiment's scorer (27.57527, key `reference_score`); a receiver that recomputes every
probability gets the same bits, and the prior is causal (keys `check_*`, all pass); the sampler
draws from the distribution whose bits are reported (keys `sample_check_*`).

Caveats. One small model, one training seed per setting, 24 stocks, 200 windows of one stock.

## Files

| File | What it is |
|---|---|
| `run.py` | train and score one setting; `collect` builds `results.json` from the per-run files |
| `check.py` | proves the reported bits are a proper code length for a run |
| `sample_check.py` | compares the sampler's replay with the scoring pass |
| `gen.py`, `gen_table.py` | rollouts for the scorecard from a run, and the table of their scores |
| `table.py`, `usage.py`, `calls.py`, `speed.py`, `ref_check.py` | the bits table, how many codes are used, network calls per message, step time, the baseline check |
| `results.json` | all numbers: every run with its settings and validation curve, checks, code usage, scorecard |
| `extra_gen_summary.json` | the scorecard rows, also by statistic |
| `lobzip/nn/fsq.py`, `lobzip/nn/fsq_stepper.py` | the model and its sampler (in the package) |

The per-run files and checkpoints are not in the repository. `run.py collect` needs the per-run
files, so do not run it here: it would rebuild `results.json` without them.

## Run

Nothing in this folder runs without the training pool and a GPU. `run.py` reads two pools of
`experiments/08_scale_up` by name (`TRAIN_POOL` and `VAL_POOL` at the top of `run.py`): the 24
stocks on three training days and on the validation day, schema v2 `pcl`
(`job.py pool --universe 24 --schema v2`). With them under `data/`:

```
python experiments/11_fsq_tokenizer/run.py all --name base_S_s0 --baseline
python experiments/11_fsq_tokenizer/run.py all --name fsq_S_8555_so_eh_s0 --levels 8,5,5,5 --enc-slots-only --dec-embed hard
python experiments/11_fsq_tokenizer/check.py --name fsq_S_8555_so_eh_s0
python experiments/11_fsq_tokenizer/gen.py --name fsq_S_8555_so_eh_s0 --seed 0           # sample (CPU)
python experiments/11_fsq_tokenizer/gen.py --name fsq_S_8555_so_eh_s0 --seed 0 --score   # convert and score
```

The exact switches of every run are stored in `results.json` under `runs.<run>.config`. `gen.py
--score` uses the converter and scorer of `experiments/12_sim_scorecard`.
