# 15 pace anchor: models with a pace input, also tried

## Question

On its own output a model's simulated clock speeds up (experiments 12 and 14). One explanation: the only
evidence the model has for how fast a stock trades is the pace of the messages in its own window, and in a
rollout that window fills with its own output. Does the clock hold if the model is given the stock's pace
as an input that the rollout cannot change?

## What was done

**The pace input ("anchor").** One byte per message: the stock's message rate over the last 30 minutes,
on a log scale (8 codes per doubling, code 96 is one message per second), computed only from messages
before the current one (`src/lobzip/nn/pace.py`, `anchor_codes`). In training it is computed from the real
day. In a rollout it is computed from the real day up to the start and then held fixed, so the generated
messages cannot move it.

**The variants.** All are the 7.6 million model with the window of 2,048 messages, same data and settings
as `ctx2048_M_5d_2p` (the reference), one training each unless a seed is named.

| run | pace input | what the model reads of past time gaps |
|---|---|---|
| `ctx2048_M_5d_2p` (reference) | none | everything |
| `pace_B` | anchor | everything |
| `pace_A` | anchor | pace noise in training: per window, gaps over 8 ms are multiplied by 2^k with k drawn between -3 and 3, gaps under 1 ms are left alone |
| `pace_A2` | anchor | pace noise in training: every gap multiplied by 2^k, k a whole number from -3 to 3 |
| `pace_C` | none | the noise of `pace_A` |
| `pace_H` | anchor | a gap of 1.05 ms or more is shown as "slow", without its length |
| `pace_H0` | none | the same as `pace_H` |
| `pace_H1` | anchor | of every past gap only whether it was zero or not |
| `pace_G` | the pace of the next 2,048 messages (a goal; in a rollout, the pace of the 2,048 real messages before the start) | everything |
| `pace_A_s1`, `pace_H_s1` | second training seeds of A and H | |
| `pace_R_s1`, `pace_B_s1`, `pace_H1_s1` | second training seeds of the reference recipe, B and H1 | trained and their bits measured; their rollouts were not sampled |

The noise and the hiding apply to what the transformer reads of earlier messages. The targets are
unchanged: every model still predicts each time gap to the nanosecond. `pace_G` reads information from
the future in training, so its bits are not a code length.

**Evaluation.** Validation day 2019-12-30. Bits per message on INTC's whole day. The long test of
experiment 14 (14 stocks, 859 starts, one sampler seed): score in floors and clock ratio (simulated over
real time of a block of 400 messages) after 0, 2,000, 4,000 and 8,000 generated messages. The 400-message
scorecard of experiment 12 (17 stocks, two sampler seeds). Three sampler settings were also tried, each
fitted on the training day 2019-10-30: the constant clock repair of experiment 12, a constant offset of
the anchor, and a feedback loop that moves the anchor during the rollout.

## Results

All numbers are from `results/tables.md` (section "Summary" and the bits table), built by `collect.py`.
Clock and floors are given at 0 / 2,000 / 4,000 / 8,000 generated messages, as trained.

| run | bits per message | clock | floors | 400-message scorecard |
|---|---:|---|---|---:|
| reference | 23.784 | 0.45 / 0.17 / 0.13 / 0.15 | 1.64 / 2.38 / 2.67 / 3.13 | 2.23 |
| `pace_B` | 23.758 | 0.42 / 0.16 / 0.14 / 0.12 | 1.57 / 2.32 / 2.53 / 2.68 | 2.18 |
| `pace_A` | 23.812 | 0.46 / 0.20 / 0.19 / 0.22 | 1.58 / 2.28 / 2.51 / 2.96 | 2.15 |
| `pace_A_s1` | 23.810 | 0.50 / 0.32 / 0.34 / 0.43 | 1.60 / 2.33 / 2.72 / 3.10 | 2.13 |
| `pace_A2` | 23.803 | 0.50 / 0.32 / 0.29 / 0.27 | 1.56 / 2.32 / 2.55 / 2.76 | 2.11 |
| `pace_C` | 23.801 | 0.42 / 0.21 / 0.20 / 0.37 | 1.62 / 2.44 / 2.87 / 3.45 | 2.19 |
| `pace_H` | 23.875 | 0.43 / 0.19 / 0.19 / 0.17 | 1.60 / 2.47 / 2.66 / 2.97 | 2.22 |
| `pace_H_s1` | 23.889 | 0.39 / 0.22 / 0.23 / 0.21 | 1.53 / 2.19 / 2.45 / 2.67 | 2.10 |
| `pace_H0` | 23.866 | 0.49 / 0.17 / 0.22 / 0.24 | 1.63 / 2.54 / 2.83 / 3.24 | 2.20 |
| `pace_H1` | 24.242 | 0.68 / 0.50 / 0.53 / 0.65 | 1.53 / 2.17 / 2.37 / 2.61 | 2.09 |
| `pace_G` | 23.738 (not a code length) | 0.50 / 0.35 / 0.29 / 0.26 | 1.54 / 2.17 / 2.38 / 2.58 | 2.08 |

- **Negative result: a pace input does not make the clock hold.** With the anchor, with noise, with the
  slow gaps hidden, or with the future pace as a goal, every model that reads the length of its past gaps
  runs at 0.12 to 0.43 of real pace after 8,000 messages. The first block is already at 0.39 to 0.50.
- **The noise between two trainings is large.** `pace_A` trained twice gives clocks of 0.22 and 0.43 at
  8,000 messages and floors of 2.96 and 3.10. `pace_H` trained twice gives floors of 2.97 and 2.67. So the
  order of these variants at depth is not established, and floor differences under about 0.3 are level.
- **The one steady clock.** `pace_H1`, whose transformer cannot read the length of any past gap, keeps a
  flat clock of 0.50 to 0.68 of real pace. With one number fitted on the training day it is near real pace
  at every depth: 1.05 / 0.86 / 0.93 / 1.06 with the constant repair, 0.97 / 0.95 / 0.93 / 1.10 with a
  constant anchor offset. It pays 0.46 bits per message for it (24.242 against 23.784). This rests on one
  training. The second seed is trained (24.279 bits) and was not sampled.
- **In bits the anchor is worth almost nothing**: 0.03 bits alone (`pace_B` against the reference), and
  nothing next to noise (`pace_A` against `pace_C`) or next to hiding (`pace_H` against `pace_H0`).
- **Partial result: the anchor limits the overshoot of the constant repair.** With the repair, the clock
  at 8,000 messages is 10.55 for the reference, 4.33 for `pace_C` and 10.80 for `pace_H0` (no anchor), and
  2.03 for `pace_B`, 1.56 for `pace_A2`, 2.36 for `pace_H` and 1.06 for `pace_H1` (anchor). Three models
  against four, one training each.
- **Scores.** At 8,000 messages `pace_B` (2.68), `pace_H1` (2.61) and `pace_G` (2.58) are below the
  reference (3.13) by more than the 0.3 seen between two trainings, each on a single training. A sampler
  setting that brings the clock near real pace makes the first block closer and does not reliably make the
  later blocks closer (`results/tables.md`, long-rollout tables).

In the talk this folder is one line of slide 16 and one note of slide 13.

![clock as trained](figures/pace_clock_as_trained.png)

## Files

| file | what it is |
|---|---|
| `results/tables.md` | every table: summary, bits, floors and clock by depth (main and deep set), the clock error split, the 400-message scorecard, the training-day fits, the anchor set by hand |
| `results/results.json` | the numbers of those tables |
| `results/slide_table.md` | the short table of the runs trained twice |
| `figures/` | the clock by depth as trained and with the sampler settings (`plot_pace.py`) |
| `src/` | the files of the model that differ for these variants, at their paths in the repository: `lobzip/nn/pace.py` (new: anchor, noise, hiding), `lobzip/nn/{model,api2,stepper}.py`, `lobzip/scale/{pool,widepool,trainer}.py`, and the training entry `experiments/08_scale_up/job.py` with the options `--anchor`, `--pace-noise`, `--censor`. With the options off they behave as the files of the main package |
| `sim/` | the samplers with the anchor: `cloud_sample_long.py` (long rollouts, the anchor feedback), `cloud_sample.py` (400 messages), `cloud_fit_anchor.py` (the anchor offset), `state_to_ckpt.py`. Scoring is `long_score.py` of experiment 14 and `remote_score.py` of experiment 12, unchanged |
| `tests/`, `pytest.ini` | tests of the anchor, the noise, the hiding and of "options off equals the main package" |
| `collect.py`, `plot_pace.py` | build the tables from the per-job score files; draw the figures |

## Run

From the stored files, no data and no GPU (run in this folder; needs matplotlib):

```
python plot_pace.py        # figures/pace_{clock,floors}_{as_trained,repaired}.png from results/results.json
```

`collect.py` built `results/results.json` and `results/tables.md` from the score files of each job. Those
files are not stored, so running it here would write empty tables.

The tests need the full package under `src/`, the training-day stream pack of experiment 12 and a
checkpoint. From the repository root:

```
cp -rn lobzip experiments/15_pace_anchor/src/         # the rest of the package; does not overwrite the changed files
mkdir -p experiments/15_pace_anchor/src/experiments/08_scale_up
cp -rn experiments/08_scale_up/assets experiments/15_pace_anchor/src/experiments/08_scale_up/
cd experiments/15_pace_anchor && python -m pytest -q
```

Training a variant is the training command of experiment 08 run with `src/` first on the Python path and
the options above, for example `--anchor --censor 1` for `pace_H1` (GPU, the token pools of experiment 08).
