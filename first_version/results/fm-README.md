# Flow-matching order-book simulator: a small test

**EXPLORATORY.** Added on 2026-12-01, after the registered analysis. It enters no registered correlation and changes no
existing result file. Every score file of this test has `"gen_dir": null` and every manifest a string `"variant"`, so
`rulers/analyze.py`, `lobfid/analysis.py`, `lobfid/codelength.py --all` and `rulers/returns_fix/` skip them (checked: no `fm-` name is in
`rulers/runs/`). One stock (INTC), one training run per configuration unless said otherwise, 4,000 training steps.

**Short answer, in the order the evidence was fixed.**

1. *The comparison fixed before any score existed* (mean L1 and mean W1 over the 23 statistics, against the reference and
   zero intelligence, two sampler seeds, nothing called inside twice the seed gap). Validation day: the plain version is
   further from the real day than the reference (0.2351 against 0.2064). The frozen configuration `fm5` is closer (0.1743
   against 0.2064, outside twice the seed gap); it is **the best of six flow-matching configurations scored on that day**,
   so that margin is a selected one. With a second training seed on each side (four runs each) it is 0.1730 against 0.2028,
   outside twice the larger range. Mean W1 shows no difference.
2. *The one test-day run*, the only number no choice was made on: `fm5` 0.2206, reference 0.2106. One run of one training
   seed, inside the reference's own training-seed spread: not called either way. The validation margin did not carry over.
3. *Added after the first scores were seen* (see "What was fixed before, and what was added after"): a control that gives the
   reference exact sizes and gaps ties `fm5` on the validation day (0.1788 against 0.1743, and against 0.1730 for the two
   flow training seeds together; both inside the noise), and the validation margin of point 1 sits in one statistic, the
   time gap: it is the only one of the 23 outside twice the noise when both training seeds of each side are pooled. These explain point 1; they were not planned.

Taken together: no evidence here that flow matching simulates better than autoregressive tokens, and the plain form is
worse. Sampling needs one backbone pass per message instead of five.

## The question, and what was measured

Does a simulator that draws the next message by denoising (flow matching) and slots it into the order book simulate better or
worse than the existing one, which samples five binned tokens autoregressively? Same backbone, same inputs, same three train
days, same windows, same optimiser and step count; only the output side differs.

Measured on the validation day 2019-12-30 (200 windows, 400 generated messages after 100 real ones, two sampler seeds each,
LOB-Bench mean L1 over 23 statistics; smaller is closer to the real day):

| simulator | mean L1, each seed | mean | seed gap | mean W1 | file stem under `results/` |
|---|---|---|---|---|---|
| flow matching, plain: `fm0` | 0.2325, 0.2378 | 0.2351 | 0.0054 | 0.2261 | `fm-val-fm0-e16-seed{1,2}` |
| flow matching, zero gap and round lots as classes: `fm1` | 0.1982, 0.1908 | 0.1945 | 0.0073 | 0.2074 | `fm-val-fm1-e16-seed{1,2}` |
| `fm1` + offset noise of half a tick: `fm2` | 0.2051, 0.1994 | 0.2022 | 0.0057 | 0.2140 | `fm-val-fm2-e16-seed{1,2}` |
| `fm1` + offset 0 as a class: `fm3` | 0.1984, 0.2073 | 0.2028 | 0.0088 | 0.2058 | `fm-val-fm3-e16-seed{1,2}` |
| the same, tick offsets -1..10 as classes too: `fm4` | 0.1714, 0.1788 | 0.1751 | 0.0073 | 0.1960 | `fm-val-fm4-e16-seed{1,2}` |
| `fm1` with a sharper flow head: `fm5` (**frozen design**) | 0.1727, 0.1758 | 0.1743 | 0.0031 | 0.1904 | `fm-val-fm5-e16-seed{1,2}` |
| *added after the test-day run:* `fm5` again with training seed 20261031 (`fm5b`) | 0.1721, 0.1712 | 0.1716 | 0.0008 | 0.1596 | `fm-val-fm5b-e16-seed{1,2}` |
| autoregressive reference `tf-s4000-T1.0-C100` | 0.2062, 0.2065 | 0.2064 | 0.0003 | 0.1891 | `fm-val-ref-seed{1,2}` |
| *added after scores:* the reference's second training seed (`seed2`, step 4,000) | 0.1946, 0.2040 | 0.1993 | 0.0094 | 0.1776 | `fm-val-ref-tseed2-seed{1,2}` |
| *added after scores:* control `refx`, the reference's tokens with size and gap drawn inside the sampled bins | 0.1785, 0.1791 | 0.1788 | 0.0006 | 0.1903 | `fm-val-refx-seed{1,2}` |
| zero intelligence | 0.2651, 0.2620 | 0.2636 | 0.0031 | 0.3066 | `fm-val-zi-seed{1,2}` |

All numbers: `results/fm-summary/2019-12-30.md` and `.json` (made by `lobfid/fm_report.py` from each run's `scores.json`).
Wording rule of `rulers/PREREG.md`: the noise figure of a comparison is the larger seed gap of the two sides, and a difference
smaller than twice that figure is not called a difference.

Six flow-matching configurations were scored on this day (`fm0` to `fm5`, all in the table); `fm5` was chosen from them.
What the table supports, on this stock and this day:

1. **The plain version is further from the real day than the reference.** `fm0` minus reference: +0.0288 in mean L1, noise
   figure 0.0054. Its one-step samples put 21 to 24 % of sizes at 100 shares where the real share is 65 %
   (`results/train/fm0/manifest.json`, `one_step`).
2. **With the point masses moved into classes and a flow head that is sharp enough, flow matching is closer than the reference
   as registered**: `fm5` minus reference -0.0321 (noise 0.0031), `fm4` minus reference -0.0313 (noise 0.0073). With two
   training seeds x two sampler seeds on each side (`fm-val-fm5-pooled`: mean 0.1730, range 0.0046; `fm-val-ref-pooled`:
   mean 0.2028, range 0.0119) the difference is -0.0299, outside twice the larger range.
3. **(Analysis added after the scores of `fm1` and `fm4` were read.) That margin is the time gap, and a token model can have
   it too.** One statistic carries it:
   `log_inter_arrival_time` is 0.7473 for the reference, which writes every gap as one of 16 bin medians, and 0.1757 for `fm5`.
   Without that statistic (22 statistics) `fm5` is at 0.1742 (0.1743 for its second training seed) and the reference at 0.1818
   (run1) and 0.1741 (its second training seed): pooled, -0.0037 with noise figure 0.0124, no difference. Of the 23 statistics
   the gap statistic is the only one whose pooled difference is outside twice the noise. The control `refx` changes nothing in
   the reference but the decode (a train-day value from inside the sampled size bin and gap bin instead of the median) and
   reaches 0.1788: `fm5` minus `refx` is -0.0045 with noise figure 0.0031, and the two flow training seeds together minus
   `refx` -0.0058 with noise figure 0.0046, **not a difference** under the rule either way (the control exists for one
   training seed only; `fm5b` alone, whose two sampler seeds happen to lie 0.0008 apart, is at -0.0072). On the gap statistic
   itself the control (0.1108) is closer to the real day than the flow head (0.1757 for `fm5`, 0.1604 for `fm4`).
4. **Mean Wasserstein distance shows no difference** between any flow-matching configuration with classes and the reference
   (`fm5` +0.0013, noise 0.0119; pooled -0.0084, noise 0.0370: the two flow training seeds differ by 0.031 in mean W1).

So, on the validation day: neither better nor worse than autoregressive tokens once both sides write exact values; worse in
the plain form; under a third of the sampling time (below). The test day, further down, is less kind to it.

## What was fixed before, and what was added after

Fixed by the task before any score existed: the reference and zero intelligence as comparisons, the validation day for
tuning, 200 windows and 400 messages, two sampler seeds, mean L1 and mean W1 over the 23 statistics, the seed gap as the
noise bar, one test-day run for the final model.

Decided during the morning of 2026-12-01, each after earlier scores had been read (times to the nearest minute or two):

- 07:18 to 08:09: the six configurations. `fm0` and `fm1` were set before any flow score; `fm2`, `fm3` after `fm0`'s one-step
  check; `fm4` after `fm0`'s scores and `fm1`'s one-step check; `fm5` after `fm1`'s scores and one-step histograms.
- 07:40: the control `refx`, built because `fm1`'s table showed its margin sat in the time-gap statistic.
- 07:44: the reference's second training seed on the validation day, after reading the registered seed noise.
- 07:50: the freezing rule, with `fm0` to `fm2` and one seed of `fm3` already scored.
- 07:56: the column "mean L1 without the gap statistic", after `fm4`'s table.
- 09:05: a second training seed of the frozen design (`fm5b`), on the validation day only, after the test-day score had been
  read. It changed nothing that was run on the test day.

So the verdicts "outside twice the noise" for `fm4` and `fm5` are on configurations picked with the validation scores in
view, against a noise bar from two seeds; and every statement that uses `refx`, the pooled reference or the 22-statistic mean
is an after-the-fact reading. All of the latter go against flow matching; none was used to choose the frozen design.

## What was built

Files: `lobfid/fm.py` (model and codec), `lobfid/fm_train.py`, `lobfid/fm_rollout.py`, `lobfid/fm_report.py`,
`lobfid/fm_onestep.py`, `lobfid/fm_classifier.py`, `tests/test_fm.py` (17 tests).

- **Backbone and inputs**: the blocks of `lobfid/model.py` (6 layers, width 256, 4,739,072 parameters without embeddings) on
  the same sequence the reference sees: 40 book-snapshot tokens and five binned tokens per past message. The state at the
  last token of a message predicts the next message, so sampling needs one backbone pass per message; the reference needs five.
- **Class head**: one softmax over event type x side (8 classes in `fm0`) times, when point masses are switched on, "which
  atom each field sits on" (176 classes in `fm1` and `fm5`, 2,288 in `fm4`). Cross-entropy.
- **Flow head**: one residual MLP v(x_t, t | backbone state, class), linear path x_t = (1 - t) x_0 + t x_1 from Gaussian noise,
  regression on x_1 - x_0, 4 (t, noise) draws per target and step (8 in `fm5`). 945 k parameters at width 256; 3.61 M in `fm5`
  (width 512 plus sin/cos features of x_t at 4 octaves).
- **Targets, exact rather than binned**: price offset in ticks from the same-side best, log(size + u), log(1 + gap_ns + u),
  u uniform on [0, 1) (dequantization), standardized on the train days; sampling floors back to integers. The exact sizes and
  gaps are in `results/train/fm-dataset/exact-<day>.npy`, row-aligned with the token arrays and checked on every row
  (`results/train/fm-dataset/manifest.json`).
- **Atoms**: a field that sits on a point mass (gap 0; sizes 100, 200, ..., 1000; in `fm4` the offsets -1..10) is read from the
  class, and its flow coordinate carries pure noise with velocity 0, in training and in sampling.
- **Sampling**: 16 Euler steps, floor, then the message goes to `Book` through a rollout loop of its own,
  `lobfid.fm_rollout.rollout_batch_exact`. `lobfid.rollouts.rollout_batch` was **not** used for the flow model: it takes five
  tokens and decodes size and gap to bin medians, which would have thrown the exact values away. The new loop keeps its
  per-step rule and counters, hands the exact message to the engine and re-encodes it into the five tokens only for the
  context; a property test checks that the two loops write the same rollouts when fed the same messages
  (`tests/test_fm.py::test_exact_loop_equals_the_token_loop_on_messages_that_are_bin_medians`).
- **Invalid messages**: the reference's rule, unchanged: a message the book refuses (a cancel at an empty level, an add that
  would cross, an offset beyond K) is resampled from the same backbone state up to 3 times, then the step is skipped; all
  counted. A sampled size below 1 or a gap outside the range is snapped to the nearest valid value and counted
  (`value_snaps`). A "snap a cancel to the nearest occupied level" policy is implemented and tested (`--invalid snap`) but was
  not measured.

Configurations (each `results/train/<run>/manifest.json`; all 4,000 steps, batch 32, the window seed of `run1`):

| run | classes | flow head | what changed | train wall |
|---|---|---|---|---|
| `fm0` | 8 | 256 wide | plain: nothing is a class but type and side | 196 s |
| `fm1` | 176 | 256 wide | gap 0 and the round lots 100..1000 become classes | 216 s |
| `fm2` | 176 | 256 wide | `fm1` + offset noise of half a tick instead of a whole one | `results/train/fm2/manifest.json` |
| `fm3` | 352 | 256 wide | `fm1` + offset 0 as a class | `results/train/fm3/manifest.json` |
| `fm4` | 2,288 | 256 wide | `fm1` + offsets -1..10 as classes | 205 s |
| `fm5` | 176 | 512 wide, Fourier features, 8 draws | `fm1` + a sharper flow head | 451 s |
| `fm5b` | 176 | as `fm5` | `fm5` with training seed 20261031 (the seed of the reference's `seed2` run) | 425 s |

The reference trained in 141 s (`results/train/run1/manifest.json`). On the discrete part the two models are equal: the
validation cross-entropy of type and side together is 1.126 nats for `fm0` (`results/train/fm0/manifest.json`) and
0.666 + 0.474 = 1.140 nats for the reference (`results/train/run1/perplexity.json`, logarithms of its `type` and `side`
perplexities), same windows.

**No bits per message.** Flow matching gives no exact likelihood. The class head has a cross-entropy and the flow head a
regression loss; their sum is not a code length. The bits-per-message ruler does not apply to these models and none is reported.

### What was taken from the post

`https://blog.janestreet.com/can-you-use-autoregressive-diffusion-to-generate-market-data/`, read once on 2026-12-01. Taken: the
layout (a causal transformer; a categorical head for the event kind; a flow-matching head for the continuous features,
conditioned on the backbone state and on the kind, true kind in training and sampled kind at inference; linear path, velocity
target); the warning that a DDPM head diverged for them, so none was tried; the idea that spikes such as a zero elapsed time
are better moved into the categorical head; and the warning that rollouts drift (their example is the spread widening, which
is also what happens here, see below). Not taken: any code or number. Different here: their "atom smoothing" (smooth the
spike, then put its mass back) was not implemented, only the categorical route; the head is conditioned by adding the
condition inside each block, not by AdaLN; their one-step evaluation on long contexts is replaced by LOB-Bench on rollouts,
with a one-step check as a tuning aid.

## Where the two models differ most (validation day, L1 per statistic, two-seed means)

From `results/fm-summary/2019-12-30.md`, section "`fm-val-fm5-e16` minus `fm-val-ref`"; "outside" = outside twice the seed gap.

| statistic | `fm5` | reference | control `refx` | `fm5` minus reference |
|---|---|---|---|---|
| log_inter_arrival_time | 0.1757 | 0.7473 | 0.1108 | -0.5716, outside |
| ask_volume_touch | 0.2327 | 0.1310 | 0.1370 | +0.1017, outside |
| returns | 0.2063 | 0.2963 | 0.3056 | -0.0900, outside |
| spread | 0.2922 | 0.3656 | 0.3744 | -0.0734, inside |
| bid_volume_touch | 0.1886 | 0.1245 | 0.1770 | +0.0641, outside |
| bid_cancellation_levels | 0.0841 | 0.1165 | 0.1186 | -0.0324, outside |
| message_type_mix | 0.0342 | 0.0090 | 0.0096 | +0.0252, outside |
| ask_cancellation_levels | 0.0851 | 0.1069 | 0.1104 | -0.0219, outside |

The flow model is closer on gaps, returns and cancellation levels, further on the volume at the touch and on the mix of event
types (its windows hold more execution rows: 3.9 % of rows in `fm5`'s windows against 2.5 % real and 3.2 % for the
reference; `results/fm-classifier/2019-12-30.json`, `feature_means.share_execution`, seed 1).

## The single test-day run

Frozen at 08:26 by the rule written down at 07:50 (lowest two-seed mean L1 on the validation day; a
tie goes to fewer hand-made classes): `fm5`, 16 Euler steps, sampler seed 20261106, the protocol of the registered runs (200
windows of 2020-01-30, 400 messages, 100 context messages, 3 resamples). Run once, at 08:31; nothing was tuned afterwards.
Table: `results/fm-summary/test-2020-01-30.md` (`python -m lobfid.fm_report --test-run fm-test-fm5-e16`).

| simulator, test day 2020-01-30 | mean L1 | mean L1 without the gap statistic (a column added after validation scores were seen) | mean W1 | file |
|---|---|---|---|---|
| flow matching `fm5`, the one run | 0.2206 | 0.2227 | 0.2651 | `results/fm-test-fm5-e16/scores.json` |
| reference `tf-s4000-T1.0-C100` | 0.2106 | 0.1857 | 0.1769 | `results/tf-s4000-T1.0-C100/scores.json` |
| its second training seed `tf-seed2-s4000-T1.0-C100` | 0.2343 | 0.2105 | 0.2353 | `results/tf-seed2-s4000-T1.0-C100/scores.json` |
| zero intelligence `zi` | 0.2956 | 0.2754 | 0.3877 | `results/zi/scores.json` |

The three lower rows are the stored scores of registered simulators, read and not changed; they are the files after the
`returns` repair of 2026-12-01 (the two transformer files were not altered by it; `zi` was, its registered mean L1 is 0.2830
in `results/zi/scores.before-returns-fix.json`). The "without the gap statistic" column is computed here from those files.
Of the 42 registered simulators with a LOB-Bench distance (`rulers/runs/points.csv`), 9 have a lower mean L1 than this run.

Reading it by the rule: this is one run of one training seed, and the two training seeds of the reference differ by 0.0237
at this step on this day (largest of the five registered pairs: 0.0367; `rulers/runs/summary.md`, "Seed noise"). The flow
model's 0.2206 lies between the reference's two seeds, so **no difference in mean L1 is called**. What can be said without
calling a winner: the advantage seen on the validation day did not carry over. The gap statistic is again far closer
(0.1748 against 0.7566), and the volume at the touch is far further from the real day than the reference's
(bid 0.3888 against 0.1773, ask 0.3963 against 0.1956), as are the order-flow-imbalance statistics (`ofi_down` 0.3106 against
0.1810). The test day is the busiest of the five (1.44 million tokenized rows against 0.64 to 0.82 million on the others,
`results/train/dataset/manifest.json`).

Counters of the test-day run (`results/fm-test-fm5-e16/failures.json`): 1.50 % of draws invalid (cancel at an empty level
0.94 %, crossing add 0.51 %, offset beyond K 0.05 %), 19 steps skipped, no short rollout, 52 values snapped (28 sizes below
1, 24 gaps above the largest train-day gap), drift 1.46 ticks after 400 messages (reference: 1.61,
`results/tf-s4000-T1.0-C100/failures.json`).

## Failure counters (validation day; each run's `failures.json`)

| run | invalid draws | cancel at an empty level | crossing add | offset beyond K | steps skipped | cancels clipped | values snapped |
|---|---|---|---|---|---|---|---|
| `fm0` seed 1 / 2 | 0.93 % / 0.90 % | 0.61 % / 0.59 % | 0.28 % / 0.25 % | 0.04 % / 0.06 % | 1 / 0 | 750 / 685 | 438 / 451 |
| `fm1` seed 1 / 2 | 1.48 % / 1.58 % | 0.89 % / 0.96 % | 0.56 % / 0.60 % | 0.03 % / 0.02 % | 14 / 17 | 585 / 574 | 27 / 27 |
| `fm4` seed 1 / 2 | 1.07 % / 1.13 % | 0.25 % / 0.26 % | 0.81 % / 0.85 % | 0.01 % / 0.01 % | 4 / 4 | 463 / 450 | 36 / 35 |
| reference seed 1 / 2 | 1.53 % / 1.53 % | 0.37 % / 0.47 % | 1.16 % / 1.05 % | 0 / 0 | 7 / 20 | 456 / 488 | n/a |
| control `refx` seed 1 / 2 | 1.50 % / 1.57 % | 0.37 % / 0.50 % | 1.13 % / 1.07 % | 0 / 0 | 8 / 21 | 540 / 563 | n/a |
| zero intelligence seed 1 / 2 | 1.92 % / 1.82 % | 1.92 % / 1.82 % | 0 / 0 | 0 / 0 | 1,562 / 1,486 | 764 / 748 | n/a |

Rates are per draw (about 81,000 draws for 80,000 written messages; zero intelligence does not resample, a refused event is a
skipped step). No rollout came out short, no market order exhausted a book and no side of a book was ever empty, in any run.
With offsets from a 256-wide flow head (`fm1`) a cancel lands on an empty level about twice as often as with the reference's
categorical offset; with offsets as classes (`fm4`) less often than the reference. The `fm5` counters are in
`results/fm-val-fm5-e16-seed{1,2}/failures.json` (invalid draws 1.46 % and 1.38 %).

**Drift** (mean absolute distance of the generated mid from the real mid after 400 messages, in ticks): 1.20 and 1.22 for
`fm4`, 1.19 and 1.17 for the reference, 0.93 and 1.00 for zero intelligence. All learned simulators lose the one-tick spread:
the spread is one tick in 94.9 % of real rows, 61.1 % for the reference, 65.4 % for `fm4`, 43.4 % for zero intelligence (seed 1
of each; `results/fm-classifier/2019-12-30.json`, `feature_means.share_spread_one_tick`).

## Sampling cost

Network calls per written message (each run's `failures.json`, `network_calls_per_message`): the flow model makes 1.00
backbone pass (window x 535 tokens) and 16.1 flow-head evaluations (16 Euler steps; resamples reuse the backbone state); the
reference makes 5.07 backbone passes (five tokens, and again for each resample).

Wall time per written message, all 200 windows advanced together on the shared laptop GPU (`latency.ms_per_message`): 0.44 to
0.53 ms for the 256-wide flow models, 0.62 and 0.63 ms for `fm5` (512-wide head), 1.80 to 1.96 ms for the reference. These
are from different moments on a GPU and CPU that other jobs were using: the control `refx`, which makes the same network
calls as the reference, took 3.6 and 4.0 ms while the machine was busier, and the test-day run of `fm5` 2.9 ms.

The like-for-like figure is a back-to-back pair under one hold of the GPU lock at 09:04 (validation day, 200 windows, 100
messages each, not scored): **1.97 ms per message for the reference, 0.57 ms for `fm5`**, a ratio of 3.4
(`results/fm-timing-ref/failures.json`, `results/fm-timing-fm5-e16/failures.json`, `latency`; 39.36 s and 11.49 s for
20,000 messages). One pair, on a machine that other jobs were using.

## One-step check (a tuning aid, validation day only)

`results/fm-summary/onestep-2019-12-30.json` (`lobfid/fm_onestep.py`): one sampled next message per real context, 40,000
contexts, compared with the real next messages as marginal histograms (total variation; 0 = the same).

| model | type x side | tick offset | size (16 bins) | gap (16 bins) |
|---|---|---|---|---|
| reference (each field given the real earlier fields) | 0.033 | 0.038 | 0.037 | 0.039 |
| `fm0`, 16 Euler steps | 0.026 | 0.083 | 0.176 | 0.088 |
| `fm1` | 0.018 | 0.063 | 0.043 | 0.077 |
| `fm4` | 0.018 | 0.053 | 0.049 | 0.060 |
| `fm5` | 0.028 | 0.052 | 0.045 | 0.058 |
| `fm5b` | 0.017 | 0.049 | 0.046 | 0.057 |

The check moves by about 0.01 between noise draws: the same check for `fm5` at the end of training (on the GPU, other draws;
`results/train/fm5/manifest.json`, `one_step.16`) gave offset 0.055, size 0.040, gap 0.049. The 256-wide flow head
smooths the offset histogram: real adds sit at 5 ticks from the touch 6.4 % of the time, `fm1` samples 3.5 %, the reference
5.1 % (`offset_by_type.add.share_by_offset`). Even where the flow model's rollouts score as well as the reference's, its
one-step marginals of offset and gap are further from the real ones than the categorical heads' after the same 4,000 steps.

## Real-versus-generated classifier on window statistics

`results/fm-classifier/2019-12-30.json` (`lobfid/fm_classifier.py`): 26 plain statistics per 400-message window, ridge logistic
regression, folds by window id. Held-out accuracy is 0.995 to 1.00 and the area under the curve 1.00 for every simulator:
the reference, the control, `fm1`, `fm4`, `fm5` and zero intelligence. It is at its ceiling and does not rank them. The
statistics that give the windows away differ: the number of distinct gaps for the reference (16 medians), the number of
distinct sizes and the depth of adds for the flow model, the share of one-tick spreads for all of them.

## What did not work, and what was not done

- The plain version (`fm0`): round lots smeared, mean L1 above the reference.
- A narrower dequantization of the offset (`fm2`) and offset 0 alone as a class (`fm3`): no change outside the seed gap
  against `fm1` (0.2022 and 0.2028 against 0.1945, seed gaps 0.006 to 0.009).
- Not done: "atom smoothing" as the post describes it; a DDPM head; a factorised class head (the joint softmax of `fm4` has
  2,288 classes); the snap policy for cancels (implemented, not measured); Euler 8 and 32 on rollouts (not run; the one-step check in `results/train/fm5/manifest.json` has gap distances 0.058 / 0.049 /
  0.048 for 8 / 16 / 32 steps);
  `fm4` with the sharper head; a second training seed on the TEST day (the test day has one run of one training seed, and
  the registered seed noise of the mean L1 between two training runs of the reference is up to 0.0367 there,
  `rulers/runs/summary.md`, "Seed noise"); the control `refx` for the reference's second training seed; the cost ruler; any
  other stock.
- The model initialisation of `fm0` to `fm3` was not seeded (their manifests lack `torch_init_seeded`); `fm4` and `fm5` are.

## Scaling beyond one stock: what this test says

A judgment from the measurements above and nothing else:

- **Not as a better simulator of this stock.** On INTC, with exact values on both sides, flow matching and autoregressive
  tokens are not distinguishable on LOB-Bench on the validation day, the plain flow version is worse, and on the test day the
  one flow run is no closer than the reference and further on 17 of the 23 statistics. INTC is a one-tick-spread stock where
  price offsets, round lots and zero gaps are point masses; the flow head had to be given classes for two of the three and a
  four-times larger head for the third before it matched.
- **Its measured advantages are speed and exact gaps.** One backbone pass per message instead of five (0.57 against 1.97 ms
  per message in the back-to-back pair), and time gaps that are not 16 medians. The second can be had for free in the token model (the
  control), the first cannot.
- **What the basket would test that this did not**: stocks whose spread is many ticks wide, where a price offset is not a
  point mass and a +-15-tick vocabulary may not cover the flow of orders. That is the case a continuous price head is for.
  Nothing here measures it.
- **What it would need**: (1) inputs per stock (tick size relative to price, a size scale) and a per-stock choice of atoms;
  (2) the current book as an input at every step rather than the book of 99 messages ago, for both model families (the
  spread drift above is shared by them); (3) more training than 4,000 steps or a larger head, since the flow head's one-step
  marginals are still behind the categorical heads'; (4) several training seeds, since the reference's two training seeds
  differ by more than most differences in the table; (5) scoring time: one LOB-Bench score of 200 windows took 3 to 8
  minutes of CPU here, per simulator, seed and stock.
- A cheaper next step than the basket: two stocks, one with a one-tick spread and one with a wide spread, same protocol,
  two training seeds each.

## How to reproduce

Run from `first_version/` with the `lobfid` environment (`env/README.md`). Training and rollouts need the parsed days under
`data/`, the tokenized dataset, the checkpoints of `run1` and a GPU; scoring needs the LOB-Bench clone and its environment.

    python -m lobfid.fm_train --build-only      # the exact sizes and gaps, row-aligned with the token arrays
    python -m lobfid.fm_train --run fm5 --dt-atoms 0 --size-atoms 100,200,300,400,500,600,700,800,900,1000 --fourier 4 --head-width 512 --repeats 8
    python -m lobfid.fm_rollout --sim fm --run fm5 --date 2019-12-30 --seed 20261106 --euler-steps 16 --name fm-val-fm5-e16-seed1 --stage rollout
    python -m lobfid.fm_rollout --name fm-val-fm5-e16-seed1 --stage score
    python -m lobfid.fm_rollout --sim ref --run run1 --step 4000 --date 2019-12-30 --seed 20261106 --name fm-val-ref-seed1 --stage rollout
    python -m lobfid.fm_rollout --sim refx --run run1 --step 4000 --date 2019-12-30 --seed 20261106 --name fm-val-refx-seed1 --stage rollout
    python -m lobfid.fm_onestep --fm-runs fm0 fm1 fm2 fm3 fm4 fm5 fm5b --euler 16

The second sampler seed is 20261107. The tables are rebuilt from the stored score files, with no data and no GPU:

    python -m lobfid.fm_report --date 2019-12-30 --pool fm-val-ref-pooled=fm-val-ref,fm-val-ref-tseed2 fm-val-fm5-pooled=fm-val-fm5-e16,fm-val-fm5b-e16
    python -m lobfid.fm_report --test-run fm-test-fm5-e16      # reads the one test-day run; never start that run again
