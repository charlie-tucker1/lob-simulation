# Experiment 10: three rulers for one order-flow model. Rules fixed before the scores are read

> Moved here on 2026-11-30, text unchanged. This file was first committed on 2026-11-21 at 23:35 (commit `707a9b2`, amended
> at 23:36 in `9f71caa`) in the repository of the compression study, where it lived as `experiments/10_three_rulers/PREREG.md`;
> its addendum was committed on 2026-11-24 at 12:35 (`75dbe56`), after the scores had been read. Where the text says "the course
> repo" it means this repository, and "here, `experiments/10_three_rulers/`" is now this folder, `rulers/`.
>
> In the hand-in repository (2026-12-03) the text is again unchanged. "This repository" is the folder `first_version/`, and
> `~/projects/lob-fidelity` in the text is that folder on the author's machine. The commits named here are in the working
> repositories, which are not part of the hand-in.

Written 2026-11-21, late evening, and committed before any LOB-Bench score or cost figure of a
transformer variant was opened. At the time of writing, one training run of the course project
exists (`~/projects/lob-fidelity/results/train/run1`, finished minutes ago) and its validation
perplexity per checkpoint has been read (8.43, 7.73, 7.35, 7.17 bits per message at steps 800 to
3,200). No rollout of a trained transformer has been scored. The zero-intelligence and bracket
baselines were scored on 2026-11-09 and those numbers are known.

## Why this experiment exists

Charlie's course project (ECE 649, repo `~/projects/lob-fidelity`) asks whether the statistical
fidelity of an order-book simulator, as LOB-Bench measures it, predicts how wrongly the simulator
prices a trade. This project measures order-flow models in bits per message. Both are run on the
same five Nasdaq days with the same three-one-one split, and the course project's design already
records a validation perplexity for every transformer variant, which is bits per message in
another unit. So the same population of simulators can be measured with three rulers:

1. **Bits per message**: how well the model predicts the next message. Cheap, exact, and the
   quantity training minimises.
2. **LOB-Bench distance**: how far the model's generated order flow is from real flow, over 23
   statistics.
3. **Execution-cost error**: how wrongly a small trade is priced inside the simulator, in basis
   points.

The course project's question is whether ruler 2 predicts ruler 3. This experiment adds: does
ruler 1 predict rulers 2 and 3?

Bits here are bits under the course project's own tokens (five tokens per message, sizes and
times in bins, cancels addressed by price level). They are comparable among the course project's
variants. They are NOT comparable with the 26 to 28 bits per message of this project's lossless
tokens, and no table may put the two side by side as if they were.

## The population

All training and scoring code is the course repo's. Training days 2019-07-30, 2019-08-30,
2019-10-30; validation day 2019-12-30; test day 2020-01-30. Rollouts and LOB-Bench scores are on
the test day, as the course spec fixes (200 windows, 100 real messages of context, 400 generated).

**The course spec's grid, unchanged (20 variants).** Run `run1` (6 layers, 256 wide, seed
20261030, 4,000 steps, checkpoints at 800, 1,600, 2,400, 3,200, 4,000) × sampling temperature
{0.8, 1.0} × context length {50, 100} messages.

**Added here, before any score was read (20 variants).** Four more training runs, each scored at
temperature 1.0 and context 100 only, at its five checkpoints:

| Run | Differs from `run1` in | Why it is in the population |
|---|---|---|
| `noprefix` | the 40 book-snapshot tokens are zeroed | the ablation the course proposal committed to |
| `seed2` | seed 20261031 | gives the run-to-run noise of all three rulers |
| `long` | 16,000 steps, checkpoints every 3,200 | extends the population toward better models |
| `small` | 2 layers, 128 wide, 4 heads, feed-forward 512 | extends it toward worse models |

The baselines (`zi`, `zi-opp`, `never-refills`, `fully-refills`) have no ruler 1 and enter only
the ruler 2 against ruler 3 comparison, which is the course project's own.

If a run fails and cannot be repaired without changing its definition, it is reported as failed
and the population is smaller. Nothing is added to the population after scores are read without
being labelled "added after the scores were seen".

## The rulers, exactly

**Ruler 1.** On the validation day, on the same 400 evenly spaced windows that
`lobfid.train.evaluate` uses.

- *1a, the checkpoint's perplexity as training wrote it:* bits per message = log2 of the
  `per_message` perplexity in `results/train/<run>/perplexity.json`. Temperature 1, no restriction
  of a token to its field, context up to the trained 100 messages. One value per checkpoint.
- *1b, the code the variant actually samples from:* at each of the five positions of a message the
  logits are restricted to that field's tokens and divided by the variant's temperature, exactly
  as `lobfid.sample.ModelBatchSampler` does, and the windows are as long as the variant's context
  (50 or 100 messages). Bits per message = five times the mean of -log2 p(true token). One value
  per variant.

**Amendment to ruler 1b, 2026-11-21, about fifteen minutes after the first commit of this file and
still before any transformer score was opened.** Reading the rollout loop
(`lobfid/rollouts.py`) showed what a variant with context C really conditions on: the book
snapshot before the oldest context message plus the C - 1 messages before the one being drawn. So
the code the variant samples from is the code of the LAST message of a C-message window, not the
average over all positions of the window (which mixes contexts of 0 to C - 1 messages). Ruler 1b
is therefore: over 20,000 evenly spaced windows of C messages on the day (windows may overlap),
the bits of each window's last message under the field-restricted, temperature-divided
distribution; bits per message is the mean over windows. Four hundred windows, as first written,
would have given 400 scored messages per variant, too few to separate variants. The first
definition (all positions of 400 windows) is still computed, because with no field restriction,
temperature 1 and context 100 it must reproduce ruler 1a to rounding, which checks the new code
against the training code.

Ruler 1b is primary, because it differs between variants that share a checkpoint. Ruler 1a is
reported beside it. Ruler 1b is also computed on the test day and reported as a secondary figure;
no choice is made with it.

**Ruler 2.** `aggregate.l1_mean` of the variant's `scores.json` (mean L1 over the 23 LOB-Bench
statistics), as the course repo computes it. Secondary: the same in floor units, the median, the
interquartile mean, and the Wasserstein mean.

**Ruler 3.** Mean absolute cost error in basis points, as the course spec defines it. It needs
`lobfid/cost.py`, which is Charlie's to write, so it is added when that file exists. Everything
about ruler 3 is the course spec's; nothing is decided here.

## Statistics

Spearman rank correlation with a 95 % percentile bootstrap interval over variants (1,000
resamples), the course spec's own statistic, computed three ways: all transformer variants; the
course grid's 20 alone; and with whole checkpoints (run and step together) resampled as clusters,
because variants that share a checkpoint are not independent. The clustered interval is the one a
claim must rest on.

Reported pairs: ruler 1b against ruler 2; ruler 1b against ruler 3; ruler 2 against ruler 3 (the
course project's own, repeated on this population).

## What will be called a finding, and what will not

- "Bits per message predicts LOB-Bench distance on this population" only if the clustered 95 %
  interval of the correlation between ruler 1b and ruler 2 over all transformer variants excludes
  zero. The same wording rule holds for ruler 3.
- An interval that includes zero is reported as "no relation shown with this many variants",
  with the interval. It is not reported as "no relation".
- **Temperature.** In `run1` there are ten pairs of variants that differ only in temperature (0.8
  against 1.0). For each pair, record the sign of the change in ruler 1b and in ruler 2. Reported
  as a count out of ten of pairs where the two rulers move in the same direction. No direction
  is predicted here.
- **Seed noise.** `seed2` and `run1` at the same step, temperature 1.0, context 100, give five
  pairs. The largest absolute difference within these pairs is the noise figure of each ruler. A
  difference between two configurations smaller than twice that figure is not called a difference.
- Every training configuration except the seed pair is one run. Sentences about "small" or "long"
  models describe one run each and must say so.
- Anything looked at beyond this list is labelled exploratory.

## Where things live

- Training, rollouts, scores: the course repo, `results/train/<run>/`, `results/<variant>/`.
- Ruler 1b: computed by a module in the course repo and written next to the variant's scores.
- This file and the analysis that joins the three rulers: here, `experiments/10_three_rulers/`.
  The analysis reads the course repo and writes nothing there.

## Addendum, 2026-11-24, written AFTER scores were read

**What had been seen when this was written.** The LOB-Bench scores of the 20 variants of the course
grid (complete at 12:28 EST), ruler 1a for them, ruler 1b for one of them, and one partial run of
`analyze.py` on those 20, which printed ruler 1a against ruler 2: rho +0.39, interval with whole
checkpoints resampled -0.01 to +0.70. The four added training runs had started; none of their
variants had been scored. No cost figure exists.

**What was found.** In that partial table the secondary figure "in floor units" was 2.35 to 2.79
for three variants and 241 to 292 for the other seventeen. The cause is one of the 23 statistics, the
project's own `returns` (mid-price change in ticks over 100 messages;
`lobbench_runner/custom_scores.py` in the course repo), and it is a defect of the measurement:

- LOB-Bench bins a continuous statistic with numpy's Freedman-Diaconis rule on the pooled real and
  generated values (`scoring.get_kwargs`, `partitioning.group_by_score` in the clone). The bin width
  of that rule is proportional to the interquartile range; when the interquartile range is zero,
  numpy uses a single bin.
- `returns` is exactly zero for 46 % of the test day's values. Whenever the lower and the upper
  quartile of the pooled sample are both zero (zeros fill its middle half), there is one bin, both
  samples fall in one group, and the stored L1 is about zero (0.00002 to 0.0003 observed) whatever
  the two samples look like.
- That is the case for 3 of the 20 scored transformer variants (`tf-s800-T0.8-C50`,
  `tf-s800-T1.0-C50`, `tf-s800-T1.0-C100`), for both zero-intelligence baselines, and for 9 of the 10
  real-against-real day pairs that define the statistic's noise floor (stored floor median
  0.00005).
- Checked from the exported order books, not from the score files: with every value that occurs as
  its own group, the distance of those five simulators is 0.22 to 0.34, not zero, and the
  real-against-real distance has median 0.138 (0.032 to 0.208). For the seventeen variants where the
  rule did give bins (148 to 370 of them), this exact distance equals the stored one to the last
  digit, so it is the same statistic with the collapse removed and nothing else changed.

So three of the four variants of the earliest checkpoint (the worst bits per message by ruler 1a)
carry a `returns` distance of zero that they did not earn, which lowers their ruler 2 by 0.013 to 0.015 (the population spans 0.21 to
0.31). The floor-unit mean is dominated by the same statistic (about 6,000 floor units from
`returns` alone wherever it did not collapse) and says nothing as stored.

**What does not change.** Ruler 2 of the registered analysis stays `aggregate.l1_mean` exactly as
the course repo stored it, defect included, and every wording rule above applies to that figure.
No score file in the course repo is changed by this experiment.

**What is added, labelled "added after the scores were seen".** Two more columns for ruler 2,
computed by `analyze.py` from the exported order books: the mean L1 with the `returns` statistic
replaced by its exact distance ("repaired"), and the mean L1 over the other 22 statistics ("left
out"); and the floor-unit mean with the exact real-against-real median as the floor of `returns`.
The same correlations, temperature count and seed noise are computed on the repaired column and
reported next to the registered ones.

**How the two are worded.** When this addendum was written it was already visible that the repair
moves the partial ruler 1a correlation from an interval that includes zero to one that does not
(+0.56, +0.03 to +0.79, same 20 variants). The repaired figures therefore cannot be presented as
if they had been registered. Every sentence about ruler 1 against ruler 2 must say which score it
rests on. If the registered and the repaired interval disagree about excluding zero, the result is
reported as exactly that: "depends on a scoring defect found after the scores were read", with
both intervals. Whether the course repo's `returns` score is changed and everything re-scored is
Charlie's decision and is recorded in the course repo, not here.
