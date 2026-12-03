# first_version: one stock, five coarse tokens, three ways to measure a simulator

This folder is the first version of the project (package `lobfid`, October to 1 December 2026). It simulates one stock,
Intel (INTC), with a small transformer that writes each order-book message as five tokens and sends it through a
matching engine. It measures 44 simulators in three ways, and it holds the flow-matching test of slide 14 of the talk.
The second version, at the repository root, came out of it.

## Question

The proposal's question: "Do generative limit-order-book simulators that reproduce market statistics also estimate
execution cost correctly?" In November a second question was added and registered before the scores were read
(`rulers/PREREG.md`): does the training loss, in bits per message, predict the other two measures?

## Data

One stock, five public Nasdaq TotalView-ITCH days, split by day: train 2019-07-30, 2019-08-30 and 2019-10-30,
validation 2019-12-30, test 2020-01-30. Regular hours without the first and last 15 minutes, event types 1 to 4.
Each day gives 200 windows of 500 messages: 100 real messages of context, then 400 scored. The table of days is in
`data/README.md`; the raw files and parsed days are not in the repository (`data/manifests/` has their hashes).
The checks of each parsed day are in `reports/validate-<day>.md`.

## The simulators

- **Tokens.** A message is five tokens: type, side, price offset in ticks from the best quote (clipped to 15 ticks
  either way), a size bin and a time-gap bin (16 bins each). The vocabulary has 69 tokens (`docs/SPEC.md`, S-1).
  Sizes and time gaps are therefore not exact. The idea is a simplification of Nagy et al., 2023.
- **Model.** A decoder-only transformer, 6 layers, width 256: 4,739,072 parameters without embeddings
  (`results/train/run1/manifest.json`, key `n_params_non_embedding`). Its context is 40 tokens of the order book and
  the last 100 messages.
- **Matching engine.** `lobfid/book.py` keeps price levels, not single orders. Replaying the real messages of the five
  days through it reproduces 99.69 % to 99.87 % of the real book rows (`reports/replay-full-<day>.md`).
- **Rollout.** A rollout is one generated continuation: the model draws a message, the engine applies it, and the
  new book is part of the next input. A draw the engine refuses is drawn again, up to three times.

The population has 44 simulators (`rulers/runs/summary.md`):

| Group | Count | What they are |
|---|---:|---|
| the course grid | 20 | training run `run1`, 5 checkpoints, sampling temperature 0.8 or 1.0, context 50 or 100 messages |
| four more training runs | 20 | `seed2` (another seed), `long` (four times the steps), `small` (2 layers, width 128), `noprefix` (no book tokens), 5 checkpoints each |
| zero intelligence | 2 | `zi` and `zi-opp`: Poisson order flow with rates counted on the training days, no model |
| brackets | 2 | `never-refills` and `fully-refills`: two reference books that generate no messages |

The four extra runs were added before any transformer score was read. `zi-opp` was designed after the test-day spread
of `zi` had been seen (`docs/SPEC.md`, S-10, entry of 2026-11-09).

## The three rulers

| Ruler | What it measures | Stored in |
|---|---|---|
| 1. Bits per message | minus log2 of the probability the model gives the real next message on the validation day; it is the training loss in bits | `results/<variant>/codelength.json` |
| 2. LOB-Bench distance | mean L1 distance over 23 statistics (the 21 of LOB-Bench and two added here) between generated and real windows of the test day; 0 is identical | `results/<variant>/scores.json`, key `aggregate.l1_mean` |
| 3. Execution-cost error | at 72 moments of the test day where a real market order hit the book, a second order of the same size is priced 1, 10 and 60 seconds later on the simulated book and on the real book; the error is the mean absolute difference in basis points | `results/cost/<variant>.json` |

Bits here are bits under this version's five coarse tokens, 6.86 to 9.62 over the 40 variants. They are not
comparable with the bits per message of the second version, whose tokens are exact.

## Results

Every number in this section is in `rulers/runs/summary.md`, unless another file is named. `rulers/analyze.py` writes
that file from the files under `results/`. The intervals are 95 % bootstrap intervals that resample the 25 checkpoints
whole, as registered.

![Bits per message against LOB-Bench distance](rulers/runs/fig_bits_1b_val_vs_l1_mean_light.png)

**The registered test (ruler 1 against ruler 2).** The registration says: "'Bits per message predicts LOB-Bench
distance on this population' only if the clustered 95 % interval of the correlation between ruler 1b and ruler 2 over
all transformer variants excludes zero." Registered result: Spearman rank correlation +0.66, interval +0.41 to +0.83,
40 variants (`rulers/runs/before-returns-fix/summary.md`). After the returns repair: +0.72, interval +0.48 to +0.87.
Both intervals exclude zero. This is a statement about one stock, one test day and one population in which every
configuration except one seed pair is a single training run.

**The returns repair.** One of the two added statistics, `returns`, was scored with a binning rule that gave a single
bin, and so a distance of about zero, for 7 simulators and for 9 of the 10 pairs of real days. The defect was found on
2026-11-24, after scores had been read (`rulers/PREREG.md`, addendum). On 2026-12-01 the statistic was scored again as
a discrete one (`rulers/returns_fix/`). The decision was made after the scores were seen, so the result on the files as
they stood at registration is quoted as "registered" and the other as "after the returns repair". Each changed score
file keeps its original next to it as `scores.before-returns-fix.json`.

**Seed noise.** The same configuration trained with a second seed differs by up to 0.188 bits, up to 0.0367 in mean
L1 (0.0499 as registered) and up to 2.43 basis points in cost error. By the registered rule a difference smaller than
twice that figure is not called a difference.

**Baselines (after the repair).** Mean L1 of the 40 transformer variants: 0.1790 to 0.3144. `zi`: 0.2956, and 38
variants are closer to the real day than it. `zi-opp`: 0.1846, and 2 variants are closer than it. Two real days
against each other: median 0.1696, from 0.1178 to 0.2380 over 10 pairs (the pairs are in `results/floor/pairs/`).

**The cost test (ruler 3), the proposal's question.** All 44 simulators have a cost file in `results/cost/` (test day,
72 moments, 2 rollouts per moment). LOB-Bench distance against cost error over the 40 transformer variants: Spearman
+0.00, interval -0.32 to +0.46. With the two zero-intelligence baselines, 42 points: +0.03, -0.25 to +0.32 (not
clustered). The interval includes zero, so in the registration's words this is "no relation shown with this many
variants"; it is not shown that there is none. Bits per message against cost error: -0.27, interval -0.54 to +0.17.

![LOB-Bench distance against execution-cost error](rulers/runs/fig_l1_mean_vs_mean_abs_cost_bps_light.png)

- Mean absolute cost error: 2.92 to 6.43 basis points for the transformer variants, 3.52 for `zi`, 3.40 for `zi-opp`,
  2.47 for `never-refills` and 2.82 for `fully-refills`. The two brackets, which generate nothing, have a lower error
  than every simulator that generates messages.
- The span of the transformer variants (3.51 basis points) is smaller than twice the seed noise (4.86), so by the
  registered rule no two variants differ in cost error.
- Five simulators are not comparable as filed: in 297 rollouts the generated clock did not reach 60 seconds within the
  step limit (`tf-s800-T0.8-C100` 144, `tf-s4000-T0.8-C50` 81, `tf-s3200-T0.8-C100` 51, `tf-s4000-T0.8-C100` 18,
  `tf-s3200-T0.8-C50` 3). Their figures hold fewer 60-second draws, and every correlation above includes them.
- The largest size bucket (an order larger than the queue it hit) has no moment: 25, 47 and 0 moments per bucket.
  The table by bucket and horizon is `rulers/runs/cost_by_bucket_tau.csv`.
- State of this result: it is stored and it reproduces from the stored files. A check on 2026-12-01 found the five
  simulators above. No report under `reports/` covers the cost test, so it has not been independently checked as a
  whole. `results/scatter/` holds the same comparison as the course specification asked for it (`lobfid/analysis.py`,
  another bootstrap seed) and the correlation of each single statistic with cost error (`ranking.csv`).

## The flow-matching test (slide 14)

An exploratory test of 1 December 2026, after the registered analysis; the full write-up is `results/fm-README.md`.
Flow matching draws the next message by denoising: type and side still come from a class head, and price offset, size
and time gap start as noise and are moved to a value in 16 steps by a second head. Backbone, inputs, training days,
steps and windows are those of the token model. The flow model needs one pass of the backbone per message; the token
model needs five. Scores are on the validation day 2019-12-30: 200 windows, 400 generated messages, two sampler seeds,
mean L1 over the 23 statistics (`results/fm-summary/2019-12-30.json`, key `groups.<name>.aggregate.l1_mean.mean`).

| Name | What it is | Mean L1 | Floors | Score files under `results/` |
|---|---|---:|---:|---|
| `zi` | zero intelligence, no model | 0.2636 | 4.75 | `fm-val-zi-seed{1,2}` |
| `ref` | the token model `tf-s4000-T1.0-C100` | 0.2064 | 3.72 | `fm-val-ref-seed{1,2}` |
| `refx` | the same tokens, with the exact size and gap drawn inside the sampled bins | 0.1788 | 3.22 | `fm-val-refx-seed{1,2}` |
| `fm0` | flow matching, plain | 0.2351 | 4.24 | `fm-val-fm0-e16-seed{1,2}` |
| `fm1` | zero gap and round lots (100 to 1,000 shares) become classes | 0.1945 | | `fm-val-fm1-e16-seed{1,2}` |
| `fm2` | `fm1` with half a tick of noise on the offset | 0.2022 | | `fm-val-fm2-e16-seed{1,2}` |
| `fm3` | `fm1` with offset 0 as a class | 0.2028 | | `fm-val-fm3-e16-seed{1,2}` |
| `fm4` | `fm1` with offsets -1 to 10 as classes | 0.1751 | | `fm-val-fm4-e16-seed{1,2}` |
| `fm5` | `fm1` with a wider flow head; the design that was frozen | 0.1743 | 3.14 | `fm-val-fm5-e16-seed{1,2}` |
| `fm5b` | `fm5` with a second training seed, added after the test-day run | 0.1716 | | `fm-val-fm5b-e16-seed{1,2}` |

**How the slide's numbers follow.** On the slide one floor is the distance of a second real sample of Intel from the
real data on the same 200 windows: 0.055488 (`../experiments/12_sim_scorecard/results.json`, key
`scores.real_next400.l1_mean`). The slide divides by it: 0.2636 / 0.055488 = 4.75, 0.2064 / 0.055488 = 3.72,
0.1788 / 0.055488 = 3.22, 0.1743 / 0.055488 = 3.14. The slide's two lower bars are models of the second version and
are in that folder. This floor is not the "floor units" of `rulers/runs/summary.md`, which divide each statistic by
the median distance between two real days.

- The plain version is further from the real day than the token model (0.2351 against 0.2064).
- `fm5` is closer than the token model (0.1743 against 0.2064). It is the best of six flow configurations scored on
  that day, so the margin is a selected one.
- The margin is one statistic, the time between messages: 0.7473 for the token model, which can only write 16 gap
  values, and 0.1757 for `fm5`. The control `refx` scores 0.1788 against 0.1743 for `fm5`. The difference of 0.0045 is
  inside twice the seed gap (0.0031), so the two are level. `refx` was added after the first scores were seen.
- Test day, one run of `fm5`: 0.2206, between the two training seeds of the token model (0.2106 and 0.2343,
  `results/fm-summary/test-2020-01-30.md`). No difference is called.
- Timing, one back-to-back pair: 1.97 ms per message for the token model and 0.57 ms for `fm5`, with 5.08 and 1.00
  backbone passes per message (`results/fm-timing-ref/failures.json`, `results/fm-timing-fm5-e16/failures.json`,
  keys `latency.ms_per_message` and `network_calls_per_message.backbone_window_passes`).
- Real against generated classifier (`results/fm-classifier/2019-12-30.json`): held-out accuracy 0.995 to 1.00 for
  every simulator. It is at its ceiling and does not rank them.
- Flow matching gives no exact likelihood, so ruler 1 does not apply to it. One stock, one training run per
  configuration except `fm5`.

## What changed in the second version

The second version replaces the five coarse tokens by exact tokens, so that a message decodes back unchanged. It
trains on every symbol of the feed, not on one stock, and uses larger models. Its scorecard scores Intel on this
folder's 200 validation-day windows through this folder's LOB-Bench wrapper.

## State of the proposal's items

| Item | State | Evidence |
|---|---|---|
| ITCH pipeline, noise floor, baselines, tokenizer and model, simulator loop, ablation without the book prefix | done | `reports/`, `results/floor/`, `results/zi*/`, `results/train/`, `results/noprefix-*/` |
| LOB-Bench scores | stored for the 42 simulators that generate messages; `returns` repaired after the scores were seen | `results/<variant>/scores.json` |
| Execution-cost test and the fidelity-against-cost plot | stored for 44 simulators; not independently checked as a whole | `results/cost/`, `rulers/runs/` |
| Live demo | not done; `lobfid/demo.py` exists and no output was made | |
| Impact response per variant | not done; `impact` is null in every score file | |
| Failure counters | not done as specified: drift is stored at message horizons, not at 1, 10 and 60 seconds, and `exhausted_book` is the engine's count, not the cost test's | `results/<variant>/failures.json` |
| Stretch arm | flow matching was tried as the exploratory test above; a second symbol was not tried in this version | `results/fm-README.md` |

## Files

| Path | What it is |
|---|---|
| `lobfid/` | the code: pipeline around itch-book, validation, tokenizer, matching engine, model, training, rollouts, baselines, bits per message (`codelength.py`), cost test (`cost.py`, `costtest.py`), flow matching (`fm*.py`) |
| `lobbench_runner/` | the wrapper around LOB-Bench (`run_scores.py`) and the two added statistics (`custom_scores.py`). Both are byte-identical to the files whose sha256 the second version's score files record |
| `rulers/` | `PREREG.md` (the rules, with a dated addendum), `analyze.py`, `figure.py`, their outputs in `runs/`, the registered analysis in `runs/before-returns-fix/`, the repair in `returns_fix/` and its dry run in `returns_dryrun/` |
| `results/` | one folder per simulator and per job: `manifest.json`, `scores.json`, `codelength.json`, `failures.json`; `cost/`, `floor/`, `train/`, `fm-*/`, `fm-README.md` |
| `data/` | manifests only (`data/README.md`) |
| `tests/` | property tests of the code and a 600-row fixture |
| `reports/` | validation of each day, the engine replay of each day, and two reports on how the tokenizer and engine tests were hardened |
| `docs/SPEC.md` | every default and convention; code comments cite it as S-1, S-2 and as "directive §n" |
| `env/` | requirements and lock files of the two environments |
| `ATTRIBUTION.md` | who wrote each file, and the inherited components |
| `reproduce.sh` | checks the LOB-Bench commit and the hashes; with `--day` it fetches and parses one day |

## Run

From `first_version/`. The environments are described in `env/README.md`.

No data and no GPU, from the stored files (run on 2026-12-03):

```
~/venvs/lobfid/bin/python -m pytest -q                     # 130 passed, 4 skipped (the 4 need the parsed days, one also a GPU)
~/venvs/lobfid/bin/python rulers/analyze.py                # rewrites rulers/runs/: identical to the stored files
~/venvs/lobfid/bin/python rulers/figure.py                 # the first figure above; --x l1_mean --y mean_abs_cost_bps gives the second
~/venvs/lobfid/bin/python -m lobfid.fm_report --date 2019-12-30 --pool fm-val-ref-pooled=fm-val-ref,fm-val-ref-tseed2 fm-val-fm5-pooled=fm-val-fm5-e16,fm-val-fm5b-e16
~/venvs/lobfid/bin/python -m lobfid.fm_report --test-run fm-test-fm5-e16
```

`figure.py` also writes a dark copy of each figure. `fm_report` rewrites the tables in `results/fm-summary/`; they
come out identical.

With the raw days (about 21 GB of downloads), the LOB-Bench clone and a GPU. Not run for the hand-in:

```
./reproduce.sh --day 12302019                              # fetch, parse, validate and cut one day; once per day
python -m lobfid.floor between-day --dates 2019-07-30 2019-08-30 2019-10-30 2019-12-30 2020-01-30
python -m lobfid.zi_sim ; python -m lobfid.zi_sim --add-reference opposite ; python -m lobfid.brackets
python -m lobfid.train --run run1                          # then: --run seed2 --seed 20261031 | --run long --steps 16000 --ckpt-every 3200
                                                           #       --run small --layers 2 --d-model 128 --heads 4 --ffn 512 | --run noprefix --no-prefix
python -m lobfid.rollouts --run run1 --step 4000 --temperature 1.0 --context 100     # one variant: rollouts and LOB-Bench scores
python -m lobfid.codelength --all                          # bits per message of every variant
python -m lobfid.costtest --variant <names> --max-moments 72 --R 2
python -m lobfid.analysis                                  # results/scatter/
```

The flow-matching commands are at the end of `results/fm-README.md`.

## Limits and clarifications

- One stock and one test day. Rollouts of 400 messages. Sizes and time gaps are one of 16 bins each. A simulator is
  started from a 10-level book, so depth beyond the tenth level is unknown to it.
- Almost all of the code was written with Claude Code in sessions Charlie directed (`ATTRIBUTION.md`).
- In the stored JSON files the absolute paths of the working machine were replaced by paths relative to this folder,
  and the sha256 values that manifests and `rulers/runs/returns_exact.json` record for those files were computed
  again. No number was changed.
- The working job log (`docs/STATUS.md`), the job-queue scripts and the notebook of the first data look are not part
  of the hand-in. Code comments that cite them refer to the working repository; "open decision n" in a comment or
  a stored note is a numbered item of that job log.
- The figures under `rulers/runs/` were drawn again on 2026-12-03 from the stored results, so they show the numbers
  after the returns repair. The registered figure is in `rulers/runs/before-returns-fix/`.
