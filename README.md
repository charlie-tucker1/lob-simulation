# Limit order book simulation with generative AI

ECE 649 project, Charlie Tucker. Presented on 2 December 2026.

An order book is the exchange's list of resting buy and sell orders. It changes one message at a time: an
order is added, cancelled, replaced or executed. This project trains a transformer to write that stream of
messages one at a time and uses it as a simulator. Every generated message goes through a matching engine,
and the next message is drawn from the book that results.

There are two versions. The first is a small model for one stock (Intel) with five coarse tokens per
message. It is in `first_version/`. The second is what the talk was about: the same kind of model with an
exact tokenizer, trained on every Nasdaq symbol at five sizes from 7.6 to 413 million parameters. It is the
rest of this repository.

## Main results

1. **Bigger models compress better and do not simulate better.** Bits per message fall at every size from
   7.6 to 413 million parameters (23.94 to 23.09 on Intel). The simulation score improves from 7.6 to 31
   million parameters and is level from there up.
2. **Breadth of data and a longer window are what improved the simulation.** Training on all 8,607 symbols
   in place of 24 stocks, and letting the model see 2,048 past messages in place of 128, each lowered the
   score. Both held on the test day.
3. **The open problem is the clock.** One step ahead on real data the model's time gaps are calibrated. On
   its own output it speeds up, and every model gets worse the longer it runs: from about 1.7 floors at the
   start of a long rollout to about 3 after 8,000 messages, at every size (on the long-rollout test's own
   scale, step 9).
4. **A controller around the model holds the clock** near real pace for 8,000 messages and improves the
   score at that depth. It is a feedback loop around the model, not a better model, and it was not run on
   the test day.
5. **One test day, opened under a pre-registration.** Four of the six findings in the talk's summary held
   on it. Two did not: training on days next to the validation day, and the full size of the clock repair.

The terms (bits per message, rollout, scorecard, floor, noise rule, clock repair) are defined below.

## Where things are

| Path | What it is | Slides of the talk |
|---|---|---|
| `lobzip/` | The package: tokenizer, model, matching engine, sampler, training and scoring code, and the compression codec. Start at `lobzip/README.md`. | 4, 5, 6 |
| `tests/` | Tests of the package. | |
| `experiments/08_scale_up/` | Whole-market training: data preparation, the five model sizes, every stored run, and the scripts and figures of the talk. | 3, 4, 7, 9, 10, and the figures of 8, 11, 12, 13 |
| `experiments/09_tokenization/` | The exact tokenizer: its 23 slots, the checks that it is lossless, the comparison with the earlier scheme. | 5 |
| `experiments/12_sim_scorecard/` | The simulation scorecard: how every model is judged, and the scores. | 8, 9, 10, 11 |
| `experiments/14_long_scorecard/` | Long rollouts (8,000 messages) and the clock controller. | 12, 13 |
| `experiments/17_test_day/` | The pre-registered evaluation on the test day. | 15 |
| `experiments/13_dbn_days/` | Eight more days (December 2019) from a market-data vendor, and the test of training on them. | 15 |
| `experiments/16_demo/` | The animation shown at the end of the talk. | 17 |
| `experiments/01_where_the_bits_go/`, `experiments/02_lobzip_cm/` | The compression side study: where the bits of a message are, and a lossless codec. | 6 |
| `experiments/11_fsq_tokenizer/`, `experiments/15_pace_anchor/` | Two things that were tried and are not results of the talk: a learned tokenizer, and models with a pace input. | 16 (one line, the pace input only) |
| `first_version/` | The first version of the project and the flow-matching test. It has its own README, environment and tests. | 14 |
| `docs/earlier_experiments.md` | A record of the earlier experiments whose code is not in this repository. | |
| `ATTRIBUTION.md` | Who wrote what, and the external components. | |

Every experiment folder has a `README.md` in the same shape: question, what was done, results with the
file each number comes from, files, and how to run. Experiment numbers are the order in which the work was
done. The numbers that are missing (00, 03 to 07, 10) are the earlier experiments in
`docs/earlier_experiments.md`.

## Terms

- **Message**: one event of the exchange's feed for one stock: an add, a cancel, a delete, a replace or an
  execution, with its nanosecond timestamp.
- **Bits per message**: the code length of a message under a model, which is the model's cross-entropy
  loss in bits summed over the message's token slots, plus the digits the tokenizer stores as they are.
  Lower is better. It is measured one step ahead on real data.
- **Rollout**: the model continues a real starting moment by itself. Each generated message updates the
  book, and the next message is drawn from the new state.
- **Scorecard**: each model continues up to 200 real starting moments on each of 17 stocks of the
  validation day (3,085 in all) for 400 messages. LOB-Bench (a public benchmark for order-book simulators,
  see References) compares 23 statistics of the generated messages and books with what really happened
  next. Each model is sampled twice (two sampler seeds) and the two scores are averaged.
- **Floor**: the same distance for a second real sample of the same stock. Scores are divided by it, so a
  perfect simulator scores 1 floor. Lower is better.
- **Noise rule**: two scores are called different only if they differ by more than twice the larger of
  their sampler-seed gaps and the gap between two training seeds of one model. That gap is 0.06 floors as
  trained and 0.02 with the clock repair, so as trained two scores closer than 0.12 floors are called level
  (`experiments/17_test_day/PREREGISTRATION.md`, section 6).
- **Clock repair**: one constant that makes the generated time gaps longer, fitted on a training day. It
  is a repair for the first 400 messages, not a fix. "As trained" means without it.

## The project step by step

Each step names the folder to open for the method, the files and the full tables.

### 1. Data

Nasdaq TotalView-ITCH: every order placed, cancelled, replaced or executed, for every symbol, with
nanosecond timestamps. Five training days in 2019 (30 January, 27 March, 30 July, 30 August, 30 October)
hold 1,622,521,185 messages for up to 8,607 symbols. The validation day is 30 December 2019 and the test
day is 30 January 2020. The split is by whole day. Per-day counts:
`experiments/08_scale_up/README.md`, from `experiments/08_scale_up/runs/hf/prep/u9000/prep.json`.

### 2. The simulator

![Schematic of the simulator](experiments/08_scale_up/figures/schematic.png)

A causal transformer has one position per message. Each position holds the previous message and the book
before the next one (ten price levels per side, the spread, the 16 most recent live orders, the front order
at each best price, the time of day). An autoregressive head writes the next message as 23 small choices,
one after another. The sampled message goes to a matching engine, which is ordinary exchange logic and is
not learned. The model never writes the book. A draw that is impossible for the current book (for example
a cancel of an order that is not there) is thrown away and drawn again. Each stock is simulated on its own.

Code: `lobzip/nn/model.py` (model), `lobzip/book.py` (engine), `lobzip/nn/api2.py` (sampler),
`experiments/08_scale_up/job.py` (data preparation, training, scoring of bits).

### 3. The tokenizer

A message becomes up to 23 slots in seven groups: type (1 slot), time gap (3), side (1), which order (7),
size (3), price (6), other (2). The slots decode back to the identical message: every price, size and
nanosecond. Prices are written relative to the book, and a cancel or an execution points at its order by
price level and place in the queue, so the same tokens mean the same thing for every stock. That is what
made one model for the whole market possible. All 231 deliberately awkward symbol-days that were chosen to
break it (sub-dollar stocks, stocks with four-digit prices, halted symbols) decode exactly, after decoder errors found by
the first run of that check were corrected.

Details and files: `experiments/09_tokenization/README.md`. Code: `lobzip/nn/tokens2.py`.

### 4. Aside: an exact model is also a compressor

A model that gives the next message probability p can store it in -log2 p bits. On 24 symbols, written as
real files and decoded back exactly (30 January 2020, the side study's test day): the exchange's own
format is 225.9 bits per message, the best
standard compressor 32.84, and a codec built for this project (context mixing and arithmetic coding, no
neural network) 26.627. Three quarters of an exact message is its timestamp (20.30 of 26.76 bits on the
validation day), and 16.91 of those bits behave like coin flips, so about 10 bits per message are left for
a model to learn. On Intel's validation day the codec needs 24.94 bits per message and the transformers
below need 23.94 to 23.09. The transformers' figures are computed code lengths, not written files, and
their weights are not counted.

Details and files: `experiments/01_where_the_bits_go/README.md`, `experiments/02_lobzip_cm/README.md`.

### 5. Does a bigger model simulate better?

Five sizes of the same model were trained on the same data, each on 3.25 billion messages (two passes).

![Validation bits per message during training, one line per model size](experiments/08_scale_up/figures/ladder_curves.png)

| Model | Parameters | Bits per message, Intel, validation day | Scorecard, floors | With the clock repair |
|---|---:|---:|---:|---:|
| M | 7.6 million | 23.94 | 2.49 | 2.37 |
| L | 31.2 million | 23.46 | 2.24 | 2.13 |
| XL | 94.8 million | 23.29 (second training seed 23.21) | 2.35 (2.28) | 2.12 (2.10) |
| XXL | 215.8 million | 23.19 | 2.23 | 2.06 |
| H | 412.9 million | 23.09 | 2.29 | 2.07 |

Bits fall at every size. As trained, the scorecard improves from 7.6 to 31 million parameters and is then
level by the noise rule. With the clock repair the validation-day scores fall a little further (2.13 at 31
million, 2.06 at 216 million). On the test day the repaired scores from 31 million up are level too
(`experiments/17_test_day/README.md`).

![Scorecard in floors against model size](experiments/08_scale_up/figures/size_scorecard.png)

Bits: `experiments/08_scale_up/runs/hf/runs/ladder_*/result.json`. Scores:
`experiments/12_sim_scorecard/tables_floors.md`, built from `experiments/12_sim_scorecard/results.json`.

### 6. Is it the data or the size?

The same 31 million parameter model and the same number of training steps, on three training sets.

| Training set | Bits per message | Scorecard, floors | On the 8 stocks outside the 24 |
|---|---:|---:|---:|
| 24 stocks, five days | 24.34 | 2.69 | 3.13 |
| All symbols, one day | 23.92 | 2.30 | 2.56 |
| All symbols, five days | 23.46 | 2.24 | 2.46 |

More stocks is the large step. More days adds little on the scorecard (2.30 and 2.24 are level by the
noise rule). Files as in step 5 (labels `data_L_panel_eqsteps`, `data_L_1d_eqsteps`, `ladder_L_5d_2p`).

### 7. How far back should the model see?

Models were trained again with a window of 512, 2,048 or 8,192 messages in place of 128, on the same data.

![Scorecard in floors against the window length](experiments/08_scale_up/figures/context_scorecard.png)

At 7.6 million parameters the score goes from 2.49 to 2.33, 2.23 and 2.10 floors as the window grows. At
31 million it goes from 2.24 to 2.11. A rollout starts with about half a window of real messages in view
(64, 256, 1,024 and 4,000), so a longer window also starts from more real history. When every model starts
from the same 64 real messages the long windows score 2.39 and 2.38 against 2.49. That difference is at
the edge of the noise rule. The part of the gain that is clearly shown comes with the longer real start
(2.38 to 2.23 for the 2,048 window). Bits do not follow the score: 23.94, 23.78, 23.78 and 23.91 for the
four windows.

One run put the long window on a larger model: 216 million parameters, the 2,048 window, 13 days (the five
training days and the eight December days of `experiments/13_dbn_days/`). It was planned for 253,932 steps
and stopped at the compute budget. The scored checkpoint (label `std_XXL_c2048_13d_p50`) is the one saved
at half of training. It scores 1.93 floors as trained and 1.89 with the repair on the validation day,
level with the best finished model on that day (the 31 million model with the 2,048 window trained on the
eight December days: 1.99 and 1.87). Both were trained on days next to the validation day. The unfinished
model has no whole-day bits and no test-day score. The only progress file stored for it is an earlier copy
made at step 86,297, so no stored file records the step of the scored checkpoint.

Files: `experiments/12_sim_scorecard/tables_floors.md` (labels `ctx*`, `std_*`),
`experiments/08_scale_up/README.md` (bits, and the state of the unfinished runs).

### 8. The clock problem

![Simulated time over real time across a 400-message rollout](experiments/08_scale_up/figures/clock_drift.png)

Fed real data, the model's time gaps are right: on Intel it predicts a long gap 20.1 % of the time, and
19.3 % are long. Running on its own output it speeds up. The 7.6 million whole-market model covers 0.75 of
the real time in its first 50 messages and 0.17 in its last 50 of a 400-message rollout. Bits cannot see
this, because bits are measured one step ahead on real data. One number that makes the time gaps longer,
fitted on a training day, holds the pace for these 400 messages (it overshoots to about 1.3 times slow,
by blocks of 50 messages) and lowers the scores, as in the table of step 5.

Files: `experiments/12_sim_scorecard/README.md` (the clock section, `tables_clock.md`),
`experiments/08_scale_up/figures/clock_drift.json` (the numbers drawn in the figure).

### 9. What happens after thousands of messages?

One long rollout per starting moment, scored in blocks of 400 messages at the start and after 2,000, 4,000
and 8,000 generated messages (14 active stocks, 859 starting moments, one sampler seed).

![Score in floors against the number of messages already generated, five model sizes](experiments/08_scale_up/figures/depth_scorecard.png)

Every model gets worse as it runs: from 1.62 to 1.77 floors at the start to 3.18, 3.03, 3.48, 2.83 and
3.01 after 8,000 messages for the five sizes, with no order by size. By then the simulated clocks run 5 to
30 times fast as trained, and 2 to 10 times slow with the constant repair, which helps at the start and
hurts later. These floors are on this test's own scale and are not comparable with the 400-message
scorecard.

Files: `experiments/14_long_scorecard/README.md`, and `tables.md` and `results.json` in the same folder.

### 10. Can the clock be held steady?

![Simulated time over real time for 8,000 messages, three clock settings](experiments/08_scale_up/figures/clock_control.png)

A controller gives each rollout its own value of the clock-repair constant and adjusts it during the
rollout. The value goes up when the last 250 generated messages took less time than the last 250 real
messages before the start, and down when they took more. With it the 7.6 million model's clock stays
between 1.07 and 1.19 of real pace for 8,000 messages (the middle value over 14 stocks; single stocks range
from 0.58 to 2.65), against 0.46 falling to 0.21 as trained and 1.39 rising to 4.73 with the constant
repair. The score at 8,000 messages is lower with the controller for all four sizes tried: 3.18 to 2.83
(7.6 million), 3.03 to 2.76 (31 million), 2.83 to 2.72 (216 million), 3.01 to 2.60 (413 million). The 216
million gain (0.11) is about the size of the gap between two training seeds at that depth (0.10), so it is
not called a difference. The score still rises over the rollout, so the clock is one cause of the decay
and not all of it. The controller's settings were chosen on a training day from the clock alone.
It was run on the validation day only.

Files: `experiments/14_long_scorecard/README.md`, and `tables_clock.md`, `results_clock.json` and
`pace_tools.py` in the same folder.

### 11. Flow matching (on the first version)

A second way to generate a message was tested on the first version of the project: type and side are drawn
from probabilities, and price offset, size and time gap start as noise and are moved to a value in 16
steps. Floors on Intel, validation day, the same 200 windows:

| Simulator | Floors |
|---|---:|
| No model (zero intelligence) | 4.75 |
| First-version token model (4.7 million parameters, Intel only) | 3.72 |
| First-version tokens, exact values drawn inside the bins | 3.22 |
| First-version flow matching, same backbone | 3.14 |
| Second version, 7.6 million parameters, whole market | 2.01 |
| Second version, 31 million parameters, whole market | 1.66 |
| A second real sample | 1.00 |

Flow matching is level with tokens once both write exact values, and it needs one network pass per
message in place of five. The gap to the second version's models is far larger than the gap between the
two heads. The two versions differ in data, size, tokenizer and engine, so that gap is not a test of flow
matching. Two caveats: 3.14 is the best of six flow-matching configurations, chosen on the day it is
reported for; and these floors are on Intel alone, where scores are lower than the 17-stock averages (the
31 million model: 1.66 here, 2.24 in step 5).

Files: `first_version/README.md` (the flow-matching section) for the upper four rows;
`experiments/12_sim_scorecard/README.md` for the second version's two rows.

### 12. The test day

The test day's scores were read once, on 1 December, after the list of models, the scoring and the rule
for calling a difference had been written down and frozen. Scorecard floors as trained, lower is better;
the first row is bits per message on Intel.

| Finding | Validation day | Test day | On the test day |
|---|---|---|---|
| Bigger models compress better (bits, 7.6 to 413 million) | 23.94 to 23.09 | 23.58 to 22.78 | holds |
| Scores from 31 to 413 million parameters | 2.23 to 2.35 | 2.24 to 2.32 | level on both days |
| Whole market against 24 stocks | 2.69 to 2.24 | 2.64 to 2.29 | holds |
| Window of 2,048 messages against 128 (31 million) | 2.24 to 2.11 | 2.29 to 2.17 | holds, narrowly |
| Three December days against three older days | 2.35 to 2.23 | 2.34 to 2.47 | reversed, narrowly |
| Clock repair, mean gain over ten models | 0.16 | 0.07 | about half as large |

No model is under two floors on the test day. The controller, the long rollouts and the unfinished runs
were not evaluated on it. Other parts of the project had read the test day before for other measurements
(bits per message in the compression study, and the first version's Intel scores). For the simulation
scores of these models it was the first reading.

Files: `experiments/17_test_day/README.md`, and `PREREGISTRATION.md`, `RESULTS.md` and `results.json` in
the same folder; `experiments/13_dbn_days/README.md` for the December days.

### 13. The demo

![A real order book and a simulated one from the same starting moment](experiments/16_demo/demo.gif)

Intel on 30 December 2019 from 10:52:26. The real market is on the left and the 31 million parameter model
with the 2,048-message window, as trained, is on the right. Both start from the same book and advance one
message per frame for 400 messages. The real market takes 6.07 seconds and the simulation 3.41. The
starting moment was chosen by a rule fixed beforehand (the one with the median clock ratio of the 200
scored Intel starting moments). One rollout is an illustration, not a result. Files: `experiments/16_demo/README.md`.

## From the proposal to the talk

The proposal asked: "Do generative limit-order-book simulators that reproduce market statistics also
estimate execution cost correctly?" The first version was built to answer it for a population of 44 small
one-stock simulators, measured three ways: bits per message, LOB-Bench distance, and the error in the cost
of an immediate order.

- Bits per message and LOB-Bench distance rank the 40 transformer variants alike: Spearman correlation
  +0.66 in the registered test, and +0.72 after a scoring defect in one statistic was repaired (the repair
  was decided after the scores had been seen).
- LOB-Bench distance against cost error, which is the proposal's question: +0.00, with an interval from
  -0.32 to +0.46, over the 40 variants. No relation is shown at this size of population. This result is
  stored and reproduces from the stored files. It has not been independently checked as a whole.
- The live demo, the impact response per variant and the failure counters as specified in the proposal
  were not done.

After that the aim of the project became a better simulator, and the measures became its evaluation. That
is the second version and the talk. Everything about the first version is in `first_version/README.md`.

## Also tried

- **A learned tokenizer** (`experiments/11_fsq_tokenizer/`): a trained encoder writes a few small integers
  per message in place of the hand-built slots. It did not beat the hand-built tokenizer in bits or on the
  scorecard and saved no compute.
- **Models with a pace input** (`experiments/15_pace_anchor/`): the model is told the stock's recent
  message rate. This did not make the clock hold. The one variant that kept a steady clock could not read
  its own past time gaps and paid 0.46 bits per message for it, on a single training run.
- **The earlier experiments of the compression study** (`docs/earlier_experiments.md`): a first neural
  compressor, whether better compression gives better prediction, sampling from a compressor, and scaling
  across symbols on 24 stocks. They led to the whole-market run.

## Next directions

These are directions from the talk, not results.

- **A clock the model holds itself.** Train the model on its own output so it learns to recover from its
  own errors; give it a pace signal it cannot distort; or draw the time for a block of messages first and
  then divide it.
- **Scale what worked.** Finish the 216 million model with the 2,048 window; try windows of 8,192 and
  beyond with a training setup that keeps enough windows per step; let the model see other stocks.
- **Test it and use it.** Rollouts of minutes on several test days as the standard test; inject an order
  and compare the price impact with the real market's; train another model on the synthetic data; flow
  matching at this scale.

## Running it

Data, checkpoints and generated rollouts are not in the repository (see Data below). What is here runs in
two tiers.

**From the stored files, with no data and no GPU.** The environment is Python 3.12 with the packages of
`requirements.txt` (the install commands are at the top of that file).

```
python -m pytest -q                                           # tests of the package: 162 pass, 93 are skipped because they need data
python experiments/08_scale_up/plot_ladder.py                 # the size-ladder figure, from the stored runs
python experiments/08_scale_up/plot_depth.py                  # the long-rollout figure, from experiments/14_long_scorecard/results.json
python experiments/08_scale_up/plot_clock_control.py          # the controller figure, from the same file
(cd experiments/12_sim_scorecard && python floors_table.py)   # every model's score in floors, from results.json
(cd experiments/14_long_scorecard && python make_tables.py)   # the long-rollout tables, from results.json
```

The first version has its own environment (`first_version/env/README.md`):

```
cd first_version
python -m pytest -q          # 130 pass, 4 are skipped
python rulers/analyze.py     # the three-ruler tables, from the stored result files (rewrites rulers/runs/ with identical output)
python rulers/figure.py      # their figures
```

**From raw data, with a GPU.** The order is: fetch and prepare the days, train, score bits, sample rollouts,
score them with LOB-Bench. The commands, and what each needs, are in the Run section of each folder:

| Stage | Where |
|---|---|
| Fetch the Nasdaq days, build the token pool, train, score bits | `experiments/08_scale_up/README.md` (`job.py fetch`, `prep`, `train`, `score`) |
| Sample 400-message rollouts and score them | `experiments/12_sim_scorecard/README.md` |
| Long rollouts and the controller | `experiments/14_long_scorecard/README.md` |
| LOB-Bench itself (an external clone at a pinned commit) and its environment | `first_version/env/README.md` |
| The first version from raw data | `first_version/README.md` |

The large runs were made on remote GPU machines. The scripts that launched them are kept as a record, with
the storage location replaced by a placeholder that the reader sets.

## Data

- **Nasdaq TotalView-ITCH sample days.** The seven days above are public files on Nasdaq's server
  (`https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/`). `job.py fetch` downloads them. They are not
  redistributed here. The five whose sizes are recorded are 3.5 to 5.6 GB each
  (`experiments/08_scale_up/raw_checksums.json`; the same five are in `first_version/ATTRIBUTION.md`).
- **Eight December 2019 days** came from a market-data vendor (Databento) and need an account there.
  `experiments/13_dbn_days/` converts them to the same message stream and checks the converter against a
  day that exists in both forms.
- Code expects data under `data/` in the repository root. The folder is git-ignored. Processed data and
  token pools are hundreds of gigabytes.

## Limits and clarifications

- One validation day and one test day. Each is one sample, and the validation day is a quiet day in a
  holiday week.
- One training run per configuration in the results above, except the 94.8 million model, which has two
  seeds.
- The scorecard's 400 messages are seconds of market time for an active stock. The long-rollout test shows
  every model decaying after that.
- A floor is the distance of a second real sample from the same day. Real days months apart differ by
  more, so 1 floor is a hard target.
- Each stock is simulated on its own. The model does not see other stocks.
- How the simulator reacts to an injected order was not measured. Training other models on its output was
  not tried. Both were motivation in the talk, not results.
- Checkpoints are not in the repository, so the stored scores can be re-tabulated and re-plotted, and a
  new score needs a model to be trained again.
- Some stored tables and code comments cite documents of the working repositories that are not included
  here (for example `CONVENTIONS.md`, `BENCHMARK.md`, `docs/STATUS.md`, experiments 03 to 07). The READMEs
  in this repository replace them.
- Hash lists in `experiments/17_test_day/` and `experiments/02_lobzip_cm/` record source files as they were
  on the day of each run. Comments in some of those files were cleaned for this repository, so their hashes
  differ today. The pre-registration itself is unchanged and its hash still verifies
  (`experiments/17_test_day/README.md`).

## Who wrote what

Charlie Tucker chose the questions, directed the experiments, decided what to run and what to report, and
gave the talk. Almost all of the code and the documentation in this repository, this file included, was
written with Claude Code in sessions he directed. `ATTRIBUTION.md` has the detail and the external
components.

## References

As recorded in the project's notes; entries marked "not re-verified" were not checked against the source.

- LOB-Bench: Nagy et al., ICML 2025, arXiv 2502.09172. `https://github.com/peernagy/lob_bench`, commit
  `276baf3039bf7630b555891b9d04ad49a92b3356`. The 21 of the 23 statistics and the scoring code.
- Nagy et al., ICAIF 2023, arXiv 2309.00638. The message tokenization that the first version simplified.
- Jane Street blog, "Can you use autoregressive diffusion to generate market data?",
  `https://blog.janestreet.com/can-you-use-autoregressive-diffusion-to-generate-market-data/`. The idea of
  the flow-matching test. No code or number was taken from it.
- Zero-intelligence models: Smith, Farmer, Gillemot and Krishnamurthy 2003 (cond-mat/0210475); Daniels et
  al. (cond-mat/0112422); Cont, Stoikov and Talreja 2010. Not re-verified.
- The PAQ and lpaq family of context-mixing compressors (Mahoney). The design the codec follows.
- Finite scalar quantization, arXiv 2309.15505. The learned tokenizer of experiment 11.
