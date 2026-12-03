# Earlier experiments that are not in the talk

The simulator of the talk grew out of a study of order-book compression, done from 17 to 24 November 2026
on a panel of 24 liquid symbols. Two parts of that study are in the talk (slide 6) and in this repository
with their code: `experiments/01_where_the_bits_go/` and `experiments/02_lobzip_cm/`. The experiments below
are not in the talk. Their code is not in this repository, because they led to the simulator but are not
part of what was presented. A short account of each is given here, with a small stored result file under
`docs/earlier/` for every number quoted.

No model of the talk was trained by the scripts of these experiments. The 24-stock models of slides 7 to 9
were trained by the scripts of experiments 08 and 09, which are in this repository.

Unit: bits per message (bpm), the size of a compressed symbol-day in bits divided by its number of
messages. The days are three training days (2019-07-30, 2019-08-30, 2019-10-30), the validation day
2019-12-30 and the test day 2020-01-30. These experiments read the 24 panel symbols of the test day for
their reported numbers, after each design was fixed.

## 00 foundation: the data panel, the book engine, the range coder

- Question: are the message streams, the order-book engine and the arithmetic coder correct, so that later
  experiments can rest on them?
- Method: every one of the 120 symbol-days is replayed through the book engine and round-tripped. The
  book is compared with LOBSTER-format reference files for Intel on all five days.
- Result: 24 symbols on 5 days are 107,992,458 messages (`docs/earlier/00_foundation_tables.md`, table
  "Messages per symbol per day"). On the five Intel days all 5,283,338 reference rows have the same book,
  the same message and the same time (`docs/earlier/00_foundation_results.json`, key `lobster`, sums of
  `lobster_rows` and of the three `..._differ` counts, which are 0). The arithmetic coder writes at most
  1.13 bytes more than the ideal length (`ac_overhead_bytes`). A minimal codec used as a plumbing test
  needs 30.20 bpm on the validation day (table "Toy codec").

## 03 neural: a small transformer as a compressor

- Question: what does a learned model buy over hand-built statistics, measured as a compressor?
- Method: a small transformer is trained on the 24 symbols' training days with a first token scheme
  (schema v1) and scored by its ideal code length on whole symbol-days. It is compared with the
  context-mixing codec of experiment 02 and with simple counting codes over the same tokens.
- Result (`docs/earlier/03_neural_tables.md`): on Intel's validation day the network with frozen weights
  needs 25.515 bpm and a counting code over the same tokens 29.102. The context-mixing codec needs 24.943
  (`experiments/02_lobzip_cm/tables.md`), so the frozen network did not beat it. When the network keeps
  learning during the day it reaches 24.722. Over all 24 symbols the frozen network needs 27.801, the
  adapting network 26.801 and the codec 26.760. On Intel's test day: 24.744 frozen, 24.263 adapting.
- This network is the ancestor of the simulator's model. The exact token scheme of the talk (schema v2,
  experiment 09) replaced schema v1.

## 04 prediction: is a better compressor a better predictor?

- Question: does a model that compresses order flow well also predict price moves well?
- Method: predictors derived from the compressors (linear probes on the network's internal state) are
  compared with predictors trained directly on the label (logistic regression and boosted trees on
  hand-made features). The score is the gain in bits per prediction over the class frequencies of the
  training days.
- Result (`docs/earlier/04_prediction_tables.md`, section "INTC 2020-01-30", table `y2`, the direction of
  the next mid-price move): boosted trees on hand features gain 0.1039 bits, logistic regression 0.0976,
  the probe on the larger compressor 0.0955 and the probe on the smaller compressor 0.0859. On the
  validation day the order is the same (0.1210, 0.1084, 0.1037, 0.0962). The probes on the compressors do
  not beat the cheap predictors trained on the label.

## 05 generation: sampling from the compressors

- Question: an arithmetic decoder fed random bits samples from its model. How realistic is the order flow
  that the codec and the network generate?
- Method: windows of 2,000 generated messages from real starting points, for Intel (200 windows), Amazon
  and SPY. 38 statistics are compared with the real windows; the distance is expressed in units of the
  distance between two real days.
- Result (`docs/earlier/05_generation_tables.md`, tables "Realism summary", column "median"): two halves
  of the same real day are 0.41 apart on Intel, a memoryless sampler 3.23, the codec with frozen tables
  2.04 and the network 1.34. On Amazon the order is reversed (codec 0.70, network 2.17); on SPY the codec
  is at 0.70 and the network at 1.18. The medians hide failures in single statistics, and over runs of
  100,000 messages no sampler kept a sane book on all three symbols (tables "Long continuations").
- This is where the question of the talk came from: a model with good bits is not thereby a good
  simulator. The later check (07) found the yardstick of "another real day" too generous.

## 06 universality and scaling: more symbols, more data

- Question: is the "language" of order flow shared across symbols, and does more training data pay?
- Method: the small network is trained on pooled data of the 24 symbols for several training lengths, and
  on 20 symbols with 4 held out. All numbers are ideal code lengths on the validation day.
- Result (`docs/earlier/06_universality_scaling_results.json`): the bits of Intel's validation day that a
  model can influence fall with the training messages seen n along a flattening curve,
  16.49 + 1.95 x (n / 2,035,712)^-0.417, fitted to seven runs from 2.0 to 65.2 million messages (key
  `law`, entries `power` and `points`). A model that never saw a symbol is worse on it than one that did
  by 0.12 bpm for Intel, 0.33 for Amazon, 0.44 for Sirius and 0.56 for SPY (key
  `transfer.held_out_rows`, field `frozen_gap`).
- These two results, that more data still paid and that unseen symbols transfer with a modest loss,
  motivated training on the whole market (experiment 08).

## 07 validation of 01 and 05: an independent re-run

- Question: do the numbers of experiments 01 and 05 hold when measured again with separately written
  code?
- Method: a second implementation re-measured the reference sizes, the compressor rows, the counting
  model's files, the timestamp noise and the statistics of the generated samples, on symbol-days of its own
  choosing.
- Result (`docs/earlier/07_validation_01_05_results.json`): every re-made measurement came out the same.
  For example 480 compressions were repeated, all decompressed to their input, and all 312 sizes with a
  recorded counterpart were identical (key `experiment_01.reference_sizes_and_standard_compressors`,
  entry `size_comparison`). Three readings were corrected; the two that concern experiment 01 are stated
  in `experiments/01_where_the_bits_go/README.md`.

## 10 three rulers

- Question: do bits per message, LOB-Bench distance and the error in the cost of executing a trade rank a
  set of simulators the same way?
- This study was pre-registered in the compression repository and then moved into the first version of
  the project. Its code and results are under `first_version/`; see the README there. No number is quoted
  here.

## The write-up of 19 November 2026

A report, "Order books as a compression problem", summarised experiments 00 to 07 after the first three
days. It is not included. Its results are the ones listed above and in the READMEs of experiments 01
and 02.

## Files under `docs/earlier/`

| file | what it is |
|---|---|
| `00_foundation_tables.md` | per symbol-day message counts, reference sizes, the plumbing-test codec |
| `00_foundation_results.json` | the checks of experiment 00, without the per-symbol-day detail |
| `03_neural_tables.md` | code lengths of the network and of the counting codes |
| `04_prediction_tables.md` | every predictor, target, symbol and day |
| `05_generation_tables.md` | realism of the generated samples, validation day |
| `06_universality_scaling_results.json` | the results file of experiment 06 |
| `07_validation_01_05_results.json` | the results file of experiment 07 |

Changes made on 3 December 2026: the per-symbol-day block was left out of `00_foundation_results.json`
to keep the file small, and six fields holding a local folder path were removed from
`07_validation_01_05_results.json`. No number was changed.
