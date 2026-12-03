# Experiment 17: the one evaluation on the test day. Preregistration

First written 2026-12-01 20:50 EST, before any byte of the test day was fetched or read by this
experiment. Section 12 (the proof on the validation day) and the line "FROZEN" below are filled
in before the first test-day read; after that line nothing above the section DEVIATIONS is
changed. Times are EST, from the laptop's clock.

**FROZEN: 2026-12-01 21:16 EST, after the proof of section 12 and before the first test-day read.**

No sentence in this file says what any answer will be.

## 1. Why

Every comparison shown so far was made on one validation day, 2019-12-30, and many choices were
made by looking at it (which checkpoints, which form of the clock repair, which models to build
next). The test day, 2020-01-30, is read once, by the rules below, as the confirmation. It also
speaks to one confound: the eight December training days bought on 2026-12-01 are neighbours
of the validation day in one holiday fortnight; 2020-01-30 is an ordinary day a month later.
The owner's decision, in his words, on the evening of 2026-12-01: "yeah lets open the test day once".

## 2. What has read the test day before (stated from this repository's own files)

- The simulation scorecard (experiments 12 and 14), the scale-up pipeline (experiment 08 from
  2026-11-19), the vendor days (13) and every model in the list of section 5: never. Their
  scripts refuse the day; experiment 08's README records that only `sha256sum` and `md5sum` ran
  over the raw file, for `raw_checksums.json`.
- The earlier compression phases of this project (experiments 00 to 07, 2026-11-17 to 11-19)
  DID read it, by the project's rule "once per reported number": bits per message of the
  standard compressors, of the context-mixing codec and of the small 24-stock neural models of
  that week on the 24 panel stocks of 2020-01-30 (root README.md, experiments/01, 03, 04, 05, 07).
  The stream cache of those 24 stocks for the day is on the laptop (`data/streams/2020-01-30`).
  This experiment does not read that cache, and does not read `~/projects/lob-fidelity`'s
  test-day files.
- So "the test day is opened for the first time" is true for simulation scores, for every model
  listed here and, in any form, for the order flow of the eight stocks outside the 24-stock
  panel (NIO TLT C ROKU ADBE COG PTON VIAC); it is not true of the project as a whole. This is
  said in the report.

## 3. The data

- Raw file: `01302020.NASDAQ_ITCH50.gz`, fetched by a cloud job from
  `https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/01302020.NASDAQ_ITCH50.gz` straight into the bucket
  folder `test17/raw/`. It must have the size and checksums that
  `experiments/08_scale_up/raw_checksums.json` records for the day (5,597,158,940 bytes, sha256
  `8f5399155242f8d84338c36fdd78a47c0b0aa3df5707829b20c5158c258364c6`, md5
  `baa0a7dfbf4384841a01594cd931e5c0`); otherwise nothing is made from it. It is never
  downloaded to the laptop.
- Packed from it, in the same job, with this folder's copy of the packing code: the 17 stocks
  of the scorecard and nothing else: INTC CSCO MSFT AAPL AMZN BKNG SPY QQQ SIRI NIO TLT C ROKU
  ADBE COG PTON VIAC.
- Where test-day data may be: bucket `test17/` (raw file, packs, bundles, rollouts, scores,
  bits) and, on the laptop, `data/test17/test/` (score files and the facts of the day only: no
  market data, no rollouts). Nowhere else; nothing is written into `raw/`, `prep/`,
  `sim/bundle*`, `sim/out*`, `sim/scores*`, `data/sim12`, `data/sim14`, and no test-day label
  is added to `experiments/12_sim_scorecard/results.json`.
- `ACCESS_LOG.md` lists every command that reads test-day data, with its time.

## 4. The scorecard (unchanged from the validation day)

- Per stock, the LOBSTER rows of the day between 09:45 and 15:45 (a message is one row, a
  replace two). `n = min(200, rows // 900)` starting points; window k starts at row
  `k * (rows // n)`: 100 real context rows, then 400 rows that a model generates, compared with
  the 400 real rows that followed. No stock, window or time span is chosen by hand; the rule
  alone decides, and it is applied once.
- A model continues each start for 400 messages from the real book at that point, with the real
  past of the same day as its history; temperature 1, plain sampling, the sampler's one
  rejection rule (`lobzip/nn/api2.py`), one rollout per window. The rollouts are turned into
  rows by this folder's copy of the converter (`lobster.py`, identical to experiment 12's) and
  cut at 400 rows.
- LOB-Bench (the clone at commit 276baf30..., the wrapper and custom scores of the validation
  day's score bundle, taken over unchanged; Python 3.11, the pinned packages) compares 23
  statistics per stock, pooled over the windows. A label's number for a stock is `l1_mean`,
  the mean L1 over the 23 statistics.
- **Floors.** `real_next400` is a second real sample of the same stock and day (the 400 real
  rows after each scored window, scored as if generated). A label's score in floors for a stock
  is its `l1_mean` divided by the `l1_mean` of `real_next400` for that stock ON THE SAME DAY;
  the label's score is the plain mean of that ratio over the stocks. A model's score is the
  mean of its two sampler seeds; its **sampler-seed gap** is the absolute difference of the two.
- Every stock goes one way through this folder's code, INTC included (on the laptop INTC's real
  rows are another repository's files; here they are made by the converter like the others).

## 5. Models, labels, seeds, options

Checkpoints are the existing files in the bucket, unchanged; the 12 hex digits are the start of
the SHA-256 that the validation-day rollouts recorded for the file, and the test-day rollouts
must record the same. The clock-repair value ("tilt") of a run is the EXISTING fit, made before
this experiment on a train day of that run (2019-10-30; for `dbn_L_dec3d` 2019-12-27) and used
unchanged; nothing is fitted on the test day, and nothing is fitted again.

| run | what | checkpoint (bucket) | sha256 | window | conditioning pack | tilt | where the tilt is recorded |
|---|---|---|---|---:|---|---:|---|
| `ladder_M_5d_2p` | whole market, five days, 7.6 M | `runs/ladder_M_5d_2p/ladder_M_5d_2p.pt` | c06910a97a0e | 128 | Nasdaq file | 0.056 | `12_sim_scorecard/results.json` `clock.tilt_fit` |
| `ladder_L_5d_2p` | 31.2 M | `runs/ladder_L_5d_2p/...pt` | 1eca2758e63e | 128 | Nasdaq file | 0.044 | same |
| `ladder_XL_5d_2p` | 94.8 M | `runs/ladder_XL_5d_2p/...pt` | e3f542e0a454 | 128 | Nasdaq file | 0.069 | same |
| `ladder_XXL_5d_2p` | 215.8 M | `runs/ladder_XXL_5d_2p/...pt` | 8ee0fc0deaa3 | 128 | Nasdaq file | 0.056 | bucket `sim/fits/<run>.json` |
| `ladder_H_5d_2p` | 412.9 M | `runs/ladder_H_5d_2p/...pt` | ad9c8b80419f | 128 | Nasdaq file | 0.061 | bucket `sim/fits` |
| `ctx2048_M_5d_2p` | 7.6 M, window 2,048 | `runs/ctx2048_M_5d_2p/...pt` | 8c896ead5c1c | 2,048 | Nasdaq file | 0.05 | bucket `sim/fits` |
| `ctx2048_L_5d_2p` | 31.2 M, window 2,048 | `runs/ctx2048_L_5d_2p/...pt` | 5a8aef2dac5b | 2,048 | Nasdaq file | 0.074 | bucket `sim/fits` |
| `data_L_panel_eqsteps` | 31.2 M, 24 stocks | `runs/data_L_panel_eqsteps/...pt` | 79ed32d907d7 | 128 | Nasdaq file | 0.046 | bucket `sim/fits` |
| `dbn_L_old3d` | 31.2 M, three older days, vendor view | `dbn/runs/dbn_L_old3d/...pt` | eb580bacb4cc | 128 | vendor view | 0.049 | bucket `sim/fits` |
| `dbn_L_dec3d` | 31.2 M, three December days, vendor view | `dbn/runs/dbn_L_dec3d/...pt` | de1664310e65 | 128 | vendor view | 0.045 | bucket `sim/fits` |

Conditional (overnight runs, still training when this was written). Each is evaluated ONLY IF
both `runs/<run>/<run>.pt` and `sim/fits/<run>.json` are in the bucket with a bucket time not
later than 2026-12-02 07:00 EST (12:00 UTC); otherwise it is not evaluated on the test day at
all, and the report says so. Their tilt is whatever `sim/fits/<run>.json` holds at that time.

| run | window | conditioning pack | sampler options (as on the validation day) |
|---|---:|---|---|
| `std_L_c2048_dec8` | 2,048 | Nasdaq file | defaults |
| `std_XXL_c2048_13d` | 2,048 | Nasdaq file | defaults |
| `std_XXL_c8192_13d` | 8,192 | Nasdaq file | `--context 4000`, attention cache 36 GB |

For EVERY run, four labels, each sampled and scored once:

| label | what |
|---|---|
| `<run>_seed0`, `<run>_seed1` | as trained, sampler seeds 0 and 1 |
| `<run>_tiltfit_seed0`, `<run>_tiltfit_seed1` | with the constant clock repair `--time-tilt <tilt>`, sampler seeds 0 and 1 |

Sampler options, the same for all (those of the validation day): 400 messages per rollout; the
start context is the default, half the model's window (64 for a window of 128, 1,024 for 2,048),
except 4,000 for the window of 8,192; `--cache-gb 16` (36 for the window of 8,192; it only
decides how many rollouts share a batch); `--threads 8`; GPU flavor h200; a rollout's random
numbers depend on (seed, its start) alone. "Vendor view" is the day's pack with the market-maker
field removed (`lobzip.scale.dbn.vendor_view`), as the two `dbn_` runs were conditioned on the
validation day; their rollouts are scored against the same real rows and the same floor as
everyone's.

Real-data labels on the test day, each scored once for all stocks:

| label | what |
|---|---|
| `real_next400` | the floor (section 4) |
| `real_as_generated` | the real continuation of every window, put through the same rollout-to-rows path as a model's: the zero point of the scale. (On the validation day this label exists for INTC only; here it is made for every stock. It is a check of the path, not a baseline of a model.) |

The small 24-stock baselines of experiment 12 (`S_v2`, `M_v2c_4x`) are not in the list and are
not run.

## 6. The comparisons, as questions, and the rule for each

Validation-day numbers that enter the rule (measured before this experiment, from
`data/sim12`): the **training-seed gap**, the difference between two training seeds of one
model (`ladder_XL_5d_2p` and `ladder_XL_5d_2p_s1`): 0.06 floors as trained, 0.02 repaired.

**The noise rule.** Two models, both as trained or both repaired, DIFFER only if the absolute
difference of their scores (section 4: floors, mean of two sampler seeds, test day) exceeds

    2 x max( sampler-seed gap of the one on the test day,
             sampler-seed gap of the other on the test day,
             the training-seed gap: 0.06 as trained, 0.02 repaired ).

The lower score is the better one. A difference that does not pass is reported as "no
difference by the rule", with the numbers. Each question is read twice, once on the as-trained
labels and once on the repaired labels, each with its own training-seed gap, and both readings
are reported.

- **(a) Is the score flat across sizes from 31 M up?** Models `ladder_L`, `ladder_XL`,
  `ladder_XXL`, `ladder_H` (window 128, whole market, five days). "Flat" = no pair of the four
  differs by the rule. If a pair differs, the pairs that do are named with their direction.
  (`ladder_M`, 7.6 M, is reported next to them; it is not part of the question.)
- **(b) Does the 2,048 window beat the 128 window at 7.6 M and at 31 M?** `ctx2048_M_5d_2p`
  against `ladder_M_5d_2p`; `ctx2048_L_5d_2p` against `ladder_L_5d_2p`. "Beats" = differs by
  the rule and is lower. Answered per size.
- **(c) Does the whole-market 31 M model beat the 24-stock 31 M model?** `ladder_L_5d_2p`
  against `data_L_panel_eqsteps`.
- **(d) Do three December days beat three older days on a day a month after December?**
  `dbn_L_dec3d` against `dbn_L_old3d` (both conditioned on the vendor view).
- **(e) Does the constant clock repair still improve the 400-message score, with fits made on
  train days?** Per model: the repair IMPROVES it if (score as trained) minus (score repaired)
  exceeds 2 x max(its sampler-seed gap as trained, its sampler-seed gap repaired, 0.06). Here
  the larger of the two training-seed gaps is used, because the pair is one as-trained and one
  repaired score. Reported: for each model the difference and whether it passes; and over the
  models of the main list, in how many the repair improves by the rule, in how many the
  repaired score is merely lower, and the mean difference.

Also read off, without a rule: the stocks and the number of starts per stock on the test day;
the floor's own `l1_mean` per stock on the test day next to the validation day's; every
model's validation score next to its test score; `real_as_generated`.

If the conditional runs are evaluated they are reported in the same table; no question above
depends on them.

## 7. Rules fixed now for things that can go wrong

1. **One evaluation per label.** No other seed, no other option, no second sampling of a label
   that has a score. All labels of the main list are started together, before any test-day score
   exists; scores are read only through `t17_table.py`.
2. **A job that fails for a technical reason** (machine lost, time limit, out of memory, a
   package that does not install, the bucket) is started again with identical arguments, and
   the report says so. A label whose rollouts are in the bucket (`DONE`) is never sampled again.
   If a sampling job runs out of GPU memory twice with the registered attention cache, the
   cache is halved (that changes only which rollouts share a batch) and it is written under
   DEVIATIONS.
3. **A stock that is absent from the test day's file, fails the stream checks, or has fewer
   than 900 rows in the span** has no windows and is left out for every label; scores are then
   means over the remaining stocks, and the validation scores are given over the same stocks
   next to the 17-stock ones.
4. **A stock with fewer than 200 windows** keeps what the rule gives it and stays in the mean;
   the report names it.
5. **A window with too little history.** If a window has fewer real messages before it than a
   model's start context needs (context + 1), that window is started with all the real
   messages it has, for that model; all other windows are unaffected. The rollouts' own record
   counts such windows and the report names them.
6. **A stock that cannot be converted or scored for a label** (after one identical retry): the
   label's score is the mean over the stocks that scored, the comparison it enters is made over
   the stocks both models have, and it is written under DEVIATIONS.
7. **The registered tilt must equal the tilt in `sim/fits/<run>.json`** where that file
   exists; the sampling job stops otherwise.
8. Anything else that forces a departure is written under DEVIATIONS with the reason and the
   time, before the affected number is looked at where that is possible.

## 8. Secondary: bits per message on INTC's whole test day

Only if it costs nothing to the above (it runs at the end of each sampling job; if it fails,
it is reported as failed and not chased). For each run of section 5: the ideal codelength of
INTC's whole day 2020-01-30 with frozen weights, the arithmetic with which experiment 08
scores a finished run on INTC's validation day (`t17_bits.py`: bf16, the model's own window
policy, raw bits added), from the same pack the rollouts are conditioned on (vendor view for
the `dbn_` runs). Reported next to the validation number stored in each checkpoint. No rule,
no comparison: a number per model.

## 9. Code

`experiments/17_test_day/` holds this experiment's own copies; no shared file is changed.

| file | copy of | what differs |
|---|---|---|
| `t17_prep.py` | experiment 12's `make_pack.py` / `make_cloud_bundle.py`, `make_starts.py`, `make_score_bundle.py`; experiment 13's `vendor_view_packs.py` | the day is an argument; no guard; one path for all stocks; runs in the cloud; also writes the real continuation in rollout form |
| `t17_fetch.py` | `job.py fetch` of experiment 08 | one day, into `test17/raw/`, no guard |
| `t17_sample.py` | experiment 12's `cloud_sample.py` | `--date`; rule 5 of section 7 |
| `t17_remote_score.py` | experiment 12's `remote_score.py` | the day comes from the bundle; `real_next400` is scored from the bundle's csv files |
| `lobster.py` | experiment 12's `lobster.py` | nothing (same SHA-256) |
| `t17_gpu.sh`, `t17_score.sh`, `t17_prep.sh` | experiment 08's `remote_eval.sh`, `remote_score.sh` | paths under `test17/`; the tilt is given, never fitted |
| `t17_bits.py` | the end of `job.py train` (INTC, whole day, bf16) | one stock from a pack |
| `t17_compare.py`, `t17_rollcmp.py`, `t17_valcheck.py` | new | the proof on the validation day |
| `t17_run.sh`, `t17_table.py`, `t17_jobs.py`, `registered.json` | new | the laptop's driver, the tables, the job log, the list of section 5 as data |

The code runs from the bucket folder `code_test17/`: the laptop's `lobzip/` (equal to the
bucket's `code/lobzip` except `scale/dbn.py`, which equals `code_dbn`'s), experiment 08's
`requirements.txt`, and this folder. `SHIPPED.sha256` has the hash of every shipped file; the
SHA-256 of that list, as shipped for the test day, is
`ab1c7766f32e7b338b5014826b440255daf68ce2211488607e3acdc29d13ac34`.

## 10. What the report will contain

The time of this preregistration, the result of section 12 and the time of the first
test-day read; the facts of the test day (stocks, starts per stock, floor per stock against the
validation day's); one table with every registered model's validation and test scores, as
trained and repaired, with the test-day sampler-seed gaps, and the bits if done; the answers
to (a) to (e) by the rule, each in one sentence from the numbers; deviations, failed and rerun
jobs, and anything a listener must be told; the command for the conditional runs, dollars,
job ids, files.

## 11. Sealing

The session that runs this experiment is the only reader. Test-day files stay in the folders
of section 3. No other experiment's driver is given a path into `test17/`.

## 12. The proof on the validation day (filled in before the first test-day read)

The whole path of this folder, pointed at 2019-12-30, must reproduce what exists: the pack,
the vendor-view pack, the starts of the existing bundle, the real rows of the score bundle,
the floor, and the scores of existing labels sampled with the same checkpoint, seed and
options (identical rollout arrays, or the same score to rounding). Run in the cloud on
2026-12-01 between 20:46 and 21:15 EST (13 jobs, `JOBS.md`); every number below is in
`VALCHECK.md` and `valcheck.json`. Nothing of the test day was involved.

| what | result |
|---|---|
| the raw file, fetched from Nasdaq by `t17_fetch.py` (the way the test day's will be) | 3,524,013,057 bytes; size, SHA-256 and MD5 equal `raw_checksums.json` |
| the pack of the 17 stocks made from it | SHA-256 equal to the existing bundle's (`9cfd34ae...`); every column of every stream equal |
| the vendor-view pack | SHA-256 equal to the existing one's (`386b64b3...`); every stream equal |
| the starts | every field of all 3,085 windows of the 17 stocks equal to the existing bundle's |
| the score bundle's streams and real rows | streams equal; 11,940 of 12,340 csv files byte for byte equal; the other 400 are INTC's message files, which differ in the order-id column only, ids one to one (this path renumbers INTC's ids like every other stock's; the existing files carry the exchange's) |
| the floor sample's files | 5,770 of 5,770 csv files of the 16 stocks other than INTC have the SHA-256 of the laptop's files |
| `real_next400`, scored by this path | the 23 L1 values of all 17 stocks, INTC included, exactly equal to the existing scores (one confidence bound of one W1 value differs in the 17th digit: the existing score was computed on the laptop, this one in the cloud) |
| `real_as_generated`, INTC | exactly equal to the existing score |
| `ctx2048_L_5d_2p_seed0` | rollouts identical, array for array, in 17 of 17 stocks; every score value equal; 2.1098 floors, as existing |
| `ctx2048_L_5d_2p_tiltfit_seed1` | rollouts identical in 17 of 17; every value equal; 1.9787, as existing |
| `dbn_L_dec3d_seed0` (vendor view) | rollouts identical in 17 of 17; every value equal; 2.2270, as existing |
| `dbn_L_dec3d_tiltfit_seed1` (vendor view) | rollouts identical in 17 of 17; every value equal; 2.1196, as existing |
| `ladder_L_5d_2p_tiltfit_seed0` | rollouts identical in 17 of 17; every L1 value equal (one W1 value of one stock differs in the 17th digit, laptop against cloud); 2.1301, as existing |
| `ladder_L_5d_2p_seed0` | NOT identical: the existing rollouts were sampled on another GPU type (a100-large; this experiment samples on h200, like the five labels above). Identical in 3 of 17 stocks; in the other 14, 1 to 7 of 200 rollouts differ from some message on. 2.2454 floors against the existing 2.2496 |
| bits per message, INTC, whole day (`ladder_L_5d_2p`, `ctx2048_L_5d_2p`, `dbn_L_dec3d`) | 23.4556, 23.1617, 22.957: each equal to the number stored in the checkpoint |

Read: the path reproduces the existing data files exactly, and the existing scores exactly
wherever the existing rollouts came from the same GPU type; the same checkpoint, seed and
options on another GPU type give a few different rollouts and a score 0.004 floors away, which
is the size of difference to expect between a validation-day label sampled on the other type
and its test-day counterpart for that reason alone. Where the validation-day labels of the
main list were sampled, by the jobs' own records: `ladder_M_5d_2p` and `ladder_L_5d_2p` as
trained on a100-large; `ladder_M_5d_2p` repaired on the laptop's CPU; `ladder_L_5d_2p` and
`ladder_XL_5d_2p` repaired, and all four labels of `ladder_XXL`, `ladder_H`, `ctx2048_M`,
`ctx2048_L`, `data_L_panel_eqsteps`, `dbn_L_old3d` and `dbn_L_dec3d` on h200; for
`ladder_XL_5d_2p` as trained no job record was found in the logs (not known).

Code after the proof's sampling and scoring jobs: `t17_prep.py` was changed once (a stock whose
stream the converter cannot follow is left out by rule 3 of section 7 instead of stopping the
job) and `t17_prep.sh` got the switches of the proof; the prep was then run again on the
validation day with that final code and with the fetch from Nasdaq, and compared again: the
first six rows of the table are from that second run (job `6b0f7e0f6c5d61fff194bd30`). The
files that sample, convert, score and compute bits (`t17_gpu.sh`, `t17_sample.py`,
`t17_score.sh`, `t17_remote_score.py`, `t17_bits.py`, `lobster.py`, `lobzip/`) have the hashes
they had in the proof (`SHIPPED_at_proof_2051.sha256` against `SHIPPED.sha256`).

**The proof passed. This file is frozen as of 2026-12-01 21:16 EST (first frozen at 21:15; one sentence
above, on which GPU type sampled which validation-day label, was then checked against the job
records and corrected before anything of the test day was read). The first test-day read (the
job that fetches the raw file) is started after this line was written, and its time is the
first line of `ACCESS_LOG.md`.**

## DEVIATIONS

(none at the time of the freeze)

**D1, written 2026-12-01 21:42 EST, before any test-day score of any label was read.** The sampling job of
`data_L_panel_eqsteps` (job `6b0f81846c5d61fff194c6ac`) sampled three of its four labels and
stopped in the fourth, `data_L_panel_eqsteps_tiltfit_seed1`, on the second stock (CSCO; INTC was
done) with the sampler's own error `sample: no valid message found, even as a forced add`: in
at least one CSCO rollout the model with the repair, seed 1, produced no message its book
accepts in 1,000 tries (50 free tries, then 950 forced to a plain add). That is not a technical
failure of a machine, and no rule of section 7 names it exactly; rule 6 (a stock that cannot be
converted or scored for a label) is the nearest and is applied to it:
1. one retry with identical arguments (the three finished labels are skipped);
2. if it stops the same way, CSCO is left out FOR THAT LABEL: the label's other 16 stocks are
   sampled with the same arguments and `--symbols` naming them (a stock's rollouts do not depend
   on another stock's), the label is scored on 16 stocks, and every comparison that the
   repaired `data_L_panel_eqsteps` enters, (c) repaired and its line of (e), is made over those
   16 stocks for both sides and both seeds; the 17-stock numbers that exist are shown next to
   them. `t17_gpu.sh` gets an optional `SYMBOLS` variable for this (unset, the script does what
   it did); `t17_table.py` gets the common-stocks arithmetic;
3. the report says that this model with the repair could not continue one start.
The same is done for any other label that stops this way.

**D1, continued, 2026-12-01 21:54 EST.** The retry with identical arguments (job `6b0f878e54072e8b717662f2`, 21:50; the
code in the bucket unchanged) stopped at the same place with the same error: INTC sampled with
the same count of rejected draws (3,404), then CSCO failed. So step 2 applies. `t17_gpu.sh` was
given the optional `SYMBOLS` variable (one line of the sampler call; shipped at 21:54 after the
last sampling job of the main list had ended; `SHIPPED_at_test_start.sha256` is the list the
main list ran with, the one whose hash section 9 records) and the label's other 16 stocks were
sampled by job `6b0f88656c5d61fff194d3fa`, started by hand with the driver's arguments plus
`SYMBOLS` (the driver had no such argument yet). No other label of the main list stopped.
Result: the 16 stocks sampled (two forced adds), the label was scored on 16 stocks, and
`t17_table.py` (changed at 21:45, before any score was read: every comparison is made over the
stocks all its labels have; its self-test on the existing validation scores gives the numbers
it gave before the change) reports (c) repaired and the model's line of (e) without CSCO.

**D2, written 2026-12-01 22:26 EST. Two technical events, no effect on any number.**
1. A bucket-listing call of the driver (`hf buckets list`, for `ctx2048_L_5d_2p_seed0`) hung
   from 21:59 to 22:10 and was killed by pid; the driver then took the label for missing and
   scored the run's other three labels. The label's rollouts were in the bucket (`DONE`); its
   scoring job (`6b0f8c416c5d61fff194dd07`) was started by hand with the driver's arguments. It
   was scored once.
2. After the main list had run, the laptop's driver `t17_run.sh` was changed (time limits and
   a retry around the provider's command line calls, the `SYMBOLS` argument, six hours for the
   sampling jobs of the conditional runs). It starts and waits for jobs; nothing in it computes
   a number. The code in the bucket that samples, converts and scores is the list of
   `SHIPPED_at_test_start.sha256` except the one line of `t17_gpu.sh` of D1.

**The scores were first read at 22:24 EST on 2026-12-01** (`t17_run.sh pull test`, then
`t17_table.py`), after all 42 labels of the main list were scored. Before that, of test-day
results, only job stage lines and two of the secondary bits numbers had been seen
(`ACCESS_LOG.md`).

## NOTES ADDED AFTER THE FREEZE (nothing above is changed; no rule is changed)

- **2026-12-01 21:29 EST: section 2 was incomplete.** Found while the sampling jobs ran, before any test-day
  score was read. Besides the bits-per-message experiments of 17 to 19 November, the test day of
  ONE stock, INTC, was used for LOB-Bench scores before today, outside the scorecard of
  experiment 12: the course project (`~/projects/lob-fidelity`) scores its own simulators on
  2020-01-30 by its specification (200 windows, 100 rows of context, 400 generated: the window
  design the scorecard took over), and experiment 10 of this project (2026-11-21 to 11-24,
  `experiments/10_three_rulers`) read those test-day scores and the real-against-real pairs of
  days that include 2020-01-30. The defect of the custom statistic `returns` (one of the 23)
  was found there, among others on test-day values, and its repair (2026-12-01 05:30, in the
  wrapper's `custom_scores.py`, which this experiment takes over unchanged) was made knowing how
  the statistic behaves on INTC's test day. No model of section 5 and no choice between them was
  involved, and none of the other 16 stocks. The report says this.
- **2026-12-01 22:44 EST: the conditional run `std_L_c2048_dec8` qualifies** (checkpoint 22:32:53, clock fit
  22:43:25 EST by the bucket's times) and is evaluated by `t17_run.sh conditional`, started
  22:44. Two facts about what is evaluated, read from the bucket before any of its test-day
  numbers existed, neither a change of the registration: (1) its clock fit, tilt 0.058, was made
  by the standard evaluation job on 2019-10-30, which is NOT one of this run's train days (it
  trained on eight December days only); the file's own text "fitted on a train day" is not true
  of this run. It is a day the model never saw and neither the validation nor the test day, and
  it is the value the validation-day labels of this run use. (2) the run trained on vendor
  data, which has no market-maker field, and is conditioned on the Nasdaq-file packs, which have
  it, on the validation day and therefore here. The other two conditional runs did not exist
  yet at that time.
