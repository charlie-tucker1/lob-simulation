# 17 test day: the one pre-registered evaluation on 2020-01-30

## Question

Every comparison of the talk was first made on one validation day, 2019-12-30, and many choices were made
by looking at that day. Do the findings hold on a day that no model and no choice had seen? The test day,
2020-01-30, was opened once for a list of models and a set of rules that were written down beforehand.

## Terms

- **Scorecard**: 17 stocks, up to 200 starting moments per stock, 400 generated messages per start,
  23 LOB-Bench statistics, two sampler seeds (experiment 12).
- **Floor**: the LOB-Bench distance of a second real sample of the same stock and day. A model's score is
  its distance divided by that of the floor, averaged over the stocks. A perfect simulator scores 1.
  Lower is better.
- **Bits per message**: the ideal code length of a message under the model, on Intel's whole day.
- **As trained / repaired**: without and with the clock repair. The repair is one constant ("tilt") added
  to the model's time-gap distribution. It was fitted earlier on a training day and is a repair for the
  first 400 messages of a rollout.

## What was fixed before the day was opened

`PREREGISTRATION.md` was frozen on 2026-12-01 at 21:16 EST. The first command that read test-day data
started at 21:17 (first line of `ACCESS_LOG.md`). The frozen part states:

- **The models** (section 5, also `registered.json`): ten finished models, each with the first 12 hex digits
  of its checkpoint's SHA-256 and the clock-repair value it already had. They are the five sizes of the
  whole-market ladder with the 128-message window (`ladder_M`, `_L`, `_XL`, `_XXL`, `_H`: 7.6, 31.2, 94.8,
  215.8 and 412.9 million parameters), the 2,048-message window at 7.6 and 31.2 million (`ctx2048_M`,
  `ctx2048_L`), the 31.2 million model trained on 24 stocks (`data_L_panel_eqsteps`), and the two models
  trained on three older days and on three December days of the vendor feed (`dbn_L_old3d`, `dbn_L_dec3d`,
  experiment 13). Three runs that were still training were listed as conditional: each would be evaluated
  only if its checkpoint and its clock fit existed by 07:00 EST on 2026-12-02.
- **The labels** (section 5): four per model, sampler seeds 0 and 1, as trained and repaired, each sampled
  and scored once.
- **The scorecard** (section 4): the same rule for starting moments, the same sampler options and the same
  LOB-Bench statistics as on the validation day, with the floor measured on the test day itself.
- **The questions and the noise rule** (section 6): two scores differ only if their gap exceeds twice the
  largest of the two sampler-seed gaps on the test day and the training-seed gap (0.06 floors as trained,
  0.02 repaired). So the threshold is at least 0.12 floors as trained.
- **What to do when something fails** (section 7), and the secondary measurement of bits per message on
  Intel (section 8).
- **A proof on the validation day** (section 12, `VALCHECK.md`, `valcheck.json`): the whole path of this
  folder, pointed at 2019-12-30, reproduced the existing data files exactly and the existing scores exactly
  for five of six labels. The sixth had been sampled on another GPU type and came out 0.004 floors away
  (2.2454 against 2.2496).

Frozen hashes: `FROZEN.sha256` holds the SHA-256 of the pre-registration at the freeze and of its part above
the heading `## DEVIATIONS`. `SHIPPED_at_test_start.sha256` lists the hash of every code file the main list
ran with; the hash of that list is written in section 9 of the pre-registration. `SHIPPED_at_proof_2051.sha256`
is the list at the validation-day proof and `SHIPPED.sha256` the list after deviation D1.

## What was run

All jobs ran in the cloud; the raw file of the day was never on the laptop. One job fetched the day from
Nasdaq, checked its size and checksums and packed the 17 stocks. Ten GPU jobs, one per model, sampled the
four labels of each model. CPU jobs converted the rollouts to rows and scored them with LOB-Bench. The scores were first
read at 22:24, after all 42 labels of the main list were scored (40 model labels and two real-data labels).
One conditional run, `std_L_c2048_dec8`, qualified and was evaluated afterwards (`CONDITIONAL.txt`).
`ACCESS_LOG.md` lists every command that read test-day data.

Deviations (written into `PREREGISTRATION.md` when they happened): D1, the 24-stock model with the repair,
seed 1, could not continue one start of CSCO, so that label is scored on 16 stocks and the comparisons it
enters are made over those 16 stocks. D2, one hung storage call and a change of the laptop's driver, with
no effect on a number.

## Results

All numbers are in `results.json` and, as tables, in `RESULTS.md`. Scores are floors on the test day, mean
of two sampler seeds (`models.<run>.as_trained.score`, `models.<run>.repaired.score`); the validation
columns are the existing validation-day scores (`...validation_score`). Bits are
`models.<run>.bits_intc.bpm` and `...validation_bpm_stored_in_the_checkpoint`.

| run | as trained, validation | as trained, test | repaired, validation | repaired, test | bits, validation | bits, test |
|---|---:|---:|---:|---:|---:|---:|
| `ladder_M_5d_2p` | 2.493 | 2.514 | 2.370 | 2.404 | 23.9415 | 23.5816 |
| `ladder_L_5d_2p` | 2.242 | 2.289 | 2.132 | 2.250 | 23.4556 | 23.1813 |
| `ladder_XL_5d_2p` | 2.348 | 2.324 | 2.116 | 2.232 | 23.2916 | 22.9183 |
| `ladder_XXL_5d_2p` | 2.232 | 2.236 | 2.058 | 2.202 | 23.1888 | 22.8389 |
| `ladder_H_5d_2p` | 2.293 | 2.290 | 2.068 | 2.213 | 23.0922 | 22.7810 |
| `ctx2048_M_5d_2p` | 2.226 | 2.259 | 2.054 | 2.136 | 23.7838 | 23.3730 |
| `ctx2048_L_5d_2p` | 2.106 | 2.167 | 1.983 | 2.104 | 23.1617 | 22.8429 |
| `data_L_panel_eqsteps` | 2.686 | 2.637 | 2.541 | 2.608 (16 stocks) | 24.3401 | 23.4570 |
| `dbn_L_old3d` | 2.349 | 2.341 | 2.180 | 2.289 | 23.5952 | 23.1525 |
| `dbn_L_dec3d` | 2.228 | 2.472 | 2.129 | 2.410 | 22.9570 | 22.9819 |
| `std_L_c2048_dec8` (conditional) | 1.993 | 2.115 | 1.874 | 2.091 | 22.7185 | 22.6598 |

The registered questions, answered by the registered rule (`results.json` key `questions`, `RESULTS.md`
section 3):

| question | test day | by the rule |
|---|---|---|
| Bits fall with size (secondary, no rule) | 23.58, 23.18, 22.92, 22.84, 22.78 from 7.6 to 412.9 million | same order as on the validation day |
| (a) Is the score flat from 31 to 413 million? | 2.289, 2.324, 2.236, 2.290; range 0.088, threshold 0.120 | flat, as trained and repaired |
| (b) Window of 2,048 against 128 | 7.6 million: 2.514 to 2.259. 31 million: 2.289 to 2.167, difference 0.122, threshold 0.120 | the long window is better at both sizes; at 31 million narrowly |
| (c) Whole market against 24 stocks, 31 million | 2.637 to 2.289 | the whole-market model is better |
| (d) Three December days against three older days | 2.341 (older) and 2.472 (December); difference 0.131, threshold 0.120 | the older days are better, narrowly. On the validation day it was the other way round (2.349 and 2.228) |
| (e) Does the clock repair still improve the score? | repaired score lower for 10 of 10 models; mean gain 0.071; passes the rule for 1 of 10 | the gain is smaller than on the validation day, where the mean over the same ten models is 0.157 (from the validation columns above) |

What held: bits fall with model size; the score is flat from 31 million parameters up; the whole market
beats 24 stocks; the longer window beats the short one. What did not hold: training on December days,
which looked better on the December validation day, is worse on the test day; and the clock repair is
worth about half of its validation-day gain (0.071 against 0.157). No model is under two floors on the test day. The lowest
score of a five-day model is 2.167 as trained and 2.104 repaired (`ctx2048_L_5d_2p`). The conditional
December-days model with the long window scores 2.115 and 2.091. Its differences from `ctx2048_L_5d_2p`
(0.052 and 0.013) are under the thresholds of the rule, so the two are level.

Caveats.

- This is one day. It is one sample, as the validation day is.
- The test day had been read earlier by other parts of the project, as section 2 and the first note of the
  pre-registration state: the compression experiments 00 to 07 measured bits per message on the 24 panel
  stocks of this day, and the first version of the project scored its one-stock models on Intel's test day.
  For simulation scores of the models listed here, and for the eight stocks outside the 24-stock panel,
  this was the first reading.
- `std_L_c2048_dec8`: its clock-repair value (0.058) was fitted on 2019-10-30, which is not one of its
  training days, and it was trained on vendor data but conditioned on the Nasdaq-file packs (note of 22:44
  in the pre-registration).

## What was not run on the test day

Only the models of `registered.json` were evaluated. Not run: the clock controller of experiment 14, any
rollout longer than 400 messages, the models with a pace input (experiment 15), the two conditional runs
that did not qualify (`std_XXL_c2048_13d` and `std_XXL_c8192_13d`, so no checkpoint of an unfinished run
was evaluated), the second training seed at 94.8 million, the windows of 512 and 8,192 messages, and the
small 24-stock baselines of experiment 12.

## Files

| file | what it is |
|---|---|
| `PREREGISTRATION.md` | the pre-registration, its deviations and the notes added after the freeze. A record: unchanged |
| `registered.json` | the registered models as data |
| `FROZEN.sha256`, `SHIPPED*.sha256` | the frozen hashes (see above) |
| `ACCESS_LOG.md` | every command that read test-day data, with its time. A record: unchanged |
| `CONDITIONAL.txt` | which conditional runs qualified, by the storage times of their files |
| `RESULTS.md`, `results.json` | the results |
| `VALCHECK.md`, `valcheck.json` | the proof on the validation day |
| `RESULTS_selftest.md`, `results_selftest.json` | the table script run on the existing validation-day scores, as a self-test |
| `t17_run.sh` | the driver: starts the cloud jobs, waits, copies score files |
| `t17_fetch.py`, `t17_prep.py`, `t17_prep.sh`, `requirements-prep.txt` | fetch the raw file, pack the 17 stocks, make starts and score bundle |
| `t17_gpu.sh`, `t17_sample.py`, `t17_bits.py` | sample the four labels of one model; bits per message on Intel |
| `t17_score.sh`, `t17_remote_score.py`, `lobster.py` | convert rollouts to rows and score them; `lobster.py` is identical to experiment 12's |
| `t17_table.py` | makes `RESULTS.md` and `results.json` from the score files |
| `t17_compare.py`, `t17_rollcmp.py`, `t17_valcheck.py` | the comparisons of the validation-day proof |

Changes made for this repository on 3 December 2026. The pre-registration and the access log are as they
were. The job list with cost estimates (`JOBS.md`, `jobs.tsv`, `t17_jobs.py`), which the pre-registration
mentions, is not included. The name of the private storage bucket was replaced by a placeholder in
`t17_run.sh` (now read from the variable `HF_BUCKET`) and in a comment of `t17_gpu.sh`, `t17_prep.sh` and
`t17_score.sh`, and the driver's sub-command for the job list was removed. These four scripts therefore no
longer have the hashes of the `SHIPPED` lists. The lists record the files as they ran on 1 December; any
file of this repository that has since received a header line or the removal of a storage name differs
from its listed hash for that reason. `t17_table.py` and `t17_run.sh` already differed from the
lists: both run on the laptop and were last changed at 22:27 on 1 December (the driver: deviation D2; the
table script: reading the validation-day scores of a conditional run from a second location). The
pre-registration calls the first version of the project `~/projects/lob-fidelity`; here it is
`first_version/`.

## Run

From the repository root, with no data and no GPU.

Check that the frozen part of the pre-registration is the text that was frozen (prints the second hash of
`FROZEN.sha256`), and the hash of the code list named in its section 9:

```
python -c "
import hashlib
t = open('experiments/17_test_day/PREREGISTRATION.md', 'rb').read()
print(hashlib.sha256(t[:t.index(b'## DEVIATIONS')].rstrip() + b'\n').hexdigest())"
sha256sum experiments/17_test_day/SHIPPED_at_test_start.sha256
```

Print every model's scores and the mean gain of the repair on both days from `results.json`:

```
python -c "
import json
r = json.load(open('experiments/17_test_day/results.json'))
gains = []
for name, m in r['models'].items():
    a, p = m['as_trained'], m['repaired']
    if 'score' not in a:
        print(name, 'not evaluated'); continue
    print(name, round(a['score'], 3), round(p['score'], 3), round(a['validation_score'], 3), round(p['validation_score'], 3), m['bits_intc']['bpm'])
    if not m['conditional']:
        gains.append(a['validation_score'] - p['validation_score'])
print('mean gain, test day', round(r['questions']['e_clock_repair']['mean_as_trained_minus_repaired'], 3))
print('mean gain, validation day', round(sum(gains) / len(gains), 3))"
```

The evaluation itself needs a GPU and remote storage and is not meant to be repeated: the test day was
opened once. For the record, it was run as `t17_run.sh ship`, `prep test`, `real test`,
`eval test <run> ...`, `conditional`, `pull test`, `table`, with `HF_BUCKET` set to a storage bucket that
holds the checkpoints, on Hugging Face Jobs (one H200 GPU per model for sampling, CPU machines for the
rest). `t17_table.py` needs the pulled score files under `data/test17/`, which are not in this repository.
