# 13 dbn days: eight December 2019 days from a market-data vendor

## Question

Nasdaq publishes only a few full sample days. Can more training days be obtained from a vendor and turned
into exactly the same message stream? And does training on days next to the validation day help?

## What was done

**The days.** Eight trading days of December 2019 were obtained from the vendor Databento (dataset
`XNAS.ITCH`, schema `MBO`, binary format DBN): 16, 17, 18, 19, 20, 23, 26 and 27 December. Together they
hold 1,844,504,466 messages for the same list of 8,607 symbols as the Nasdaq sample days
(`runs/prep_u9013.json`, key `days`, entries with `source: dbn`).

| day | symbols with a stream | messages |
|---|---:|---:|
| 2019-12-16 | 8,479 | 257,358,404 |
| 2019-12-17 | 8,470 | 262,521,914 |
| 2019-12-18 | 8,467 | 214,691,871 |
| 2019-12-19 | 8,455 | 241,069,024 |
| 2019-12-20 | 8,451 | 260,472,669 |
| 2019-12-23 | 8,442 | 218,621,584 |
| 2019-12-26 | 8,440 | 170,619,650 |
| 2019-12-27 | 8,435 | 219,149,350 |

No symbol failed to convert on any of the eight days (`failed` is empty for each day). The symbols without
a stream had no instrument on that day.

**The conversion.** The vendor does not hand out ITCH messages. It turns each message into one to three
order-by-order records: an add is one Add record, a delete or partial cancel one Cancel record, an
execution a Trade, a Fill and a Cancel record, a replace a Cancel and an Add record. Records made from one
message share a sequence number. `lobzip/scale/dbn.py` groups the records by sequence number and rebuilds
the message. Side, price and remaining shares of the order a Cancel or Fill refers to are taken from the
project's own order book, as the ITCH parser does. `convert.py` is the command line for one day and writes
the same two pack files the training pipeline reads from a Nasdaq file.

One piece of information is lost. The vendor drops the market participant id of attributed quotes, so an
attributed add (ITCH type F) becomes a plain add. A day parsed from Nasdaq's own file can be reduced to
what the vendor keeps (`lobzip.scale.dbn.vendor_view`, command line `vendor_view_packs.py`). This is
called the vendor view below.

**The validation of the converter.** The validation day 2019-12-30 exists in both forms. `validate.py`
converted the vendor's records of three stocks on that day and compared the result, row by row, with the
stream parsed from Nasdaq's file in vendor view, and then compared the tokens.

**The training runs.** Two runs test the days themselves: `dbn_L_dec3d` (23, 26 and 27 December) against
`dbn_L_old3d` (30 July, 30 August and 30 October 2019, in vendor view). Both are the 31.2 million
parameter model with the 128-message window, the same number of training steps and the same number of
messages trained on (`runs/hf/<run>/config.json`). Both were scored on the 17-stock scorecard of
experiment 12 with the conditioning data in vendor view. Later runs use all eight days:
`std_L_c2048_dec8` (31.2 million parameters, window of 2,048 messages, the eight December days only) and
`std_XXL_c2048_13d` and `std_XXL_c8192_13d` (215.8 million parameters, the five Nasdaq days plus the eight
vendor days). Their stored files are under `experiments/08_scale_up/runs/hf/runs/`.

## Results

**The converter is exact apart from the dropped attribution** (`runs/validate_<SYMBOL>_2019-12-30.json`;
keys `file_counts.records_of_the_symbol`, `streams`, `documented_differences.attribution`, `tokens`,
`verdict`).

| stock | vendor records | messages, Nasdaq file | messages, converted | rows that differ | attributed adds the vendor drops | tokens (schema v1, schema v2) |
|---|---:|---:|---:|---:|---:|---|
| INTC | 831,633 | 749,489 | 749,489 | 0 | 1,401 | identical |
| SIRI | 74,899 | 69,941 | 69,941 | 0 | 446 | identical |
| BKNG | 104,469 | 74,731 | 74,731 | 0 | 356 | identical |

The verdict of each file is "identical apart from the documented differences". The eight assumptions about
the vendor's records that the converter rests on (S1 to S8 in `lobzip/scale/dbn.py`) are listed with their
outcome under the key `assumptions`.

**Days next to the validation day help on the validation day and not on the test day.** Scores are in
floors: the LOB-Bench distance of the model's 400-message rollouts from the real data, divided by the
distance of a second real sample, averaged over 17 stocks and two sampler seeds. Lower is better. Bits per
message is the ideal code length on Intel's whole day.

| run | training messages | bits, validation day | floors, validation day | floors, test day | bits, test day |
|---|---:|---:|---:|---:|---:|
| `dbn_L_old3d` (three older days) | 863,806,663 | 23.5952 | 2.349 | 2.341 | 23.1525 |
| `dbn_L_dec3d` (three December days) | 608,390,584 | 22.9570 | 2.228 | 2.472 | 22.9819 |

Sources: training messages and validation bits in `runs/hf/<run>/result.json` (`train_messages`,
`val.all.total`); the other columns in `experiments/17_test_day/results.json`
(`models.<run>.as_trained.validation_score`, `.score`, `models.<run>.bits_intc.bpm`). The validation-day
scores per stock are in `experiments/12_sim_scorecard/results.json` under
`by_symbol.<stock>.scores.dbn_L_*`.

- On the validation day (30 December 2019) the December model is 0.64 bits lower and 0.121 floors lower.
  The scorecard does not call gaps under 0.12 floors a difference, so this is a narrow difference.
- On the test day (30 January 2020) the order is reversed, also narrowly: the older-days model is 0.131
  floors lower, against a pre-registered threshold of 0.120 (`experiments/17_test_day/RESULTS.md`,
  question (d)). The December model still needs fewer bits on the test day.
- With the clock repair the picture is the same: 2.180 and 2.129 on the validation day, 2.289 and 2.410 on
  the test day (`models.<run>.repaired`).
- The model trained on all eight December days with the long window, `std_L_c2048_dec8`, scores 1.993 on
  the validation day and 2.115 on the test day (same file). The five-day model with the same window scores
  2.106 and 2.167.

The three December days and the validation day lie in one holiday fortnight; the test day is an ordinary
day a month later. The gain on the validation day did not carry over to it. Two days cannot separate
nearness in time from a holiday regime.

Caveats.

- The comparison is not clean. The December days are thinner, so with the same number of training steps
  the December run passes over its data 2.0 times and the older-days run 1.41 times (`passes_over_data` in
  `result.json`). The symbol list was fixed from the older days.
- Both runs and their conditioning data are in vendor view, so their bits are not comparable with the bits
  of the models trained on Nasdaq files.
- The vendor's files of the two Fridays, 20 and 27 December, end just before 20:00 and lack the
  end-of-day delete messages that Nasdaq's own files carry. Nothing was added to close the books.
- Each day is one sample. Each run was trained once.

## Files

| file | what it is |
|---|---|
| `convert.py` | one day of vendor records to the pack files of the training pipeline |
| `validate.py` | the vendor's records of one stock on one day against the stream from Nasdaq's file |
| `vendor_view_packs.py` | packs made from Nasdaq files, reduced to the vendor view |
| `fit_bundle_day.py` | the inputs of the clock-repair fit for another training day (used for the December run) |
| `fetch.py` | orders and downloads days from the vendor; prints the vendor's quote first and buys only with `--yes` |
| `sizes.py` | counts records, messages and bytes of a vendor file |
| `requirements-dbn.txt` | the packages these scripts need, with the vendor's client |
| `runs/validate_*.json` | the three validation reports |
| `runs/prep_u9013.json` | symbols and messages of all thirteen training days and the validation day |
| `runs/hf/dbn_L_dec3d/`, `runs/hf/dbn_L_old3d/` | configuration, training curve and final result of the two runs |

The converter itself is `lobzip/scale/dbn.py`; its tests are `tests/test_dbn.py`. The shell scripts that
drove the cloud jobs are not included.

## Run

With no data and no GPU, from the repository root, print the validation verdicts:

```
python -c "
import json
for s in ('INTC', 'SIRI', 'BKNG'):
    r = json.load(open(f'experiments/13_dbn_days/runs/validate_{s}_2019-12-30.json'))
    print(s, r['streams']['reference_rows'], r['streams']['converted_rows'], r['streams']['identical'], r['documented_differences']['attribution'], r['verdict'])"
```

The rest needs vendor data, which is not in this repository.

- `fetch.py --date 2019-12-30 --symbols INTC --out data/dbn` prints the vendor's quote and stops; with
  `--yes` it downloads. It needs a Databento account. The key is read from the environment variable
  `DATABENTO_API_KEY` and from nowhere else.
- `validate.py --dbn FILE --symbol INTC --date 2019-12-30` needs the vendor file and the stream of the same
  stock parsed from Nasdaq's file (`data/streams/`, made by the pipeline of experiment 08).
- `convert.py --dbn FILE_OR_FOLDER --date 2019-12-23 --symbols ALL --out PREP_FOLDER` converts a whole day
  in 2 to 3 GB of memory.
- Training on the converted days uses the scripts of experiment 08 and needs a GPU.

Every script that takes a date refuses the test day.
