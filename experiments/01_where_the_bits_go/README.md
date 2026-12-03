# 01 where the bits go: the size of an exact order message, field by field

This is the first part of the compression side study of the talk (slide 6). The second part is
`experiments/02_lobzip_cm/`.

## Question

How many bits does an order-book message need when nothing is lost? How far do standard compressors get,
and which fields of the message hold the bits that remain?

## What was done

No learned model is used here. Everything is measured on a panel of 24 liquid symbols: the validation day
2019-12-30 (18,551,523 messages) and, once, this study's test day 2020-01-30 (32,272,082 messages).

- **Reference sizes.** The messages as native ITCH, as CSV, as packed records and as columns.
- **Standard compressors.** gzip, bzip2, xz, 7z PPMd and two settings of zstd on five representations of
  the same messages: CSV, packed rows, columns, columns with delta transforms, and columns rewritten
  relative to the order book (a price as its distance from the best quote, an order as its price level and
  place in the queue). Every size is a real file that was decompressed and compared (`baselines.py`,
  `verify_7z.py`).
- **A counting model.** For each field of a message, count how often each value followed each context so
  far that day, and code with those counts. Five rungs add context step by step: nothing, the earlier
  fields of the message, the previous messages, the coarse book state, the state of the referenced order.
  The top rung ("ladder4") is written as real files and decoded back exactly (`run_ladder.py`,
  `lobzip/budget/`).
- **The time gap.** The gap to the previous message is split into a zero flag, the octave (the position of
  its leading bit) and the mantissa bits below it. Each mantissa bit was tested against a fair coin
  (`run_analysis.py`, `run_time_extra.py`).

Terms. **Bits per message (bpm)** is the file size in bits divided by the number of messages. **Track A**
keeps the exchange's order ids; **Track B** relabels them, which loses nothing about the book. **Real
bytes** means a file was written and decoded; **ideal code length** is the sum of -log2 p under the model,
with no file.

## Results

All numbers are in `tables.md` (made by `report.py`) and in `results.json`.

**Reference rows** (`tables.md`, tables "T0 ... panel 2019-12-30 (validation)" and "T0 ... panel
2020-01-30 (test)"; bits per message):

| representation | validation day | test day |
|---|---:|---:|
| native ITCH messages | 225.176 | 225.906 |
| best standard compressor on CSV (xz) | 65.779 | 65.967 |
| best standard compressor on delta columns, with order ids | 49.382 | 49.006 |
| best standard compressor on book-relative columns, with order ids (Track A) | 36.845 | 36.536 |
| best standard compressor on book-relative columns (Track B) | 33.132 (xz) | 32.842 (7z PPMd) |
| counting model, top rung, real files decoded exactly (Track B) | 28.057 | 27.869 |

The talk quotes the test-day column: 225.9 bits for a native message and 32.84 for the best standard
compressor. On the test day only xz, 7z PPMd and bzip2 were run on all symbols; gzip and zstd were skipped
for time, and `tables.md` marks them "not run".

![reference rows](figures/reference_rows.png)

**The budget by field** (validation day, top rung, Track B; `tables.md` table "T7b ... panel 2019-12-30
(validation)", row "all"):

| total | time | type | side | price | size | which order | other |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 28.057 | 20.588 | 1.301 | 0.398 | 1.737 | 1.135 | 2.892 | 0.005 |

Almost three quarters of the message is its timestamp.

**The timestamp** (`tables.md` tables T4a to T4j). A time gap has 17.109 mantissa bits per message on
average. Of the 20.588 time bits, 3.606 are the octave, 7.704 are the top eight mantissa bits coded with
counts (a saving of 0.127 on 7.831 raw bits), and 9.279 are lower mantissa bits sent as they are (table
T4e, row "rung 4, fast"). Tested bit by bit against a fair coin, only the first few bits below the leading
one carry structure (table T4a). So the mantissa costs 7.704 + 9.279 = 16.98 bits: about 17 of the 28 bits
are low digits of the time gap that behave like coin flips, and what a model can learn sits in the other
11 bits.

![gaps under 2500 ns](figures/gaps_under_2500ns.png)

**Independent re-run.** A second implementation repeated the compressor measurements and tested the
timestamp claim another way (`validation_07.json`). It repeated 480 compressions; all 480 decompressed to
their input, and the 312 with a recorded counterpart had the recorded size (`section_2b.compressions`). On
five single symbol-days the unpredictable part of the time gap came out at 16.0 to 17.2 bits per message
(`section_4`, `noise_bpm`).

**One reading was corrected by that re-run.** Rewriting the messages relative to the book and compressing
the columns saves about 12.5 bits per message against the best delta columns at equal information (49.382
to 36.845 on the validation day). This gain does not need the book. A rewrite that keeps only a table of
live orders, with no price levels and no queues, lands within about 0.3 bits of the book-relative columns
on four symbol-days, on either side (`validation_07.json`, `section_2b.steps_bpm`,
`left_for_the_book_after_an_order_table`).

Caveats. One validation day and one test day, 24 liquid symbols. This study read 24 symbols of 2020-01-30,
which is also the test day of the simulator (see `experiments/17_test_day/README.md`). The counting model
was fixed before its test-day run, and the compressors have nothing to tune.

## Files

| file | what it is |
|---|---|
| `baselines.py`, `verify_7z.py` | reference sizes and the standard compressors; a second pass that decodes the 7z archives |
| `run_ladder.py`, `check_rungs.py`, `tune_limits.py` | the counting model: all rungs, the real files, the choice of its two forgetting limits on training days |
| `run_analysis.py`, `run_time_extra.py` | the time gap, the ways to name an order, the order ids |
| `report.py` | collects the measurements into `results.json` and `tables.md` |
| `make_figures.py`, `figures/` | the two figures |
| `results.json`, `tables.md` | every measured number |
| `time_extra_dev.json` | the short-gap counts the second figure is drawn from |
| `validation_07.json` | the numbers of the independent re-run |

The library code is `lobzip/budget/`. Changes made for this repository on 3 December 2026: one entry of
`results.json` that quoted a working log (`tuning`, the entry on dropped variants) was removed, with the
two lines of `report.py` that read it. No number was changed. The intermediate files that `report.py` reads
(the per-job outputs of the scripts above) are not included.

## Run

From the repository root, with no data: redraw the two figures from the stored JSON files (needs
matplotlib).

```
python experiments/01_where_the_bits_go/make_figures.py
```

The measurements need the message streams of the 24 symbols under `data/streams/`, built from the Nasdaq
sample files by `lobzip/data.py`, and the command-line tools gzip, bzip2, xz, zstd and 7z. No GPU.

```
E=experiments/01_where_the_bits_go
python $E/baselines.py dev 10       # reference sizes and compressors, validation day, 10 processes
python $E/run_ladder.py dev 12      # the counting model and its real files
python $E/run_analysis.py 8         # time, which order, ids
python $E/run_time_extra.py 4       # the zero-gap flag, the shortest gaps
python $E/tune_limits.py 6          # the two forgetting limits, training days only
python $E/check_rungs.py            # the lower rungs as real files on two symbol-days
python $E/verify_7z.py dev 4 canonB,canonA,delta
python $E/report.py                 # results.json and tables.md
```

The test-day runs were `run_ladder.py test 12` and `baselines.py test 20 xz-9e,7z-ppmd-o32-2g,bzip2-9`.
