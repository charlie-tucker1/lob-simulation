# 02 lobzip cm: a context-mixing codec for order-book messages

This is the second part of the compression side study of the talk (slide 6). The first part is
`experiments/01_where_the_bits_go/`.

## Question

How small can an exact order-message stream be made by a hand-built codec with no neural network, written
as real files that decode back to the identical messages? The answer is the reference that the neural
models of the talk are set against.

## What was done

`lobzip/cm/` is a lossless codec for the messages of one symbol on one day. It follows the context-mixing
recipe of the PAQ and lpaq compressors. In plain words:

1. **Binary decisions.** Each message is written as a sequence of yes/no decisions. The type takes up to
   six. The order that a delete, cancel, execution or replace refers to is found by offering a few likely
   orders one by one, and failing that by its side, its price level counted from the best quote, and its
   place in the queue. The time gap is a zero flag, the octave of the gap, the top four mantissa bits, and
   the remaining mantissa bits at one bit each. Price and size are asked the cheap questions first ("same
   as the last add?", "at the best quote?", "100 shares?").
2. **Many small adaptive predictors.** For each decision, many contexts each look up a cell in one
   hashed table: a probability with a use count. A context is a hash of some facts, such as the earlier
   fields of the message, the previous messages, the spread and the depth, the age and size of the
   referenced order, or the time of day.
3. **Logistic mixing.** The cell probabilities are turned into log-odds and combined by three mixers, each
   a weighted sum with a weight row chosen by a small context. A final mixer combines the three.
4. **Two SSE stages.** Two small tables correct the mixed probability (secondary symbol estimation).
5. **Arithmetic coding.** A binary arithmetic coder (`lobzip/ac.py`) writes the decision with the final
   probability p, at a cost of -log2 p bits. Then every cell, weight and table moves a little towards what
   happened.
6. **The order book as side information.** Encoder and decoder both replay the book with the same matching
   rules (`lobzip/book.py`), so the book before each message is known to both and is free to use as
   context. All arithmetic on the coding path is integer, so the decoder repeats the encoder exactly.

**Track A** is fully lossless: the decoder returns the stream with the exchange's order ids. **Track B**
relabels the order ids, which keeps every message and every book state. The numbers of the talk are
Track B.

The codec is run **cold**: the model starts empty on each symbol-day and learns while it codes, so nothing
but the decoder is needed to read a file. Two primed variants were also run (starting from tables learned
on the symbol's own training days, or on all 24 symbols' training days).

**The frozen configuration and the single test-day run.** The design was tuned on the validation day
2019-12-30 and on training days. `FROZEN.json` (written 2026-11-17 22:11) records the SHA-256 of the codec
files and its parameters (three first-layer mixers `nsel`, two SSE stages `napm`, four modelled mantissa
bits `mant`). `run.py` refuses the test day before that file exists and logs every invocation
that names it: `test_day_log.jsonl` has nine lines, from 22:35 on, and each symbol, track and variant of
2020-01-30 was encoded once and decoded once. Encoding and decoding are separate processes. After all
measurements, two of the frozen files were edited (an error path, and a clamp used only when sampling);
`POST_FREEZE_EDITS.json` records the edit and that all 456 compressed files of the experiment were decoded
again with the edited code, all exact. The files in `lobzip/cm/` are the edited ones.

## Results

All numbers are in `tables.md` (made by `report.py`) and in `results.json`. Bits per message (bpm), 24
symbols, whole days.

**Real files** (`tables.md`, "Headline" tables and "Cold round trips, every day"):

| | validation day 2019-12-30 | test day 2020-01-30 |
|---|---:|---:|
| messages | 18,551,523 | 32,272,082 |
| native ITCH messages | 225.176 | 225.906 |
| best standard compressor on book-relative columns (experiment 01) | 33.132 | 32.842 |
| counting model of experiment 01 | 28.057 | 27.869 |
| this codec, cold, Track B: bytes | 62,054,117 | 107,414,013 |
| this codec, cold, Track B: bpm | 26.760 | 26.627 |
| this codec, cold, Track A: bpm | 29.713 | 29.619 |
| files decoded back exactly | 24 of 24 | 24 of 24 |

**Where the bits are** (validation day, cold, Track B; `tables.md`, "Field groups, 2019-12-30, Track B,
cold", row "all messages"):

| total | time | type | side | price | size | which order | other |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 26.760 | 20.304 | 1.227 | 0.338 | 1.430 | 0.920 | 2.538 | 0.003 |

The timestamp is 20.30 of 26.76 bits, three quarters of the message. It splits into 3.39 bits for the zero
flag and the octave and 16.91 for the mantissa (`tables.md`, "Model fields of the full model", rows
`time.octave` 3.3895 and `time.mantissa` 16.9145). The mantissa behaves like coin flips: raw it is 17.109
bits per message, and coding its top m bits with an adaptive table saves at most 0.122 bits, at m = 6
(`time_bits.json`; `tables.md`, "Time gap"). So 26.76 - 16.91 = 9.85, about 10 bits per message, is the
part a model can still learn.

**What the contexts and the mixing buy** (validation day, ideal code length; `tables.md`, "Information
ladder: panel" and "Machinery ablation and sensitivities: panel"): no context 29.700; with the earlier
fields of the message 28.842; with the message history 27.222; with the price levels of the book 27.038;
with the queues and single orders 26.773; with everything 26.760. With every context but no mixing, taking
the single best context per field, 27.937; with one mixer 27.003; with the full mixing and SSE 26.760.

![information ladder](figures/ladder.png)

**Priming does not help much.** Starting from the symbol's own training days gives 26.739 on the
validation day and 26.620 on the test day. Starting from one model primed on all 24 symbols gives 26.799
and 26.665, worse than cold (`tables.md`, "Headline" tables). `figures/learning_curve.png` and
`figures/per_symbol.png` show the learning curve within a day and the result per symbol.

**Against the neural models of the talk.** On Intel's validation day the codec needs 24.943 bits per
message (`tables.md`, "Per symbol, 2019-12-30", row INTC, column "B cold"). The whole-market transformers
need 23.9415 at 7.6 million parameters and 23.0922 at 412.9 million on the same symbol-day
(`experiments/17_test_day/results.json`, `models.ladder_M_5d_2p.bits_intc` and
`models.ladder_H_5d_2p.bits_intc`, key `validation_bpm_stored_in_the_checkpoint`). The two are not the
same kind of number. The codec's is a real file that needs nothing but the decoder. The neural numbers
are computed code lengths, and the weights of the model are not counted.

**Independent re-run.** The compression numbers were reproduced by a second implementation of the checks:
every one of the 456 compressed files was decoded by a process that cannot open the original stream and
compared, 456 exact (`POST_FREEZE_EDITS.json`, `evidence_that_coding_is_unchanged`).

Caveats. 24 liquid symbols, one validation day and one test day. The test day of this study, 2020-01-30,
is also the test day of the simulator (see `experiments/17_test_day/README.md`). `tables.md` also holds a
sampling experiment (the decoder fed random bytes); it is not part of the talk.

## Files

| file | what it is |
|---|---|
| `run.py` | every measurement: encode, decode, the information ladder, the ablations, speed |
| `report.py` | collects the measurements into `results.json` and `tables.md` |
| `time_bits.py`, `time_bits.json` | how many mantissa bits of the time gap carry structure |
| `figures.py`, `figures/` | three figures drawn from `results.json` |
| `results.json`, `tables.md` | every measured number |
| `FROZEN.json` | the frozen design: file hashes and parameters, written before the test-day run |
| `test_day_log.jsonl` | every invocation of `run.py` that named the test day |
| `POST_FREEZE_EDITS.json` | the two edits made after the measurements, and the evidence that coding is unchanged |
| `universal_choice.json` | the rule, written beforehand, for the table size of the model primed on all symbols |
| `codelength_arrays.json` | a check that the saved per-message code lengths are complete |

The codec is `lobzip/cm/` (`model.py` the message model, `mix.py` the mixing, `codec.py` the file format),
with `lobzip/ac.py` and `lobzip/book.py`; its tests are `tests/test_cm.py`. The hashes in `FROZEN.json` and
`POST_FREEZE_EDITS.json` are of the files as they were on those dates; a header line added later changes
them. The compressed files, the saved model states and the per-message code lengths are not included.

## Run

From the repository root, with no data: redraw the three figures from `results.json` (needs matplotlib).

```
python experiments/02_lobzip_cm/figures.py
```

The measurements need the message streams of the 24 symbols under `data/streams/`, built from the Nasdaq
sample files by `lobzip/data.py`. No GPU; the whole experiment took about 32 process-hours of CPU
(`results.json`, `session.compute`).

```
E=experiments/02_lobzip_cm
python $E/run.py cold --dates 2019-12-30 --workers 14              # encode, write the files
python $E/run.py decode --acc cold --dates 2019-12-30 --workers 14 # decode in a separate process, compare
python $E/run.py ladder                                            # information ladder, validation day
python $E/run.py ablate --set machinery                            # mixing ablations
python $E/time_bits.py                                             # the mantissa test
python $E/report.py                                                # results.json and tables.md
```

One symbol-day by hand:

```python
from lobzip import cm, data
s = data.load_stream("INTC", "2019-12-30")
blob = cm.compress(s, track="B")       # bytes; nothing else is needed to decode
out = cm.decompress(blob, track="B")   # the same messages, order ids relabelled
```
