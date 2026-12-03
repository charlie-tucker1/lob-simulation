# lobzip: the package

The code shared by all experiments: the data layer, the matching engine, the tokenizer, the model,
the sampler that turns the model into a simulator, the training and scoring code, and the two
compression codecs. The name comes from the first phase of the project, which studied the order
stream as a compression problem.

All hot loops are compiled with numba. The first import of a module compiles it and stores the
result in `__pycache__`, so the first run of anything takes a few minutes.

Terms used below. A *stream* is the full-day message stream of one symbol on one day, as a dict of
numpy arrays. *Bits per message* is the ideal code length of a message under a model: the
cross-entropy of its token slots in bits, plus the digits the tokenizer stores as they are.

| Module | What it does | Used by experiments |
|---|---|---|
| `data.py` | The data layer: the 24-symbol panel, the day roles (train, validation, test), conversion of the raw Nasdaq ITCH day files, loading one symbol-day as a stream. Data folders default to `data/` in the repository root and can be moved with `LOBZIP_RAW_DIR`, `LOBZIP_DATA_DIR`, `LOBZIP_LOBSTER_DIR`. | all |
| `book.py` | **The matching engine.** An order-by-order limit order book: add, cancel, execute, replace, with strict checks (unknown order, too many shares, an add that would lock or cross). Also the "canonical" form of a message, in which prices are written relative to the book and orders by their place in the queue. | all |
| `nn/tokens.py` | Token schema v1: one message becomes 19 small categorical slots, exactly reversible. Also computes what the model sees of the book before each message (ten price levels per side, the spread, the 16 most recent live orders, the front order at each best price, the time of day). | 08, 09, 11 to 17 |
| `nn/tokens2.py` | **The tokenizer of the talk**: schema v2, 23 slots. Variant `pcl` has all three additions switched on (`pmove`, `pcache`, `lcache`). Described slot by slot in `experiments/09_tokenization/README.md`. | 08, 09, 11 to 17 |
| `nn/schema.py` | The two schemas as tables (slot names, table sizes, reporting groups). | 08, 09, 11 to 17 |
| `nn/model.py` | **The model.** A causal transformer with one position per message, and a small autoregressive head that writes the slots of the next message one after another. `Config` holds the size, the window (`n_ctx`), the schema and the kind of positions (`pos="count"`: rotary positions driven by the message count). | 08, 09, 11 to 17 |
| `nn/stepper.py` | Drives the model one message and one slot at a time, with its own book per rollout (`Stepper` for v1, `Stepper2` for v2). The basis of sampling and of decoding. | 12, 14 to 17 |
| `nn/api2.py` | **The sampler: the model as a simulator.** `generate2` continues real prefixes with generated messages. Every drawn message is checked against the rollout's own book and applied to it. A draw that is impossible for the book is thrown away and drawn again. Options used in the talk: the constant clock nudge (`time_tilt`) and the pace controller. | 11, 12, 14 to 17 |
| `nn/api.py` | The same entry points for schema v1 models (`load_model`, `codelengths`, `generate`). | 09 |
| `nn/evaluate.py` | Bits per message of a model on a whole symbol-day (`day_nll`), by field group (`group_bits`). | 08, 09, 11, 15, 17 |
| `nn/train.py`, `nn/prep.py` | The optimizer and loss of one training step; token caches for the 24-symbol panel. | 08, 09, 11 |
| `nn/accode.py` | Arithmetic coding with the neural model: writes real bytes and decodes them back in a separate process. | 12 |
| `nn/fsq.py`, `nn/fsq_stepper.py` | A learned message code (finite scalar quantization) and its sampler. A side test, not used in the talk's models. | 11 |
| `scale/universe.py` | Message counts of whole day files and the rule that picks the symbols to train on. | 08, 13 |
| `scale/wide.py` | One pass over a raw day file to the streams of any list of symbols, stored compressed ("packs"). | 08, 12 to 17 |
| `scale/widepool.py`, `scale/pool.py` | **The training pool**: all tokenized symbol-days as memory-mapped arrays; random training windows are drawn from it. | 08, 11, 13, 15, 17 |
| `scale/fastgather.py` | Copies training windows out of the pool with several threads. | 08, 11, 15 |
| `scale/trainer.py` | **The training loop**, resumable: AdamW, warm-up, cosine decay, validation checks, the best weights kept. | 08, 11, 15 |
| `scale/score.py` | **Scoring**: bits per message of frozen weights on whole symbol-days and on the validation panel. | 08, 11, 17 |
| `scale/dbn.py` | Converts a data vendor's order-by-order records into the same streams and packs. | 13, 17 |
| `ac.py` | **The arithmetic coder** (binary, 16-bit probabilities) and small adaptive models built on it. | 01, 02, 09, 12 |
| `cm/` | **The context-mixing codec** (`lobzip-cm`): many small adaptive predictors of one bit, mixed, then arithmetic coding, with the order book as context. `codec.py` is the entry point, `model.py` the message model, `mix.py` the mixing machinery, `gen.py` the decoder used as a generator. | 02 |
| `budget/` | Counting models that measure where the bits of a message go (`ladder.py`), byte representations for standard compressors (`columns.py`), timestamp analyses (`analysis.py`). | 01, 09 |
| `toycodec.py` | A minimal complete codec built from `book.py` and `ac.py`; a template and an integration test. | 02 |
| `validate.py` | Compares the book engine with an independent book (LOBSTER-format files of Intel). | 08 |
| `_jit.py` | The numba decorators and a guard that recompiles when a source file changes. | all |

Left out of this repository: the subpackages `gen/` and `pred/` and the modules `scale/merged.py`,
`scale/cross.py` and `scale/law.py`. They belong to earlier experiments that are not part of the
talk (see `docs/earlier_experiments.md`), and nothing kept here imports them.

Comments in the code sometimes cite a section of an experiment's README or an earlier experiment by
number (03, 06). Those were working notes; the READMEs in this repository are new and shorter.

## Tests

`tests/` holds the tests of the modules above. From the repository root:

```
python -m pytest -q
```

Tests that need raw or processed data under `data/` skip when it is absent.
