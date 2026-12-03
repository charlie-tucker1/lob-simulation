# ATTRIBUTION

## The proposal's sentence and the tool

The project proposal says: "Solo-project: every component, experiment, and the presentation are mine;
external components and AI generated code will be cited in the repository."

This file is that citation. The tool is Claude Code. It is named in this repository only by those two
words.

## Who did what

**Charlie Tucker** chose the project and its questions, directed every experiment, decided what to run and
in what order, and decided what to report. Decisions that changed stored results or opened held-out data
were his, and are dated where they were made: the repair of the `returns` statistic in the first version
(`first_version/README.md`), the single opening of the test day (`experiments/17_test_day/`), the choice of
the model sizes, windows and training sets of the whole-market runs. He gave the talk.

**Claude Code**, in sessions he directed, wrote almost all of the code and the documentation:

| Path | Author | Written |
|---|---|---|
| `lobzip/`, `tests/` | Claude Code | 17 November to 2 December 2026 |
| `experiments/01_where_the_bits_go/`, `experiments/02_lobzip_cm/` | Claude Code | 17 to 19 November 2026 |
| `experiments/08_scale_up/`, `experiments/09_tokenization/` | Claude Code | 19 November to 2 December 2026 |
| `experiments/11_fsq_tokenizer/` to `experiments/17_test_day/` | Claude Code | 1 and 2 December 2026 |
| `docs/`, every `README.md`, this file | Claude Code | 3 December 2026, from the stored results and the working notes |
| `first_version/` | per file in `first_version/ATTRIBUTION.md` | 27 October to 1 December 2026 |

The first version has a per-file table because its plan was different: four core routines (the tokenizer,
the matching-engine step, the zero-intelligence rates and the pricing of a child order) were meant to be
written by Charlie by hand. They were not; they were written with Claude Code as dated fallbacks, and
`first_version/ATTRIBUTION.md` says so for each.

The slide deck was drafted with Claude Code at Charlie's direction and edited by him.

Source files that carry an `# Author:` line keep it. No header was added to the other files when this
repository was assembled, because stored hash lists (`experiments/17_test_day/SHIPPED*.sha256`,
`experiments/02_lobzip_cm/FROZEN.json`, the scorer hashes recorded in
`experiments/12_sim_scorecard/results.json`) record those files' bytes.

## External components

Nothing external is copied into this repository.

| Component | Source | Role |
|---|---|---|
| Nasdaq TotalView-ITCH 5.0 sample days | `https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/` | The real data. Not redistributed. File names and sizes: `first_version/ATTRIBUTION.md` |
| December 2019 days | Databento (market-data vendor) | Eight more days in the same feed, converted by `experiments/13_dbn_days/`. Not redistributed |
| LOB-Bench | `https://github.com/peernagy/lob_bench` (Nagy et al., ICML 2025, arXiv 2502.09172), commit `276baf3039bf7630b555891b9d04ad49a92b3356` | The distributional scores of every scorecard. Cloned by the reader; called through `first_version/lobbench_runner/` |
| itch-book 0.2.1 | PyPI `itch-book` | The ITCH parser |
| PyTorch, NumPy, Numba and the other packages | pinned in `requirements.txt` and `first_version/env/` | Libraries |
| gzip, bzip2, xz, zstd, 7z | system tools | The standard compressors of `experiments/01_where_the_bits_go/`, named with their settings in its tables |

## Ideas taken from the literature

| Idea | Source | Where it is used |
|---|---|---|
| Tokenizing order-book messages for an autoregressive model | Nagy et al., ICAIF 2023 (arXiv 2309.00638) | The first version's five tokens are a simplification of it. The second version's 23-slot scheme is this project's own (`experiments/09_tokenization/`) |
| Context mixing | The PAQ and lpaq family of compressors | The codec `lobzip/cm/` follows that design; its counting models use the Krichevsky-Trofimov estimator |
| Zero-intelligence order flow | Smith, Farmer, Gillemot and Krishnamurthy 2003; Daniels et al.; Cont, Stoikov and Talreja 2010 (not re-verified) | The first version's baseline |
| Finite scalar quantization | arXiv 2309.15505 | `experiments/11_fsq_tokenizer/`; `lobzip/nn/fsq.py` describes the method from memory |
| A flow-matching head on a causal transformer for market data | Jane Street blog, "Can you use autoregressive diffusion to generate market data?" | The flow-matching test in `first_version/`. The post was read once; no code or number was taken from it |
