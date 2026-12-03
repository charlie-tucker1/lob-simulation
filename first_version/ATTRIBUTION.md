# ATTRIBUTION: the first version (`lobfid`)

## (a) The proposal's sentence, verbatim, and the tool

"Solo-project: every component, experiment, and the presentation are mine; external components and AI generated code will be cited in the repository." The tool is Claude Code, and it is named in this repository only as those two words. Authors in the per-file table are one of: Charlie Tucker; Claude Code; Claude Code (fallback, <date>); inherited.

## (b) Inherited components

| Component | Source | Pin | Licence | Role |
|---|---|---|---|---|
| LOB-Bench | `https://github.com/peernagy/lob_bench` (Nagy et al., ICML 2025, arXiv 2502.09172) | commit `276baf3039bf7630b555891b9d04ad49a92b3356` (HEAD of `main`, 2026-01-16; VERIFIED 2026-10-27) | MIT per README's last line (no LICENSE file) | distributional scores, the own-bound, impact response; cloned under `external/`, gitignored, never edited |
| itch-book | PyPI `itch-book` 0.2.1 (released 2026-09-06; `github.com/groovg/itch-book`) | `itch-book[cli]==0.2.1` | MIT per README | ITCH 5.0 parser and book reconstruction (`itch2parquet lobster`); its README's throughput and validation figures are the author's claims |
| Nasdaq TotalView-ITCH 5.0 sample days | `https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/` | `12302019.NASDAQ_ITCH50.gz` 3,524,013,057 B, md5 (computed) `23514ef98821448a3f8f4c5b4095f3f5`; `07302019` 3,662,140,094 B; `10302019` 3,872,931,242 B; `01302020` 5,597,158,940 B; `08302019` 4,075,649,457 B (published md5 where fetchable; the `.md5sum` URLs returned 404 on 2026-10-27) | terms of use (unverified); nothing redistributed | the real data |
| Message tokenization idea | Nagy et al., ICAIF 2023 (arXiv 2309.00638) | — | — | five tokens per message, structural masking |
| Zero-intelligence family | Smith, Farmer, Gillemot, Krishnamurthy 2003 (cond-mat/0210475); Daniels et al. (cond-mat/0112422); Cont–Stoikov–Talreja 2010 | citations from the Oct 13 notes, not re-verified; Charlie supplies the entries | — | the `zi` baseline's family (cited, not reproduced) |

## (c) Per-file table

`reviewed-by` is filled when someone other than the author has read the file against its tests; `explained-on` is filled only by Charlie, after he has explained the file from memory. The plan was for Charlie to write the four core routines himself: the tokenizer, the engine step, the zero-intelligence rates and the child pricing. Three of them (`lobfid/tokenizer.py`, `lobfid/book.py`, `lobfid/zi.py`) were written with Claude Code as dated fallbacks on 2026-11-09, after their planned dates of Oct 30 and Nov 2 had passed without his version. The fourth, `lobfid/cost.py`, was written as a fallback on 2026-11-30 at his request. All four are tool-written and cited as such in the table, and none carries an `explained-on` date. Files revised on 2026-11-09 keep their first date in this table and say `revised 2026-11-09` in their header.

| path | author | date | reviewed-by | explained-on |
|---|---|---|---|---|
| `env/smoke_gpu.py` | Claude Code | 2026-10-27 | unreviewed | — |
| `lobfid/__init__.py` | Claude Code | 2026-10-27 | unreviewed | — |
| `lobfid/pipeline.py` | Claude Code | 2026-10-27 | unreviewed | — |
| `lobfid/validate.py` | Claude Code | 2026-10-27 | unreviewed | — |
| `lobfid/segment.py` | Claude Code | 2026-10-27 | unreviewed | — |
| `lobfid/bench.py` | Claude Code | 2026-10-27 | unreviewed | — |
| `lobfid/floor.py` | Claude Code | 2026-10-27 | unreviewed | — |
| `lobfid/variants.py` | Claude Code | 2026-10-27 | unreviewed | — |
| `lobfid/brackets.py` | Claude Code | 2026-10-27 | unreviewed | — |
| `lobfid/simulate.py` | Claude Code | 2026-10-27 | unreviewed | — |
| `lobfid/zi_sim.py` | Claude Code | 2026-10-27 | unreviewed | — |
| `lobfid/model.py` | Claude Code | 2026-10-27 | unreviewed | — |
| `lobfid/train.py` | Claude Code | 2026-10-27 | unreviewed | — |
| `lobfid/sample.py` | Claude Code | 2026-10-27 | unreviewed | — |
| `lobfid/costtest.py` | Claude Code | 2026-10-27 | unreviewed | — |
| `lobfid/analysis.py` | Claude Code | 2026-10-27 | unreviewed | — |
| `lobfid/demo.py` | Claude Code | 2026-10-27 | unreviewed | — |
| `lobfid/replay.py` | Claude Code | 2026-11-09 | unreviewed | — |
| `lobfid/rollouts.py` | Claude Code | 2026-11-09 | unreviewed | — |
| `lobfid/codelength.py` | Claude Code | 2026-11-21 | unreviewed | — |
| `lobfid/fm.py` | Claude Code | 2026-12-01 | unreviewed | — |
| `lobfid/fm_train.py` | Claude Code | 2026-12-01 | unreviewed | — |
| `lobfid/fm_rollout.py` | Claude Code | 2026-12-01 | unreviewed | — |
| `lobfid/fm_report.py` | Claude Code | 2026-12-01 | unreviewed | — |
| `lobfid/fm_classifier.py` | Claude Code | 2026-12-01 | unreviewed | — |
| `lobfid/fm_onestep.py` | Claude Code | 2026-12-01 | unreviewed | — |
| `lobfid/tokenizer.py` | Claude Code (fallback, 2026-11-09) | 2026-11-09 | unreviewed | — |
| `lobfid/book.py` | Claude Code (fallback, 2026-11-09) | 2026-11-09 | unreviewed | — |
| `lobfid/zi.py` | Claude Code (fallback, 2026-11-09) | 2026-11-09 | unreviewed | — |
| `lobfid/cost.py` | Claude Code (fallback, 2026-11-30) | 2026-11-30 | unreviewed | — |
| `lobbench_runner/run_scores.py` | Claude Code | 2026-10-27 | unreviewed | — |
| `lobbench_runner/custom_scores.py` | Claude Code | 2026-10-27 | unreviewed | — |
| `lobbench_runner/own_bound.py` | Claude Code | 2026-10-27 | unreviewed | — |
| `rulers/returns_fix/rescore.py` | Claude Code | 2026-12-01 | unreviewed | — |
| `rulers/returns_fix/apply.py` | Claude Code | 2026-12-01 | unreviewed | — |
| `reproduce.sh` | Claude Code | 2026-10-27 | unreviewed | — |
| `tests/conftest.py` | Claude Code | 2026-10-27 | unreviewed | — |
| `tests/test_tokenizer.py` | Claude Code | 2026-10-27 | refuter report `reports/refute-tokenizer.md` | — |
| `tests/test_book.py` | Claude Code | 2026-10-27 | refuter report `reports/refute-engine.md` | — |
| `tests/test_cost.py` | Claude Code | 2026-10-27 | unreviewed | — |
| `tests/test_zi.py` | Claude Code | 2026-10-27 | unreviewed | — |
| `tests/test_brackets.py` | Claude Code | 2026-10-27 | unreviewed | — |
| `tests/test_pipeline.py` | Claude Code | 2026-10-27 | unreviewed | — |
| `tests/test_segment.py` | Claude Code | 2026-10-27 | unreviewed | — |
| `tests/test_bench_io.py` | Claude Code | 2026-10-27 | unreviewed | — |
| `tests/test_simulate.py` | Claude Code | 2026-10-27 | unreviewed | — |
| `tests/test_attribution.py` | Claude Code | 2026-10-27 | unreviewed | — |
| `tests/test_conventions.py` | Claude Code | 2026-11-09 | unreviewed | — |
| `tests/test_rollouts.py` | Claude Code | 2026-11-09 | unreviewed | — |
| `tests/test_codelength.py` | Claude Code | 2026-11-21 | unreviewed | — |
| `tests/test_variants.py` | Claude Code | 2026-11-21 | unreviewed | — |
| `tests/test_costtest.py` | Claude Code | 2026-11-30 | unreviewed | — |
| `tests/test_fm.py` | Claude Code | 2026-12-01 | unreviewed | — |
| `rulers/analyze.py` | Claude Code | 2026-11-21 | unreviewed | — |
| `rulers/figure.py` | Claude Code | 2026-11-24 | unreviewed | — |
| `rulers/returns_dryrun/dryrun.py` | Claude Code | 2026-11-24 | unreviewed | — |

The rows under `rulers/` were added on 2026-11-30, when those files were moved here from the repository of the compression study (section (e)); each keeps the date of its first commit there.

The `fm` rows (`lobfid/fm*.py`, `tests/test_fm.py`) were added on 2026-12-01 for an exploratory test made after the registered analysis: the same backbone with a categorical head for the event kind and a flow-matching head for the exact price offset, size and time gap. The design follows a public post, `https://blog.janestreet.com/can-you-use-autoregressive-diffusion-to-generate-market-data/` (read once on 2026-12-01; no code and no number taken from it); what was taken is listed in `results/fm-README.md` and in the docstring of `lobfid/fm.py`.

## (d) The attribution correction

The proposal's "Mine: (1) an ITCH → LOBSTER-format pipeline for one ticker (book reconstruction, validated: no crossed books; executions reconcile with the reconstructed book)" reads, in this repository: "parser and book reconstruction = itch-book 0.2.1 (cited); trim, filter, validation, segmentation = mine".

| The proposal's "Mine" item | mine | tool-written (cited) | inherited |
|---|---|---|---|
| (1) ITCH → LOBSTER pipeline | trim, filter, validation, segmentation | the driver and manifests around them | itch-book 0.2.1 (parser, book reconstruction) |
| (2) tokenizer + matching engine + generator | tokenizer; engine step (`Book.apply`) | model, training loop, sampler, the loop | the tokenization idea (Nagy et al. 2023) |
| (3) ZI + brackets | ZI rates (`fit_rates`) | ZI emitter, bracket modes | the Santa Fe ZI family (cited) |
| (4) cost test + scatter | child pricing (`price_child`) | cost-test driver, scatter, ranking, demo | LOB-Bench scores (the x-axis) |

The "mine" column is the plan of October. Since the fallbacks of 2026-11-09 and 2026-11-30 the four routines in it (the tokenizer, the engine step, the ZI rates and the child pricing) are tool-written and cited in the table of section (c).

## (e) Bits per message, the rules of the comparison and the documents (added 2026-11-30)

The proposal did not mention bits per message or compression. Both were added in November: `lobfid/codelength.py` (the ruler) and `rulers/` (the rules fixed before the transformer scores were read, the analysis and the figure). The measure comes from a side study of order-book compression of 17 to 19 November 2026. That study's code is at the root of this repository (`../lobzip/`, `../experiments/01_where_the_bits_go/`, `../experiments/02_lobzip_cm/`) and is covered by the root `ATTRIBUTION.md`. All of this code was written with Claude Code in sessions Charlie directed; none of it is his own hand-written code, and every source file of this folder has a row in the table above.

The Markdown documents in this folder (this file, `README.md`, and the files under `docs/`, `reports/`, `rulers/`, `results/`, `data/` and `env/`) were also written in those sessions. `docs/SPEC.md` reproduces sections of the build plan ("the directive") the sessions worked under, which is why code comments cite directive section numbers.
