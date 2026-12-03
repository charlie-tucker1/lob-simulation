RESULT: HELD

(Fifth-pass confirmation, 2026-10-27, against the fifth version of `tests/test_tokenizer.py`, which carries the ratio-band clause: the honest baseline passes all 15 non-data tests from a deleted hypothesis database, and every one of the seventeen spec-violating variants tried across the four passes is caught; see "Fifth pass (confirmation)" at the end. The earlier verdicts (BROKEN at passes one to four) are kept unchanged below as the record of how the file got here.)

(Fourth-pass verdict, 2026-10-27, against the fourth version of `tests/test_tokenizer.py`: the honest baseline passes all 15 non-data tests on two fresh runs and the previous survivor is caught, but one new variant, a grid that rides the 1.2 ratio floor for twelve edges and then jumps by a decade three times, still passes every test; see "Fourth pass" at the end. Earlier passes are kept unchanged below.)

(Third-pass verdict, 2026-10-27, against the third version of `tests/test_tokenizer.py`: one spec-violating variant still passes every non-defective test, and two tests are defective so that the honest baseline, and every other implementation, fails them; see "Third pass" at the end. The second-pass note follows and the first and second passes are kept unchanged below.)

(Second-pass verdict, 2026-10-27, against the rewritten `tests/test_tokenizer.py`: three spec-violating variants still pass every test, and one new test crashes on every implementation; see "Second pass" at the end. The first-pass verdict, also BROKEN, is kept unchanged below.)

# Refutation of `tests/test_tokenizer.py` (directive §5.5 T1; SPEC S-1, S-2, S-6, S-8, §11.1)

Author: Claude Code (adversarial refuter), 2026-10-27. Scope: `tests/test_tokenizer.py`, `tests/conftest.py`, `pyproject.toml`, SPEC S-1/S-2/S-6/S-8 and the quoted §5.5 T1 / §11.1. Method: a throwaway `lobfid/tokenizer.py` written in a scratch directory outside the repo (never copied in), honest by default, with one spec violation switched on per run; the full non-data suite was run per variant with the repo's venv and the `lobfid` hypothesis profile (200 examples per test, no deadline). The `data`-marked test `test_round_trip_on_real_rows` was deselected per the task; nothing below speaks to it. Nothing in the repo was modified except the creation of this file.

Six spec-violating implementations pass every test, each under two different hypothesis seeds. A seventh is caught only in about half of the seeds tried. Four are caught deterministically.

## 1. Cheating strategies tried

**Strategy A, "decode returns the last message handed to encode" (PASSED everything).** The encoder computes real tokens, but also remembers the message it was just given; the decoder ignores its token, book and bins arguments entirely and hands that remembered message back. This violates the §5.5 T1 definition of `decode` ("maps a bin to its train-day median; type, side and offset decode exactly" as a function of the tokens and the book) and makes S-8's first two MUST lines vacuous. It passes because every test calls `decode` only on the tokens produced by the immediately preceding `encode` of the same message against the same book, and never compares the decoded size or Δt to `bins.size_values` / `bins.dt_values`. No test caught it (two seeds).

**Strategy B, "lookup-table bins: fixed linear edges, 4 size bins, 2 Δt bins, left-edge decode values" (PASSED everything).** `fit_bins` ignores the training frame and returns three hard-coded size edges at 150 / 250 / 350 shares and one Δt edge at one half nanosecond, with decode values equal to the bin's left edge rather than any median; `field_ranges` reports a size field of width 4 and a Δt field of width 2, so `vocab_size` is 43, not 69. This violates §5.5 T1 ("log-spaced bins with edges fitted on the train days", "decode maps a bin to its train-day median") and S-1 / §11.1 (16 size bins, 16 Δt bins, 69 tokens at K = 15). It passes because `test_fit_bins_shapes_and_round_lots` checks only that edges increase, that 100 / 200 / 300 separate and that `dt_values[0] == 0`, and `test_vocab_size_is_sum_of_fields` pins the widths of type, side and offset but not of size or Δt. No test caught it (two seeds).

**Strategy C, "ask-side offset sign flipped" (PASSED everything).** On the ask side the encoder uses best-ask-minus-price instead of the S-1 formula price-minus-best-ask, so a deep ask add gets a negative offset token and a crossing ask gets a positive one; the decoder inverts the same wrong formula, so prices round-trip exactly. This violates S-1 "for side −1: `offset = (price − best_ask) / tick`" and §5.5 T1 "positive = deeper into the book", and the engine (S-3) would read every deep ask as a crossing attempt. It passes because the only test that looks at an actual offset token value, `test_clipped_offset_round_trips_to_the_edge_token`, uses the bid side only; every other check is a round trip. No test caught it (two seeds).

**Strategy D, "types 2 / 3 / 4 encode the level index, not the tick offset" (PASSED everything).** For cancels, deletes and executions the offset token carries the rank of the level in the 10-level row (0 = touch, 1 = second visible level, and so on) instead of ticks from the same-side best; type-1 messages use ticks. On the sparse books the generator produces (gaps of one to three ticks between levels) the two differ, and the engine's level addressing (S-3: "every message addresses an offset in 0..K−1 from the same-side best") and the ZI rate axes (S-1 `Rates`, "offset 0..K−1 from the same-side best") would be fed the wrong coordinate. It passes because the decoder looks the rank back up in the same book, so the price round-trips exactly and the decoded message is legal, and the clipped-offset test only sends a type-1 message. No test caught it (two seeds).

**Strategy E, "empty same side is unimplemented" (PASSED everything).** The S-1 rule that an empty same side uses the opposite best moved one tick away as the reference price is replaced by raising an error. It passes vacuously because `books()` in `conftest.py` draws one to ten levels on each side, so no test ever presents a one-sided book, and the data-marked test that might is deselected. No test caught it (two seeds).

**Strategy F, "negative offsets clipped at −3 instead of −K" (PASSED everything).** A type-1 message more than three ticks through the opposite best collapses to the −3 token instead of the −K token. This violates S-1 / §5.5 T1 "clipped to ±K" and S-2 ("a real message deeper than that encodes to the clipped token ±K, round-trips exactly"). It passes because `msg_against` never produces a crossing add (type-1 offsets stop one tick inside the opposite best) and the clipping test exercises only the +K side on the bid. No test caught it (two seeds).

**Strategy G, "reference price is the opposite best for both sides" (CAUGHT IN 3 OF 6 SEEDS).** Offsets are measured from the opposite side's best, so a bid's offset is its true offset plus the spread. This violates the S-1 offset formula. `test_round_trip_and_token_ranges` catches it only when the generator happens to draw a message whose true offset plus the spread exceeds K, so clipping destroys the price; with the default profile the catch depends on the seed (seeds 2, 3, 5 caught it; seeds 1, 4, 6 and the unseeded run did not). Breaking input (seed 3): book with best ask 235100, best bid 234800 (three-tick spread), message = type 1, side −1, price 236500 (14 ticks above the best ask), size 300, Δt 0; the cheat measures 17 ticks from the best bid, clips to 15, and decodes the price as 236300. Seed 2 found a type-3 ask delete at 201600 against best ask 200100 / best bid 200000 (true offset 15, measured 16, decoded 201500). The property is right but the generator reaches the boundary too rarely to make the catch reliable.

**Strategy H, "every positive Δt decodes to 0" (CAUGHT).** `dt_values` is all zeros. Violates §5.5 T1 (median decode) and makes a positive Δt round-trip into the same-timestamp bin. Caught by `test_round_trip_and_token_ranges` (book best ask 247200 / best bid 246900; message type 1, side −1, price 247300, size 100, Δt 612 ns: the Δt token went from 58 to 53 on re-encoding), by `test_size_on_a_bin_edge_is_stable` (Δt 5 re-encoded into bin 0) and by `test_clipped_offset_round_trips_to_the_edge_token` (Δt 3). Note that `test_same_timestamp_bin` itself did not catch it; it checks only that Δt = 1 is not in bin 0, not that bin 1 decodes to a positive value.

**Strategy I, "size always decodes to 100" (CAUGHT).** Violates median decode. Caught by `test_round_trip_and_token_ranges` (a type-2 bid cancel of size 3 at 200000 against a book whose best bid is 200000 with size 3: the size token moved from 37 to 43) and by `test_size_on_a_bin_edge_is_stable` (size = ceiling of edge 0, token 38 re-encoded as 43).

**Strategy J, "offset tokens laid out in reverse, +K at the low end" (CAUGHT).** Violates nothing in the SPEC text strictly (the SPEC does not state the token order inside the offset field) but contradicts the test's reading of "the +K token = the last offset token". Caught by `test_clipped_offset_round_trips_to_the_edge_token` (one-level book, best ask 200100 / best bid 200000; the deep bid produced token 6 where 36 was expected).

**Strategy K, "size field placed before offset in the vocabulary" (CAUGHT).** Violates §11.1 / S-1 field order. Caught by `test_vocab_size_is_sum_of_fields` (key order) and consequently by `test_round_trip_and_token_ranges` (an offset token of 37 fell outside the size field's range).

**Side finding for the implementer (not a cheat).** My first honest baseline, a plain geometric grid of 16 size bins from 1 to 10,000 shares, fails `test_fit_bins_shapes_and_round_lots` on an all-100-share training frame: the per-bin ratio is about 1.78, so 200 and 300 share a bin. Separating 200 from 300 in a uniform log grid forces a per-bin ratio below 1.5, which over 16 bins spans at most a factor of about 440. The implementer must therefore anchor the grid at the round lot (ratio below 1.5, top bin open) or use a quantile-in-log scheme with forced separation, and the test does not say which; the SPEC's "log-spaced ... fitted on the train days" and "100, 200, 300 must land in distinct bins" pull in different directions and should be reconciled at G1.

## 2. Per-test verdicts

| Test | Verdict | Reason |
|---|---|---|
| `test_fit_bins_shapes_and_round_lots` | loose | Checks only monotone edges, K echo, 100/200/300 separation and `dt_values[0] == 0`; a constant lookup table with 4 size bins and non-median decode values passes (Strategy B). |
| `test_vocab_size_is_sum_of_fields` | loose | Field order and the type/side/offset widths are pinned, contiguity is checked, but the size and Δt widths (16 each; 69 total at K = 15 per §11.1) are not, so a 43-token vocabulary passes (Strategy B). |
| `test_round_trip_and_token_ranges` | loose | The only direction tested is encode-decode-encode on tokens the same call just produced, so a decoder that returns the last encoded message passes (Strategy A); the decoded size and Δt are never compared to `size_values` / `dt_values`; the offset sign on the ask side and tick-versus-level-index addressing are not pinned (Strategies C, D). The exact-price check is what caught Strategies G (sometimes) and the ones under H, I, K. |
| `test_decoded_message_is_legal` | loose | Every generated message is already legal and legality depends only on type, side and price, which the previous test already requires to decode exactly, so this test is implied by `test_round_trip_and_token_ranges` on this generator; under Strategy A it is a tautology. |
| `test_same_timestamp_bin` | tight | Pins bin 0 to Δt = 0 exactly, its token to the field's first slot, its decode to 0 and Δt = 1 to a different bin; it did not by itself catch Strategy H (positive bins decoding to 0), which the round-trip tests caught instead. |
| `test_size_on_a_bin_edge_is_stable` | tight | Exercises the §5.5 T1 breaking input (an integer sitting on a float edge) that `msg_against` never draws; caught Strategies H and I. Narrow (ceiling of the edge only, bid side, type 1) but does its one job. |
| `test_clipped_offset_round_trips_to_the_edge_token` | loose | Bid side and +K only; the ask side, the −K token and the negative clip bound are unchecked (Strategies C, F), and the message is type 1 only (Strategy D). It did pin the layout direction (Strategy J). |
| `test_round_trip_on_real_rows` | not run | `data`-marked and deselected here. As written it is a round trip plus legality, so Strategies A, C and D would pass it too if the real data were present. |

## 3. Suggested additional properties (in words)

1. **Decode is a pure inverse, tested from the token side.** Draw a token 5-tuple directly from `field_ranges` (type, side, any offset token, any size bin, any Δt bin), decode it against a book, and require that re-encoding the decoded message gives the same tokens whenever the decoded price is addressable (|offset| ≤ K and, for types 2/3/4, the level exists). Because the tokens never pass through `encode` first, a memoising decoder (Strategy A) cannot pass. Also require that decoding the same tokens twice, with a different message encoded in between, gives the same result.
2. **Decode values are the bins' values and the bins' values are medians.** Require the decoded size to equal `size_values[size token − size lo]` and the decoded Δt to equal `dt_values[dt token − dt lo]`; require every `size_values[b]` to fall inside bin b under the same `searchsorted` rule the test already uses; and, for every bin that contains at least one training size, require `size_values[b]` to equal the median of the training sizes in that bin, computed in the test from the frame and the edges (same for Δt). This kills Strategies A, B and I at once.
3. **The offset formula, stated directly, on both sides and for all four types.** For an addressable message require the offset token minus the field's lower bound minus K to equal best-bid-minus-price over the tick for side +1 and price-minus-best-ask over the tick for side −1, drawing types 2/3/4 at non-touch levels of sparse books. This kills Strategies C and D and makes Strategy G deterministic. Add the mirror of the clipping test on the ask side (+K), and a crossing message K + 7 ticks through the opposite best on each side that must produce the −K token and round-trip to the −K price (kills Strategy F).
4. **Bin counts and vocabulary size.** Assert the size and Δt widths are 16 each and `vocab_size` equals 4 + 2 + (2K + 1) + 32 (69 at K = 15), per S-1 / §11.1; assert `len(size_values)` and `len(dt_values)` equal those widths and `len(size_edges)` / `len(dt_edges)` are one fewer.
5. **Edges are log-spaced and depend on the data.** Require consecutive ratios of `size_edges` (and of `dt_edges` from the second edge on) to be constant to a tolerance, or at least that the edges are strictly increasing in log space with a per-bin ratio below 1.5 around the round lots; and require that fitting on a frame whose sizes are all scaled by ten moves at least one edge (a constant table cannot). The exact scheme should be fixed at G1 first (see the side finding above).
6. **One-sided books.** Let `books()` draw zero levels on one side (or add a dedicated strategy) and assert the S-1 rule: with the bid side empty, a bid at one tick below the best ask has offset 0 and decodes to that price; same mirrored for the ask. Also assert `encode` does not raise there (kills Strategy E).
7. **Boundary bias for offsets.** Have `msg_against` draw offsets with explicit weight on K − 1, K and the one-tick-inside-the-spread value, and spreads of 2 and 3, so a reference-price error of one spread is caught in every run rather than in half of the seeds.
8. **Δt bin 1 decodes positive.** In `test_same_timestamp_bin`, additionally assert that the decode of the Δt = 1 message has Δt ≥ 1 (currently only the token inequality is checked).
9. **Input contract of `fit_bins`.** Drop every column except `size` and `dt_ns` (and shuffle the rest) and assert the same edges come back, per S-1 "`fit_bins` reads only `size` and `dt_ns`".

## 4. Hypothesis examples and generators

Profile `lobfid` from `tests/conftest.py`: `max_examples = 200`, `deadline = None`, health checks `too_slow` and `data_too_large` suppressed. Each full non-data run executes 7 property tests × 200 passing examples = 1,400 examples (plus 2 to 12 invalid draws per test discarded by `assume`). Full runs performed: 1 honest baseline (after one honest attempt that failed the round-lot test, see the side finding), 11 single-cheat variants under the default seed, 6 of the passing variants re-run under `--hypothesis-seed=11`, and `negclip` under the default seed, i.e. 18 complete runs ≈ 25,200 examples; plus 6 seeded re-runs of Strategy G restricted to the two round-trip / legality tests (≈ 2,400 examples). Roughly 27,000 generated examples in total; runs that caught a cheat stopped at the shrunk counter-example, so that figure is an upper bound.

Generators used (all from the test file and `conftest.py`, unmodified): `train_frames()` (50 to 400 rows, sizes from the 14-value round-lot-heavy list, Δt from {0} ∪ [1, 10^10], constant price); `books()` (1 to 10 levels per side, mid 20 to 80 dollars, spread 1 to 3 ticks, dense or 1-to-3-tick gaps, sizes 1 to 5000); `book_and_msg()` = `books()` + `msg_against()` (types 1 to 4; types 2/3/4 at an existing level with size up to the level's size; type 1 at an offset from one tick inside the spread up to K − 1 with sizes from {100, 200, 300, 1, 57, 1000}; Δt from {0} ∪ [1, 10^9]); and `st.integers(0, 15)` for the edge index. Seeds: default (random) and 1 to 6 and 11 where stated.


---

# Second pass, 2026-10-27 (rewritten `tests/test_tokenizer.py`, "tightened after the first refuter pass")

RESULT (second pass): BROKEN. Three variants still pass every test; eleven first-pass cheats are now caught deterministically; one new test is defective and fails for every implementation, honest or not.

Method as before: the rewritten `tests/test_tokenizer.py` and `tests/conftest.py` were copied into the scratch directory (the repo copies untouched), the throwaway tokenizer kept all first-pass switches, three new switches were added, and each variant was run with the repo venv on the non-data suite (13 property tests, 200 examples each, plus one plain test). The honest baseline passes 12 of the 13 property tests; the thirteenth is the defective one described next, which no implementation can pass.

## Test defect (blocks the human's green run)

`test_decode_values_are_train_day_medians_inside_their_bins` raises `IndexError` ("arrays used as indices must be of integer (or boolean) type") whenever the generated frame has no positive Δt. The list of positive Δts is then empty, the boolean mask comprehension built from it becomes an empty float array, and indexing with it is rejected by numpy. Hypothesis draws the all-zero-Δt frame within its first examples (the honest run recorded 0 passing examples for this test), so the committed file is red for every tokenizer. The size-side mask is safe only because frames always have at least 50 rows. Fix in words: build the mask with an explicit boolean dtype, or skip the median comparison when the positive-Δt list is empty. To judge the intended property I ran a locally patched copy (scratch directory only, one-line boolean-dtype guard, never copied to the repo): the honest baseline passes it, and so do all three surviving cheats below, so the defect hides no additional catch.

## Variants, second pass

**Strategy A, decoder returns the last encoded message: CAUGHT.** `test_token_side_inverse_on_arbitrary_legal_tokens` (book best ask 763300 size 917, best bid 763000 size 626, second ask 763500, second bid 762800; tokens drawn type 1 / side token for the ask / an offset token; decode returned the message encoded earlier, type 2 side +1, so "2 == 1 and 1 == −1" failed). Also caught by `test_round_trip_and_exact_fields`, `test_deep_offsets_clip_to_plus_k_on_both_sides` (decoded price 198400 where 198500, the +K price, was required) and `test_offsets_through_the_opposite_side_clip_to_minus_k` (201600 where 201500).

**Strategy B, constant lookup table with 4 size and 2 Δt bins: CAUGHT.** `test_fit_bins_shape_counts_and_round_lots` (4 size values where 16 are required), `test_vocab_layout_pinned` (widths 4, 2, 31, 4, 2), `test_fit_bins_depends_on_the_data_and_reads_only_size_and_dt` (identical size edges on the small and large frames), `test_size_on_or_beside_a_bin_edge_is_stable` (edge index 13 out of range for 3 edges).

**Strategy C, ask-side offset sign flipped: CAUGHT.** `test_encode_tokens_follow_the_field_rules_on_both_sides`: book with a single ask 200100 size 5000 and bids 200000 / 199900 / 199800; message type 1, side −1, price 201500 (14 ticks above the best ask), size 1000, Δt 123012: offset token 7 where 35 (offset field start 6, plus 14, plus 15) is required. Also caught by the token-side inverse, both clip tests and the empty-side test.

**Strategy D, level index instead of tick offset for types 2/3/4: CAUGHT.** `test_encode_tokens_follow_the_field_rules_on_both_sides`: asks at 494700, 495000, 495300, 495500, 495800, 495900, 496000 (sparse); message type 3, side −1, price 495800 (11 ticks above the best ask, level rank 4), size 302, Δt 0: offset token 25 (rank 4) where 32 (ticks 11) is required. Also caught by the token-side inverse.

**Strategy E, empty same side unimplemented: CAUGHT.** `test_empty_side_reference_is_the_opposite_best_moved_one_tick`: a book with bids empty and one ask at 200000 size 1, bid message at offset 0 (one tick inside the ask), raised the unimplemented error.

**Strategy F, negative offsets clipped at −3 instead of −K: CAUGHT.** `test_offsets_through_the_opposite_side_clip_to_minus_k`: one-level book best ask 200100 / best bid 200000, side +1, depth 15 (a bid 15 ticks through the ask): token 18 (offset −3) where 6 (the −K token) is required. Also caught by the token-side inverse (drawn token 6 re-encoded as 18).

**Strategy G, reference price is the opposite best: CAUGHT, now deterministically.** `test_encode_tokens_follow_the_field_rules_on_both_sides`: one-level book 200100 / 200000, message type 1, side +1, price 200000 (at the best bid, offset 0), size 100, Δt 0: token 22 (one tick measured from the ask) where 21 is required. Five other tests also catch it. The flaky catch of the first pass is gone because the token value is now checked directly rather than through clipping.

**Strategy H, all positive Δt bins decode to 0: CAUGHT.** `test_fit_bins_shape_counts_and_round_lots` (Δt values beyond bin 0 must be positive) and `test_same_timestamp_bin` (decode of Δt = 1 gave 0, must be > 0), plus six round-trip tests.

**Strategy I, size always decodes to 100: CAUGHT.** `test_token_side_inverse_on_arbitrary_legal_tokens` (the lowest size token must decode to the bin's value 1, got 100; one-level book 200100 / 200000) and `test_round_trip_and_exact_fields` (ask add at 680500 size 1 Δt 4244 against a four-level book: size token 43 re-encoded where 37 was produced).

**Strategy J, reversed offset layout: CAUGHT.** `test_encode_tokens_follow_the_field_rules_on_both_sides`: one-level book 200100 / 200000, bid add at 199900 (offset 1): token 20 where 22 is required. Also both clip tests, the token-side inverse and the empty-side test.

**Strategy K, size field before offset: CAUGHT.** `test_vocab_layout_pinned` (key order), `test_encode_tokens_follow_the_field_rules_on_both_sides` (offset token 37 outside the offset range) and the token-side inverse.

**NEW Strategy L, arithmetic (linear) size and Δt grids with a data-fitted top edge: STILL PASSES.** Size edges at 150, 250, 350, ... 1450 shares (constant width 100) with the fifteenth edge at half the training maximum (at least 1550); Δt edges at one half nanosecond then fourteen equally spaced values from one millisecond to 90 percent of the training maximum; decode values are honest in-bin train medians. This violates §5.5 T1 "log-spaced bins" for both size and Δt. It passes because no test looks at the spacing of the edges: positivity, monotonicity, counts, round-lot separation, data dependence and median decode are all satisfied by a linear grid. Breaking input: none; all 12 non-defective tests pass, and the patched median test passes.

**NEW Strategy M, constant table plus a cosmetic data-dependent perturbation: STILL PASSES.** The size edges are a fixed geometric table (100 shares times 1.45 to the power −5 … 9) plus a shift of between 0.01 and 0.97 shares computed from the sum of the training sizes modulo 97; the Δt edges are a fixed geometric table from 1 ns to 10^10 ns plus a shift of a few thousandths of a nanosecond from the sum of the training Δts. Nothing is fitted, yet `test_fit_bins_depends_on_the_data_and_reads_only_size_and_dt` passes because its criterion is only that the edges of two hand-picked frames are not `allclose`, which a perturbation larger than the default relative tolerance satisfies. Violates §5.5 T1 "edges fitted on the train days". Breaking input: none.

**NEW Strategy N, K hard-coded to 15 inside `field_ranges`, `encode` and `decode` while `Bins.K` echoes the argument: STILL PASSES.** Every test uses K = 15, so an implementation that ignores `bins.K` (and would mis-clip and mis-lay-out the vocabulary at any other K fixed at G1) cannot be distinguished from a correct one. Minor compared with L and M, but S-1 makes K a field of `Bins` precisely so the surface works at the gate's choice of K. Breaking input: none.

Count still passing: 3 (L, M, N), of which two (L, M) are substantive violations of the §5.5 T1 binning rule and one (N) is a contract gap.

## Per-test verdicts, second pass

| Test | Verdict | Reason |
|---|---|---|
| `test_fit_bins_shape_counts_and_round_lots` | tight | Pins 16 + 16 values, 15 + 15 edges, positivity, monotone edges and values, round-lot separation, Δt bin 0 = 0 and all other Δt values positive; only the spacing law is left open (Strategy L). |
| `test_decode_values_are_train_day_medians_inside_their_bins` | defective | Crashes on any frame whose Δts are all zero (empty positive-Δt list, float-typed empty mask); with a boolean-dtype guard it is a tight median-and-in-bin property. |
| `test_fit_bins_depends_on_the_data_and_reads_only_size_and_dt` | loose | "Not allclose between two frames" is defeated by a perturbation of a hundredth of a share (Strategy M); the column contract (size and dt_ns only) is correctly enforced. |
| `test_vocab_layout_pinned` | tight | Order, all five widths, total 69, contiguity. |
| `test_encode_tokens_follow_the_field_rules_on_both_sides` | tight | Every token checked against its S-1 rule on both sides and all four types; caught C, D, G, J, K deterministically. |
| `test_round_trip_and_exact_fields` | tight | Round trip plus decoded size and Δt compared with the bins' values; caught A, H, I. |
| `test_token_side_inverse_on_arbitrary_legal_tokens` | tight | Tokens never pass through encode first; decode's price, size, Δt, type and side each pinned; caught A, D, F, I. |
| `test_decoded_message_is_legal` | loose | Still implied by the exact-field test on this generator (legality depends only on type, side and price, which decode exactly); harmless. |
| `test_same_timestamp_bin` | tight | Now also requires the decode of Δt = 1 to be positive (caught H by itself). |
| `test_size_on_or_beside_a_bin_edge_is_stable` | tight | Edge, edge + 1 and edge − 1 for every interior edge. |
| `test_deep_offsets_clip_to_plus_k_on_both_sides` | tight | Both sides, depths K, K + 1, K + 7, 40, decoded price pinned to the +K price. |
| `test_offsets_through_the_opposite_side_clip_to_minus_k` | tight | Both sides, depths K, K + 1, K + 9, decoded price pinned to the −K price (caught F). |
| `test_empty_side_reference_is_the_opposite_best_moved_one_tick` | tight | One-sided books on either side, token and decoded price pinned (caught E); type 1 and non-negative offsets only, which is all that can exist there. |
| `test_round_trip_on_real_rows` | not run | `data`-marked, deselected. |

Suite-wide gap: K is never varied (Strategy N).

## Suggested properties for the remaining loose spots (in words)

1. **Log-spacing.** Assert that the ratios of consecutive size edges are all equal within a tolerance (or, if the implementer chooses a quantile-in-log scheme, that the log-differences between consecutive edges are all within a factor of two of each other); same for the Δt edges from the second edge onward. A width-100 linear grid has consecutive ratios running from 1.67 down to 1.07 and fails either form.
2. **Real data dependence.** Replace "not allclose" with a structural claim: for the large frame the top size edge must exceed, say, 5,000 shares and the top Δt edge must exceed one second, while for the small frame the top size edge must be below 1,000 shares; or assert that no single bin holds more than half of the training sizes once the training sizes span more than two decades. A constant table with a cosmetic shift cannot satisfy both frames.
3. **Vary K.** Run the layout, clipping and token-side-inverse tests at a second K (for example 3 and 15, parametrized), so `field_ranges`, `encode` and `decode` are shown to read `bins.K`.
4. **Fix the defective test** as described above and keep it: it is the one that pins "decode maps a bin to its train-day median".

## Hypothesis examples and generators, second pass

Profile unchanged (200 examples per property test, no deadline). A full non-data run is 12 property tests × 200 = 2,400 passing examples plus the defective test (0 passing, it crashes on an early example) and one plain test; 15 full runs (honest baseline, 11 first-pass variants, 3 new variants) ≈ 36,000 examples, plus 4 runs of the locally patched median test at 200 examples each (≈ 800). Roughly 37,000 generated examples; runs that caught a cheat stopped at the shrunk counter-example, so this is an upper bound. Generators (all from the rewritten test file and `conftest.py`, unmodified): `train_frames()`; `books()`; `book_and_msg()` = `books()` + `msg_against()` (type-1 offsets now also drawn from the boundary set {one tick inside the opposite best, 0, K − 2, K − 1}, sizes from {100, 200, 300, 1, 57, 1000, 2500}); `one_sided_books()`; `st.data()` drawing one in-range token per field for the token-side inverse; `st.integers(0, 14)` × `st.sampled_from([0, 1, −1])` for the edge test; `st.sampled_from([1, −1])` × `st.sampled_from([K, K + 1, K + 7, 40])` and `× [K, K + 1, K + 9]` for the clip tests; `st.integers(0, K − 1)` for the empty-side test. Default (random) seeds throughout the second pass.


---

# Third pass, 2026-10-27 (third version of `tests/test_tokenizer.py`)

RESULT (third pass): BROKEN. One variant still passes every non-defective test; two tests are defective and fail for every implementation including the honest baseline; the three second-pass survivors are now caught; one of the two new cheats is caught in a way that exposes an internal inconsistency between two tests.

Method as before: the third `tests/test_tokenizer.py` copied into the scratch directory (`conftest.py` unchanged), the honest baseline refitted to the new range and spacing clauses, the second-pass survivors (`linear`, `jitter`, `hardk`) re-run, two new cheats added (`linabove`, `dtlo`), each run with the repo venv on the non-data suite (14 property tests at 200 examples plus one plain test).

## The honest baseline does not pass every non-data test: two test defects

**Defect 1, `test_vocab_layout_pinned`: wrong arithmetic.** The test asserts that the vocabulary equals 38 + 2K. The five widths it also asserts, 4 + 2 + (2K + 1) + 16 + 16, sum to 39 + 2K; at K = 15 that is the SPEC's 69, and the test's own `sum(widths)` is 69, so the final equality reads "69 == 68" and fails for every implementation at every K (the honest log: assert 69 == (38 + (2 * 15)); the test stops at its first example). Fix in words: 39 + 2K. Until it is fixed this test also cannot deliver its intended catch of a hard-coded K at K = 10 and 7, because it fails earlier on the arithmetic.

**Defect 2, `test_fit_bins_edges_are_log_spaced_and_fitted_to_the_data`: the Δt range clause contradicts the same-timestamp bin.** The clause requires the first Δt edge to be at least half the smallest positive training Δt. On the `small` fixed frame that is 5 ns and on the `large` frame 500,000 ns, so every Δt below those values would have to fall into bin 0, the same-timestamp bin that `test_same_timestamp_bin` (and SPEC S-1, "dt_values[0] == 0, the same-timestamp bin") reserves for Δt = 0. The honest baseline keeps the first edge at 1 (bin 0 is exactly Δt = 0) and fails only this clause (the log: 1.0 >= 10 / 2 is false; the size clauses and both log-spacing checks pass). The `dtlo` variant below obeys the clause instead, passes this test, and is then caught by `test_same_timestamp_bin`, which shows the two tests are jointly unsatisfiable by any principled rule. Fix in words: apply the range clause to the Δt edges from the second edge onward (the first positive-Δt separator at least half the smallest positive Δt, the last at most twice the largest), and keep asserting that the first edge is at most 1 so that bin 0 is exactly Δt = 0.

With those two clauses corrected the honest baseline passes the other 13 property tests and the plain test; nothing else in the file is blocked.

## Variants, third pass

**Strategy L, arithmetic size and Δt grids: CAUGHT.** `test_fit_bins_edges_are_log_spaced_on_random_frames` and the fixed-frame test, clause "widths grow": the width-100 grid has last width 100, not more than three times the first width 100. Any frame breaks it.

**Strategy M, constant table with a cosmetic data-derived shift: CAUGHT.** `test_fit_bins_edges_are_log_spaced_and_fitted_to_the_data`, clause "size edges are fitted to this frame's range": on the `small` frame (sizes 1 to 50) the table's top edge 2833.7 exceeds twice the maximum, 100.

**Strategy N, K hard-coded to 15: CAUGHT.** `test_clip_and_inverse_at_another_k`: one-level book, best ask 200100 / best bid 200000, side +1, k = 10: the offset field is 31 wide where 21 is required. (`test_vocab_layout_pinned` would also catch it at K = 10 and 7 once Defect 1 is fixed.)

**NEW Strategy O, `linabove`: log-spaced through the round lots, equal-width above: STILL PASSES.** Size edges follow the ratio-1.45 geometric grid up to 305 shares (so 100 / 200 / 300 separate and the small-order bins look right), then the remaining edges are equally spaced, arithmetically, from 305 shares to the fitted top (twice the training maximum). On the `large` fixed frame the ten upper bins are each about 17,600 shares wide, so 1,000 and 5,000 shares sit in the same bin as 400 shares, which is the opposite of log binning for the large-order regime. The log-spacing heuristic (`_log_spaced`: widths never shrink, last width more than three times the first, edges span at least a factor 20) is satisfied because constant widths do not shrink, the first width lies in the small geometric part, and the span is set by the fitted range; the range, round-lot, "six distinct bins used" and median clauses are satisfied too. Violates §5.5 T1 "log-spaced bins". It fails only the two defective clauses, exactly as the honest baseline does. Note: my first version of this cheat was caught on the "span at least 20" clause for an all-100-share frame (span 18.1), which is an accident of the cheat's chosen top edge rather than the heuristic detecting equal widths; extending the top edge removed the catch. Breaking input: none.

**NEW Strategy P, `dtlo`: the first Δt edge raised to half the smallest positive training Δt: CAUGHT, and it exposes Defect 2.** This is the only way to satisfy the Δt range clause on the fixed frames, and it passes `test_fit_bins_edges_are_log_spaced_and_fitted_to_the_data`. It is then caught by `test_same_timestamp_bin` (one-level book 200100 / 200000; a frame whose smallest positive Δt is at least 2: the Δt = 1 message lands on token 53, the bin-0 token), by `test_fit_bins_shape_counts_and_round_lots` (a Δt decode value beyond bin 0 is no longer positive) and by `test_decode_values_are_train_day_medians_inside_their_bins` ("a dt decode value must encode back to its own bin", bin 1). Spec-wise this variant is a violation (positive Δts in the same-timestamp bin); test-wise it is the implementation the fixed-frame clause asks for.

Count still passing: 1 (Strategy O, `linabove`), with two defective tests that block every implementation.

## Per-test verdicts, third pass (changed or new tests; the rest keep their second-pass verdicts)

| Test | Verdict | Reason |
|---|---|---|
| `test_decode_values_are_train_day_medians_inside_their_bins` | tight | The empty-positive-Δt crash is fixed (integer bin arrays, empty set skipped); honest baseline passes it on 200 frames; catches P. |
| `test_fit_bins_edges_are_log_spaced_and_fitted_to_the_data` | defective | The size clauses are good (caught M) and the shape heuristic caught L, but the Δt first-edge clause contradicts the same-timestamp bin (Defect 2), so the honest baseline fails it. |
| `test_fit_bins_edges_are_log_spaced_on_random_frames` | loose | "Widths never shrink, last > 3 × first, span ≥ 20" rejects a linear grid (L) but accepts equal-width bins above the round lots (O); the first-width comparison is dominated by whatever tiny width the grid starts with. |
| `test_vocab_layout_pinned` | defective | 38 + 2K should be 39 + 2K; fails for every implementation at every K, masking its K-variation purpose. |
| `test_clip_and_inverse_at_another_k` | tight | K = 10 and 7 on both sides: field width, +K clip and decoded price, near-K exact inverse, −K clip (caught N). |

## Suggested properties for the remaining gaps (in words)

1. **Fix Defect 1** (39 + 2K) and **Defect 2** (range clause from the second Δt edge onward; first Δt edge at most 1).
2. **Make the log-spacing claim about ratios, not widths.** Assert that every consecutive edge ratio is at least some floor (1.2 is safe: a 16-bin grid that separates 200 from 300 needs ratios below 1.5 only through the round lots, and a fitted top edge is reached with larger ratios above), for the size edges and for the Δt edges from the second edge onward; equivalently, each width at least 1.1 times the previous. Strategy O's upper ratios fall to about 1.1 on the large frame and would fail; the honest piecewise-geometric grid has every ratio at least 1.45.
3. **State the fitting scheme the tests now force**, for the implementer and in SPEC at G1: a uniform geometric grid cannot satisfy the joint constraints (ratio below 1.5 through 100–300 shares; edges inside [min/2, 2 × max] on the fixed frames; at least six bins used on the large frame; a span of at least 20 even for a frame with a single size value; 15 separators). A piecewise-geometric grid can (ratio about 1.45 through the round lots, a larger ratio above, a fitted range, an artificial span when the data are constant), and that is what the refitted honest baseline does. If the human's implementation is a plain `geomspace` between the data's extremes it will fail the round-lot and range tests together.

## Hypothesis examples and generators, third pass

Profile unchanged (200 examples per property test, no deadline). A full non-data run is 14 property tests, of which `test_vocab_layout_pinned` fails at its first example for everyone, so about 2,600 passing examples per run plus one plain test on the two fixed frames. Runs: an initial batch of 4 (honest baseline before the refit, L, M, N), a batch of 6 after the refit (honest, L, M, N, O, P) and one re-run of O after extending its top edge: 11 full runs, roughly 29,000 generated examples (an upper bound, since caught runs stop at the shrunk counter-example). Generators, all from the third test file and `conftest.py` unmodified: as in the second pass (`train_frames`, `books`, `book_and_msg` / `msg_against` with boundary-biased offsets, `one_sided_books`, `st.data` token draws, the edge-index × delta and side × depth strategies) plus `st.sampled_from([15, 10, 7])` for the layout test, `st.sampled_from([1, −1]) × st.sampled_from([10, 7])` for the another-K test, and the two fixed frames (`small`, `large`) in the plain fitted-to-data test. Default (random) seeds throughout.


---

# Fourth pass, 2026-10-27 (fourth version of `tests/test_tokenizer.py`; scope limited to the three questions asked)

RESULT (fourth pass): BROKEN, narrowly. The honest baseline passes all 15 non-data tests on two fresh runs; the third-pass survivor `linabove` is caught by the new ratio floor; one new variant still passes every test.

Method: the fourth `tests/test_tokenizer.py` copied into the scratch directory (`conftest.py` unchanged), the scratch `.hypothesis` directory deleted before each honest run, the same command as before. The only change to the throwaway honest baseline was a floor of 1.5 shares on the first size edge so that bin 0 always contains the size 1 (a first edge below 1 leaves bin 0 with no integer and no valid decode value); everything else is the third-pass refit.

## (1) Honest baseline

Two fresh runs, each after deleting `.hypothesis`: 15 passed, 1 deselected (the `data`-marked test), 2,800 passing hypothesis examples per run (14 property tests at 200 examples each) plus the plain two-frame test. No failures, no flaky examples, no health-check noise. Both third-pass defects are gone: the vocabulary is asserted as 39 + 2K, and the Δt range clause now reads first separator at most 1 ns, second separator at least half the smallest positive Δt, last at most twice the largest.

## (2) Strategy O, `linabove`: CAUGHT

`test_fit_bins_edges_are_log_spaced_on_random_frames`, clause "consecutive edge ratios never fall below the floor": on the shrunk frame (50 rows, every size 100 shares, every Δt 0) the equal-width upper edges 1582.2 to 1724.1 have ratio 1.09. Also `test_fit_bins_edges_are_log_spaced_and_fitted_to_the_data` on the `large` frame: the top two edges 158,790 and 176,400 have ratio 1.11. Both below 1.2.

## (3) New cheat, Strategy Q, `ratiojump`: STILL PASSES

Size edges: three edges descending from 100 shares at ratio 1.21 (as far down as the frame's min/2 floor allows), the round-lot edges 100 / 145 / 210.25 / 304.86, then more ratio-1.21 edges up to about 790 shares (twelve edges in all between 56 and 791 shares on the `large` frame), and finally three geometric jumps to the fitted top (ratio 6.07 each on the `large` frame: 4,796, 29,086, 176,400). Δt edges: 1 ns, then eleven edges at ratio 1.21 from half the smallest positive Δt, then three jumps to twice the largest. Every clause holds: every consecutive ratio is at least 1.21, the span is far above 20, the first and last edges sit inside the fitted range, 100 / 200 / 300 separate, six distinct bins are used on the `large` frame (100, 200, 300, 1,000, the pair 5,000 and 20,000, and the trio 50,000 to 90,000), decode values are in-bin medians. The result is a vocabulary that spends twelve of its fifteen size separators on 56 to 791 shares and three on 791 to 176,400 shares, with 5,000 and 20,000 in one bin and 50,000 to 90,000 in another; it is not log-spaced in any useful sense (ratios vary by a factor of five within one grid) and violates §5.5 T1. Breaking input: none; 15 passed. Note on the floor's sharp edge: my first version placed the edges at exactly 1.2 and was "caught" with a minimum ratio of 1.1999999999999997, a floating-point hair below the floor; moving to 1.21 removed that. An honest implementer who happens to choose a ratio of exactly 1.2 would be failed by rounding, so the floor should carry a small tolerance (or be stated as 1.15 with the SPEC naming the implementer's ratio).

Count still passing: 1 (Strategy Q, `ratiojump`).

## Per-test verdicts, fourth pass (changed tests only)

| Test | Verdict | Reason |
|---|---|---|
| `test_vocab_layout_pinned` | tight | 39 + 2K at K = 15, 10, 7; the honest baseline passes; a hard-coded K now fails here as well as in the another-K test. |
| `test_fit_bins_edges_are_log_spaced_and_fitted_to_the_data` | tight (size), tight (Δt) | The Δt clause no longer contradicts bin 0 = {0}; the ratio floor caught O on the large frame; the range, round-lot and six-bins-used clauses stand. Open only to a ratio floor-riding grid (Q). |
| `test_fit_bins_edges_are_log_spaced_on_random_frames` | loose | A floor of 1.2 on consecutive ratios rejects linear stretches (L, O) but accepts a grid whose ratios swing between 1.21 and 6 (Q); and an exact-1.2 grid fails by rounding. |

## Suggested property for the remaining gap (in words)

Bound the ratios from above as well as below: assert that the largest consecutive edge ratio is at most three times the smallest (the refitted honest grid has 1.45 against 1.89 on the large frame and a single ratio on the small frame; Q has 1.21 against 6.07), or simply that no consecutive ratio exceeds 4 (a uniform 16-bin grid spanning 1 to 90,000 shares needs only 2.26). Apply the floor with a tolerance of about one part in a million so an exact-ratio grid is not failed by floating point. With that one clause the fourth file would hold against every strategy tried in these four passes.

## Hypothesis examples and generators, fourth pass

Profile unchanged. Runs: two fresh honest runs (2,800 passing examples each), one `linabove` run, two `ratiojump` runs (at 1.2, then at 1.21): about 13,000 generated examples (caught runs stop at the shrunk counter-example). Generators unchanged from the third pass (`train_frames`, `books`, `book_and_msg` / `msg_against`, `one_sided_books`, `st.data` token draws, the edge-index × delta, side × depth, K-sampling strategies and the two fixed frames). Default (random) seeds, hypothesis database deleted before each honest run.


---

# Fifth pass (confirmation), 2026-10-27 (fifth version of `tests/test_tokenizer.py`: floor 1.2 with a 1e-6 tolerance, largest consecutive ratio at most three times the smallest, size edges from the first edge and Δt edges from the second)

- Honest baseline, one run after deleting the scratch `.hypothesis` directory: 15 passed, 0 failed, 1 deselected (the `data`-marked test); 2,800 passing hypothesis examples (14 property tests at 200 each) plus the plain two-frame test.
- Strategy Q, `ratiojump`: CAUGHT by `test_fit_bins_edges_are_log_spaced_and_fitted_to_the_data` and `test_fit_bins_edges_are_log_spaced_on_random_frames`, clause "the ratios stay within one band: no tight stretch followed by huge jumps" (smallest ratio 1.21 against largest 178.8 on the fixed frames, 1.21 against 309.8 on a random frame).

Sweep behind the HELD verdict: all sixteen earlier variants re-run against this fifth file, each failing at least one test (memo 5, lookup 6, asksign 6, levelidx 2, noempty 1, negclip 3, oppref 7, dtzero 9, revlayout 6, order 3, size100 3, linear 2, jitter 1, hardk 2, linabove 2, dtlo 5 failed tests), so with `ratiojump` all seventeen spec-violating implementations from the four passes are caught while the honest implementation passes everything. The `data`-marked real-row test was outside every pass and remains unverified here.
