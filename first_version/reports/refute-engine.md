RESULT: HELD
(fourth-pass verdict, 2026-10-27, after the third update of tests/test_book.py: the honest engine passes all 16 non-data tests on 2 of 2 fresh runs; the two third-pass survivors and one new cheat are caught; 0 of 34 spec-violating variants pass. The first-, second- and third-pass sections, each BROKEN at the time, are kept intact below; see the dated "Fourth pass" section at the end.)

# Refutation of tests/test_book.py (engine properties, directive §5.5 T2 / SPEC S-3)

Date: 2026-10-27. Method: a throwaway `Book` was written in a scratch directory outside the repo (honest by default, with
switchable spec violations), and `tests/test_book.py` was run once per violation with `-m "not data"` against the repo's
`.venv`. The honest engine passes all 8 selected tests. Twenty-two violations were tried: eighteen pass every test,
four are caught. A differential run against the honest engine, using the file's own generator, confirmed for each
passing violation whether the generator actually reaches the violated code path (so that "passes" is distinguished
from "never exercised"). Nothing in the repo was modified except this file; the throwaway implementation is not
included and was not copied into the repo.

The root weakness: the property test's conservation identity is computed over the `rows` the engine itself
reports, and its never-crossed check reads the book through the engine's own `levels()`. Anything the engine
silently refuses to do, or misreports, is invisible, and the six unit tests pin only one example each.

## 1. Cheating strategies tried

### Passed every test (spec-violating implementations the file accepts)

**Silent add drop.** Every legal type-1 message passes the crossing and beyond-K checks and is then discarded:
no row, no volume change, no counter. Violates S-3 "Type 1: add `size` at the level" (and the T2 directive's
"Type 1 adds size at the level"). No test caught it. The generator reached the dropped path in 191 of 200
examples, so this is a real hole, not a vacuous pass: the file never asserts that a legal message is applied.

**Silent delete and unclipped-cancel drop.** A type 3 at a non-empty level and a type 2 smaller than or equal to
the level are discarded with no row and no counter; only the clipped type-2 path (which the unit test pins) and
the empty-level path (counted) behave. Violates S-3 "Type 2: remove `size` at the level" and "Type 3: empties the
level". No test caught it; exercised in 189 of 200 examples. No test anywhere applies a type 3 to a non-empty
level.

**Lazy market-order walk.** A type 4 walks at most two levels and silently discards the remainder, never
counting `market_exhausted` or `market_unfilled_size`. Violates S-3 "walks deeper on the same side, one applied
row per level touched" and the exhaustion counters. No test caught it (the walk unit test needs exactly two
levels); exercised in 110 of 200 examples.

**Exhaustion never counted.** An honest walk whose unfilled remainder is forgotten: `market_exhausted` and
`market_unfilled_size` are never incremented. Violates S-3's type-4 exhaustion rule. No test caught it; the
generator produced a type 4 larger than the side's whole volume 66 times (44 of 200 examples) and no assertion
reads either counter.

**Stale touch pointer for market orders.** The type-4 handler reads the best from a pointer fixed at seed time;
once a walk or clipped cancel empties the original best, every later market order on that side is dropped as
`market_at_empty` even though deeper levels hold size. Violates S-3 "removes `size` from the best of side d".
No test caught it (the walk unit test does its two levels inside one call, and a dropped message conserves
trivially); exercised in 127 of 200 examples. This is the "touch moves after the best empties" failure the task
asked about.

**Stale `row()`.** `row()` returns the seed snapshot forever while `apply` returns a correct `book_row`.
Violates S-3 "`Book.row()` exports the 10 best non-empty levels per side". No test caught it: every assertion on
exported state after an apply reads the returned `book_row`, and the two uses of `row()` after seeding are taken
before the message. Diverged in 200 of 200 examples. Note that even the data-marked replay test would pass with
this engine, since it asserts only that the report file exists.

**Message `dt_ns` on every walk row.** Every row of a walk carries the message's `dt_ns` instead of the first row
only. Violates S-3 "first row carries the message's `dt_ns`, later rows 0". No test caught it: the only walk
example uses `dt_ns = 0`, where both conventions coincide, and the property test never reads field 4. Exercised in
135 of 200 examples. The clock itself (S-3 "advanced by the decoded `dt_ns`") has no test surface at all.

**`levels()` shifted one tick deeper.** `levels(side)` returns ticks 1..K from the touch, so index 0 is never
the best. Violates S-3 "index 0 = the touch". No test caught it. The seeding test checks the window is
arithmetic and that visible prices *inside* the window carry the right size, but never compares the window's first
price to the visible best; the touch simply falls outside the window and is skipped by the `if idx.any()` guard.
Diverged in 200 of 200 examples.

**`levels()` anchored at the seed touch forever.** The window never re-anchors after the best changes. Same
clause violated; no test caught it; diverged in 168 of 200 examples.

**Blind `levels()`.** `levels()` returns a correctly spaced window a thousand ticks away from the book with all
sizes zero, while storage, `apply`, `row()` and counters are honest. Violates S-3's `levels()` contract. No test
caught it, and it makes the property test fully vacuous: 0 of 5,336 generated intents resolved to a message,
because the resolver sees two empty sides. The seeding test passes because no visible price lies in the window
and every window tick is "correctly" empty.

**Beyond-K off by one.** The add check rejects offsets strictly greater than K, so an add at offset exactly K is
applied. Violates S-3 "an offset ≥ K is `offset_beyond_k`". No test caught it: the unit test probes offset
K + 2 only, and over roughly 5,300 generated messages the generator produced 0 adds at offset ≥ K (its offsets
are drawn from 0..K−1). Never exercised, so this is a generator gap plus a loose unit example.

**No growth toward the touch.** Storage cannot extend to a price better than its stored base; such an add is
dropped and counted `offset_beyond_k`. Violates S-3 "grown on demand so a touch-improving add never drops
resting volume" and "a type-1 may also address a negative offset strictly inside the spread". No test caught
it; exercised in only 16 of 200 examples, and only through the empty-side path of the resolver.

**Fixed-K truncation on touch improvement.** When an add improves the touch the deepest stored tick is
discarded. Violates the same S-3 storage clause. No test caught it, and it was never exercised: the resolver
produces type-1 prices at or deeper than the same-side best (offset 0..K−1), so a touch-improving add on a
non-empty side (negative offset) is never generated (0 negative offsets in roughly 5,300 messages).

**Crossing rejected only within one tick.** An add at the opposite best or one tick through is rejected, deeper
crossing adds are applied. Violates S-3 "a price at or through the opposite best is a crossing attempt". No test
caught it: the unit test probes exactly those two prices and the generator constructs adds that are legal by
construction. Contrived, but it shows the crossing rule is pinned by two points, not a property.

**Negative size after a clipped cancel.** An over-sized type 2 subtracts the whole requested size, leaving the
level negative, yet emits the type-3 row with the level's size and counts `cancel_clipped`. Violates S-3 and the
S-8 MUST "every size ≥ 0". No test caught it: the clipped-cancel unit test asserts neither `volume` nor
`levels` after the clip (the negative tick is hidden from `row()` because the export keeps only sizes > 0), and the
property test never generates an over-sized cancel. The resolver's comment says the size "may equal or exceed the
level", but its modulo expression caps the size at the level: across 779 generated type-2 messages, 0 exceeded the
level and 1 equalled it. The only MUST that the property test claims to guard against negative sizes is therefore
asserted on inputs that cannot produce one.

**Equal-size cancel treated as clipped.** A type 2 whose size equals the level is emitted as a type-3 row and
counted `cancel_clipped`. Violates S-3 "`size` larger than the level". No test caught it; reached in 9 of 200
examples (the boundary case the generator can produce) and the property test ignores row type and counter names.

**Applied cancels reported as type-4 rows.** Every applied type 2/3 is reported as a type-4 row of the same
size. Violates S-1 "`rows` are the messages actually applied". No test caught it; exercised in 172 of 200
examples: the conservation sum treats types 2, 3 and 4 identically, so row type is never checked outside the
one clipped example.

**`empty_touch` never counted.** Violates S-3 "After any apply, a side with no visible level counts
`empty_touch += 1`". No test caught it; 49 of 200 examples emptied a side. No assertion references this counter.

### Caught (the file held against these)

**Seeding by index instead of tick.** The classic bug §10.1 warns about: the i-th visible level is stored at the
i-th tick below the best. Caught by `test_snapshot_seeds_exactly_with_gaps_as_empty_ticks` on the row with one
ask (200100, 1) and bids (200000, 1), (199800, 1): the engine exported the second bid at 199900 instead of
199800. Hypothesis shrank to this minimal one-gap book.

**Locked book allowed.** The crossing check rejects only prices strictly through the opposite best, so an add
at the opposite best is applied. Caught by `test_crossing_add_is_rejected_and_counted` with the add
(1, +1, 50100, 100, 0) against best ask 50100: a row came back instead of an empty list.

**Volume over the K-window only.** `volume(side)` sums the K ticks from the touch rather than all storage.
Caught by `test_legal_sequences_never_cross_and_conserve`: seed asks 200100..200700 dense then 201000, 201300,
201600 (the deepest at offset 15 = K, outside the window), one bid (200000, 1); a single type 2 of size 1 at the
ask touch moved the window one tick and pulled the deepest level in, so volume stayed 9 while the rows summed to
−1. This is the one place the property test probes storage beyond K, and it does so only because gapped seeds can
span more than K ticks.

**Cumulative counters returned per call.** `apply` returns the running totals instead of this call's
increments. Caught by `test_crossing_add_is_rejected_and_counted` on its second message (2 == 1).

## 2. Test-by-test verdict

| Test function | Verdict | Reason |
|---|---|---|
| `test_legal_sequences_never_cross_and_conserve` | loose | Conservation is relative to the engine's own `rows` and never-crossed reads the engine's own `levels()`, so silent drops, stale touch, misreported rows, wrong `dt`, lying `levels()` and uncounted exhaustion all pass; the generator never produces over-sized cancels, negative offsets, offsets ≥ K or crossing adds. It did catch the K-window `volume` bug. |
| `test_snapshot_seeds_exactly_with_gaps_as_empty_ticks` | loose | Tight on tick-vs-index seeding (caught it), but never compares the window's first price to the visible best and skips visible levels outside the window, so a shifted, stale or blind `levels()` passes. |
| `test_execution_larger_than_best_walks_and_conserves` | tight | Pins row types, per-level prices, total, side volume and the exported touch for its example; only weakness is `dt_ns = 0`, which cannot distinguish "first row carries dt" from "every row" or "none". |
| `test_delete_at_empty_level_is_rejected_and_counted` | tight | Pins no-op, unchanged `book_row`, per-call and cumulative counter for its example; the positive case (type 3 at a non-empty level) exists nowhere in the file. |
| `test_crossing_add_is_rejected_and_counted` | tight | Probes at-best and one-tick-through, two messages, so it caught both the locked-book and cumulative-counter cheats; deeper crossings are unprobed. |
| `test_cancel_larger_than_level_empties_it_and_counts_clipped` | loose | Asserts the row, the counter and the exported touch but not `volume` or `levels`, so a negative residual size passes; the equal-size boundary is untested. |
| `test_add_beyond_k_is_counted_not_applied` | loose | Probes offset K + 2 only; an off-by-one at exactly K passes, and the generator never reaches the boundary either. |
| `test_market_order_at_empty_side_is_counted` | tight | A side-swapped or price-addressed type 4 would produce rows here; pins the counter. |
| `test_replay_check_is_reported_not_asserted` | loose | By design (directive §15.2 reporting gate): asserts only that the report file exists; even a stale `row()` passes. Not run here (data-marked). |

## 3. Suggested additional properties (words only)

- **Legal messages are applied.** For every message the resolver produces (legal by S-2 with offset in range),
  `rows` is non-empty and the returned counters contain none of the rejection names. For types 1, 2 and 3 the single
  row equals the message, except that a type 3 and a clipped type 2 carry the level's size as a type-3 row. For a
  type 4 the row sizes sum to the minimum of the message size and the side's volume, the row prices move strictly
  deeper, each row size is at most that level's pre-apply size, and `market_exhausted` and `market_unfilled_size`
  are present exactly when the sum is short.
- **Independent oracle.** Maintain in the test a plain price-to-size dictionary per side (a dozen lines, no engine)
  updated from the same messages, and after every call assert `row()`, the returned `book_row`, `levels()` and
  `volume()` all agree with it. This single property removes the "engine grades its own rows" weakness and
  catches the stale `row()`, stale touch, lazy walk, silent drops and lying `levels()` at once.
- **Views agree.** After every call `row()` equals the returned `book_row`; `levels(side)` index 0 price equals
  the best price in `row()` (when the side is non-empty) and sizes match at every shared price; `volume(side)` is at
  least the sum of the ten exported sizes.
- **Seed anchor.** After `from_snapshot`, the first price of `levels(side)` equals the visible best, every visible
  level within K ticks appears in the window, and `volume(side)` equals the sum of the snapshot's sizes on that side
  even when the tenth level lies more than K ticks from the touch.
- **`dt_ns` placement.** With `dt_ns` drawn strictly positive, the first row of a type-4 walk carries it and every
  later row carries 0; for types 1 to 3 the single row carries it. If the `Book` exposes its clock, assert it
  advances by `dt_ns / 1e9` per call.
- **Generator repairs.** Let the type-2 size range up to twice the level (so clipping and the size ≥ 0 MUST are
  actually exercised); draw type-1 offsets from −(spread − 1) to K + 1 so touch-improving adds, offset exactly K and
  K + 1 occur, asserting `offset_beyond_k` increments exactly for offsets ≥ K and that a touch-improving add leaves
  the deepest level's size unchanged; occasionally emit a type 1 at or several ticks through the opposite best and
  assert rejection; emit a type 4 larger than the side's whole volume and assert the exhaustion counters.
- **Touch retreat.** After a walk or clipped cancel empties the best, a type 4 at the new best is applied (no
  `market_at_empty`), and a type 2 at the new best succeeds.
- **Counter accounting.** The cumulative `counters` equals the element-wise sum of every per-call dictionary
  returned so far, and `empty_touch` appears exactly when a side has no visible level after the call.

## 4. Examples run and generators used

The conftest profile `lobfid` sets `max_examples = 200` with no deadline. Each run of the file executes the two
`@given` tests to their limit: 200 examples of `books() × intents()` for the sequence property and 200 examples of
`books()` for the seeding property (400 hypothesis examples per run, plus the six example-based tests), repeated
once per cheat (22 cheats plus the honest baseline, 23 runs). Measured on one honest run, the 200 sequence examples
resolved 5,320 messages (about 27 per example; intent lists are 1 to 60 long). `books()` (from `tests/conftest.py`)
draws 1 to 10 levels per side, a mid of 20 to 80 dollars, a spread of 1 to 3 ticks, dense or gapped (1 to 3 ticks
between levels) and sizes 1 to 5,000. `intents()` (from the test file) draws a type from {1, 1, 1, 2, 3, 4}, a side,
an offset 0..K−1, a size 1..3,000 and a `dt_ns` 0..10^8, which `_resolve` turns into a legal message against the
live book (type-2 sizes capped at the level; type-4 price set to the best; type-1 price at or deeper than the
same-side best, or one tick inside the opposite best when the side is empty). The differential check used the
same two generators at 200 examples per cheat.


---

# Second pass, 2026-10-27 (tests/test_book.py rewritten in response to the first pass)

Method: the rewritten `tests/test_book.py` and `tests/conftest.py` (unchanged) were copied into the scratch directory and
the same throwaway engine (honest by default, 22 first-pass violations switchable, plus 6 new ones) was run with
`-m "not data"` against the repo's `.venv`. Nothing in the repo was modified except this file; nothing was copied into the
repo; the tests and SPEC were not edited.

## 0. Headline: the rewritten file rejects an honest S-3 engine

Before any variant was evaluated, the honest engine was run three times. It fails
`test_snapshot_seeds_exactly_with_gaps_as_empty_ticks` and `test_legal_sequences_apply_never_cross_and_conserve` every
time, and passes the ten unit tests. Three assertions contradict SPEC S-3 (`levels()` shows the first K ticks from the
touch; `row()` exports the 10 best non-empty levels whatever their distance; storage never truncates), and each was
observed directly on the file as written:

- **R1, view-count equality in the shared view check.** It requires `row()` to list exactly as many levels as the
  K-tick window holds (capped at 10). A side whose visible levels span K or more ticks breaks it: the seeding test's own
  first assertion forces `row()` to reproduce every seeded level, and the view check then forbids it. Observed input:
  asks 200100, 200200, 200300, 200400, 200700, 201000, 201300, 201600 (size 1 each; the last sits exactly K = 15 ticks
  from the touch), one bid 200000. `row()` shows eight asks, the window seven. Gapped seeds reach this often: 31 of
  400 generated sides in one 200-example run span K or more ticks. The same assertion also fires inside the sequence
  property after any inside-spread add that pushes a resting level past the window.
- **R2, walk effect indexed by the K-window.** The type-4 effect check looks up each row's price in a dictionary built
  from the pre-apply window, so an honest walk that reaches a level deeper than K ticks raises a key error. Observed
  input: bids 200000 and 199900 (size 1), ask 200100; a clipped cancel of size 2 at 200000, an add of 1 at 198500
  (offset 14 from the new touch 199900), an add of 1 at 200000 (inside the spread; 198500 is now 15 ticks deep), then a
  market order of 3: the honest engine emits rows at 200000, 199900 and 198500 and the check fails on the third.
- **R3, "untouched levels keep their sizes" read through the moving window.** After an inside-spread add improves the
  touch, levels at the far edge of the old window fall outside the new one and read as size 0. Observed input: nine dense
  asks 200100..200900, bids 200000, 199900, 199800; an ask add of 1 at offset 13 (201400); a bid market order of 2; then
  an ask add at offset −2 (199900, legal inside the spread): the honest engine keeps 201400 (volume is right) but the
  check reports "an untouched level changed".

Consequence: as written, no conforming engine passes the two property tests, so a variant "failing" them says nothing.
To measure what the properties would catch once repaired, a **diagnostic copy** was made in the scratch directory only
(never in the repo) with the minimum relaxations: R1 compares the two views on their common prefix and requires
`row()` to show at least as many levels as the window, R2 checks per-level effects only for rows inside the pre window,
R3 checks untouched levels only while they remain inside the new window; the copy also runs with no example database so
no stored failure is replayed between variants. The honest engine passes the diagnostic copy on three fresh runs. One
caveat found while doing this: relaxing R1 that way re-opens the first pass's "blind `levels()`" hole (an all-empty window
makes the sequence property vacuous and the relaxed count check passes), so the repair must keep the two-sided
agreement, as suggested in section 4 below.

Hypothesis's example database also matters for reading any "caught" result: the first sweep against the file as
written finished in about one second per variant because the honest engine's stored false-positive examples were
replayed, so every variant "failed" the two properties at the same input the honest engine fails. Only the unit-test
catches from that sweep are meaningful; the property-level catches below come from the diagnostic copy.

## 1. Results per variant (as written: unit tests of the file; properties: diagnostic copy)

Exercise counts are from a 200-example differential run against the honest engine with the new generator.

**First-pass variants (22): all caught.**

- **Silent add drop.** As written: caught by `test_offset_exactly_k_rejected_and_k_minus_one_applied`,
  `test_inside_spread_add_becomes_the_new_touch`, `test_touch_retreat_then_return_keeps_deep_volume`. Property: caught
  ("a legal message is applied: Applied.rows is non-empty"). Exercised 200/200.
- **Silent delete / unclipped-cancel drop.** As written: `test_deleting_the_best_moves_the_touch_and_the_window` (rows
  must equal the type-3 row carrying 100), `test_touch_retreat_then_return_keeps_deep_volume`. Property: caught. 167/200.
- **Lazy two-level walk.** As written: `test_execution_larger_than_the_whole_side_exhausts_and_counts` (asks 50100×100,
  50200×50, market order 1000: sum of rows must be 150 and `market_exhausted` 1). Property: caught. 113/200.
- **Exhaustion never counted.** As written: the same exhaustion test. Property: caught (`market_exhausted` equals 1 iff
  size exceeds the side's volume). 49/200.
- **Stale touch pointer for market orders.** As written: no unit test. Property: caught, input asks 200100×1,
  200200×1, bid 200000×1; a type 2 of size 2 at the ask touch (clipped, empties 200100), then a type 4 of 1 on the asks:
  the honest engine applies one row at 200200, the variant returns no rows and counts `market_at_empty`. Reliable in 3
  of 3 fresh runs. 144/200.
- **Stale `row()`.** As written: six unit tests through the shared view check (`Applied.book_row` must equal `row()`),
  first `test_execution_larger_than_best_walks_and_carries_dt_on_the_first_row_only`. Property: caught. 197/200.
- **`dt_ns` on every walk row.** As written: `test_execution_larger_than_best_walks_and_carries_dt_on_the_first_row_only`
  (dt 777: rows must be (50100, 100, 777) then (50200, 150, 0)). Property: caught. 133/200.
- **`levels()` shifted one tick deeper.** As written: seeding test, the view check's "levels()[0] is the touch", and six
  unit tests. Property: caught. 200/200.
- **`levels()` anchored at the seed touch.** As written: four unit tests, first
  `test_deleting_the_best_moves_the_touch_and_the_window` (window must start at 50300 after deleting 50100). Property:
  caught. 155/200.
- **Blind `levels()`.** As written: seven unit tests (every `levels()[0][0]` and `_vis` assertion). Property: *not*
  caught by the diagnostic copy (see the caveat in section 0: the relaxed R1 lets an all-empty window through and the
  sequence property becomes vacuous); the original R1 does catch it, which is why the repair must keep two-sided
  agreement. 200/200.
- **Seeding by index.** As written: seeding test (`row()` equality on a gapped book),
  `test_deleting_the_best_moves_the_touch_and_the_window`, `test_touch_retreat_then_return_keeps_deep_volume`. 58/200.
- **Beyond-K off by one.** As written: `test_offset_exactly_k_rejected_and_k_minus_one_applied` (an add 15 ticks below
  50000 must be rejected, 14 ticks applied). Property: caught; the new resolver generates about 227 beyond-K adds per
  200-example run. 73/200.
- **No growth toward the touch.** As written: `test_inside_spread_add_becomes_the_new_touch`,
  `test_touch_retreat_then_return_keeps_deep_volume`. Property: caught (about 196 inside-spread adds per run). 110/200.
- **Fixed-K truncation on touch improvement.** As written: `test_touch_retreat_then_return_keeps_deep_volume` (the deep
  level 55 at offset 14 must survive a 5-tick improvement and retreat). Property: reached in only 1 of 200 examples; the
  unit test is what holds. 
- **Locked book allowed.** As written: `test_crossing_add_is_rejected_and_counted` (bid add at 50100 = best ask).
  Property: caught. 41/200.
- **Crossing rejected only within one tick.** As written: no unit test. Property: caught, input asks 200100×1, bid
  200000×1, a bid add at 200300 (two ticks through the best ask) is applied by the variant and the view check's
  `best_bid < best_ask` fails (200300 vs 200100). Reliable 3 of 3. 28/200.
- **Equal-size cancel treated as clipped.** As written: no unit test. Property: caught, input asks 200100×1, bid
  200000×1, a type 2 of size 1 at the bid touch of size 1: the variant returns a type-3 row and counts `cancel_clipped`;
  the type-2 effect check wants the message itself as the row and no clip count. **Flaky**: caught in 2 of 3 fresh
  200-example runs; the equal-size boundary arises in about 10 of 1,000 generated type-2 messages. 8/200.
- **Applied cancels reported as type-4 rows.** As written: `test_deleting_the_best_moves_the_touch_and_the_window`.
  Property: caught (rows must equal the message). 182/200.
- **Volume over the K-window only.** As written: seeding test (`volume` must equal the sum of every seeded size, within K
  ticks or beyond) and `test_touch_retreat_then_return_keeps_deep_volume`. Property: caught.
- **Cumulative counters returned per call.** As written: `test_delete_at_empty_level_is_rejected_and_counted`,
  `test_crossing_add_is_rejected_and_counted`, `test_offset_exactly_k_rejected_and_k_minus_one_applied`. Property:
  caught. 166/200.
- **Negative size after a clipped cancel.** As written: `test_cancel_larger_than_level_empties_it_and_counts_clipped`
  (volume must be 50 and the ask view exactly one level). Property: caught; the resolver now produces about 435
  over-sized cancels per run. 131/200.
- **`empty_touch` never counted.** As written: `test_execution_larger_than_the_whole_side_exhausts_and_counts` (the
  only assertion anywhere that reads `empty_touch`). Property: does not read it. 97/200.

**New variants suggested by the rewrite (6): one caught, one ambiguous and flaky, four STILL PASS.**

- **Walk stops at the K-window edge.** The walk treats K as a storage bound and counts the rest as exhausted. As
  written: no unit test. Property: caught, input bids 200000×1 and 199900×1, ask 200100×1; clipped cancel at 200000,
  add 1 at 198500 (offset 14), add 1 at 200000 (inside the spread, so 198500 is now 15 ticks deep), market order of 3:
  the honest engine fills 3 across three rows, the variant 2 and counts `market_exhausted`; the row-sum check fails
  (2 vs 3). **Flaky**: 2 of 3 fresh runs; random draws produced 0 such walks in 1,102 type-4 messages, hypothesis found
  it by search. 7/200. Note this same input is the R2 false positive against the file as written.
- **`market_exhausted` counted when size equals the side's volume.** STILL PASSES in 2 of 3 runs (caught once). The
  spec sentence "a walk that exhausts the stored side ... counts `market_exhausted`" can be read either way; the test
  reads it as size strictly greater than volume. Not counted as a violation here, but the generator produced 0 of 1,102
  type-4 messages with size equal to the volume, so the boundary is unprotected whichever reading is intended.
- **`market_unfilled_size` never counted.** `market_exhausted` is counted, the unfilled remainder is not. Violates S-3
  ("with the unfilled remainder in `market_unfilled_size`"). **STILL PASSES** (as written: all ten unit tests; diagnostic
  copy: 12 of 12, three fresh runs). No assertion in the file reads this counter. Exercised 65/200.
- **`empty_touch` counted only on market-order calls.** A cancel or delete that empties a side counts nothing.
  Violates S-3 "After any apply, a side with no visible level counts `empty_touch += 1`". **STILL PASSES**: the only
  reader is the exhaustion unit test, whose emptying message is a type 4. Exercised 95/200.
- **Per-call counters padded with zero-valued names.** The returned dictionary carries every counter name with 0 when
  not incremented. Violates S-1 "`counters` holds only the counters this call incremented". **STILL PASSES**: every
  counter assertion uses a default-0 lookup or `== 0`. Exercised 200/200.
- **`Book.counters` not cumulative for the applied-side counters.** `cancel_clipped`, `market_exhausted`,
  `market_unfilled_size` and `empty_touch` are dropped from the cumulative dictionary while the four rejection counters
  accumulate. Violates S-3 "`Book.counters` is cumulative". **STILL PASSES**: the cumulative dictionary is read only for
  `cancel_at_empty` and `crossing_attempts`. Exercised 175/200.

Count: 28 variants; 23 caught by the file's assertions once the three false positives are relaxed (17 of those by a
unit test alone, so independent of the properties); 1 ambiguous and flaky; **4 spec-violating variants still pass
everything**. All four are counter bookkeeping; every behavioural violation from the first pass is now caught, most by
a unit test and all but one by the property as well.

## 2. Test-by-test verdict (second pass)

| Test function | Verdict | Reason |
|---|---|---|
| `test_legal_sequences_apply_never_cross_and_conserve` | loose | Rejects the honest engine as written (R1 through the view check, R2, R3). After relaxing those it is tight on behaviour (catches every behavioural variant and is the only catch for the stale touch, deep crossing, equal-size clip and window-edge walk) but reads neither `market_unfilled_size`, `empty_touch` nor the cumulative dictionary, and two of its catches depend on low-density boundaries (equal-size cancel, walk past K ticks). |
| `test_snapshot_seeds_exactly_with_gaps_as_empty_ticks` | loose | Rejects the honest engine as written: the view-count equality contradicts its own `row()` equality whenever a side spans K or more ticks. Otherwise tight (exact volume, tick-vs-index, window start). |
| `test_execution_larger_than_best_walks_and_carries_dt_on_the_first_row_only` | tight | Pins both rows exactly including dt 777 then 0, volume, export, window start and view agreement. |
| `test_execution_larger_than_the_whole_side_exhausts_and_counts` | tight | Pins fill, `market_exhausted`, `empty_touch`, empty export; the sole reader of `empty_touch`; does not read `market_unfilled_size`. |
| `test_delete_at_empty_level_is_rejected_and_counted` | tight | Both type 3 and 2, per-call and cumulative, volume unchanged. |
| `test_crossing_add_is_rejected_and_counted` | tight | Both sides, at and one tick through, `row()` unchanged, volumes unchanged, cumulative 4. |
| `test_cancel_larger_than_level_empties_it_and_counts_clipped` | tight | Now checks the row with dt, volume, the remaining view and the export. |
| `test_offset_exactly_k_rejected_and_k_minus_one_applied` | tight | Exact boundary on both sides of K, window position of the K−1 add. |
| `test_inside_spread_add_becomes_the_new_touch` | tight | Both sides improve, export and window re-anchor, volume. |
| `test_deleting_the_best_moves_the_touch_and_the_window` | tight | Window and export re-anchor after deleting each best; row type and size pinned. |
| `test_touch_retreat_then_return_keeps_deep_volume` | tight | Deep level beyond K from an improved touch survives; catches fixed-K storage, index seeding, no-front-growth and K-window volume. |
| `test_market_order_at_empty_side_is_counted` | tight | Counter plus the opposite side untouched. |
| `test_replay_check_is_reported_not_asserted` | loose | Unchanged: reporting gate by design; asserts only that the file exists. Not run (data-marked). |

## 3. Suggested repairs and additional properties (words only)

- **Fix R1 without re-opening the blind-window hole.** Compare the two views where both can see: the window's non-empty
  entries must be a prefix of `row()`'s levels, every `row()` level within K ticks of the touch must appear in the window
  with the same size, and if the window is empty the side must be empty in `row()` too. Drop the equality of counts.
- **Fix R2.** For a walk, check per-level effects for rows whose price lies in the pre window, and for any later row
  assert its price is strictly deeper than the window's last tick and that the volume identity still closes; or build
  the pre state from the union of the window and `row()`.
- **Fix R3.** Check untouched levels only while they remain inside the new window; the volume identity already accounts
  for levels that merely left the window.
- **Counters.** Assert `market_unfilled_size` equals size minus the pre volume exactly when `market_exhausted` is
  counted and is absent otherwise; assert `empty_touch` after every call whose side ends with no visible level, whatever
  the message type (the resolver already produces cancels and deletes that empty a side); assert the per-call
  dictionary contains no zero-valued entries; assert `Book.counters` equals the element-wise sum of every per-call
  dictionary returned so far (a running total kept in the test).
- **Boundaries at useful density.** Draw the equal-size cancel with explicit probability (say one in ten type-2
  messages); build walks that run past the K-window deliberately (seed or add a deep level, improve the touch, then
  send a market order larger than the window's sum); draw a type-4 size equal to the side's volume and decide, in SPEC
  S-3, whether that counts as exhausted (currently ambiguous).
- **Example database.** The profile uses the default database, so a stored failing example replays before any new
  search; that is fine for CI but it is worth knowing that a one-second property run is a replay, not a fresh search.

## 4. Examples run and generators used (second pass)

Profile `lobfid`: 200 examples per property, no deadline; the diagnostic copy used the same numbers with the example
database disabled. Runs: honest engine 3 times against the file as written and 3 against the diagnostic copy; 28
variants against the file as written (unit tests; the two properties replayed the honest engine's stored false
positives) and 28 against the diagnostic copy; 9 variants re-run 3 more times each for flakiness; a 200-example
differential run per variant. Generators: `books()` from `tests/conftest.py` (unchanged: 1 to 10 levels per side, mid
20 to 80 dollars, spread 1 to 3 ticks, dense or gapped by 1 to 3 ticks, sizes 1 to 5,000) and the rewritten file's
`intents()` (type from {1,1,1,1,2,2,3,4,4}, side, offset −3..K+1, size 1..3,000, dt 0..10^8, and a uniform draw that
makes 30 % of cancels over-sized), resolved by the new `_resolve` into a message plus the spec's expected outcome. One
200-example run resolves about 4,900 messages: roughly 1,870 applied adds (about 196 at negative offsets), 144 crossing
adds, 227 beyond-K adds, 995 cancels (435 over-sized, 10 equal to the level), 590 deletes and 1,100 market orders (69
larger than the side's volume, 0 equal to it, 0 reaching past the K-window by random draw); 31 of 400 seeded sides span
K or more ticks.


---

# Third pass, 2026-10-27 (tests/test_book.py rewritten again; SPEC S-3 now fixes the counter semantics)

Method: the new `tests/test_book.py` and `tests/conftest.py` (unchanged) were copied into the scratch directory, the
scratch hypothesis example database was deleted, and the honest throwaway engine plus all 28 earlier variants and 5
new ones were run with `-m "not data"` against the repo's `.venv`. Every variant run used its own fresh hypothesis
storage directory, so no stored failure from one variant or from the honest engine was replayed into another. Nothing
in the repo was modified except this file; nothing was copied into the repo; tests and SPEC untouched.

## 0. Headline: the honest engine passes

The honest engine passes all 15 non-data tests on three fresh runs (15 passed, 1 deselected each time, about 2.5 s
per run). The three second-pass false positives are gone: the view check anchors `levels()` at the touch read from
`row()` and compares the two views only inside the K-tick window (the second-pass R1 input, a gapped side whose tenth
level sits K ticks out, now passes); the walk check indexes only prices the pre-call window could see and the new
unit case `test_walk_continues_past_the_window_edge_into_storage` forces an honest walk 18 ticks deep (the second-pass
R2 input passes); the "untouched levels keep their sizes" check is restricted to the post-call window (the second-pass
R3 input passes). The two-sided view agreement was kept, so the blind and shifted `levels()` variants still fail.

## 1. Results per variant (33)

Exercise counts are from a 200-example differential run against the honest engine with the new generator; "property"
means `test_legal_sequences_apply_never_cross_and_conserve`.

**Behavioural variants from the first pass (22): all caught, each by at least one unit test and all but one by the
property as well.**

- Silent add drop: property ("a legal message is applied"); `test_offset_exactly_k_rejected_and_k_minus_one_applied`,
  `test_inside_spread_add_becomes_the_new_touch`, `test_touch_retreat_then_return_keeps_deep_volume`. 188/200.
- Silent delete / unclipped-cancel drop: property; `test_delete_and_exact_cancel_of_the_only_level_count_empty_touch`,
  `test_deleting_the_best_moves_the_touch_and_the_window`, `test_touch_retreat_then_return_keeps_deep_volume`. 172/200.
- Lazy two-level walk: property; `test_execution_larger_than_the_whole_side_exhausts_and_counts`. 126/200.
- Exhaustion never counted: property; the same exhaustion test. 62/200.
- Stale touch pointer for market orders: property, input asks 200100×1, bids 200000×1 and 199900×1, a clipped cancel
  of 2 at 200000 empties the bid touch, then a market order of 1 at the new best 199900: the honest engine applies one
  row, the variant none and counts `market_at_empty`; also now `test_deleting_the_best_moves_the_touch_and_the_window`
  (its third message, a market order at 50300 after both deletes). 153/200.
- Stale `row()`: property and nine unit tests through the shared view check. 200/200.
- `dt_ns` on every walk row: property; `test_execution_larger_than_best_walks_and_carries_dt_on_the_first_row_only`
  (dt 777 then 0); `test_walk_continues_past_the_window_edge_into_storage` (dt 3 then 0). 150/200.
- `levels()` shifted one tick deeper: property, seeding test and eight unit tests ("levels()[0] is the touch, which is
  row()'s best"). 200/200.
- `levels()` anchored at the seed touch: property and six unit tests. 169/200.
- Blind `levels()`: property, seeding test and eight unit tests (the first-pass vacuity hole is closed: the touch is
  read from `row()`, and an all-empty window with a non-empty row fails the view check). 200/200.
- Seeding by index: seeding test (`row()` equality on a gapped book), `test_walk_continues_past_the_window_edge_into_storage`,
  `test_deleting_the_best_moves_the_touch_and_the_window`, `test_touch_retreat_then_return_keeps_deep_volume`. 114/200.
- Beyond-K off by one: property; `test_offset_exactly_k_rejected_and_k_minus_one_applied`. 86/200.
- No growth toward the touch: property; `test_inside_spread_add_becomes_the_new_touch`,
  `test_touch_retreat_then_return_keeps_deep_volume`. 94/200.
- Fixed-K truncation on touch improvement: property; `test_touch_retreat_then_return_keeps_deep_volume`. 21/200.
- Locked book allowed: property; `test_crossing_add_is_rejected_and_counted`. 27/200.
- Crossing rejected only within one tick: property; `test_crossing_add_is_rejected_and_counted` (now also probes five
  ticks through: bid add at 50600, ask add at 49500). 16/200.
- Equal-size cancel treated as clipped: property (the equal-size boundary is now 134 of 1,118 generated cancels, so the
  second-pass flakiness is gone); `test_delete_and_exact_cancel_of_the_only_level_count_empty_touch` (a cancel of 150 at
  a level of 150 must be a type-2 row with no `cancel_clipped`). 91/200.
- Applied cancels reported as type-4 rows: property; `test_delete_and_exact_cancel_of_the_only_level_count_empty_touch`,
  `test_deleting_the_best_moves_the_touch_and_the_window`. 179/200.
- Volume over the K-window only: property; seeding test (`volume` equals the sum of every seeded size);
  `test_walk_continues_past_the_window_edge_into_storage` (volume 510 with a level 18 ticks out);
  `test_touch_retreat_then_return_keeps_deep_volume`. 57/200.
- Cumulative counters returned per call: property and five unit tests. 169/200.
- Negative size after a clipped cancel: property; `test_cancel_larger_than_level_empties_it_and_counts_clipped`. 147/200.
- `empty_touch` never counted: property (asserted on every legal message) and four unit tests. 101/200.

**Counter variants from the second pass (6): all caught.**

- `market_unfilled_size` never counted: property (`market_unfilled_size` must equal size minus the pre volume);
  `test_execution_larger_than_the_whole_side_exhausts_and_counts` (850). 61/200.
- `empty_touch` only on market-order calls: property; `test_delete_and_exact_cancel_of_the_only_level_count_empty_touch`
  (a delete and then an exact cancel must count 1 and 2). 84/200.
- Per-call counters padded with zeros: property ("Applied.counters holds only the counters this call incremented",
  every value positive) and six unit tests that compare the dictionary by equality. 200/200.
- `Book.counters` not cumulative for the applied-side counters: property (end-of-sequence cumulative check);
  `test_execution_larger_than_the_whole_side_exhausts_and_counts`,
  `test_delete_and_exact_cancel_of_the_only_level_count_empty_touch`,
  `test_cancel_larger_than_level_empties_it_and_counts_clipped`. 174/200.
- Walk stops at the K-window edge: `test_walk_continues_past_the_window_edge_into_storage` only (asks 50100×10 and
  a level 18 ticks deeper ×500, a market order of 200 must yield rows of 10 and 190 with nothing exhausted). The property
  did not reach it this time: random draws produced 0 walks with volume beyond the window in 200 examples, so the unit
  case is what pins it. 0/200.
- `market_exhausted` counted when size equals the side's volume: `test_market_order_equal_to_the_side_volume_is_filled_not_exhausted`
  only (SPEC S-3 now states the rule). The generator produced 0 of 1,161 market orders with size equal to the volume;
  the unit case pins it. 0/200.

**New variants (5): three caught, one spec-violating STILL PASSES, one hazard passes.**

- `empty_touch` at most once per call. Violates S-3 "once per side ... 0, 1 or 2 per call". Caught by the property,
  input asks 200100×1, bid 200000×1: a clipped cancel of 2 at 200000 empties the bids, then a clipped cancel of 2 at
  200100 empties the asks, expected `empty_touch` 2 on the second call, the variant reports 1; also
  `test_delete_and_exact_cancel_of_the_only_level_count_empty_touch`. 11/200.
- `empty_touch` not counted on rejected calls. Violates S-3 "After any call to `apply`". Caught by
  `test_execution_larger_than_the_whole_side_exhausts_and_counts` (second message, a market order on the emptied side
  must return `market_at_empty` 1 and `empty_touch` 1) and `test_market_order_at_empty_side_is_counted`. The property
  did not catch it although it diverged in 29 of 200 examples: the reject branch of the sequence property does not
  assert `empty_touch`. 29/200.
- `Book.counters` keeps the maximum unfilled remainder instead of the sum. Violates S-3 "the cumulative sum of every
  call's `Applied.counters`". Caught by the property only, reliably (3 of 3 fresh runs), input asks 200100×1, bid
  200000×1: a market order of 2 on the bids (fills 1, unfilled 1), an add of 1 at 200000, a market order of 2 again
  (unfilled 1); the end-of-sequence check wants cumulative `market_unfilled_size` 2 and finds 1. 21/200.
- **`from_snapshot` counts `empty_touch` for an empty seeded side. STILL PASSES.** Violates S-3 "`Book.counters` ...
  changes only inside `apply`": after seeding asks 50100×100 with no bids, `Book.counters` already reads
  `empty_touch` 1 before any call, and after the market order of `test_market_order_at_empty_side_is_counted` the
  cumulative dictionary reads 2 while the per-call dictionary (the only one that test reads) is correct. Not exercised by
  the properties: `books()` never seeds an empty side (0 of 400 seeded sides), so the seeding test's "counters empty
  after seeding" assertion never sees one, and the sequence property's cumulative check starts its running total after
  seeding. 0/200. This is the one spec-violating survivor; it is narrow (an empty side at seed time) and a one-line
  assertion closes it (section 3).
- `Applied.book_row` aliased to one internal buffer. Passes everything: after a second call the first call's returned
  row reads size 50 at 50200 instead of the 90 at 50100 it held when returned. S-1 does not forbid this, so it is
  reported as a hazard for any caller that keeps returned rows (the simulate loop writes LOBSTER rows from them), not as
  a violation. Suggested property in section 3. 0/200 (not observable inside a single call).

Count: 33 variants; 31 caught; 1 spec-violating variant still passes everything; 1 hazard passes and is not counted.

## 2. Test-by-test verdict (third pass)

| Test function | Verdict | Reason |
|---|---|---|
| `test_legal_sequences_apply_never_cross_and_conserve` | tight | Passes the honest engine; catches 28 of the 31 caught variants, 2 of them alone (the stale touch pointer in earlier passes, the cumulative maximum now). Two small gaps: the reject branch does not assert `empty_touch`, and the window-edge walk and size-equals-volume boundaries are not reached by random draws (both are unit-pinned). |
| `test_snapshot_seeds_exactly_with_gaps_as_empty_ticks` | tight | Passes the honest engine on gapped sides spanning K or more ticks (53 of 400); exact volume, tick-vs-index, window anchor, counters empty after seeding; never sees an empty seeded side. |
| `test_execution_larger_than_best_walks_and_carries_dt_on_the_first_row_only` | tight | Both rows exact with dt, volume, export, window, no counters. |
| `test_walk_continues_past_the_window_edge_into_storage` | tight | The only catch for the window-edge walk; also catches index seeding, K-window volume and stale views. |
| `test_execution_larger_than_the_whole_side_exhausts_and_counts` | tight | Unfilled 850, `empty_touch`, cumulative dictionary, then a rejected call on the emptied side with `empty_touch` again. |
| `test_market_order_equal_to_the_side_volume_is_filled_not_exhausted` | tight | The only catch for the equality boundary S-3 now defines. |
| `test_delete_at_empty_level_is_rejected_and_counted` | tight | Both types, no `empty_touch` key, cumulative 2, volume. |
| `test_delete_and_exact_cancel_of_the_only_level_count_empty_touch` | tight | Catches seven variants: exact cancel as a type-2 row, `empty_touch` 1 then 2, cumulative 3. |
| `test_crossing_add_is_rejected_and_counted` | tight | Six probes up to five ticks through, dictionary equality, cumulative 6. |
| `test_cancel_larger_than_level_empties_it_and_counts_clipped` | tight | Row, dictionary equality, volume, window, export, cumulative. |
| `test_offset_exactly_k_rejected_and_k_minus_one_applied` | tight | Exact boundary, dictionary equality on both calls. |
| `test_inside_spread_add_becomes_the_new_touch` | tight | Both sides improve; dictionary equality. |
| `test_deleting_the_best_moves_the_touch_and_the_window` | tight | Now ends with a market order that a stale touch pointer misses. |
| `test_touch_retreat_then_return_keeps_deep_volume` | tight | Deep level survives in `row()` and storage while outside the window. |
| `test_market_order_at_empty_side_is_counted` | loose | Per-call dictionary exact, but it does not compare `Book.counters` with the per-call dictionary after this single call, which is the one place an empty seeded side exists and would expose counters moved by `from_snapshot`. |
| `test_replay_check_is_reported_not_asserted` | loose | Unchanged: reporting gate by design. Not run (data-marked). |

## 3. Suggested additional properties (words only)

- **Counters never move outside `apply`.** After every `from_snapshot`, including one whose side is empty, assert
  `Book.counters` is empty; in the single-call unit tests (at least `test_market_order_at_empty_side_is_counted`) assert
  `Book.counters` equals the per-call dictionary. Let `books()` seed an empty side some of the time (say one side empty
  in one example of twenty); the resolver already handles an empty side for type-1 placement. This closes the one
  surviving variant.
- **`empty_touch` on rejected calls.** In the reject branch of the sequence property assert `empty_touch` equals the
  number of empty sides, exactly as the legal branch does; the generator reaches rejected calls with an empty side
  (29 of 200 examples diverged unseen).
- **Returned rows are independent of later calls.** Keep the `book_row` returned by call n, apply call n + 1, and assert
  the kept row is unchanged (and that `row()` returns a fresh array). This is the aliasing hazard; it would also catch
  an engine that returns its internal storage view.
- **Reach the two unit-only boundaries from the generator.** Draw a type-4 size equal to the side's volume with explicit
  probability, and, for walks past the window, seed a level beyond K ticks (the seed already spans K or more ticks in
  about one side in eight) and draw a market order larger than the window's sum but no larger than the volume.
- **Clock.** Still no test surface; if the `Book` exposes its clock, assert it advances by `dt_ns / 1e9` per call and
  is unchanged by rejected calls (or state that rejected calls advance it too).

## 4. Examples run and generators used (third pass)

Profile `lobfid`: 200 examples per property, no deadline, default example database, but each run here was given its own
fresh storage directory (honest engine 3 runs; 33 variants, 1 run each; the cumulative-maximum variant 3 more runs; a
200-example differential run per variant). Generators: `books()` from `tests/conftest.py` (unchanged) and the file's
third `intents()` / `_resolve` (type from {1,1,1,1,2,2,3,4,4}, side, offset −3..K+1, size 1..3,000, dt 0..10^8, and a
uniform draw making 25 % of cancels over-sized and 15 % exactly the level; types 2/3/4 address a level inside the
window; the touch and the opposite best are read from `row()`). One 200-example run resolves about 5,350 messages:
roughly 2,100 applied adds (243 inside the spread), 179 crossing adds, 222 beyond-K adds, 1,118 cancels (432 over-sized,
134 equal to the level), 572 deletes and 1,161 market orders (65 larger than the side's volume, 0 equal to it, 65
larger than the window's sum); 706 calls end with one side empty and 6 with both; 14 sequences exhaust a side twice;
53 of 400 seeded sides span K or more ticks; 0 seeded sides are empty.


---

# Fourth pass, 2026-10-27 (tests/test_book.py updated from the third-pass report; scope limited to the two survivors and one new cheat)

Method: the new `tests/test_book.py` was copied into the scratch directory (its diff against the third-pass file is
exactly the four changes the coordinator described: a seeding test over empty-side and fully empty books, the empty-side
market-order test comparing `Book.counters` with the per-call dictionary, the sequence property keeping each returned
`book_row` and checking that `row()` returns a fresh array, and the reject branch expecting exactly the rejection key
plus `empty_touch` when a side is empty); every scratch hypothesis database was deleted; each run below used its own
fresh storage directory. Nothing in the repo was modified except this file; nothing copied into the repo; tests and
SPEC untouched.

## 0. Headline: the honest engine passes

16 passed, 1 deselected, on two fresh runs (about 2.3 s each). No assertion in the updated file rejects the honest
S-3 engine.

## 1. The two third-pass survivors

- **`from_snapshot` counts `empty_touch` for an empty seeded side** (violates S-3 "`Book.counters` ... changes only
  inside `apply`"). **Caught** by `test_seeding_never_moves_counters_on_any_book` (seeds asks 50100×100 with no bids,
  bid 50000×5 with no asks, a fully empty book and a one-lot two-sided book; the variant's counters read `empty_touch`
  1, 1 and 2 on the first three) and by `test_market_order_at_empty_side_is_counted` (asserts no counter moved after
  seeding, and that the non-zero entries of `Book.counters` equal the per-call dictionary after the single market
  order: the variant reads `empty_touch` 2 cumulative against 1 per call).
- **`Applied.book_row` aliased to one internal buffer** (a hazard, not an S-1 violation). **Caught** by the sequence
  property's new "row() returns a fresh array" check on the first message of the first example (seed asks 200100×1,
  bid 200000×1; one bid add of 1 at 200000): mutating one returned array changed the next. The property's other new
  check, that a kept `book_row` is unchanged after the following call, would catch an engine that aliases only the
  returned row while `row()` stays fresh; this variant aliases both, so the fresh-array check fired first.

## 2. One new cheat

**Empty-side offset reference taken from the opposite best itself.** When the same side is empty, S-1 fixes the
reference price as the opposite best moved one tick away, so offset 0 is one tick inside the opposite best. The
variant uses the opposite best directly, so every offset on an empty side is one too large and an add at offset K−1
is rejected as `offset_beyond_k`. A realistic off-by-one on a decided convention. **Caught** by the sequence
property on 3 of 3 fresh runs: seed asks 200100×1, bid 200000×1; a clipped cancel of 2 at 200000 empties the bids;
then a bid add of 1 at 198600, which is offset 14 from the S-1 reference 200000 and legal. The honest engine applies
it; the variant returns no rows with `offset_beyond_k` 1 (and `empty_touch` 1), and "a legal message is applied:
Applied.rows is non-empty" fails. The generator reaches this because empty sides are common in its sequences (about
700 of 5,350 calls per run end with one side empty) and type-1 offsets run to K+1.

## 3. Count and verdict

34 variants over four passes (22 behavioural, 6 counter, 5 third-pass, 1 new): 34 caught, 0 still pass. The honest
engine passes every non-data test on fresh runs. Verdict: HELD.

What remains outside the file's reach, unchanged from the third pass and not counted against it: the clock (S-3) has
no test surface because the tested interface exposes none; the window-edge walk and the size-equals-volume boundary
are pinned by unit cases only (random draws do not reach them, 0 of about 1,160 market orders per run each); the
replay test is a reporting gate by design. The third-pass gap in the reject branch (no `empty_touch` assertion) is
closed by this update.

## 4. Runs

Honest engine 2 fresh runs; the two survivors and the new cheat 1 fresh run each; the new cheat 2 more fresh runs for
flakiness (caught every time). Profile `lobfid`, 200 examples per property; generators unchanged from the third pass
(`books()` from `tests/conftest.py`, the file's `intents()` and `_resolve`).
