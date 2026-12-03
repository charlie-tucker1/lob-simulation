# Author: Claude Code, 2026-10-27; reviewed-by: refuter report reports/refute-engine.md (passes 1-3 BROKEN, HELD at pass 4, 0 of 34 variants survive); see ATTRIBUTION.md
"""Properties for lobfid.book.Book (directive §5.5 T2; SPEC S-3). No reference implementation: every assertion is a
local effect of one message on the level it addresses, an agreement between the engine's two views (row() over all
storage, levels() over the K-tick window at the touch), or an identity over the engine's own reported rows.
Tightened twice after the refuter's passes; the third version keeps every check inside the window where levels()
is defined and reads the touch from row()."""
import numpy as np
import pytest
from hypothesis import given, strategies as st

from lobfid.book import Book

from conftest import ROOT, SENT_ASK, SENT_BID, TICK, book_levels, books, make_book

K = 15
INVALID_KEYS = ("cancel_at_empty", "market_at_empty", "offset_beyond_k", "crossing_attempts")


# ---------- views ----------

def _win(book, side):
    """Non-empty (price, size) pairs inside the K-tick window from levels(), touch first."""
    p, s = book.levels(side)
    nz = s > 0
    return [(int(a), int(b)) for a, b in zip(p[nz], s[nz])]


def _row_vis(row, side):
    p, s = book_levels(row, side)
    return [(int(a), int(b)) for a, b in zip(p, s) if b > 0]


def _best(book, side):
    rv = _row_vis(book.row(), side)
    return rv[0][0] if rv else None


def _in_window(price, touch, side):
    return 0 <= ((touch - price) if side == 1 else (price - touch)) < K * TICK


def _check_views(book, book_row=None):
    """row() shows the 10 best non-empty levels per side over all storage; levels() is the K-tick window anchored at
    the touch read from row(); inside the window the two agree exactly; never crossed; sizes >= 0."""
    row = book.row()
    assert row.shape == (40,) and row.dtype == np.int64
    if book_row is not None:
        assert np.array_equal(book_row, row), "Applied.book_row must equal row()"
    for side in (1, -1):
        p, s = book.levels(side)
        assert len(p) == K and len(s) == K and np.all(s >= 0)
        step = -TICK if side == 1 else TICK
        assert np.array_equal(p, p[0] + step * np.arange(K)), "levels() is K consecutive ticks"
        rv = _row_vis(row, side)
        win = _win(book, side)
        if rv:
            assert p[0] == rv[0][0], "levels()[0] is the touch, which is row()'s best"
            rv_in = [x for x in rv if _in_window(x[0], rv[0][0], side)]
            assert rv_in == win[: len(rv_in)] and len(rv_in) == min(10, len(win)), (rv, win)
            assert book.volume(side) >= sum(z for _, z in rv)
        else:
            assert win == [] and book.volume(side) == 0, "an empty row means an empty side"
    bb, ba = _best(book, 1), _best(book, -1)
    if bb is not None and ba is not None:
        assert bb < ba
    return row


def _signed_volume(rows):
    return sum(r[3] for r in rows if r[0] == 1) - sum(r[3] for r in rows if r[0] in (2, 3, 4))


# ---------- the resolver: an abstract intent becomes a concrete message plus what the spec says must happen ----------

@st.composite
def intents(draw, n=st.integers(1, 60)):
    m = draw(n)
    return draw(st.lists(st.tuples(st.sampled_from([1, 1, 1, 1, 2, 2, 3, 4, 4]), st.sampled_from([1, -1]),
                                   st.integers(-3, K + 1), st.integers(1, 3000), st.integers(0, 10**8), st.floats(0, 1)),
                         min_size=m, max_size=m))


def _resolve(book, intent):
    """Returns (msg, expectation) with expectation in {'apply', 'reject:crossing_attempts', 'reject:offset_beyond_k'} or None.
    Types 2/3/4 address a level inside the window (what the tokenizer can name); type 1 may sit inside the spread."""
    et, side, off, size, dt, u = intent
    win = _win(book, side)
    best_o = _best(book, -side)
    if et in (2, 3, 4):
        if not win:
            return None
        price, lvl_size = win[off % len(win)]
        if et == 2:
            if u < 0.25:
                size = lvl_size + 1 + size % lvl_size        # over-sized: becomes a delete, counted cancel_clipped
            elif u < 0.4:
                size = lvl_size                              # exactly the level: a plain cancel that empties it
            else:
                size = max(1, size % (lvl_size + 1))
        if et == 4:
            price = win[0][0]
        return (et, side, price, size, dt), "apply"
    best = _best(book, side)
    if best is not None:
        ref = best
    elif best_o is not None:
        ref = best_o - side * TICK
    else:
        return None
    off = max(-3, min(K + 1, off))
    price = ref - off * TICK if side == 1 else ref + off * TICK
    if best_o is not None and ((side == 1 and price >= best_o) or (side == -1 and price <= best_o)):
        return (1, side, price, size, dt), "reject:crossing_attempts"
    if off >= K:
        return (1, side, price, size, dt), "reject:offset_beyond_k"
    return (1, side, price, size, dt), "apply"


def _assert_effect(book, msg, pre_win, pre_vol, applied):
    """The local effect of one legal message, read inside the window (pre_win is the window before the call)."""
    et, side, price, size, dt = msg
    rows, book_row, inc = applied
    pre = dict(pre_win)
    assert rows, "a legal message is applied: Applied.rows is non-empty"
    assert all(r[1] == side for r in rows)
    for k in INVALID_KEYS:
        assert inc.get(k, 0) == 0, (k, msg)
    now_win = _win(book, side)
    now = dict(now_win)
    touch_now = now_win[0][0] if now_win else None
    if et == 1:
        assert rows == [msg]
        assert now.get(price, 0) == pre.get(price, 0) + size
        assert book.volume(side) == pre_vol + size
        assert inc.get("cancel_clipped", 0) == 0 and inc.get("market_exhausted", 0) == 0
    elif et == 2:
        old = pre[price]
        if size <= old:
            assert rows == [msg] and now.get(price, 0) == old - size and inc.get("cancel_clipped", 0) == 0
            assert book.volume(side) == pre_vol - size
        else:
            assert rows == [(3, side, price, old, dt)] and now.get(price, 0) == 0 and inc.get("cancel_clipped", 0) == 1
            assert book.volume(side) == pre_vol - old
    elif et == 3:
        old = pre[price]
        assert rows == [(3, side, price, old, dt)] and now.get(price, 0) == 0
        assert book.volume(side) == pre_vol - old and inc.get("cancel_clipped", 0) == 0
    else:  # market order: walks from the touch through storage, one row per level touched, first row carries dt
        executed = min(size, pre_vol)
        assert all(r[0] == 4 for r in rows)
        assert sum(r[3] for r in rows) == executed
        assert rows[0][2] == pre_win[0][0] and rows[0][4] == dt and all(r[4] == 0 for r in rows[1:])
        prices = [r[2] for r in rows]
        assert prices == sorted(prices, reverse=(side == 1)) and len(set(prices)) == len(prices), "touch first, deeper after, one row per level"
        for r in rows:
            if r[2] in pre:                       # levels the window could see before the call
                assert r[3] <= pre[r[2]]
                if touch_now is not None and _in_window(r[2], touch_now, side):
                    assert now.get(r[2], 0) == pre[r[2]] - r[3]
            assert r[3] >= 1
        assert book.volume(side) == pre_vol - executed
        unfilled = size - executed
        assert inc.get("market_exhausted", 0) == (1 if unfilled > 0 else 0)
        assert inc.get("market_unfilled_size", 0) == unfilled
    # untouched levels that stay inside the window keep their sizes
    touched = {r[2] for r in rows}
    if touch_now is not None:
        for p_, z in pre.items():
            if p_ not in touched and _in_window(p_, touch_now, side):
                assert now.get(p_, 0) == z, ("an untouched level changed", p_)
    # empty_touch: one per side that is empty after the call
    assert inc.get("empty_touch", 0) == sum(1 for s_ in (1, -1) if book.volume(s_) == 0)


@given(books(), intents())
def test_legal_sequences_apply_never_cross_and_conserve(row0, seq):
    book = Book.from_snapshot(row0, K)
    _check_views(book)
    totals = {}
    kept = None
    for intent in seq:
        res = _resolve(book, intent)
        if res is None:
            continue
        msg, expect = res
        side = msg[1]
        pre_win = _win(book, side)
        pre_vol = {1: book.volume(1), -1: book.volume(-1)}
        pre_row = book.row().copy()
        applied = book.apply(msg)
        rows, book_row, inc = applied[0], applied[1], applied[2]
        assert all(v > 0 for v in inc.values()), "Applied.counters holds only the counters this call incremented"
        for k, v in inc.items():
            totals[k] = totals.get(k, 0) + v
        _check_views(book, book_row)
        if expect == "apply":
            _assert_effect(book, msg, pre_win, pre_vol[side], applied)
        else:
            key = expect.split(":")[1]
            empties = sum(1 for s_ in (1, -1) if book.volume(s_) == 0)
            assert rows == [] and inc == ({key: 1, "empty_touch": empties} if empties else {key: 1}), (msg, expect, inc)
            assert np.array_equal(book.row(), pre_row) and book.volume(side) == pre_vol[side]
        for s_ in (1, -1):
            assert book.volume(s_) == pre_vol[s_] + _signed_volume([r for r in rows if r[1] == s_])
        if kept is not None:
            assert np.array_equal(kept[0], kept[1]), "a returned book_row is independent of later calls (no aliasing of internal storage)"
        kept = (book_row, book_row.copy())
        r1, r2 = book.row(), book.row()
        r1[0] = -1
        assert r2[0] != -1 and book.row()[0] != -1, "row() returns a fresh array"
    for k, v in totals.items():
        assert book.counters.get(k, 0) == v, ("Book.counters is cumulative", k)
    assert all(book.counters.get(k, 0) == 0 for k in book.counters if k not in totals), "no counter moved outside apply"


@given(books())
def test_snapshot_seeds_exactly_with_gaps_as_empty_ticks(row):
    book = Book.from_snapshot(row, K)
    assert np.array_equal(book.row(), row)
    _check_views(book)
    for side in (1, -1):
        p, s = book.levels(side)
        vis_p, vis_s = book_levels(row, side)
        for q, z in zip(vis_p, vis_s):
            if (p == q).any():
                assert s[p == q][0] == z
        assert np.all(s[~np.isin(p, vis_p)] == 0)
        assert book.volume(side) == int(vis_s.sum()), "storage holds every seeded level, within K ticks or beyond"
    assert book.counters == {} or all(v == 0 for v in book.counters.values())


def test_execution_larger_than_best_walks_and_carries_dt_on_the_first_row_only():
    row = make_book(asks=[(50100, 100), (50200, 200), (50300, 300)], bids=[(50000, 150)])
    book = Book.from_snapshot(row, K)
    rows, book_row, counters = book.apply((4, -1, 50100, 250, 777))
    assert rows == [(4, -1, 50100, 100, 777), (4, -1, 50200, 150, 0)]
    assert book.volume(-1) == 350 and book_row[0] == 50200 and book_row[1] == 50 and book_row[4] == 50300
    assert _best(book, -1) == 50200 and book.levels(-1)[0][0] == 50200
    assert counters.get("market_exhausted", 0) == 0 and counters.get("market_unfilled_size", 0) == 0 and counters.get("empty_touch", 0) == 0
    _check_views(book, book_row)


def test_walk_continues_past_the_window_edge_into_storage():
    far = 50100 + (K + 3) * TICK
    row = make_book(asks=[(50100, 10), (far, 500)], bids=[(50000, 100)])
    book = Book.from_snapshot(row, K)
    assert book.volume(-1) == 510 and _win(book, -1) == [(50100, 10)]
    rows, book_row, counters = book.apply((4, -1, 50100, 200, 3))
    assert rows == [(4, -1, 50100, 10, 3), (4, -1, far, 190, 0)]
    assert book.volume(-1) == 310 and book_row[0] == far and book_row[1] == 310
    assert counters.get("market_exhausted", 0) == 0 and counters.get("market_unfilled_size", 0) == 0
    _check_views(book, book_row)


def test_execution_larger_than_the_whole_side_exhausts_and_counts():
    row = make_book(asks=[(50100, 100), (50200, 50)], bids=[(50000, 150)])
    book = Book.from_snapshot(row, K)
    rows, book_row, counters = book.apply((4, -1, 50100, 1000, 5))
    assert sum(r[3] for r in rows) == 150
    assert counters.get("market_exhausted", 0) == 1 and counters.get("market_unfilled_size", 0) == 850
    assert book.volume(-1) == 0 and book_row[0] == SENT_ASK and book_row[1] == 0
    assert counters.get("empty_touch", 0) == 1
    assert _win(book, -1) == [] and _best(book, 1) == 50000
    assert book.counters["market_exhausted"] == 1 and book.counters["market_unfilled_size"] == 850 and book.counters["empty_touch"] == 1
    _check_views(book, book_row)
    rows, book_row, counters = book.apply((4, -1, 50100, 1, 0))  # the side is empty now
    assert rows == [] and counters.get("market_at_empty", 0) == 1 and counters.get("empty_touch", 0) == 1
    assert book.counters["empty_touch"] == 2


def test_market_order_equal_to_the_side_volume_is_filled_not_exhausted():
    row = make_book(asks=[(50100, 100), (50200, 50)], bids=[(50000, 150)])
    book = Book.from_snapshot(row, K)
    rows, book_row, counters = book.apply((4, -1, 50100, 150, 0))
    assert sum(r[3] for r in rows) == 150 and counters.get("market_exhausted", 0) == 0 and counters.get("market_unfilled_size", 0) == 0
    assert counters.get("empty_touch", 0) == 1 and book.volume(-1) == 0


def test_delete_at_empty_level_is_rejected_and_counted():
    row = make_book(asks=[(50100, 100)], bids=[(50000, 150)])
    book = Book.from_snapshot(row, K)
    before = book.row().copy()
    for et in (3, 2):
        rows, book_row, counters = book.apply((et, 1, 49900, 10, 0))
        assert rows == [] and np.array_equal(book_row, before) and counters.get("cancel_at_empty", 0) == 1
        assert "empty_touch" not in counters
    assert book.counters["cancel_at_empty"] == 2 and book.volume(1) == 150


def test_delete_and_exact_cancel_of_the_only_level_count_empty_touch():
    row = make_book(asks=[(50100, 100)], bids=[(50000, 150)])
    book = Book.from_snapshot(row, K)
    rows, book_row, counters = book.apply((3, -1, 50100, 0, 4))
    assert rows == [(3, -1, 50100, 100, 4)] and counters.get("empty_touch", 0) == 1 and counters.get("cancel_clipped", 0) == 0
    assert book_row[0] == SENT_ASK and book.volume(-1) == 0
    rows, book_row, counters = book.apply((2, 1, 50000, 150, 0))
    assert rows == [(2, 1, 50000, 150, 0)] and counters.get("cancel_clipped", 0) == 0 and counters.get("empty_touch", 0) == 2
    assert book.volume(1) == 0 and book_row[2] == SENT_BID
    assert book.counters["empty_touch"] == 3
    _check_views(book, book_row)


def test_crossing_add_is_rejected_and_counted():
    row = make_book(asks=[(50100, 100)], bids=[(50000, 150)])
    book = Book.from_snapshot(row, K)
    before = book.row().copy()
    for side, price in ((1, 50100), (1, 50200), (1, 50600), (-1, 50000), (-1, 49900), (-1, 49500)):
        rows, book_row, counters = book.apply((1, side, price, 100, 0))
        assert rows == [] and np.array_equal(book_row, before) and counters == {"crossing_attempts": 1}, counters
        assert np.array_equal(book.row(), before)
    assert book.counters["crossing_attempts"] == 6 and book.volume(1) == 150 and book.volume(-1) == 100


def test_cancel_larger_than_level_empties_it_and_counts_clipped():
    row = make_book(asks=[(50100, 100), (50200, 50)], bids=[(50000, 150)])
    book = Book.from_snapshot(row, K)
    rows, book_row, counters = book.apply((2, -1, 50100, 1000, 9))
    assert rows == [(3, -1, 50100, 100, 9)] and counters == {"cancel_clipped": 1}
    assert book.volume(-1) == 50 and _win(book, -1) == [(50200, 50)] and book_row[0] == 50200 and book_row[1] == 50
    assert book.counters["cancel_clipped"] == 1
    _check_views(book, book_row)


def test_offset_exactly_k_rejected_and_k_minus_one_applied():
    row = make_book(asks=[(50100, 100)], bids=[(50000, 150)])
    book = Book.from_snapshot(row, K)
    v0 = book.volume(1)
    rows, _, counters = book.apply((1, 1, 50000 - K * TICK, 100, 0))
    assert rows == [] and counters == {"offset_beyond_k": 1} and book.volume(1) == v0
    msg = (1, 1, 50000 - (K - 1) * TICK, 100, 0)
    rows, book_row, counters = book.apply(msg)
    assert rows == [msg] and book.volume(1) == v0 + 100 and counters == {}
    p, s = book.levels(1)
    assert p[K - 1] == 50000 - (K - 1) * TICK and s[K - 1] == 100
    _check_views(book, book_row)


def test_inside_spread_add_becomes_the_new_touch():
    row = make_book(asks=[(50300, 100)], bids=[(50000, 150)])  # spread 3 ticks
    book = Book.from_snapshot(row, K)
    rows, book_row, counters = book.apply((1, 1, 50100, 70, 0))  # offset -1 for the bid side
    assert rows == [(1, 1, 50100, 70, 0)] and counters == {}
    assert _best(book, 1) == 50100 and book.levels(1)[0][0] == 50100 and book_row[2] == 50100 and book_row[3] == 70
    assert book_row[6] == 50000 and book_row[7] == 150 and book.volume(1) == 220
    _check_views(book, book_row)
    rows, book_row, counters = book.apply((1, -1, 50200, 30, 0))  # the ask side improves too; still not crossed
    assert rows == [(1, -1, 50200, 30, 0)] and _best(book, -1) == 50200 and book_row[0] == 50200
    _check_views(book, book_row)


def test_deleting_the_best_moves_the_touch_and_the_window():
    row = make_book(asks=[(50100, 100), (50300, 200)], bids=[(50000, 150), (49700, 400)])
    book = Book.from_snapshot(row, K)
    rows, book_row, _ = book.apply((3, -1, 50100, 0, 0))
    assert rows == [(3, -1, 50100, 100, 0)]
    assert _best(book, -1) == 50300 and book.levels(-1)[0][0] == 50300 and book_row[0] == 50300 and book_row[1] == 200
    rows, book_row, _ = book.apply((3, 1, 50000, 0, 0))
    assert _best(book, 1) == 49700 and book.levels(1)[0][0] == 49700 and book_row[2] == 49700 and book_row[3] == 400
    assert book.volume(1) == 400 and book.volume(-1) == 200
    rows, book_row, counters = book.apply((4, -1, 50300, 150, 2))  # the touch pointer must follow: this hits 50300
    assert rows == [(4, -1, 50300, 150, 2)] and book_row[1] == 50
    _check_views(book, book_row)


def test_touch_retreat_then_return_keeps_deep_volume():
    """Volume beyond K ticks from a temporarily improved touch is kept, not dropped (SPEC S-3: storage never truncates)."""
    row = make_book(asks=[(60000, 10)], bids=[(50000, 100), (50000 - (K - 1) * TICK, 55)])
    book = Book.from_snapshot(row, K)
    assert book.volume(1) == 155
    book.apply((1, 1, 50000 + 5 * TICK, 1, 0))     # improve the touch by 5 ticks: the deep level is now K+4 ticks away
    assert book.volume(1) == 156 and _win(book, 1) == [(50000 + 5 * TICK, 1), (50000, 100)]
    assert book.row()[10] == 50000 - (K - 1) * TICK and book.row()[11] == 55, "row() still exports the deep level"
    book.apply((3, 1, 50000 + 5 * TICK, 0, 0))     # retreat
    p, s = book.levels(1)
    assert p[0] == 50000 and s[K - 1] == 55 and book.volume(1) == 155
    _check_views(book)


def test_market_order_at_empty_side_is_counted():
    row = make_book(asks=[(50100, 100)], bids=[])
    book = Book.from_snapshot(row, K)
    assert not any(book.counters.values()), "seeding an empty side moves no counter: counters change only inside apply"
    rows, _, counters = book.apply((4, 1, 50000, 100, 0))
    assert rows == [] and counters == {"market_at_empty": 1, "empty_touch": 1} and book.volume(-1) == 100
    assert {k: v for k, v in book.counters.items() if v} == counters


def test_seeding_never_moves_counters_on_any_book():
    for row in (make_book(asks=[(50100, 100)], bids=[]), make_book(asks=[], bids=[(50000, 5)]), make_book(asks=[], bids=[]),
                make_book(asks=[(50100, 1)], bids=[(50000, 1)])):
        book = Book.from_snapshot(row, K)
        assert not any(book.counters.values())
        assert np.array_equal(book.row(), row)


@pytest.mark.data
def test_replay_check_is_reported_not_asserted(day1_trimmed):
    """Directive §15.2: seed from the first trimmed row, apply the first 10,000 real type 1-4 messages,
    count rows where the engine's top-10 differs from the itch-book row, classify, write the report."""
    msgs, books_ = day1_trimmed
    n = min(10_000, len(msgs) - 1)
    book = Book.from_snapshot(books_[0], K)
    classes = {"replace_pair_same_timestamp": 0, "C_execution_at_message_price": 0, "beyond_K": 0, "other": 0}
    mismatches = 0
    for i in range(1, n + 1):
        r = msgs.iloc[i]
        msg = (int(r.event_type), int(r.direction), int(r.price), int(r.size), int(r.dt_ns))
        book.apply(msg)
        if not np.array_equal(book.row(), books_[i]):
            mismatches += 1
            if i + 1 < len(msgs) and msgs.iloc[i + 1].time == r.time and {int(r.event_type), int(msgs.iloc[i + 1].event_type)} == {1, 3}:
                classes["replace_pair_same_timestamp"] += 1
            elif int(r.event_type) == 4:
                classes["C_execution_at_message_price"] += 1
            else:
                p, s = book_levels(books_[i - 1], int(r.direction))
                classes["beyond_K" if (len(p) and abs(int(p[0]) - int(r.price)) // TICK >= K) else "other"] += 1
            book = Book.from_snapshot(books_[i], K)  # re-seed so one divergence does not cascade
    out = ROOT / "reports" / "replay-2019-12-30.md"
    out.write_text("# Engine replay check (reporting gate, directive §15.2)\n\n"
                   f"messages replayed: {n}\nrows with a top-10 mismatch: {mismatches}\n\n"
                   + "\n".join(f"- {k}: {v}" for k, v in classes.items()) + "\n")
    assert out.exists()
