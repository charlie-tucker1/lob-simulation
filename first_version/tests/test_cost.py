# Author: Claude Code, 2026-10-27; reviewed-by: unreviewed; see ATTRIBUTION.md
"""Properties for lobfid.cost.price_child (directive §5.5 T4; SPEC S-4). No reference implementation."""
import math

import numpy as np
from hypothesis import assume, given, strategies as st

from lobfid.cost import price_child

from conftest import SENT_ASK, SENT_BID, TICK, book_levels, books, make_book


def _mid(row):
    return (int(row[0]) + int(row[2])) / 2.0


def _mirror(row):
    """Reflect the book about its mid: asks become bids and vice versa, prices mirrored, sizes kept."""
    mid = _mid(row)
    asks_p, asks_s = book_levels(row, -1)
    bids_p, bids_s = book_levels(row, 1)
    new_bids = [(int(round(2 * mid - p)), int(s)) for p, s in zip(asks_p, asks_s)]
    new_asks = [(int(round(2 * mid - p)), int(s)) for p, s in zip(bids_p, bids_s)]
    return make_book(asks=new_asks, bids=new_bids)


@given(books())
def test_child_smaller_than_best_queue_costs_the_half_spread(row):
    mid = _mid(row)
    for side, best_idx, best_sz_idx in ((1, 0, 1), (-1, 2, 3)):
        size = max(1, int(row[best_sz_idx]) // 2)
        avg, bps, frac = price_child(row, side, size, mid)
        assert frac == 1.0
        assert avg == int(row[best_idx])
        half = (int(row[0]) - int(row[2])) / 2.0
        assert math.isclose(bps, 10_000.0 * half / mid, rel_tol=1e-12, abs_tol=1e-9)


@given(books(), st.integers(1, 20000), st.integers(1, 20000))
def test_cost_non_decreasing_in_size(row, s1, s2):
    mid = _mid(row)
    lo, hi = sorted((s1, s2))
    for side in (1, -1):
        c_lo = price_child(row, side, lo, mid)[1]
        c_hi = price_child(row, side, hi, mid)[1]
        if not math.isnan(c_hi):
            assert not math.isnan(c_lo)
            assert c_hi >= c_lo - 1e-9
        # a NaN at the smaller size implies a NaN at the larger one
        if math.isnan(c_lo):
            assert math.isnan(c_hi)


@given(books(), st.integers(1, 20000))
def test_buy_and_mirrored_sell_cost_the_same(row, size):
    mid = _mid(row)
    m = _mirror(row)
    assume(_mid(m) == mid)
    buy = price_child(row, 1, size, mid)
    sell = price_child(m, -1, size, mid)
    assert buy[2] == sell[2]
    if math.isnan(buy[1]):
        assert math.isnan(sell[1])
    else:
        assert math.isclose(buy[1], sell[1], rel_tol=1e-9, abs_tol=1e-9)


@given(books())
def test_sentinels_never_averaged_and_partial_fill_is_nan(row):
    mid = _mid(row)
    for side in (1, -1):
        _, sizes = book_levels(row, -side)
        total = int(sizes.sum())
        avg, bps, frac = price_child(row, side, total + 1, mid)
        assert frac < 1.0 and math.isnan(bps)
        assert abs(avg) < 1e9  # a sentinel would blow the average up
        avg_full, bps_full, frac_full = price_child(row, side, total, mid)
        assert frac_full == 1.0 and not math.isnan(bps_full)


def test_sign_convention_literal_case():
    row = make_book(asks=[(50100, 100), (50200, 100)], bids=[(50000, 100), (49900, 100)])
    mid = 50050.0
    avg, bps, frac = price_child(row, 1, 150, mid)  # buy 150: 100 @ 50100, 50 @ 50200
    assert avg == (100 * 50100 + 50 * 50200) / 150
    assert bps > 0 and math.isclose(bps, 10_000.0 * (avg - mid) / mid, rel_tol=1e-12)
    avg_s, bps_s, _ = price_child(row, -1, 150, mid)  # sell 150: 100 @ 50000, 50 @ 49900
    assert avg_s == (100 * 50000 + 50 * 49900) / 150
    assert bps_s > 0 and math.isclose(bps_s, 10_000.0 * (mid - avg_s) / mid, rel_tol=1e-12)


def test_bps_in_float64_from_integers():
    row = make_book(asks=[(1234567, 3)], bids=[(1234467, 3)])
    mid = (1234567 + 1234467) / 2.0
    avg, bps, frac = price_child(row, 1, 3, mid)
    assert isinstance(avg, float) and isinstance(bps, float)
    assert bps == 10_000.0 * (1234567.0 - mid) / mid


def test_direction_minus_one_market_order_yields_a_buy_child_that_walks_the_asks():
    """A moment whose type-4 rows carry direction -1 consumed the ask queue (SPEC §10.4): the child is a buy."""
    resting_side = -1
    child_side = -resting_side
    row = make_book(asks=[(50100, 100), (50200, 100)], bids=[(50000, 500)])
    avg, bps, frac = price_child(row, child_side, 150, 50050.0)
    assert child_side == 1 and frac == 1.0
    assert avg == (100 * 50100 + 50 * 50200) / 150  # ask prices only


def test_size_equal_to_best_queue_fills_at_the_best():
    row = make_book(asks=[(50100, 100), (50200, 100)], bids=[(50000, 500)])
    avg, bps, frac = price_child(row, 1, 100, 50050.0)
    assert avg == 50100 and frac == 1.0
