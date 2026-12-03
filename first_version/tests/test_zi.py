# Author: Claude Code, 2026-10-27; reviewed-by: unreviewed; see ATTRIBUTION.md
"""Properties for lobfid.zi.fit_rates (directive §5.5 T3; SPEC S-1 Rates, S-5). No reference implementation."""
import numpy as np
import pandas as pd
import pytest
from hypothesis import given, strategies as st

from lobfid.zi import fit_rates

from conftest import TICK, make_book

K = 15
T_LO, T_HI = 35100.0, 56700.0
BASE_ASK, BASE_BID = 50100, 50000


def _day(events, t_start=T_LO, t_end=T_HI, first_time=None):
    """A synthetic Day from a list of (time, event_type, side, offset, size); books rebuilt as flat static rows.

    The books carry a fixed 10-level ladder on both sides (sizes 1000) so every offset 0..9 exists; the
    pre-state of message i is books[i-1] (SPEC S-1 Day). Times may be given explicitly to form merges."""
    rows = []
    for (t, et, side, off, size) in events:
        price = (BASE_BID - off * TICK) if side == 1 else (BASE_ASK + off * TICK)
        rows.append((t, et, 0, size, price, side))
    msgs = pd.DataFrame(rows, columns=["time", "event_type", "order_id", "size", "price", "direction"])
    msgs["dt_ns"] = np.rint(np.diff(msgs["time"].to_numpy(), prepend=msgs["time"].iloc[0] if len(msgs) else 0.0) * 1e9).astype(np.int64)
    ladder = make_book(asks=[(BASE_ASK + i * TICK, 1000) for i in range(10)], bids=[(BASE_BID - i * TICK, 1000) for i in range(10)])
    books = np.tile(ladder, (len(msgs), 1))
    return (msgs, books, t_start, t_end)


def _events_from(counts, start=36000.0, gap=2.0):
    """counts: dict[(event_idx, side, offset)] -> n; emits one row per event, gap seconds apart (no merges)."""
    ev = []
    t = start
    for (e, side, off), n in sorted(counts.items()):
        et = {0: 1, 1: 2, 2: 4}[e]
        for _ in range(n):
            ev.append((t, et, side, off, 100))
            t += gap
    return ev


@st.composite
def count_tables(draw):
    keys = draw(st.lists(st.tuples(st.integers(0, 2), st.sampled_from([1, -1]), st.integers(0, 9)), min_size=1, max_size=12, unique=True))
    return {k: draw(st.integers(0, 6)) for k in keys}


@given(count_tables())
def test_rates_non_negative_and_sum_to_counts_exactly(counts):
    day = _day(_events_from(counts))
    rates = fit_rates([day], K)
    lam, cnt, T = rates[0], rates[1], rates[2]
    assert lam.shape == (3, 2, K) and np.all(lam >= 0) and np.all(np.isfinite(lam))
    assert T == T_HI - T_LO
    for e in range(3):
        for si, side in ((0, 1), (1, -1)):
            expected = sum(n for (ee, ss, _), n in counts.items() if ee == e and ss == side)
            assert int(round(lam[e, si].sum() * T)) == expected
            assert cnt[e, si].sum() == expected


def test_merge_rule_counts_three_rows_within_a_microsecond_as_one_market_order():
    t = 36000.0
    ev = [(t, 4, -1, 0, 100), (t + 4e-7, 4, -1, 0, 100), (t + 8e-7, 4, -1, 0, 100),  # one merged order
          (t + 10.0, 4, -1, 0, 100),                                                   # a second
          (t + 20.0, 4, 1, 0, 100), (t + 20.0 + 2e-6, 4, 1, 0, 100)]                   # two: gap > 1 us
    rates = fit_rates([_day(ev)], K)
    cnt = rates[1]
    assert cnt[2, 1, 0] == 2 and cnt[2, 0, 0] == 2


@given(count_tables(), count_tables())
def test_union_of_days_is_the_count_weighted_mean(c1, c2):
    d1 = _day(_events_from(c1), t_start=T_LO, t_end=T_HI)
    d2 = _day(_events_from(c2), t_start=T_LO, t_end=T_LO + 10800.0)  # a shorter second day
    r1, r2, r12 = fit_rates([d1], K), fit_rates([d2], K), fit_rates([d1, d2], K)
    T1, T2 = r1[2], r2[2]
    assert r12[2] == T1 + T2
    assert np.allclose(r12[0], (r1[0] * T1 + r2[0] * T2) / (T1 + T2), rtol=1e-12, atol=1e-15)


def test_zero_events_yield_zero_not_nan():
    rates = fit_rates([_day([])], K)
    assert np.all(rates[0] == 0) and not np.any(np.isnan(rates[0]))


def test_offset_beyond_k_rejected_at_fit_time():
    day = _day([(36000.0, 1, 1, 37, 100)])
    with pytest.raises(ValueError):
        fit_rates([day], K)


def test_T_from_trimmed_bounds_not_messages():
    late = _day([(50000.0, 1, 1, 0, 100), (50001.0, 1, 1, 0, 100)])
    rates = fit_rates([late], K)
    assert rates[2] == T_HI - T_LO
    assert np.isclose(rates[0][0, 0, 0], 2.0 / (T_HI - T_LO))


@given(count_tables())
def test_size_bin_probabilities_sum_to_one(counts):
    ev = _events_from(counts)
    rates = fit_rates([_day(ev)], K)
    for e, probs in rates.size_probs.items():
        probs = np.asarray(probs)
        if probs.size:
            assert np.all(probs >= 0) and np.isclose(probs.sum(), 1.0)
