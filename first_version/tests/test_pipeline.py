# Author: Claude Code, 2026-10-27; reviewed-by: unreviewed; see ATTRIBUTION.md
"""lobfid.pipeline and lobfid.validate (directive §8.3–8.4). Fixture: tests/fixtures/day1-cut/ (two CSVs cut from day 1)."""
import pathlib

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, strategies as st

from lobfid.pipeline import add_dt_ns, filter_types, load_lobster_pair, trim
from lobfid.validate import REQUIRED_PASS, run_checks, write_report

from conftest import ROOT, make_book

FIX = ROOT / "tests" / "fixtures" / "day1-cut"


@st.composite
def synthetic_day(draw):
    n = draw(st.integers(20, 300))
    times = np.sort(draw(st.lists(st.floats(34200.0, 57600.0), min_size=n, max_size=n)))
    types = np.array(draw(st.lists(st.sampled_from([1, 1, 2, 3, 4, 5, 6, 7]), min_size=n, max_size=n)))
    msgs = pd.DataFrame({"time": times, "event_type": types, "order_id": np.arange(n), "size": 100,
                         "price": 50000, "direction": 1})
    books = np.tile(make_book(asks=[(50100, 100)], bids=[(50000, 100)]), (n, 1))
    return msgs, books


@given(synthetic_day())
def test_trim_bounds(day):
    msgs, books = day
    m, b, info = trim(msgs, books)
    assert len(m) == len(b)
    assert np.all(m["time"].to_numpy() >= 35100.0) and np.all(m["time"].to_numpy() < 56700.0)
    assert info["rows_before"] == len(msgs) and info["rows_after"] == len(m)
    assert info["rows_before"] - info["rows_after"] == info["dropped_before_t_lo"] + info["dropped_at_or_after_t_hi"]


@given(synthetic_day())
def test_type_filter_drops_message_and_book_rows_together(day):
    msgs, books = day
    m, b, info = filter_types(msgs, books)
    assert len(m) == len(b)
    assert set(m["event_type"].unique()) <= {1, 2, 3, 4}
    assert sum(info["dropped_by_type"].values()) == len(msgs) - len(m)
    kept_idx = msgs.index[msgs["event_type"].isin([1, 2, 3, 4])]
    assert np.array_equal(b, books[kept_idx])


def test_dt_ns_is_zero_for_the_first_row_and_same_timestamps():
    msgs = pd.DataFrame({"time": [100.0, 100.0, 100.5], "event_type": [1, 1, 1], "order_id": [1, 2, 3],
                         "size": [1, 1, 1], "price": [1, 1, 1], "direction": [1, 1, 1]})
    m = add_dt_ns(msgs)
    assert list(m["dt_ns"]) == [0, 0, 500_000_000]


def _fixture_pair():
    m = FIX / "message_10.csv"
    b = FIX / "orderbook_10.csv"
    assert m.exists() and b.exists(), "fixture not cut yet: tests/fixtures/day1-cut/ is written from the parsed day 1 (waiting on the parse)"
    return load_lobster_pair(m, b)


def test_fixture_validates():
    msgs, books = _fixture_pair()
    m, b, _ = trim(msgs, books)
    m, b, _ = filter_types(m, b)
    checks = run_checks(m, b, raw_msgs=msgs, raw_books=books)
    ids = [c.id for c in checks]
    assert ids == [f"V{i}" for i in range(1, 11)]
    status = {c.id: c.status for c in checks}
    for v in REQUIRED_PASS:
        assert status[v] == "PASS", (v, [c for c in checks if c.id == v])
    for v in ("V7", "V8", "V10"):
        assert status[v] == "PRINT"
    text = write_report(checks, None, "fixture")
    assert text.count("CHECK V") == 10


def test_fixture_is_small():
    total = sum(p.stat().st_size for p in FIX.glob("*.csv"))
    assert 0 < total <= 200_000


@pytest.mark.data
def test_parsed_day1_validates(day1_trimmed):
    msgs, books = day1_trimmed
    checks = run_checks(msgs, books)
    status = {c.id: c.status for c in checks}
    for v in REQUIRED_PASS:
        assert status[v] == "PASS", [c for c in checks if c.id == v]
