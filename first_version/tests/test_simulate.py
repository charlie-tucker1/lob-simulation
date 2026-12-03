# Author: Claude Code, 2026-10-27; reviewed-by: unreviewed; see ATTRIBUTION.md
"""lobfid.simulate (directive §12.1–12.2): the loop writes 1:1 rows, counters sum, the clock advances, names match."""
import re

import numpy as np
import pandas as pd
from hypothesis import given, strategies as st

from lobfid.simulate import GEN_RE, counters_template, export_rollout, gen_name, rollout
from lobfid.tokenizer import encode, fit_bins

from conftest import TICK, book_levels, books, make_book, train_frames

K = 15


def _legal_add_sampler(bins):
    """A deterministic stand-in for the model: always a type-1 add at the bid touch, 100 shares, dt 1 ms."""
    def sampler(context_tokens, book_row):
        p, _ = book_levels(book_row, 1)
        price = int(p[0]) if len(p) else int(book_levels(book_row, -1)[0][0]) - TICK
        return encode((1, 1, price, 100, 1_000_000), book_row, bins)
    return sampler


@given(train_frames(), books(), st.integers(1, 60))
def test_rollout_writes_one_book_row_per_message_and_counters_sum(frame, row, n_steps):
    bins = fit_bins(frame, K)
    prefix = [(1, 1, int(book_levels(row, 1)[0][0]), 100, 0)] * 5
    res = rollout(prefix, row, bins, _legal_add_sampler(bins), n_steps=n_steps, K=K, clock0=36000.0)
    assert len(res.msgs) == len(res.book_rows) == len(res.times) == n_steps
    assert res.book_rows.shape == (n_steps, 40)
    c = res.counters
    assert set(counters_template()) <= set(c)
    assert all(v >= 0 for v in c.values())
    assert c["steps"] == n_steps and c["samples"] >= c["steps"] - c["skipped_steps"]
    assert c["invalid"] == c["invalid_cancel_at_empty"] + c["invalid_market_at_empty"] + c["invalid_offset_beyond_k"] + c["invalid_crossing"]


@given(train_frames(), books())
def test_clock_advances_by_the_decoded_dt_values(frame, row):
    bins = fit_bins(frame, K)
    prefix = [(1, 1, int(book_levels(row, 1)[0][0]), 100, 0)]
    res = rollout(prefix, row, bins, _legal_add_sampler(bins), n_steps=4, K=K, clock0=36000.0)
    dts = np.diff(np.array([36000.0] + list(res.times)))
    decoded_dt_s = np.array([m[4] for m in res.msgs]) / 1e9
    assert np.allclose(dts, decoded_dt_s, atol=1e-9)
    assert all(m[4] in set(int(v) for v in bins.dt_values) for m in res.msgs)


def test_gen_names_match_the_regex_and_export_writes_both_files(tmp_path):
    for kind in ("message", "orderbook"):
        n = gen_name("INTC", "2019-12-30", kind, 12, 3)
        assert GEN_RE.match(n) and n == f"INTC_2019-12-30_{kind}_real_id_00012_gen_id_3.csv"
    row = make_book(asks=[(50100, 100)], bids=[(50000, 100)])

    class R:
        msgs = [(1, 1, 50000, 100, 1000), (1, -1, 50100, 50, 0)]
        book_rows = np.stack([row, row])
        times = [36000.000001, 36000.000001]
        counters = counters_template()

    export_rollout(R(), tmp_path, "INTC", "2019-12-30", 12, 3)
    m = pd.read_csv(tmp_path / gen_name("INTC", "2019-12-30", "message", 12, 3), header=None)
    b = pd.read_csv(tmp_path / gen_name("INTC", "2019-12-30", "orderbook", 12, 3), header=None)
    assert m.shape == (2, 6) and b.shape == (2, 40)
    assert re.match(r"^\d+\.\d{9}$", str(pd.read_csv(tmp_path / gen_name("INTC", "2019-12-30", "message", 12, 3), header=None, dtype=str).iloc[0, 0]))
