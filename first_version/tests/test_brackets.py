# Author: Claude Code, 2026-10-27; reviewed-by: unreviewed; see ATTRIBUTION.md
"""Properties for lobfid.brackets (directive §10.2, §3.7 A3; SPEC S-5). brackets imports lobfid.book at top level."""
import json

import numpy as np
import pandas as pd
import pytest

from lobfid.brackets import market_order_moments, merge_market_orders, reference_books, write_degenerate_scores

from conftest import SENT_ASK, SENT_BID, TICK, make_book

K = 15
T_LO, T_HI = 35100.0, 56700.0


def _frame(rows):
    msgs = pd.DataFrame(rows, columns=["time", "event_type", "order_id", "size", "price", "direction"])
    msgs["dt_ns"] = np.rint(np.diff(msgs["time"].to_numpy(), prepend=msgs["time"].iloc[0]) * 1e9).astype(np.int64)
    return msgs


def _books(n, best_ask_sizes):
    rows = []
    for i in range(n):
        rows.append(make_book(asks=[(50100, best_ask_sizes[i]), (50200, 300)], bids=[(50000, 400), (49900, 300)]))
    return np.stack(rows)


def test_one_row_and_three_row_orders_obey_the_same_reference_rule():
    t = 40000.0
    rows = [
        (t - 2.0, 1, 1, 100, 50000, 1),        # 0
        (t - 1.0, 1, 2, 100, 49900, 1),        # 1  <- t0^- for the first order (last row with time < t0)
        (t, 4, 3, 100, 50100, -1),             # 2  one-row market order (t0 = t)
        (t + 0.5, 1, 4, 100, 50000, 1),        # 3  <- t0^+ (first row after the order's last row)
        (t + 100.0, 1, 5, 100, 49900, 1),      # 4  <- t0^- for the second order
        (t + 101.0, 4, 6, 100, 50100, -1),     # 5  merged order rows: same side, same price, 0.4 us apart
        (t + 101.0 + 4e-7, 4, 7, 100, 50100, -1),  # 6
        (t + 101.0 + 8e-7, 4, 8, 100, 50100, -1),  # 7
        (t + 102.0, 1, 9, 100, 50000, 1),      # 8  <- t0^+ for the second order
        (t + 200.0, 1, 10, 100, 50000, 1),     # 9
    ]
    msgs = _frame(rows)
    books = _books(len(rows), [500, 500, 400, 400, 400, 300, 200, 100, 100, 100])
    merged = merge_market_orders(msgs)
    assert len(merged) == 2
    assert list(merged["size"]) == [100, 300]
    assert list(merged["i_first"]) == [2, 5] and list(merged["i_last"]) == [2, 7]
    moments = market_order_moments(msgs, books, T_LO, T_HI, tau_max=60.0, min_gap=60.0)
    assert len(moments) == 2
    for mo, (im, ip) in zip(moments, [(1, 3), (4, 8)]):
        assert mo["i_minus"] == im and mo["i_plus"] == ip
        assert mo["side_child"] == 1  # direction -1 consumed the asks: the child buys
        bm, bp = reference_books(books, msgs, mo)
        assert bm.shape == (40,) and bp.shape == (40,) and bm.dtype == np.int64
        assert np.array_equal(bm, books[im]) and np.array_equal(bp, books[ip])
        # sentinels intact
        assert bm[4 * 2] == SENT_ASK and bm[4 * 2 + 2] == SENT_BID


def test_t0_minus_is_by_time_not_index_when_rows_share_the_timestamp():
    t = 40000.0
    rows = [(t - 1.0, 1, 1, 100, 50000, 1), (t, 1, 2, 100, 49900, 1), (t, 4, 3, 100, 50100, -1), (t + 1.0, 1, 4, 100, 50000, 1)]
    msgs = _frame(rows)
    books = _books(4, [500, 500, 400, 400])
    mo = market_order_moments(msgs, books, T_LO, T_HI, tau_max=60.0, min_gap=60.0)[0]
    assert mo["i_minus"] == 0  # the row at time == t0 is not "time < t0"
    assert mo["i_plus"] == 3


def test_moment_spacing_and_bucket_by_level_one_queue():
    t = 40000.0
    rows = [(t - 1.0, 1, 1, 100, 50000, 1), (t, 4, 2, 100, 50100, -1), (t + 10.0, 4, 3, 100, 50100, -1),
            (t + 100.0, 4, 4, 600, 50100, -1), (t + 101.0, 1, 5, 100, 50000, 1)]
    msgs = _frame(rows)
    books = _books(5, [500, 400, 300, 300, 300])
    moments = market_order_moments(msgs, books, T_LO, T_HI, tau_max=60.0, min_gap=60.0)
    assert [m["t0"] for m in moments] == [t, t + 100.0]  # the order 10 s after the first is dropped by spacing
    assert moments[0]["bucket"] == 0  # 100 / 500 = 20 % <= 50 %
    assert moments[1]["bucket"] == 2  # 600 / 300 = 200 % > 100 %


def test_degenerate_scores_file_and_no_message_file(tmp_path):
    out = tmp_path / "never-refills"
    d = write_degenerate_scores(out, variant="never-refills", period="2019-12-30", n_real=7)
    s = json.loads((out / "scores.json").read_text())
    assert s["degenerate"] == "empty-stream" and s["variant"] == "never-refills"
    assert all(v["l1"] == 1.0 and v["w1"] is None for v in s["scores"].values())
    assert len(s["scores"]) == 23
    assert not list(out.rglob("*message*.csv"))
    assert d == s
