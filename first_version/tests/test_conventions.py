# Author: Claude Code, 2026-11-09; reviewed-by: unreviewed; see ATTRIBUTION.md
"""The conventions between order-level LOBSTER rows and the level-level engine (SPEC S-11), and the ZI rollout
driver: engine_message, replace pairs and pre-states, order-id attribution at export, the vectorised prefix,
lobfid.zi_sim.rollout. Session-written modules are tested like core code (directive §15.5)."""
import numpy as np
import pandas as pd
from hypothesis import given, strategies as st

from lobfid.book import Book
from lobfid.simulate import (assign_order_ids, engine_message, export_rollout, gen_name, pre_state_rows, prefix_tokens,
                             prefix_tokens_many, replace_pair_first_rows)
from lobfid.tokenizer import fit_bins
from lobfid.zi import fit_rates
from lobfid.zi_sim import addressable_day, rollout

from conftest import SENT_ASK, SENT_BID, TICK, book_levels, books, make_book, train_frames

K = 15
T_LO, T_HI = 35100.0, 56700.0


# ---------- engine_message ----------

def test_a_delete_of_one_order_reduces_the_level_and_does_not_empty_it():
    row = make_book(asks=[(50100, 500)], bids=[(50000, 900)])
    book = Book.from_snapshot(row, K)
    rows, book_row, counters = book.apply(engine_message((3, 1, 50000, 100, 7)))
    assert rows == [(2, 1, 50000, 100, 7)] and book_row[3] == 800 and counters == {}
    assert engine_message((1, 1, 50000, 100, 7)) == (1, 1, 50000, 100, 7)
    assert engine_message((4, -1, 50100, 100, 0)) == (4, -1, 50100, 100, 0)
    rows, book_row, counters = book.apply(engine_message((3, 1, 50000, 5000, 0)))   # larger than the level: the level goes
    assert rows == [(3, 1, 50000, 800, 0)] and counters.get("cancel_clipped") == 1


# ---------- replace pairs ----------

def _frame(rows):
    msgs = pd.DataFrame(rows, columns=["time", "event_type", "order_id", "size", "price", "direction"])
    msgs["dt_ns"] = np.rint(np.diff(msgs["time"].to_numpy(), prepend=msgs["time"].iloc[0]) * 1e9).astype(np.int64)
    return msgs


def test_the_add_of_a_replace_pair_gets_the_state_after_the_delete_as_its_pre_state():
    b0 = make_book(asks=[(50200, 300)], bids=[(50000, 400), (49900, 100)])
    after_pair = make_book(asks=[(50200, 300)], bids=[(50100, 100), (50000, 300), (49900, 100)])   # 100 moved from 50000 to 50100
    later = make_book(asks=[(50200, 300)], bids=[(50100, 100), (50000, 300), (49900, 200)])
    msgs = _frame([(40000.0, 1, 1, 100, 49900, 1),      # 0
                   (40001.0, 3, 2, 100, 50000, 1),      # 1  the delete of the pair: its book row already holds the add
                   (40001.0, 1, 3, 100, 50100, 1),      # 2  the add of the pair
                   (40002.0, 1, 4, 100, 49900, 1)])     # 3
    bk = np.stack([b0, after_pair, after_pair, later])
    assert replace_pair_first_rows(msgs, bk).tolist() == [False, True, False, False]
    pre, info = pre_state_rows(msgs, bk, K)
    assert info == {"replace_pairs": 1, "pre_states_rebuilt": 1}
    assert np.array_equal(pre[1], b0) and np.array_equal(pre[3], after_pair)
    assert np.array_equal(pre[2], make_book(asks=[(50200, 300)], bids=[(50000, 300), (49900, 100)])), "the add arrived on the book after the delete"


def test_two_rows_at_one_timestamp_with_different_books_are_not_a_pair():
    b0 = make_book(asks=[(50200, 300)], bids=[(50000, 400)])
    b1 = make_book(asks=[(50200, 300)], bids=[(50000, 300)])
    b2 = make_book(asks=[(50200, 300)], bids=[(50000, 300), (49900, 100)])
    msgs = _frame([(40000.0, 1, 1, 100, 50000, 1), (40001.0, 3, 2, 100, 50000, 1), (40001.0, 1, 3, 100, 49900, 1)])
    bk = np.stack([b0, b1, b2])
    assert not replace_pair_first_rows(msgs, bk).any()
    pre, info = pre_state_rows(msgs, bk, K)
    assert np.array_equal(pre[2], b1) and info["replace_pairs"] == 0


# ---------- order ids at export ----------

def test_order_ids_follow_the_three_attribution_rules():
    seed = make_book(asks=[(50100, 1000)], bids=[(50000, 1000)])
    msgs = [(1, 1, 50000, 100, 0),     # id 1
            (1, 1, 50000, 200, 0),     # id 2
            (1, 1, 50000, 100, 0),     # id 3
            (3, 1, 50000, 100, 0),     # a cancel of 100: the newest order of exactly 100 -> id 3
            (3, 1, 50000, 150, 0),     # no order of 150: the newest live order -> id 2 (200 left -> 50)
            (4, 1, 50000, 300, 0),     # an execution: the oldest order at the level -> the seed volume, id 0
            (3, -1, 50100, 100, 0),    # only the seed volume rests there -> id 0
            (3, 1, 49900, 100, 0)]     # nothing rests there -> id 0
    assert assign_order_ids(msgs, seed) == [1, 2, 3, 3, 2, 0, 0, 0]
    assert assign_order_ids(msgs[:3]) == [1, 2, 3]


@given(st.lists(st.tuples(st.sampled_from([1, 1, 3, 4]), st.sampled_from([1, -1]), st.integers(0, 3), st.sampled_from([100, 200, 50])), min_size=1, max_size=80))
def test_every_add_opens_a_new_id_and_every_other_row_points_at_an_earlier_add_or_the_seed(events):
    msgs = [(et, side, 50000 - side * 100 * lvl, size, 0) for et, side, lvl, size in events]
    ids = assign_order_ids(msgs, make_book(asks=[(49900, 500)], bids=[(50000, 500)]))
    assert len(ids) == len(msgs)
    opened = set()
    for m, oid in zip(msgs, ids):
        if m[0] == 1:
            assert oid not in opened and oid == len(opened) + 1
            opened.add(oid)
        else:
            assert oid == 0 or oid in opened


# ---------- the vectorised prefix ----------

@given(train_frames(), st.lists(books(), min_size=1, max_size=6))
def test_prefix_tokens_many_equals_the_row_by_row_rule(frame, rows):
    bins = fit_bins(frame, K)
    many = prefix_tokens_many(np.stack(rows), bins)
    assert many.shape == (len(rows), 40)
    for r, got in zip(rows, many):
        assert got.tolist() == prefix_tokens(r, bins)


def test_prefix_tokens_many_on_a_one_sided_book():
    frame = pd.DataFrame({"size": [100, 200, 300] * 30, "dt_ns": [0, 10, 1000] * 30})
    bins = fit_bins(frame, K)
    row = make_book(asks=[(50100, 100), (50300, 70)], bids=[])
    assert prefix_tokens_many(row[None], bins)[0].tolist() == prefix_tokens(row, bins)


# ---------- the ZI rollout driver ----------

def _zi_day():
    ladder = make_book(asks=[(50100 + i * TICK, 1000) for i in range(10)], bids=[(50000 - i * TICK, 1000) for i in range(10)])
    rows, t = [], 36000.0
    for k in range(600):
        side = 1 if k % 2 else -1
        et = (1, 1, 3, 1, 4, 3)[k % 6]
        off = (0, 1, 0, 2, 0, 1)[k % 6]
        price = (50000 - off * TICK) if side == 1 else (50100 + off * TICK)
        rows.append((t, et, 0, (100, 200, 100, 300, 100, 100)[k % 6], price, side))
        t += 0.05
    msgs = _frame(rows)
    return msgs, np.tile(ladder, (len(msgs), 1)), ladder


def test_zi_rollout_writes_exactly_n_rows_with_a_legal_book_and_summed_counters(tmp_path):
    msgs, bk, ladder = _zi_day()
    rates = fit_rates([(msgs, bk, T_LO, T_HI)], K)
    res = rollout(rates, ladder, K, n_messages=300, seed=7, clock0=36000.0)
    assert len(res.msgs) == len(res.times) == len(res.book_rows) == 300
    assert np.all(np.diff(np.array([36000.0] + res.times)) >= 0), "the clock never runs backwards"
    assert all(m[0] in (1, 2, 3, 4) and m[3] >= 1 for m in res.msgs)
    for row in res.book_rows:
        if row[0] != SENT_ASK and row[2] != SENT_BID:
            assert row[2] < row[0], "never crossed"
        assert np.all(row[1::2] >= 0)
    c = res.counters
    assert c["invalid"] == c["invalid_cancel_at_empty"] + c["invalid_market_at_empty"] + c["invalid_offset_beyond_k"] + c["invalid_crossing"]
    assert c["messages_written"] == 300 and c["steps"] >= 300 - c["skipped_steps"]
    again = rollout(rates, ladder, K, n_messages=300, seed=7, clock0=36000.0)
    assert again.msgs == res.msgs and np.array_equal(again.book_rows, res.book_rows), "one seed, one rollout"
    export_rollout(res, tmp_path, "INTC", "2020-01-30", 3, 0)
    m = pd.read_csv(tmp_path / gen_name("INTC", "2020-01-30", "message", 3, 0), header=None)
    b = pd.read_csv(tmp_path / gen_name("INTC", "2020-01-30", "orderbook", 3, 0), header=None)
    assert m.shape == (300, 6) and b.shape == (300, 40)
    adds = m[m[1] == 1][2]
    assert adds.is_unique and (adds > 0).all()


def test_zi_rollout_stops_on_the_clock_when_asked():
    msgs, bk, ladder = _zi_day()
    rates = fit_rates([(msgs, bk, T_LO, T_HI)], K)
    res = rollout(rates, ladder, K, n_messages=10**6, seed=1, clock0=36000.0, stop_time=36000.0 + 600.0)
    assert res.times[-1] > 36600.0 and (len(res.times) < 2 or res.times[-2] <= 36600.0)


def test_addressable_day_drops_only_rows_at_or_beyond_k():
    ladder = make_book(asks=[(50100, 100)], bids=[(50000, 100)])
    msgs = _frame([(40000.0, 1, 1, 100, 50000, 1), (40001.0, 1, 2, 100, 50000 - K * TICK, 1), (40002.0, 1, 3, 100, 50000 - (K - 1) * TICK, 1)])
    kept, kept_books, info = addressable_day(msgs, np.tile(ladder, (3, 1)), K)
    assert list(kept["order_id"]) == [1, 3] and len(kept_books) == 2 and info["dropped_offset_ge_K_by_type"][1] == 1
