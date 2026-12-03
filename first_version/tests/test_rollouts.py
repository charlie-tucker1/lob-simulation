# Author: Claude Code, 2026-11-09; revised 2026-11-30; reviewed-by: unreviewed; see ATTRIBUTION.md
"""lobfid.rollouts.rollout_batch: the batched loop writes what the one-window loop (lobfid.simulate.rollout) writes
when both are driven by the same deterministic sampler, and keeps the loop's counter identities."""
import numpy as np
from hypothesis import given, settings, strategies as st

from lobfid.rollouts import rollout_batch
from lobfid.simulate import rollout
from lobfid.tokenizer import encode, fit_bins

from conftest import TICK, book_levels, books, train_frames

K = 15


def _scripted(bins):
    """A deterministic stand-in for the model. The choice depends only on the book row, so the batched and the
    one-window loop see the same samples: an add at the bid touch, an add one tick deeper on the ask side, a delete
    of 100 at the bid touch, or a delete fourteen ticks deep on the ask side, which is refused when nothing rests there."""
    def one(row):
        pb, sb = book_levels(row, 1)
        pa, _ = book_levels(row, -1)
        bid = int(pb[0]) if len(pb) else int(pa[0]) - TICK
        ask = int(pa[0]) if len(pa) else int(pb[0]) + TICK
        pick = int(row[3] // 100 + row[1] // 100) % 4
        if pick == 0:
            return encode((1, 1, bid, 100, 1_000_000), row, bins)
        if pick == 1:
            return encode((1, -1, ask + TICK, 200, 2_000), row, bins)
        if pick == 2 and len(pb):
            return encode((3, 1, bid, 100, 0), row, bins)
        return encode((3, -1, ask + 14 * TICK, 100, 5_000), row, bins)   # usually nothing rests there: refused and resampled

    def single(context_tokens, book_row):
        return one(book_row)

    def batch(contexts, rows):
        return np.array([one(r) for r in rows])
    return single, batch


@settings(max_examples=40)
@given(train_frames(), st.lists(books(), min_size=1, max_size=4), st.integers(1, 30), st.sampled_from([6, 20]))
def test_batched_loop_equals_the_one_window_loop(frame, seed_rows, n_messages, context_messages):
    bins = fit_bins(frame, K)
    single, batch = _scripted(bins)
    windows = []
    for row in seed_rows:
        bid = int(book_levels(row, 1)[0][0])
        prefix = [(1, 1, bid, 100, 1000)] * (context_messages - 1)
        windows.append({"prefix_msgs": prefix, "prefix_pre_rows": [row] * len(prefix), "seed_row": row, "clock0": 36000.0})
    got = rollout_batch(windows, bins, batch, n_messages, K, context_messages=context_messages)
    assert len(got) == len(windows)
    for w, res in zip(windows, got):
        ref = rollout(w["prefix_msgs"], w["seed_row"], bins, single, n_steps=3 * n_messages, K=K, clock0=36000.0,
                      context_messages=context_messages, prefix_pre_rows=w["prefix_pre_rows"], max_messages=n_messages)
        assert res.msgs == ref.msgs
        assert np.array_equal(res.book_rows, ref.book_rows)
        assert np.allclose(res.times, ref.times)
        c = res.counters
        assert len(res.msgs) == len(res.book_rows) == len(res.times) == c["messages_written"] <= n_messages
        assert c["invalid"] == c["invalid_cancel_at_empty"] + c["invalid_market_at_empty"] + c["invalid_offset_beyond_k"] + c["invalid_crossing"]
        assert c["samples"] >= c["steps"] - c["skipped_steps"]


@settings(max_examples=40)
@given(train_frames(), st.lists(books(), min_size=1, max_size=4), st.lists(st.floats(0.0005, 0.02), min_size=4, max_size=4),
       st.sampled_from([6, 20]))
def test_batched_loop_with_a_stop_time_equals_the_one_window_loop(frame, seed_rows, horizons, context_messages):
    """The cost test's rule: each window runs until its own clock is past its own stop time (added 2026-11-30)."""
    bins = fit_bins(frame, K)
    single, batch = _scripted(bins)
    windows = []
    for row, h in zip(seed_rows, horizons):
        bid = int(book_levels(row, 1)[0][0])
        prefix = [(1, 1, bid, 100, 1000)] * (context_messages - 1)
        windows.append({"prefix_msgs": prefix, "prefix_pre_rows": [row] * len(prefix), "seed_row": row, "clock0": 36000.0, "stop_time": 36000.0 + h})
    got = rollout_batch(windows, bins, batch, 10**9, K, context_messages=context_messages, max_steps=200)
    for w, res in zip(windows, got):
        ref = rollout(w["prefix_msgs"], w["seed_row"], bins, single, n_steps=200, K=K, clock0=36000.0, context_messages=context_messages,
                      prefix_pre_rows=w["prefix_pre_rows"], stop_time=w["stop_time"])
        assert res.msgs == ref.msgs
        assert np.array_equal(res.book_rows, ref.book_rows)
        assert np.allclose(res.times, ref.times)
        assert res.counters["steps"] == ref.counters["steps"] and res.counters["samples"] == ref.counters["samples"]
        if len(res.times) and res.counters["steps"] < 200:
            assert res.times[-1] > w["stop_time"]                      # it stopped because the clock passed, and only then
            assert all(t <= w["stop_time"] for t in res.times[:-1]) or len(set(res.times[-2:])) == 1

