# Author: Claude Code (fallback, 2026-11-09) for T3, not committed by Mon Nov 2 12:15; reviewed-by: unreviewed; see ATTRIBUTION.md
"""T3, the zero-intelligence rates (directive §5.5 T3, §10.3; SPEC S-1 Rates, S-5).

    lambda[event, side, offset] = count on the train days / seconds in the trimmed windows

event  0 add (type 1), 1 cancel-or-delete (types 2 and 3), 2 market order (type-4 rows merged by SPEC S-5)
side   index 0 = bid (+1), index 1 = ask (-1); for a market order, the resting side it consumed
offset ticks from the same-side best in the book the message arrived on, 0 .. K-1

T is the sum of (t_end - t_start) over the days, taken from the trimmed bounds and never from the first and last
message. Sizes: per event, the empirical distribution over log bins fitted on the same days (a merged market
order's size is the sum of its rows).

Why a rate is count / T: a Poisson stream with rate lambda has expected count lambda * T, and the maximum-likelihood
estimate is count / T. The emitter (lobfid.zi_sim) races the 3 * 2 * K independent exponential clocks: the next
event arrives after Exp(sum of lambda), and it is stream i with probability lambda_i / sum.

Three rules for rows the table cannot hold as they are: an offset >= K raises (the caller filters with `offsets`
first); an add inside the spread (offset < 0) is counted at offset 0, because it becomes the touch; a market
order is counted at offset 0 whatever its message price, because an execution always consumes the touch."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

from lobfid.tokenizer import fit_size_bins

TICK = 100
SENT_ASK, SENT_BID = 9999999999, -9999999999
MERGE_GAP_NS = 1000      # SPEC S-5: type-4 rows on one side and price within 1 microsecond are one market order
EVENT_OF_TYPE = {1: 0, 2: 1, 3: 1, 4: 2}


class Rates(NamedTuple):
    lam: np.ndarray           # float64 (3, 2, K), events per second
    counts: np.ndarray        # int64 (3, 2, K)
    T: float                  # seconds
    size_edges: dict          # event index -> bin separators
    size_probs: dict          # event index -> probability of each size bin
    size_values: dict         # event index -> the size a bin decodes to (its train median)
    K: int


def offsets(msgs, books, add_reference="same"):
    """Ticks from the same-side best for every row, in the book the row arrived on: books[i-1] (books[0] for row 0).
    If the same side is empty the reference is the opposite best moved one tick away (SPEC S-1).
    add_reference="opposite" measures ADDS from the opposite best moved one tick away instead (offset 0 = one tick
    from the other side, wherever the same-side best is); cancels and executions keep the same-side reference."""
    price = msgs["price"].to_numpy(dtype=np.int64)
    side = msgs["direction"].to_numpy(dtype=np.int64)
    if len(msgs) == 0:
        return np.zeros(0, dtype=np.int64)
    pre = np.vstack([books[:1], books[:-1]])
    best_ask, best_bid = pre[:, 0], pre[:, 2]
    ref_bid = np.where(best_bid != SENT_BID, best_bid, best_ask - TICK)
    ref_ask = np.where(best_ask != SENT_ASK, best_ask, best_bid + TICK)
    if add_reference == "opposite":
        is_add = msgs["event_type"].to_numpy() == 1
        ref_bid = np.where(is_add & (best_ask != SENT_ASK), best_ask - TICK, ref_bid)
        ref_ask = np.where(is_add & (best_bid != SENT_BID), best_bid + TICK, ref_ask)
    elif add_reference != "same":
        raise ValueError("add_reference is 'same' or 'opposite'")
    return np.where(side == 1, (ref_bid - price) // TICK, (price - ref_ask) // TICK)


def merged_market_order_starts(msgs):
    """(is_first_row, order_size): is_first_row marks the first row of each merged market order (SPEC S-5);
    order_size holds the merged size at that row and 0 elsewhere."""
    et = msgs["event_type"].to_numpy()
    side = msgs["direction"].to_numpy()
    price = msgs["price"].to_numpy()
    size = msgs["size"].to_numpy(dtype=np.int64)
    gap = msgs["dt_ns"].to_numpy()
    is4 = et == 4
    joins_previous = np.zeros(len(msgs), dtype=bool)
    joins_previous[1:] = is4[1:] & is4[:-1] & (side[1:] == side[:-1]) & (price[1:] == price[:-1]) & (gap[1:] <= MERGE_GAP_NS)
    first = is4 & ~joins_previous
    order_id = np.cumsum(first) - 1
    order_size = np.zeros(len(msgs), dtype=np.int64)
    if first.any():
        order_size[first] = np.bincount(order_id[is4], weights=size[is4], minlength=int(first.sum())).astype(np.int64)
    return first, order_size


def fit_rates(train_days, K, add_reference="same"):
    """train_days: list of Day = (msgs, books, t_start, t_end). Returns Rates.
    add_reference="same" is the directive's table (every offset from the same-side best). "opposite" is the variant
    `zi-opp` (SPEC S-10, 2026-11-09): add offsets are measured from the opposite best, so an add can land inside an
    open spread; the emitter must be run with the same setting."""
    counts = np.zeros((3, 2, K), dtype=np.int64)
    sizes = {0: [], 1: [], 2: []}
    T = 0.0
    for msgs, books, t_start, t_end in train_days:
        T += float(t_end) - float(t_start)
        if len(msgs) == 0:
            continue
        et = msgs["event_type"].to_numpy()
        off = offsets(msgs, books, add_reference)
        first, order_size = merged_market_order_starts(msgs)
        counted = (et != 4) | first                          # one count per merged market order, at its first row
        off = np.where((et == 1) & (off < 0), 0, off)        # an add inside the spread becomes the touch
        off = np.where(et == 4, 0, off)                      # an execution consumes the touch
        if np.any(counted & ((off < 0) | (off >= K))):
            bad = int(off[counted & ((off < 0) | (off >= K))][0])
            raise ValueError(f"offset {bad} is outside 0..{K - 1}: filter the day with lobfid.zi.offsets first")
        event = np.vectorize(EVENT_OF_TYPE.get, otypes=[np.int64])(et)
        side_index = np.where(msgs["direction"].to_numpy() == 1, 0, 1)
        np.add.at(counts, (event[counted], side_index[counted], off[counted]), 1)
        size = np.where(et == 4, order_size, msgs["size"].to_numpy(dtype=np.int64))
        for e in (0, 1, 2):
            sizes[e].append(size[counted & (event == e)])
    lam = counts / T if T > 0 else np.zeros(counts.shape)
    size_edges, size_probs, size_values = {}, {}, {}
    for e in (0, 1, 2):
        s = np.concatenate(sizes[e]) if sizes[e] else np.zeros(0, dtype=np.int64)
        if len(s) == 0:
            size_edges[e], size_probs[e], size_values[e] = np.zeros(0), np.zeros(0), np.zeros(0, dtype=np.int64)
            continue
        edges, values = fit_size_bins(s)
        in_bin = np.bincount(np.searchsorted(edges, s, side="right"), minlength=len(values))
        size_edges[e], size_probs[e], size_values[e] = edges, in_bin / in_bin.sum(), values
    return Rates(lam, counts, T, size_edges, size_probs, size_values, int(K))
