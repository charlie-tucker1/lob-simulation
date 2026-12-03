# Author: Claude Code (fallback, 2026-11-09) for T1, not committed by Fri Oct 30 12:15; reviewed-by: unreviewed; see ATTRIBUTION.md
"""T1, the message tokenizer (directive §5.5 T1; SPEC S-1, S-2). One message becomes five tokens:
event type, side, price offset from the same-side best (ticks, clipped to +-K), log-binned size,
log-binned inter-arrival time. Cancels address a price level, not an order id.

Vocabulary, one shared table with per-field offsets: type (4), side (2), offset (2K + 1), size (16), dt (16).
The dt bin 0 is the same-timestamp bin {0}. decode() returns the exact type, side and price, and the
train-day median of the size bin and of the dt bin.

Bin edges (fit_bins): a geometric grid e_i = e_0 * r**i fitted to the train days.
  size: r = (q99.9 / q1) ** (1/15), kept inside [1.26, 1.9]. When the data hold a round lot the grid is shifted
        (by less than one step) so that 150 is an edge: 150 separates 100 from 200, and for any r in that band the
        grid then has an edge in (200, 300] too, so 100 / 200 / 300 land in three bins.
  dt:   edge 0 is 0.5 ns and fences off bin 0 = {0}; edges 1..14 are q1 * r**i with r = (q99.9 / q1) ** (1/15).
A bin is [e_(k-1), e_k); bin index = number of edges <= value (np.searchsorted, side="right")."""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

TICK = 100
SENT_ASK, SENT_BID = 9999999999, -9999999999
N_SIZE_BINS, N_DT_BINS = 16, 16
Q_LO, Q_HI = 0.01, 0.999          # the quantiles of the train days the grid spans
R_MIN, R_MAX = 1.26, 1.9          # r >= 1.26 makes 14 steps span 20x; r <= 1.9 keeps an edge inside (200, 300]
ROUND_LOT_EDGE = 150.0            # the separator between one round lot and two


class Bins(NamedTuple):
    size_edges: np.ndarray        # float64, 15 separators
    dt_edges: np.ndarray          # float64, 15 separators (the first fences off dt == 0)
    K: int
    size_values: np.ndarray       # int64, 16 decode values (train-day medians)
    dt_values: np.ndarray         # int64, 16 decode values; dt_values[0] == 0


# ---------- fitting ----------

def _size_edges(sizes):
    """15 geometric separators for the sizes; see the module docstring."""
    sizes = np.asarray(sizes, dtype=np.float64)
    lo, hi = (np.quantile(sizes, [Q_LO, Q_HI]) if len(sizes) else (100.0, 100.0))
    lo = max(float(lo), 1.0)
    fitted = (max(float(hi), lo) / lo) ** (1.0 / (N_SIZE_BINS - 1))
    r = min(max(fitted, R_MIN), R_MAX)
    first = lo * math.sqrt(r)                      # puts q1 mid-way through bin 0 and q99.9 mid-way through bin 15
    if hi >= 100.0 or fitted < R_MIN:              # a round lot is present, or the data are too narrow to fill 16 bins
        j = round(math.log(ROUND_LOT_EDGE / first) / math.log(r))
        j_max = min(12, math.floor(math.log(ROUND_LOT_EDGE * (r - 1.0)) / math.log(r)))   # e_0 * (r - 1) >= 1: every bin holds an integer
        j = min(max(j, 0), j_max)
        first = ROUND_LOT_EDGE / r ** j            # 150 is edge number j
    return first * r ** np.arange(N_SIZE_BINS - 1)


def _dt_edges(dts):
    """15 separators for the inter-arrival times in ns: 0.5 (bin 0 is {0}), then a geometric grid over the positive values."""
    pos = np.asarray(dts, dtype=np.float64)
    pos = pos[pos > 0]
    lo, hi = (np.quantile(pos, [Q_LO, Q_HI]) if len(pos) else (1e3, 1e9))
    lo = max(float(lo), 1.0)
    r = max((max(float(hi), lo) / lo) ** (1.0 / (N_DT_BINS - 1)), R_MIN, 1.0 + 1.0 / lo)   # lo * (r - 1) >= 1: every bin holds an integer
    return np.concatenate([[0.5], lo * r ** np.arange(1, N_DT_BINS - 1)])


def _bin_index(edges, values):
    return np.searchsorted(edges, values, side="right")


def _bin_values(edges, data, first_value=None):
    """One decode value per bin: the median of the train values in the bin (rounded down, so it stays in the bin);
    an empty bin gets an integer inside it, near its geometric middle."""
    data = np.asarray(data, dtype=np.int64)
    which = _bin_index(edges, data)
    n = len(edges) + 1
    out = np.zeros(n, dtype=np.int64)
    for b in range(n):
        inside = data[which == b]
        if len(inside):
            out[b] = int(math.floor(np.median(inside)))
        elif b == 0:
            out[b] = max(1, int(math.floor(edges[0] / 2.0)))
        elif b == n - 1:
            out[b] = int(math.ceil(edges[-1] * math.sqrt(edges[-1] / edges[-2])))
        else:
            out[b] = max(int(math.ceil(edges[b - 1])), int(math.floor(math.sqrt(edges[b - 1] * edges[b]))))
    if first_value is not None:
        out[0] = first_value
    return out


def fit_size_bins(sizes):
    """(edges, values) for a set of sizes. Public because lobfid.zi bins each event's sizes with the same rule."""
    edges = _size_edges(sizes)
    return edges, _bin_values(edges, sizes)


def fit_bins(train_msgs, K=15):
    """Bins from the train days. Reads only the `size` and `dt_ns` columns."""
    sizes = np.asarray(train_msgs["size"], dtype=np.int64)
    dts = np.asarray(train_msgs["dt_ns"], dtype=np.int64)
    size_edges, size_values = fit_size_bins(sizes)
    dt_edges = _dt_edges(dts)
    dt_values = _bin_values(dt_edges, dts[dts > 0], first_value=0)
    return Bins(size_edges, dt_edges, int(K), size_values, dt_values)


# ---------- vocabulary layout ----------

def field_ranges(bins):
    """Half-open token ranges per field, in the order the five tokens are written."""
    widths = [("type", 4), ("side", 2), ("offset", 2 * bins[2] + 1), ("size", N_SIZE_BINS), ("dt", N_DT_BINS)]
    out, lo = {}, 0
    for name, w in widths:
        out[name] = (lo, lo + w)
        lo += w
    return out


def vocab_size(bins):
    return 4 + 2 + (2 * bins[2] + 1) + N_SIZE_BINS + N_DT_BINS


# ---------- encode / decode ----------

def reference_price(book, side):
    """The price that offset 0 means on `side`: the same-side best; if that side is empty, the opposite best moved
    one tick away from it (SPEC S-1)."""
    best_ask, best_bid = int(book[0]), int(book[2])
    if side == 1:
        if best_bid != SENT_BID:
            return best_bid
        if best_ask != SENT_ASK:
            return best_ask - TICK
    else:
        if best_ask != SENT_ASK:
            return best_ask
        if best_bid != SENT_BID:
            return best_bid + TICK
    raise ValueError("both sides of the book are empty: no reference price")


def encode(msg, book, bins):
    """Msg = (event_type, side, price, size, dt_ns) against the 40-int book row it arrived on -> five tokens."""
    event_type, side, price, size, dt_ns = msg
    K = bins[2]
    ref = reference_price(book, side)
    offset = (ref - price) // TICK if side == 1 else (price - ref) // TICK   # positive = deeper into the book
    offset = max(-K, min(K, offset))
    size_bin = int(_bin_index(bins[0], size))
    dt_bin = 0 if dt_ns == 0 else int(_bin_index(bins[1], dt_ns))
    fr = field_ranges(bins)
    return (fr["type"][0] + event_type - 1,
            fr["side"][0] + (0 if side == 1 else 1),
            fr["offset"][0] + offset + K,
            fr["size"][0] + size_bin,
            fr["dt"][0] + dt_bin)


def decode(tokens, book, bins):
    """Five tokens against a 40-int book row -> Msg. Type, side and price are exact; size and dt are bin medians."""
    K = bins[2]
    fr = field_ranges(bins)
    event_type = int(tokens[0]) - fr["type"][0] + 1
    side = 1 if int(tokens[1]) == fr["side"][0] else -1
    offset = int(tokens[2]) - fr["offset"][0] - K
    ref = reference_price(book, side)
    price = ref - offset * TICK if side == 1 else ref + offset * TICK
    size = int(bins.size_values[int(tokens[3]) - fr["size"][0]])
    dt_ns = int(bins.dt_values[int(tokens[4]) - fr["dt"][0]])
    return (event_type, side, price, size, dt_ns)
