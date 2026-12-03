# Author: Claude Code (fallback, 2026-11-09) for T2, not committed by Mon Nov 2 12:15; reviewed-by: unreviewed; see ATTRIBUTION.md
"""T2, the price-level matching engine (directive §5.5 T2, §10.1; SPEC S-3). No order ids: a level is a price
and a total size.

Data structure, per side: one int64 array of sizes indexed by ticks from the touch, plus the price of index 0.
    bid side: price(i) = p0 - i * TICK        ask side: price(i) = p0 + i * TICK
Invariant after every call: a side is either empty (zero-length array) or its index 0 holds size > 0, so index 0
is the touch and an index is an offset in ticks. Storage is never truncated; K only bounds which offsets a
message may address (0 .. K-1, or inside the spread for an add).

apply(msg) per event type (Msg = (event_type, side, price, size, dt_ns); side is the resting side for type 4):
    1  add       size joins the level; at or through the opposite best -> crossing_attempts; offset >= K -> offset_beyond_k
    2  cancel    size leaves the level; more than the level holds -> the level is deleted, cancel_clipped
    3  delete    the level is emptied (the message size is ignored)
    4  execute   size leaves the touch of `side` and walks deeper while it lasts, one row per level touched
A type 2 / 3 at an empty level is cancel_at_empty; a type 4 at an empty side is market_at_empty; nothing is applied.
Conservation, per call and per side: volume_after - volume_before = adds - cancels - deletes - executions over
the returned rows. The book is never crossed because the only event that could cross it, an add, is refused."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

TICK = 100
SENT_ASK, SENT_BID = 9999999999, -9999999999
N_LEVELS_OUT = 10


class Applied(NamedTuple):
    rows: list              # the Msg tuples actually applied
    book_row: np.ndarray    # the 40-int LOBSTER row after the call
    counters: dict          # only the counters this call incremented


class Book:
    def __init__(self, K):
        self.K = int(K)
        self.counters = {}                                       # cumulative, changed only inside apply()
        self._p0 = {1: None, -1: None}                           # price of index 0 (the touch), None when the side is empty
        self._sz = {1: np.zeros(0, dtype=np.int64), -1: np.zeros(0, dtype=np.int64)}

    # ---------- construction ----------

    @classmethod
    def from_snapshot(cls, book_row, K):
        """Seed from one 40-int LOBSTER row. A gap between two real prices stays an empty tick."""
        book = cls(K)
        row = np.asarray(book_row, dtype=np.int64)
        for side, prices, sizes, sentinel in ((-1, row[0::4], row[1::4], SENT_ASK), (1, row[2::4], row[3::4], SENT_BID)):
            keep = (prices != sentinel) & (sizes > 0)
            prices, sizes = prices[keep], sizes[keep]
            if len(prices) == 0:
                continue
            ticks = np.abs(prices - prices[0])
            if np.any(ticks % TICK):
                raise ValueError("a level price is off the tick grid")
            arr = np.zeros(int(ticks.max() // TICK) + 1, dtype=np.int64)
            arr[ticks // TICK] = sizes
            book._p0[side], book._sz[side] = int(prices[0]), arr
        return book

    # ---------- views ----------

    def best(self, side):
        return self._p0[side]

    def volume(self, side):
        return int(self._sz[side].sum())

    def levels(self, side):
        """(prices[K], sizes[K]): the first K ticks from the touch, index 0 = the touch, empty ticks with size 0.
        An empty side is anchored one tick away from the opposite best."""
        step = -TICK if side == 1 else TICK
        p0 = self._p0[side]
        if p0 is None:
            opposite = self._p0[-side]
            p0 = 0 if opposite is None else opposite - side * TICK
        sizes = np.zeros(self.K, dtype=np.int64)
        n = min(self.K, len(self._sz[side]))
        sizes[:n] = self._sz[side][:n]
        return p0 + step * np.arange(self.K, dtype=np.int64), sizes

    def row(self):
        """A fresh 40-int LOBSTER row: the 10 best non-empty levels per side over all storage, sentinels after."""
        out = np.zeros(4 * N_LEVELS_OUT, dtype=np.int64)
        out[0::4], out[2::4] = SENT_ASK, SENT_BID
        for side, px_col in ((-1, 0), (1, 2)):
            idx = np.flatnonzero(self._sz[side])[:N_LEVELS_OUT]
            if len(idx):
                step = -TICK if side == 1 else TICK
                out[px_col:px_col + 4 * len(idx):4] = self._p0[side] + step * idx
                out[px_col + 1:px_col + 1 + 4 * len(idx):4] = self._sz[side][idx]
        return out

    # ---------- the step ----------

    def apply(self, msg):
        event_type, side, price, size, dt_ns = (int(x) for x in msg)
        if side not in (1, -1):
            raise ValueError(f"side must be +1 or -1, got {side}")
        inc = {}
        if event_type == 1:
            rows = self._add(side, price, size, dt_ns, inc)
        elif event_type in (2, 3):
            rows = self._cancel(event_type, side, price, size, dt_ns, inc)
        elif event_type == 4:
            rows = self._execute(side, size, dt_ns, inc)
        else:
            raise ValueError(f"event type must be 1..4, got {event_type}")
        empty_sides = sum(1 for s in (1, -1) if self._p0[s] is None)
        if empty_sides:
            inc["empty_touch"] = empty_sides
        for name, n in inc.items():
            self.counters[name] = self.counters.get(name, 0) + n
        return Applied(rows, self.row(), inc)

    def _offset(self, side, price, ref):
        ticks = (ref - price) if side == 1 else (price - ref)
        if ticks % TICK:
            raise ValueError("a message price is off the tick grid")
        return ticks // TICK

    def _add(self, side, price, size, dt_ns, inc):
        if size < 1:
            raise ValueError("an add needs size >= 1")
        opposite = self._p0[-side]
        if opposite is not None and (price >= opposite if side == 1 else price <= opposite):
            inc["crossing_attempts"] = 1
            return []
        p0 = self._p0[side]
        if p0 is None:                                           # empty side: offset 0 is one tick away from the opposite best
            ref = price if opposite is None else opposite - side * TICK
            if self._offset(side, price, ref) >= self.K:
                inc["offset_beyond_k"] = 1
                return []
            self._p0[side], self._sz[side] = price, np.array([size], dtype=np.int64)
            return [(1, side, price, size, dt_ns)]
        i = self._offset(side, price, p0)
        if i >= self.K:
            inc["offset_beyond_k"] = 1
            return []
        sz = self._sz[side]
        if i < 0:                                                # inside the spread: the add becomes the new touch
            sz = np.concatenate([np.zeros(-i, dtype=np.int64), sz])
            self._p0[side], i = price, 0
        elif i >= len(sz):
            sz = np.concatenate([sz, np.zeros(i + 1 - len(sz), dtype=np.int64)])
        sz[i] += size
        self._sz[side] = sz
        return [(1, side, price, size, dt_ns)]

    def _cancel(self, event_type, side, price, size, dt_ns, inc):
        p0, sz = self._p0[side], self._sz[side]
        if p0 is None:
            inc["cancel_at_empty"] = 1
            return []
        i = self._offset(side, price, p0)
        if i >= self.K:
            inc["offset_beyond_k"] = 1
            return []
        if i < 0 or i >= len(sz) or sz[i] == 0:
            inc["cancel_at_empty"] = 1
            return []
        held = int(sz[i])
        if event_type == 2 and size < 1:
            raise ValueError("a cancel needs size >= 1")
        if event_type == 2 and size <= held:
            sz[i] -= size
            row = (2, side, price, size, dt_ns)
        else:                                                    # a delete, or a cancel larger than the level
            if event_type == 2:
                inc["cancel_clipped"] = 1
            sz[i] = 0
            row = (3, side, price, held, dt_ns)
        self._settle(side)
        return [row]

    def _execute(self, side, size, dt_ns, inc):
        if size < 1:
            raise ValueError("an execution needs size >= 1")
        p0, sz = self._p0[side], self._sz[side]
        if p0 is None:
            inc["market_at_empty"] = 1
            return []
        step = -TICK if side == 1 else TICK
        rows, left = [], size
        for i in range(len(sz)):                                 # the walk: the touch first, then deeper, through all storage
            if left == 0:
                break
            if sz[i] == 0:
                continue
            take = min(left, int(sz[i]))
            sz[i] -= take
            left -= take
            rows.append((4, side, p0 + step * i, take, dt_ns if not rows else 0))
        if left > 0:
            inc["market_exhausted"] = 1
            inc["market_unfilled_size"] = left
        self._settle(side)
        return rows

    def _settle(self, side):
        """Restore the invariant: drop empty ticks at the touch (and past the deepest level)."""
        sz = self._sz[side]
        idx = np.flatnonzero(sz)
        if len(idx) == 0:
            self._p0[side], self._sz[side] = None, np.zeros(0, dtype=np.int64)
            return
        first, last = int(idx[0]), int(idx[-1])
        if first or last + 1 < len(sz):
            step = -TICK if side == 1 else TICK
            self._p0[side] = self._p0[side] + step * first
            self._sz[side] = sz[first:last + 1].copy()
