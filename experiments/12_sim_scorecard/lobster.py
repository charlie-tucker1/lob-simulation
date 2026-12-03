# Author: Claude Code, 2026-12-01
"""lobzip stream (order-level ITCH events) -> LOBSTER-style rows, the form LOB-Bench reads.

One stream message becomes one row, except a replace (U), which becomes two rows at one
timestamp: a delete of the old order (type 3) and an add of the new one (type 1). Both rows
carry the book AFTER the whole replace; that is what the real files of the first_version
repository do (they come from the same converter), so real and generated files follow one rule.

    message row   time [s after midnight, 9 decimals], event_type, order_id, size [shares],
                  price [dollars x 10,000], direction (+1 bid / buy order, -1 ask / sell order;
                  for cancels and executions: the side of the RESTING order)
    event_type    1 add (A, F, second row of U)      2 partial cancel (X)
                  3 delete (D, first row of U)       4 execution of a visible order (E, C)
    price         the order's limit price; for C (an execution at another price) the execution price
    book row      40 integers after the message: ask price 1, ask size 1, bid price 1, bid size 1,
                  ask price 2, ... level 10. An empty level is price 9999999999 (ask) or
                  -9999999999 (bid) with size 0.

`rows_from_stream` needs the book the first message arrives on (a lobzip.book array), because
the price and size of the order a replace removes are in the book, not in the message.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from lobzip import book as B
from lobzip._jit import alloc

LEVELS = 10
SENT_ASK, SENT_BID = 9999999999, -9999999999
MSG_COLS = ("time_ns", "event_type", "order_id", "size", "price", "direction")


@alloc
def _rows_kernel(ts, typ, side, price, size, oid, old_oid, i0, i1, b, msg, books, src):
    """Apply messages i0..i1-1 to book b; write their rows. Returns (b, rows written), or
    (b, -(i + 1)) if message i does not fit the book."""
    r = 0
    for i in range(i0, i1):
        t = typ[i]
        first = r
        if t == B.T_U:                                   # the old order's facts, before it goes
            slot = B.book_find(b, old_oid[i])
            if slot < 0:
                return b, -(i + 1)
            msg[r, 0] = ts[i]; msg[r, 1] = 3; msg[r, 2] = old_oid[i]
            msg[r, 3] = B.order_rem(b, slot); msg[r, 4] = B.order_price(b, slot)
            msg[r, 5] = 1 if B.order_side(b, slot) == 0 else -1
            src[r] = i
            r += 1
            kind = 1
        elif t <= B.T_F:
            kind = 1
        elif t == B.T_D:
            kind = 3
        elif t == B.T_X:
            kind = 2
        else:
            kind = 4
        if t >= B.T_D and t != B.T_U:                    # the resting order's side, price (and all its shares for D)
            slot = B.book_find(b, oid[i])
            if slot < 0:
                return b, -(i + 1)
            msg[r, 3] = B.order_rem(b, slot) if t == B.T_D else size[i]
            msg[r, 4] = price[i] if t == B.T_C else B.order_price(b, slot)   # C: the execution price, as the real files have it
            msg[r, 5] = 1 if B.order_side(b, slot) == 0 else -1
        else:
            msg[r, 3] = size[i]; msg[r, 4] = price[i]
            msg[r, 5] = 1 if side[i] == 0 else -1
        msg[r, 0] = ts[i]; msg[r, 1] = kind; msg[r, 2] = oid[i]
        src[r] = i
        r += 1
        st = B.apply_message(b, t, side[i], price[i], size[i], oid[i], old_oid[i], i, ts[i])
        if st == B.ERR_FULL:
            b = B.grow_book(b)
            st = B.apply_message(b, t, side[i], price[i], size[i], oid[i], old_oid[i], i, ts[i])
        if st < 0:
            return b, -(i + 1)
        for q in range(first, r):                        # the book after the whole message, on each of its rows
            for s in range(2):                           # s = 0 bid, 1 ask; file order is ask, bid
                n = b[s]
                rec = b[B.M_LEV + s] + B.LW * (n - 1)
                col = 2 if s == 0 else 0
                for k in range(LEVELS):
                    if k < n:
                        books[q, 4 * k + col] = b[rec + B.L_PRICE]
                        books[q, 4 * k + col + 1] = b[rec + B.L_TOTAL]
                        rec -= B.LW
                    else:
                        books[q, 4 * k + col] = SENT_BID if s == 0 else SENT_ASK
                        books[q, 4 * k + col + 1] = 0
    return b, r


def rows_from_stream(stream, b, i0=0, i1=None):
    """LOBSTER rows of messages i0..i1-1 of `stream`, applied to book `b` (the state after message
    i0 - 1; it is not changed, a copy is used). Returns (msg int64 (R, 6) in MSG_COLS order with the
    time in ns, books int64 (R, 40), src int64 (R,) = the stream index each row came from, book after)."""
    n = len(stream["ts"])
    i1 = n if i1 is None else int(i1)
    cap = 2 * (i1 - i0)
    msg = np.zeros((cap, 6), np.int64)
    books = np.zeros((cap, 4 * LEVELS), np.int64)
    src = np.zeros(cap, np.int64)
    c = lambda k, d: np.ascontiguousarray(stream[k], d)
    b2, r = _rows_kernel(c("ts", np.int64), c("type", np.uint8), c("side", np.uint8), c("price", np.int64),
                         c("size", np.int32), c("order_id", np.int64), c("old_order_id", np.int64),
                         int(i0), i1, b.copy(), msg, books, src)
    if r < 0:
        raise ValueError(f"message {-r - 1} cannot be applied to the book")
    return msg[:r], books[:r], src[:r], b2


def time_text(ns):
    """Nanoseconds since midnight -> '35100.230987589' (exact, no float on the way)."""
    ns = np.asarray(ns, np.int64)
    return [f"{int(v) // 10**9}.{int(v) % 10**9:09d}" for v in ns]


def gen_name(kind, real_id, gen_id=0, symbol="INTC", date="2019-12-30"):
    return f"{symbol}_{date}_{kind}_real_id_{int(real_id):05d}_gen_id_{int(gen_id)}.csv"


def write_pair(folder, real_id, msg, books, gen_id=0, symbol="INTC", date="2019-12-30"):
    """Write one rollout as the two csv files LOB-Bench reads (no header)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    t = time_text(msg[:, 0])
    with open(folder / gen_name("message", real_id, gen_id, symbol, date), "w") as f:
        for k in range(len(msg)):
            f.write(f"{t[k]},{msg[k, 1]},{msg[k, 2]},{msg[k, 3]},{msg[k, 4]},{msg[k, 5]}\n")
    np.savetxt(folder / gen_name("orderbook", real_id, gen_id, symbol, date), books, fmt="%d", delimiter=",")


@alloc
def _apply_kernel(ts, typ, side, price, size, oid, old_oid, i0, i1, b):
    for i in range(i0, i1):
        st = B.apply_message(b, typ[i], side[i], price[i], size[i], oid[i], old_oid[i], i, ts[i])
        if st == B.ERR_FULL:
            b = B.grow_book(b)
            st = B.apply_message(b, typ[i], side[i], price[i], size[i], oid[i], old_oid[i], i, ts[i])
        if st < 0:
            return b, i
    return b, -1


class DayBook:
    """A book that walks along a real stream: `at(g)` is a copy of the book after messages 0 .. g-1.
    Ask for increasing positions."""

    def __init__(self, stream):
        c = lambda k, d: np.ascontiguousarray(stream[k], d)
        self.cols = (c("ts", np.int64), c("type", np.uint8), c("side", np.uint8), c("price", np.int64),
                     c("size", np.int32), c("order_id", np.int64), c("old_order_id", np.int64))
        self.b, self.pos = B.new_book(4096), 0

    def at(self, g):
        if g < self.pos:
            raise ValueError("positions must not decrease")
        self.b, bad = _apply_kernel(*self.cols, self.pos, int(g), self.b)
        if bad >= 0:
            raise ValueError(f"message {bad} cannot be applied to the book")
        self.pos = int(g)
        return self.b.copy()


def read_pair(folder, real_id, gen_id=0, symbol="INTC", date="2019-12-30"):
    """Read back one rollout: (time text list, int64 (R, 5) event_type..direction, int64 (R, 40))."""
    folder = Path(folder)
    t, rest = [], []
    with open(folder / gen_name("message", real_id, gen_id, symbol, date)) as f:
        for line in f:
            a = line.rstrip("\n").split(",")
            t.append(a[0])
            rest.append([int(v) for v in a[1:]])
    books = np.loadtxt(folder / gen_name("orderbook", real_id, gen_id, symbol, date), dtype=np.int64, delimiter=",", ndmin=2)
    return t, np.asarray(rest, np.int64).reshape(len(t), 5), books


def write_files(msg_path, book_path, msg, books):
    """The two csv files of one window under any names (the real rows of a symbol other than INTC)."""
    Path(msg_path).parent.mkdir(parents=True, exist_ok=True)
    t = time_text(msg[:, 0])
    with open(msg_path, "w") as f:
        for k in range(len(msg)):
            f.write(f"{t[k]},{msg[k, 1]},{msg[k, 2]},{msg[k, 3]},{msg[k, 4]},{msg[k, 5]}\n")
    np.savetxt(book_path, books, fmt="%d", delimiter=",")
