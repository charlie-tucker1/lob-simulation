"""Check the book engine against the INTC LOBSTER-format files (an independent book).

The LOBSTER files hold, for 09:30:00 to 16:00:00, one message row and one 10-level orderbook
row per event; the orderbook row is the book AFTER that event. They were written by
itch-book 0.2.1 (its C++ book, exported with `itch2parquet lobster`) from the same raw ITCH
files. So this compares two independent book implementations fed by the same parser. It does
not test the parser.

Alignment. LOBSTER rows are not one-to-one with stream messages, but the mapping is exact:
    stream A, F   -> one row of type 1 (submission)
    stream X      -> one row of type 2 (partial cancel)
    stream D      -> one row of type 3 (deletion)
    stream E, C   -> one row of type 4 (execution of a visible order)
    stream U      -> two rows: type 3 for the old order, then type 1 for the new one, and both
                     carry the book after the whole replace
    (nothing)     -> rows of type 5 (hidden execution), 6 (cross), 7 (halt): these do not
                     touch the visible book, so their orderbook row must equal our book as it
                     stands between the neighbouring stream messages
We walk both sequences together, so EVERY LOBSTER row is compared, both its message fields
(time, type, order id, size, price, direction) and its 40 orderbook numbers.
"""
from __future__ import annotations

import numpy as np

from . import data
from ._jit import alloc
from .book import (ERR_FULL, apply_message, book_find, grow_book, new_book, order_id, order_price,
                   order_rem, order_side, snapshot)
from .data import T_C, T_D, T_E, T_F, T_U, T_X

OPEN_NS = 34_200 * 10**9
CLOSE_NS = 57_600 * 10**9
ASK_EMPTY = 9_999_999_999
BID_EMPTY = -9_999_999_999
LEVELS = 10


def load_lobster(date, nrows=None, symbol="INTC"):
    """(msg, book): msg is a dict of int64 arrays (ts in ns, type, order_id, size, price,
    direction); book is an int64 array (rows, 40) = [ask px, ask size, bid px, bid size] x 10."""
    import pandas as pd

    msg_path, book_path = data.lobster_paths(date, symbol)
    m = pd.read_csv(msg_path, header=None, nrows=nrows,
                    names=["time", "type", "order_id", "size", "price", "direction"])
    # seconds with 9 decimals are exact in a float64 (57600 s needs 16 bits, ns need 30)
    msg = {"ts": np.rint(m["time"].to_numpy() * 1e9).astype(np.int64)}
    for k in ("type", "order_id", "size", "price", "direction"):
        msg[k] = m[k].to_numpy(dtype=np.int64)
    book = pd.read_csv(book_path, header=None, nrows=nrows, dtype=np.int64).to_numpy()
    return msg, np.ascontiguousarray(book)


@alloc
def _same_book(b, row, snap):
    """Number of the 40 LOBSTER orderbook cells that differ from our book (0 = identical)."""
    snapshot(b, LEVELS, snap)
    bad = 0
    for k in range(LEVELS):
        ask_px, ask_sz = snap[1, k, 0], snap[1, k, 1]
        bid_px, bid_sz = snap[0, k, 0], snap[0, k, 1]
        if ask_px == 0:
            ask_px = ASK_EMPTY
        if bid_px == 0:
            bid_px = BID_EMPTY
        bad += (row[4 * k] != ask_px) + (row[4 * k + 1] != ask_sz)
        bad += (row[4 * k + 2] != bid_px) + (row[4 * k + 3] != bid_sz)
    return bad


@alloc
def _lobster_kernel(ts, typ, side, price, size, oid, old_oid,
                    l_ts, l_type, l_oid, l_size, l_price, l_dir, l_book, row_ok, counts):
    """Walk the stream and the LOBSTER rows together. row_ok[j] = 1 when orderbook row j equals
    our book. counts: [rows compared, book rows differing, book cells differing, message rows
    whose fields differ, rows whose time differs, stream messages inside the window,
    rows of type 5-7, first differing book row or -1]."""
    b = new_book(4096)
    snap = np.zeros((2, LEVELS, 3), np.int64)
    m = len(l_ts)
    j = 0
    counts[7] = -1
    n = len(ts)
    for i in range(n + 1):
        # Rows that have no stream message (hidden trades, crosses, halts). Any such row at the
        # pointer comes before stream message i in the feed, so it must show our current book.
        if i == n or ts[i] >= OPEN_NS:
            while j < m and l_type[j] >= 5:
                bad = _same_book(b, l_book[j], snap)
                counts[0] += 1
                counts[6] += 1
                counts[2] += bad
                if bad:
                    counts[1] += 1
                    if counts[7] < 0:
                        counts[7] = j
                else:
                    row_ok[j] = 1
                j += 1
        if i == n:
            break
        inside = OPEN_NS <= ts[i] < CLOSE_NS
        t = typ[i]
        # what LOBSTER will print for this message, read from the book before it changes
        e_oid = oid[i]
        e_size = size[i]
        e_price = price[i]
        e_side = side[i]
        u_oid = 0
        u_size = 0
        u_price = 0
        if t > T_F:
            slot = book_find(b, old_oid[i] if t == T_U else oid[i])
            if slot < 0:
                return i
            e_side = order_side(b, slot)
            if t == T_U:
                u_oid = order_id(b, slot)
                u_size = order_rem(b, slot)
                u_price = order_price(b, slot)
            elif t == T_D:
                e_size = order_rem(b, slot)
                e_price = order_price(b, slot)
            elif t == T_X or t == T_E:
                e_price = order_price(b, slot)
        st = apply_message(b, t, side[i], price[i], size[i], oid[i], old_oid[i], i, ts[i])
        if st == ERR_FULL:
            b = grow_book(b)
            st = apply_message(b, t, side[i], price[i], size[i], oid[i], old_oid[i], i, ts[i])
        if st < 0:
            return i
        if not inside:
            continue
        counts[5] += 1
        direction = 1 - 2 * e_side
        n_rows = 2 if t == T_U else 1
        for r in range(n_rows):
            if j >= m:
                return -1                                   # LOBSTER file was read partially
            if t == T_U and r == 0:
                want_type, want_oid, want_size, want_price = 3, u_oid, u_size, u_price
            elif t == T_U or t <= T_F:
                want_type, want_oid, want_size, want_price = 1, e_oid, e_size, e_price
            elif t == T_X:
                want_type, want_oid, want_size, want_price = 2, e_oid, e_size, e_price
            elif t == T_D:
                want_type, want_oid, want_size, want_price = 3, e_oid, e_size, e_price
            else:
                want_type, want_oid, want_size, want_price = 4, e_oid, e_size, e_price
            if (l_type[j] != want_type or l_oid[j] != want_oid or l_size[j] != want_size
                    or l_price[j] != want_price or l_dir[j] != direction):
                counts[3] += 1
            if l_ts[j] != ts[i]:
                counts[4] += 1
            bad = _same_book(b, l_book[j], snap)
            counts[0] += 1
            counts[2] += bad
            if bad:
                counts[1] += 1
                if counts[7] < 0:
                    counts[7] = j
            else:
                row_ok[j] = 1
            j += 1
    return -1


def validate_lobster(date, nrows=None, symbol="INTC"):
    """Compare our book with the LOBSTER orderbook file of one day. Returns a dict of counts.

    nrows limits how many LOBSTER rows are read (for quick tests); None reads the whole day.
    """
    s = data.load_stream(symbol, date)
    msg, lbook = load_lobster(date, nrows, symbol)
    m = len(msg["ts"])
    row_ok = np.zeros(m, np.uint8)
    counts = np.zeros(8, np.int64)
    bad = _lobster_kernel(s["ts"], s["type"], s["side"], s["price"], s["size"], s["order_id"],
                          s["old_order_id"], msg["ts"], msg["type"], msg["order_id"], msg["size"],
                          msg["price"], msg["direction"], lbook, row_ok, counts)
    if bad >= 0:
        raise ValueError(f"stream message {bad} cannot be applied to the book")
    compared = int(counts[0])
    # a looser alignment: the last row of each distinct timestamp
    last_of_ts = np.flatnonzero(np.diff(msg["ts"][:compared], append=np.int64(-1)) != 0)
    return {
        "date": date,
        "lobster_rows": m,
        "rows_compared": compared,
        "book_rows_equal": int(row_ok[:compared].sum()),
        "book_rows_differ": int(counts[1]),
        "book_cells_differ": int(counts[2]),
        "message_rows_differ": int(counts[3]),
        "time_rows_differ": int(counts[4]),
        "stream_messages_in_window": int(counts[5]),
        "rows_without_stream_message": int(counts[6]),
        "first_differing_row": int(counts[7]),
        "distinct_timestamps": int(len(last_of_ts)),
        "last_row_per_timestamp_equal": int(row_ok[last_of_ts].sum()),
    }
