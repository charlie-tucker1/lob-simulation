"""A deliberately simple Track B codec: the smallest end-to-end use of book.py and ac.py.

It is here as a template and as an integration test, not as a result. Every field of the
canonical events is coded with an adaptive model that looks at almost nothing (the message
type, sometimes the side). A real codec replaces the context choices; the plumbing stays.

    blob = toycodec.compress(stream)              # bytes: 8-byte message count + the code
    stream2 = toycodec.decompress(blob)           # equals book.relabel_ids(stream)

The point to copy is the decoder: it has no order ids and no prices. It is told "the order at
queue position r of level k" and "p ticks behind the best bid", so it must keep the same book
as the encoder and ask it. Arithmetic decoding and book updates alternate message by message.
"""
from __future__ import annotations

import numpy as np

from . import ac
from ._jit import alloc, hot
from .book import (ERR_FULL, NO_REF, best_price, book_add, book_remove, book_reduce, book_replace,
                   encode_canonical, grow_book, new_book, order_at_level, order_id, order_price,
                   order_rem, price_from_offsets)
from .data import T_C, T_D, T_F, T_U, TICK

LIMIT = 255                      # adaptation speed of every model (see ac.py, counted cells)
U = ac.UINT_CELLS
# where each model lives in the one cell array
M_TYPE = 0                       # 8 trees of 8 cells: next type given the previous type
M_BITS = M_TYPE + 64             # single-bit contexts
M_SUB = M_BITS + 64              # 7-bit tree for a sub-cent remainder
M_DT = M_SUB + 128               # one integer model per type
M_OFF = M_DT + 8 * U             # price offset, per (type, which reference)
M_PRICE = M_OFF + 16 * U         # absolute price (only when the book is empty)
M_SIZE = M_PRICE + U             # per type
M_MPID = M_SIZE + 8 * U
M_LEVEL = M_MPID + U             # per type
M_RANK = M_LEVEL + 8 * U         # per type
N_CELLS = M_RANK + 8 * U


@hot
def _put_price(st, buf, cells, t, off_same, off_opp, price):
    """A price is sent relative to the same-side best, else the opposite best, else in full."""
    if off_same != NO_REF:
        ac.uint_encode(st, buf, cells, M_OFF + (2 * t) * U, ac.zigzag(off_same), LIMIT)
    elif off_opp != NO_REF:
        ac.uint_encode(st, buf, cells, M_OFF + (2 * t + 1) * U, ac.zigzag(off_opp), LIMIT)
    else:
        ac.uint_encode(st, buf, cells, M_PRICE, price // TICK, LIMIT)
    sub = price % TICK
    ac.cbit_encode(st, buf, cells, M_BITS + 8, sub != 0, LIMIT)
    if sub != 0:
        ac.tree_encode(st, buf, cells, M_SUB, 7, sub, LIMIT)


@hot
def _get_price(st, code, cells, b, t, side):
    """Mirror of _put_price: the decoder knows from its own book which reference was used."""
    off_same = 0
    off_opp = 0
    tick = 0
    if best_price(b, side) > 0:
        off_same = ac.unzigzag(ac.uint_decode(st, code, cells, M_OFF + (2 * t) * U, LIMIT))
    elif best_price(b, 1 - side) > 0:
        off_opp = ac.unzigzag(ac.uint_decode(st, code, cells, M_OFF + (2 * t + 1) * U, LIMIT))
    else:
        tick = ac.uint_decode(st, code, cells, M_PRICE, LIMIT)
    sub = 0
    if ac.cbit_decode(st, code, cells, M_BITS + 8, LIMIT):
        sub = ac.tree_decode(st, code, cells, M_SUB, 7, LIMIT)
    if best_price(b, side) > 0 or best_price(b, 1 - side) > 0:
        return price_from_offsets(b, side, off_same, off_opp, sub)
    return tick * TICK + sub


@alloc
def _encode(dt, typ, side, price, size, mpid, printable, off_same, off_opp, ref_level, ref_rank,
            st, buf):
    cells = ac.new_counted(N_CELLS)
    prev = 0
    for i in range(len(dt)):
        t = typ[i]
        ac.tree_encode(st, buf, cells, M_TYPE + 8 * prev, 3, t, LIMIT)
        prev = t
        ac.uint_encode(st, buf, cells, M_DT + t * U, dt[i], LIMIT)
        ac.cbit_encode(st, buf, cells, M_BITS + t, side[i], LIMIT)
        if t <= T_F:
            _put_price(st, buf, cells, t, off_same[i], off_opp[i], price[i])
            ac.uint_encode(st, buf, cells, M_SIZE + t * U, size[i], LIMIT)
            if t == T_F:
                ac.uint_encode(st, buf, cells, M_MPID, mpid[i], LIMIT)
            continue
        ac.uint_encode(st, buf, cells, M_LEVEL + t * U, ref_level[i], LIMIT)
        ac.uint_encode(st, buf, cells, M_RANK + t * U, ref_rank[i], LIMIT)
        if t != T_D:
            ac.uint_encode(st, buf, cells, M_SIZE + t * U, size[i], LIMIT)
        if t == T_C or t == T_U:
            _put_price(st, buf, cells, t, off_same[i], off_opp[i], price[i])
        if t == T_C:
            ac.cbit_encode(st, buf, cells, M_BITS + 9, printable[i], LIMIT)
    return ac.finish_encoder(st, buf)


@alloc
def _decode(code, ts, typ, side, price, size, remaining, printable, oid, old_oid, mpid):
    st = ac.new_decoder(code)
    cells = ac.new_counted(N_CELLS)
    b = new_book(4096)
    prev = 0
    now = 0
    next_id = 0
    for i in range(len(ts)):
        t = ac.tree_decode(st, code, cells, M_TYPE + 8 * prev, 3, LIMIT)
        if t > T_U:                                   # only corrupt data decodes to type 7
            return i
        prev = t
        now += ac.uint_decode(st, code, cells, M_DT + t * U, LIMIT)
        s = ac.cbit_decode(st, code, cells, M_BITS + t, LIMIT)
        typ[i], ts[i], side[i], printable[i] = t, now, s, 1
        if t <= T_F:
            p = _get_price(st, code, cells, b, t, s)
            q = ac.uint_decode(st, code, cells, M_SIZE + t * U, LIMIT)
            if t == T_F:
                mpid[i] = ac.uint_decode(st, code, cells, M_MPID, LIMIT)
            next_id += 1
            status = book_add(b, next_id, s, p, q, i, now)
            if status == ERR_FULL:
                b = grow_book(b)
                status = book_add(b, next_id, s, p, q, i, now)
            price[i], size[i], remaining[i], oid[i] = p, q, q, next_id
        else:
            level = ac.uint_decode(st, code, cells, M_LEVEL + t * U, LIMIT)
            rank = ac.uint_decode(st, code, cells, M_RANK + t * U, LIMIT)
            slot = order_at_level(b, s, level, rank)          # which order the message is about
            if slot < 0:
                return i
            oid[i], price[i], size[i] = order_id(b, slot), order_price(b, slot), order_rem(b, slot)
            if t == T_D:
                book_remove(b, slot)
                status = 0
            else:
                q = ac.uint_decode(st, code, cells, M_SIZE + t * U, LIMIT)
                size[i] = q
                if t == T_C or t == T_U:
                    price[i] = _get_price(st, code, cells, b, t, s)
                if t == T_C:
                    printable[i] = ac.cbit_decode(st, code, cells, M_BITS + 9, LIMIT)
                if t == T_U:
                    next_id += 1
                    old_oid[i], oid[i], remaining[i] = oid[i], next_id, q
                    status = book_replace(b, slot, next_id, price[i], q, i, now)
                    if status == ERR_FULL:
                        b = grow_book(b)
                        status = book_replace(b, slot, next_id, price[i], q, i, now)
                else:
                    status = book_reduce(b, slot, q)
                    remaining[i] = max(status, 0)
        if status < 0:
            return i
    return -1


def compress(stream) -> bytes:
    """Track B code of one symbol-day stream: 8 bytes of message count, then the coded events."""
    c = encode_canonical(stream)
    n = len(c["dt"])
    st, buf = ac.new_encoder(64 * n + 64)
    size = _encode(c["dt"], c["type"], c["side"], c["price"], c["size"], c["mpid"], c["printable"],
                   c["off_same"], c["off_opp"], c["ref_level"], c["ref_rank"], st, buf)
    if size < 0:
        raise RuntimeError("encoder buffer too small")
    return n.to_bytes(8, "little") + buf[:size].tobytes()


def decompress(blob: bytes):
    """Inverse of compress, from the bytes alone. Order ids come back as 1, 2, 3, ..."""
    n = int.from_bytes(blob[:8], "little")
    code = np.frombuffer(blob, dtype=np.uint8, offset=8)
    out = {"ts": np.zeros(n, np.int64), "type": np.zeros(n, np.uint8), "side": np.zeros(n, np.uint8),
           "price": np.zeros(n, np.int64), "size": np.zeros(n, np.int32),
           "remaining": np.zeros(n, np.int32), "printable": np.zeros(n, np.uint8),
           "order_id": np.zeros(n, np.int64), "old_order_id": np.zeros(n, np.int64),
           "mpid": np.zeros(n, np.uint32)}
    bad = _decode(code, out["ts"], out["type"], out["side"], out["price"], out["size"],
                  out["remaining"], out["printable"], out["order_id"], out["old_order_id"], out["mpid"])
    if bad >= 0:
        raise ValueError(f"corrupt data: event {bad} does not fit the book")
    return out
