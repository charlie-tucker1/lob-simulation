"""The entropy ladder: one counting model of the canonical events, with five context "rungs".

    bits, info = ladder.cost(stream, rung=4)             # (n, 8) float32 bits per field group
    blob = ladder.compress(stream, rung=4)               # real bytes (Track B)
    stream2 = ladder.decompress(blob)                    # == book.relabel_ids(stream)

Every field of a message is turned into a few binary decisions, and every decision is coded
with the adaptive-count cell (lobzip/budget/kt.py) picked by a CONTEXT: a small integer built
from things the decoder already knows. The rung says how much the context may look at:

    rung 0   nothing: each field alone
    rung 1   + the earlier fields of the same message (the type first)
    rung 2   + the previous one or two messages
    rung 3   + coarse book state before the message (spread, touch sizes, imbalance, whether
               the next level is adjacent)
    rung 4   + order-level state of the referenced order (queue length, remaining shares, age)

Nothing is learned except counts, and the counts start at zero on every symbol-day ("cold").

Order of the fields inside a message, the same in every rung:

    type | A F:        side, price, size, mpid (F)                              | dt | id (Track A)
         | D X E C U:  side, level, queue rank, size (not D), price (U C),
         |             printable (C)                                            | dt | id (U, Track A)

The time gap comes last so that it can be conditioned on the rest of the message (at rung 4:
on how old the referenced order is).

Why the numbers can be trusted as codelengths. _run is written once and used in three modes
(kt.COST, ENCODE, DECODE). It keeps its own book, updated only after a message is coded, and
every context is computed from that book and from values RETURNED by the coding calls. In
DECODE mode the input arrays are empty and the returned values are what was read from the
bytes, so a context that peeked at something the decoder cannot know yet would decode to a
different stream. decompress(compress(s)) == relabel_ids(s) is therefore the proof of
causality, and it is run for every reported symbol-day at rung 4.

The exact context of every decision is in the _ctx_* functions below (README of experiment
01_where_the_bits_go has the same list as a table).
"""
from __future__ import annotations

import numpy as np

from .. import ac, book
from .._jit import alloc, hot
from ..book import (ERR_FULL, NO_REF, best_price, book_add, book_reduce, book_remove, book_replace,
                    grow_book, level_count, level_index, level_price, level_size, n_levels,
                    new_book, order_add_ts, order_at_level, order_price, order_rem, price_offsets)
from ..data import T_C, T_D, T_F, T_U, TICK
from . import G_ID, G_MISC, G_PRICE, G_REF, G_SIDE, G_SIZE, G_TIME, G_TYPE, guard_cache
from . import kt
from .kt import COST, DECODE, ENCODE, SMALL, UINT_CELLS, code_bit, code_raw, code_small, code_tree, code_uint

guard_cache(__file__, [kt.__file__])

RUNGS = (0, 1, 2, 3, 4)
POST_OPEN = (34_200 * 10**9, 34_241 * 10**9)   # where the old "late" order ids appear (BENCHMARK 8)

# ----------------------------------------------------------------------------- cell layout
#
# One array of cells; each model owns a block of (number of contexts) x (cells per context).

_next = 0
BLOCKS = []                         # (first cell, one past the last cell, field group)


def _block(n_ctx, width, group):
    global _next
    base = _next
    _next += n_ctx * width
    BLOCKS.append((base, _next, group))
    return base


B_TYPE = _block(8193, 8, G_TYPE)            # 3-bit tree
B_SIDE = _block(515, 1, G_SIDE)             # side of a new order
B_RSIDE = _block(1286, 1, G_REF)           # side of the referenced order
B_LEVEL = _block(16651, SMALL, G_REF)
B_LEVEL_T = _block(6, UINT_CELLS, G_REF)
B_RANK = _block(1301, SMALL, G_REF)        # rank from the front (rungs 0-3)
B_RANK_T = _block(6, UINT_CELLS, G_REF)
B_RKB = _block(3840, 1, G_REF)             # rung 4: "is the last order of its queue"
B_RKF = _block(3840, 1, G_REF)             # rung 4: "is the first order of its queue"
B_RKM = _block(60, SMALL, G_REF)           # rung 4: orders behind it, for the ones in between
B_RKM_T = _block(5, UINT_CELLS, G_REF)
B_ROUND = _block(1884, 1, G_SIZE)           # size is a multiple of 100
B_LOTS = _block(1884, SMALL, G_SIZE)        # size / 100 - 1
B_LOTS_T = _block(8, UINT_CELLS, G_SIZE)
B_ODD = _block(8, SMALL, G_SIZE)            # size - 1 for sizes that are not round lots
B_ODD_T = _block(8, UINT_CELLS, G_SIZE)
B_FULL = _block(70, 1, G_SIZE)              # rung 4: size equals the order's remaining shares
B_PRICE = _block(27657, SMALL, G_PRICE)      # zigzag tick offset from the same-side best
B_PRICE_T = _block(5, UINT_CELLS, G_PRICE)
B_POPP = _block(4, SMALL, G_PRICE)           # ... from the opposite best (same side empty)
B_POPP_T = _block(1, UINT_CELLS, G_PRICE)
B_PABS = _block(1, UINT_CELLS, G_PRICE)      # absolute tick (empty book)
B_SUBF = _block(4, 1, G_PRICE)               # price has a sub-cent part
B_SUBV = _block(1, 128, G_PRICE)
B_MPID = _block(1024, 256, G_MISC)          # four letters, each given its position and the letter before
B_PRINT = _block(1, 1, G_MISC)
B_OCT = _block(111133, 64, G_TIME)          # 0 = zero gap, k + 1 = gap in [2^k, 2^(k+1)) ns
B_MTOP = _block(448, 8, G_TIME)             # top three mantissa bits
B_MMID = _block(320, 1, G_TIME)             # mantissa bits 4 to 8
B_IDK = _block(6, 4, G_ID)                # Track A: kind of id step
B_IDG = _block(48, SMALL, G_ID)           # (id - running max) / 4 - 1
B_IDG_T = _block(1, UINT_CELLS, G_ID)
B_IDL = _block(1, UINT_CELLS, G_ID)       # late ids: (running max - id) / 4 - 1
B_IDO = _block(1, UINT_CELLS, G_ID)       # anything else: zigzag(id - running max)
N_CELLS = _next

T_OCT, T_MANT, T_RAW = 8, 9, 10     # scratch slots of `acc`: the three parts of the time bits
MANT_TREE = 3                       # mantissa bits coded with a tree per (octave, type)
MANT_CELLS = 8                      # mantissa bits coded adaptively at all; the rest are raw


# ----------------------------------------------------------------------------- buckets

@hot
def _floor_log2(x):
    k = 0
    while (x >> (k + 1)) > 0:
        k += 1
    return k


@hot
def _cut(x, a, b, c):
    """0 if x < a, 1 if x < b, 2 if x < c, else 3."""
    if x < a:
        return 0
    if x < b:
        return 1
    if x < c:
        return 2
    return 3


@hot
def _dt_class(dt):
    """8 classes of a gap: zero, under 1 us (2^10 ns), 16 us, 131 us, 1 ms, 17 ms, 1.07 s, more."""
    if dt <= 0:
        return 0
    k = _floor_log2(dt)
    return 1 + _cut(k, 10, 14, 17) + _cut(k, 20, 24, 30)


@hot
def _age_class(a):
    """9 classes of an order's age in ns at the previous message (0 = added in that nanosecond)."""
    if a <= 0:
        return 0
    k = _floor_log2(a)
    return 1 + _cut(k, 14, 17, 20) + _cut(k, 24, 27, 30) + (1 if k >= 34 else 0)


@hot
def _spread7(bb, ba):
    """0 a side is empty; else spread in ticks: 1, 2, 3-4, 5-8, 9-16, 17 or more -> 1..6."""
    if bb <= 0 or ba <= 0:
        return 0
    sp = ba // TICK - bb // TICK
    return 1 + _cut(sp, 2, 3, 5) + _cut(sp, 9, 17, 1 << 62)


@hot
def _imbalance5(qb, qa):
    """Touch shares bid against ask: 0 bid >= 4x ask, 1 bid >= 1.5x, 2 balanced (or a side
    empty), 3 ask >= 1.5x, 4 ask >= 4x."""
    if qb <= 0 or qa <= 0:
        return 2
    if qb >= 4 * qa:
        return 0
    if 2 * qb >= 3 * qa:
        return 1
    if qa >= 4 * qb:
        return 4
    if 2 * qa >= 3 * qb:
        return 3
    return 2


@hot
def _touch_shares(b, s):
    return level_size(b, s, 0) if n_levels(b, s) > 0 else 0


@hot
def _touch_count4(b, s):
    """Orders at the touch of side s: 0-1, 2-3, 4-7, 8 or more."""
    c = level_count(b, s, 0) if n_levels(b, s) > 0 else 0
    return _cut(c, 2, 4, 8)


@hot
def _next_level4(b, s):
    """Ticks from the touch of side s to its second level: 1, 2, 3 or more -> 0, 1, 2; no
    second level -> 3. (0 means the level right behind the touch exists.)"""
    if n_levels(b, s) < 2:
        return 3
    gap = abs(level_price(b, s, 1) // TICK - level_price(b, s, 0) // TICK)
    return _cut(gap, 2, 3, 1 << 62)


@hot
def _place4(x):
    """A level index or a tick offset from the touch: 0 (or better), 1, 2-5, 6 or more."""
    return _cut(x, 1, 2, 6)


@hot
def _size_class8(q):
    """The previous message's share count: 100..500 -> 0..4, another round lot -> 5, an odd
    lot under 100 -> 6, another odd size -> 7."""
    if q % 100 == 0:
        lots = q // 100
        return lots - 1 if 1 <= lots <= 5 else 5
    return 6 if q < 100 else 7


@hot
def _rem_class7(rem):
    """Remaining shares of the referenced order: odd under 100, 100, 200, 300-400, 500-900,
    1000 or more (round), odd over 100."""
    if rem % 100 != 0:
        return 0 if rem < 100 else 6
    lots = rem // 100
    return 1 + _cut(lots, 2, 3, 5) + (1 if lots >= 10 else 0)


@hot
def _qlen_class12(q):
    """Queue length (>= 2): 2..8 exactly, then 9-16, 17-32, 33-64, 65-128, more."""
    if q <= 8:
        return q - 2
    return 7 + _cut(q, 17, 33, 65) + (1 if q > 128 else 0)


# ----------------------------------------------------------------------------- field coders

@hot
def _size_value(mode, st, buf, cells, limit, acc, v, rctx, tl, octx):
    """A share count: is it a round lot, then the lots (or the shares) minus one."""
    rnd = code_bit(mode, st, buf, cells, B_ROUND + rctx, 1 if v % 100 == 0 else 0, limit, acc, G_SIZE)
    if rnd:
        return 100 * (1 + code_small(mode, st, buf, cells, B_LOTS + SMALL * rctx,
                                     B_LOTS_T + UINT_CELLS * tl, v // 100 - 1, limit, acc, G_SIZE))
    return 1 + code_small(mode, st, buf, cells, B_ODD + SMALL * octx, B_ODD_T + UINT_CELLS * tl,
                          v - 1, limit, acc, G_SIZE)


@hot
def _price(mode, st, buf, cells, limit, acc, b, s, pt4, pctx, ptail, off_same, off_opp, price):
    """A price as ticks from the same-side best; from the opposite best if the same side is
    empty; as an absolute tick if the book is empty. Then the sub-cent part. Returns the price."""
    sgn = 1 - 2 * s
    same = best_price(b, s)
    opp = best_price(b, 1 - s)
    if same > 0:
        z = code_small(mode, st, buf, cells, B_PRICE + SMALL * pctx, B_PRICE_T + UINT_CELLS * ptail,
                       ac.zigzag(np.int64(off_same)), limit, acc, G_PRICE)
        tick = same // TICK - sgn * ac.unzigzag(z)
    elif opp > 0:
        z = code_small(mode, st, buf, cells, B_POPP + SMALL * pt4, B_POPP_T,
                       ac.zigzag(np.int64(off_opp)), limit, acc, G_PRICE)
        tick = opp // TICK - sgn * ac.unzigzag(z)
    else:
        tick = code_uint(mode, st, buf, cells, B_PABS, price // TICK, limit, acc, G_PRICE)
    sub = price % TICK
    if code_bit(mode, st, buf, cells, B_SUBF + pt4, 1 if sub != 0 else 0, limit, acc, G_PRICE):
        sub = code_tree(mode, st, buf, cells, B_SUBV, 7, sub, limit, acc, G_PRICE)
    else:
        sub = 0
    return tick * TICK + sub


@hot
def _gap(mode, st, buf, cells, limit, acc, dt, octx, mctx):
    """The time gap: octave symbol (0 = zero gap), then the mantissa. The top MANT_TREE
    mantissa bits use a tree per (octave, mctx), the next ones a cell per (octave, position),
    and everything below MANT_CELLS bits is sent raw at one bit per bit."""
    o = 0
    if dt > 0:
        o = _floor_log2(dt) + 1
    o = code_tree(mode, st, buf, cells, B_OCT + 64 * octx, 6, o, limit, acc, T_OCT)
    if o == 0:
        return 0
    k = o - 1
    mant = dt - (1 << k)
    top = min(k, MANT_TREE)
    out = code_tree(mode, st, buf, cells, B_MTOP + 8 * (o * 7 + mctx), top, mant >> (k - top),
                    limit, acc, T_MANT)
    for j in range(top, min(k, MANT_CELLS)):
        bit = code_bit(mode, st, buf, cells, B_MMID + o * 5 + (j - MANT_TREE),
                       (mant >> (k - 1 - j)) & 1, limit, acc, T_MANT)
        out = (out << 1) | bit
    if k > MANT_CELLS:
        low = k - MANT_CELLS
        out = (out << low) | code_raw(mode, st, buf, low, mant & ((1 << low) - 1), acc, T_RAW)
    return (1 << k) + out


@hot
def _mpid(mode, st, buf, cells, limit, acc, v):
    """The four MPID letters, each with a 256-symbol tree chosen by position and previous letter."""
    out = 0
    prev = 0
    for pos in range(4):
        byte = (v >> (24 - 8 * pos)) & 255
        byte = code_tree(mode, st, buf, cells, B_MPID + (pos * 256 + prev) * 256, 8, byte,
                         limit, acc, G_MISC)
        out = (out << 8) | byte
        prev = byte
    return out


@hot
def _new_id(mode, st, buf, cells, limit, acc, new_id, runmax, kctx, gctx):
    """Track A: a new order id as a step from the largest id seen so far on this symbol.
    kind 0: a step up by a multiple of 4; kind 1: an OLD id, a multiple of 4 below the
    maximum (the post-open releases); kind 2: anything else, coded in full."""
    delta = new_id - runmax
    kind = 2
    if delta > 0 and delta % 4 == 0:
        kind = 0
    elif delta < 0 and (-delta) % 4 == 0:
        kind = 1
    kind = code_tree(mode, st, buf, cells, B_IDK + 4 * kctx, 2, kind, limit, acc, G_ID)
    if kind == 0:
        return runmax + 4 * (1 + code_small(mode, st, buf, cells, B_IDG + SMALL * gctx, B_IDG_T,
                                            delta // 4 - 1, limit, acc, G_ID))
    if kind == 1:
        return runmax - 4 * (1 + code_uint(mode, st, buf, cells, B_IDL, (-delta) // 4 - 1,
                                           limit, acc, G_ID))
    return runmax + ac.unzigzag(code_uint(mode, st, buf, cells, B_IDO, ac.zigzag(np.int64(delta)),
                                          limit, acc, G_ID))


# ----------------------------------------------------------------------------- the model

@alloc
def _run(mode, rung, track_a, limit, limit_t, unit, c_type, c_side, c_dt, c_off_same, c_off_opp, c_price,
         c_sub, c_size, c_mpid, c_printable, c_ref_level, c_ref_rank, c_new_id, st, buf, cells, out, chg, tparts):
    """Code (or decode) every message. Returns -1, or the index of the first message that
    cannot be coded (only corrupt input in DECODE mode does that).

    out[i, g] receives the bits spent on field group g of message i; chg[i] is 1 when message
    i changed the best bid or best ask price. In DECODE mode the c_* arrays are filled in.
    `cells` must be fresh (kt.new_cells(N_CELLS)); afterwards it holds the final counts.
    tparts[0:3] receives the total time bits spent on the octave symbol, on the adaptively
    coded mantissa bits and on the raw mantissa bits. `unit` is the number of ns in one unit
    of c_dt (1 normally; 1000 when the timestamps were truncated to microseconds)."""
    n = len(c_type)
    acc = np.zeros(11)
    b = new_book(4096)
    t1 = 7                    # previous type (7 = none yet)
    t2 = 7
    s1 = 0                    # side of the previous message (new order or referenced order)
    dc1 = 0                   # class of the previous gap
    lv1 = 0                   # level index of the previous message's order, capped at 7
    sz1 = 0                   # share count of the previous message
    now = 0
    next_id = 0
    runmax = 0
    last_new_ts = 0
    for i in range(n):
        acc[:] = 0.0
        slot = -1
        # ---- the book before the message: legal context for every field
        bb = best_price(b, 0)
        ba = best_price(b, 1)
        sp7 = _spread7(bb, ba)
        sp3 = 0 if sp7 == 1 else (1 if sp7 == 2 else 2)
        imb5 = _imbalance5(_touch_shares(b, 0), _touch_shares(b, 1))

        # ---- type
        x = 0
        if rung >= 2:
            x = 1 + t1 + 8 * t2 + 64 * dc1
        if rung >= 3:
            x = 513 + (x - 1) * 15 + sp3 * 5 + imb5
        t = code_tree(mode, st, buf, cells, B_TYPE + 8 * x, 3, np.int64(c_type[i]), limit_t, acc, G_TYPE)
        if t > T_U:
            return i
        age9 = 0
        if t <= T_F:
            # ---- a new order: side, price, size, mpid
            x = 0
            if rung >= 1:
                x = 1 + t
            if rung >= 2:
                x = 3 + (t * 8 + t1) * 2 + s1
            if rung >= 3:
                x = 35 + (x - 3) * 15 + sp3 * 5 + imb5
            s = code_bit(mode, st, buf, cells, B_SIDE + x, np.int64(c_side[i]), limit, acc, G_SIDE)
            same = 1 if s == s1 else 0
            x = 0
            tail = 0
            if rung >= 1:
                x = 1 + t * 2 + s
                tail = 1 + t
            if rung >= 2:
                x = 9 + ((t * 2 + s) * 8 + t1) * 5 + (min(lv1, 3) if same else 4)
            if rung >= 3:
                x = 329 + (x - 9) * 84 + (sp7 * 4 + _next_level4(b, s)) * 3 + _cut(_touch_shares(b, s), 200, 1000, 1 << 62)
            p = _price(mode, st, buf, cells, limit, acc, b, s, t, x, tail,
                       c_off_same[i], c_off_opp[i], c_price[i])
            if p <= 0:
                return i
            off_same, off_opp = price_offsets(b, s, p)
            place = 0 if off_same == NO_REF else _place4(off_same)
            lvl = 0
            rank = 0
            q = _add_size(mode, st, buf, cells, limit, acc, rung, t, s, t1, same, place, sz1, sp3,
                          np.int64(c_size[i]))
            mp = 0
            if t == T_F:
                mp = _mpid(mode, st, buf, cells, limit, acc, np.int64(c_mpid[i]))
            printable = 1
        else:
            # ---- an existing order: which one (side, level, rank), then what happens to it
            r = t - 2
            x = 0
            if rung >= 1:
                x = 1 + r
            if rung >= 2:
                x = 6 + (r * 8 + t1) * 2 + s1
            if rung >= 3:
                x = 86 + (x - 6) * 15 + sp3 * 5 + imb5
            s = code_bit(mode, st, buf, cells, B_RSIDE + x, np.int64(c_side[i]), limit, acc, G_REF)
            same = 1 if s == s1 else 0
            x = 0
            tail = 0
            if rung >= 1:
                x = 1 + r * 2 + s
                tail = 1 + r
            if rung >= 2:
                x = 11 + (((r * 2 + s) * 8 + t1) * 2 + same) * 8 + lv1
            if rung >= 3:
                x = 1291 + (x - 11) * 12 + sp3 * 4 + _touch_count4(b, s)
            lvl = code_small(mode, st, buf, cells, B_LEVEL + SMALL * x, B_LEVEL_T + UINT_CELLS * tail,
                             np.int64(c_ref_level[i]), limit, acc, G_REF)
            if lvl >= n_levels(b, s):
                return i
            qlen = level_count(b, s, lvl)                 # known once the level is known
            lvb = _place4(lvl)
            samelv = 1 if (same == 1 and min(lvl, 7) == lv1) else 0
            rank = np.int64(c_ref_rank[i])
            if rung <= 3:                                 # rank from the front, queue length unused
                x = 0
                if rung >= 1:
                    x = 1 + r * 4 + lvb
                if rung >= 2:
                    x = 21 + ((r * 4 + lvb) * 8 + t1) * 2 + samelv
                if rung >= 3:
                    x = 341 + (x - 21) * 3 + sp3
                rank = code_small(mode, st, buf, cells, B_RANK + SMALL * x, B_RANK_T + UINT_CELLS * tail,
                                  rank, limit, acc, G_REF)
            elif qlen == 1:
                rank = 0                                  # the only order there: nothing to say
            else:
                x = (((r * 12 + _qlen_class12(qlen)) * 4 + lvb) * 8 + t1) * 2 + samelv
                if code_bit(mode, st, buf, cells, B_RKB + x, 1 if rank == qlen - 1 else 0, limit, acc, G_REF):
                    rank = qlen - 1
                elif qlen == 2:
                    rank = 0
                elif code_bit(mode, st, buf, cells, B_RKF + x, 1 if rank == 0 else 0, limit, acc, G_REF):
                    rank = 0
                elif qlen == 3:
                    rank = 1
                else:                                     # orders behind it, minus one
                    behind = code_small(mode, st, buf, cells, B_RKM + SMALL * (r * 12 + _qlen_class12(qlen)),
                                        B_RKM_T + UINT_CELLS * r, qlen - 2 - rank, limit, acc, G_REF)
                    rank = qlen - 2 - behind
            slot = order_at_level(b, s, lvl, rank)
            if slot < 0:
                return i
            # ---- order-level state: legal only from here on
            rem = order_rem(b, slot)
            ref_off = abs(best_price(b, s) // TICK - order_price(b, slot) // TICK)
            age9 = 1 + _age_class((now - order_add_ts(b, slot)) * unit)   # `now` is still the previous time
            place = lvb
            q = rem
            if t != T_D:
                q = _ref_size(mode, st, buf, cells, limit, acc, rung, t, s, t1, same, place, sz1, sp3,
                              rem, rank, np.int64(c_size[i]))
                if q > rem and t != T_U:           # a replace may raise the size, nothing else can
                    return i
            p = 0
            off_same = NO_REF
            off_opp = NO_REF
            if t == T_U or t == T_C:
                pt = 2 if t == T_U else 3
                x = 0
                ptail = 0
                if rung >= 1:
                    x = 1 + pt * 2 + s
                    ptail = 1 + pt
                if rung >= 2:
                    x = 9 + ((pt * 2 + s) * 8 + t1) * 5 + (min(lv1, 3) if same else 4)
                if rung >= 3:
                    x = 329 + (x - 9) * 84 + (sp7 * 4 + _next_level4(b, s)) * 3 + _cut(_touch_shares(b, s), 200, 1000, 1 << 62)
                if rung >= 4 and t == T_U:
                    x = 27209 + ((s * 8 + (ref_off if ref_off <= 5 else (6 if ref_off <= 10 else 7))) * 7 + sp7) * 4 + _next_level4(b, s)
                p = _price(mode, st, buf, cells, limit, acc, b, s, pt, x, ptail,
                           c_off_same[i], c_off_opp[i], c_price[i])
                if p <= 0:
                    return i
                off_same, off_opp = price_offsets(b, s, p)
            printable = 1
            if t == T_C:
                printable = code_bit(mode, st, buf, cells, B_PRINT, np.int64(c_printable[i]), limit, acc, G_MISC)
            mp = 0

        # ---- the gap, given the rest of the message
        x = 0
        if rung >= 1:
            x = 1 + t * 4 + place
        if rung >= 2:
            x = 29 + (((t * 4 + place) * 8 + t1) * 8 + dc1) * 2 + same
        if rung >= 3:
            x = 3613 + (x - 29) * 3 + sp3
        if rung >= 4:
            x = 14365 + (x - 3613) * 9 + (age9 - 1 if age9 > 0 else 0)
        dt = _gap(mode, st, buf, cells, limit_t, acc, c_dt[i], x, t if rung >= 1 else 0)
        now += dt

        # ---- Track A: the new order's id
        new = 1 if (t <= T_F or t == T_U) else 0
        nid = 0
        if new:
            next_id += 1
            if track_a:
                gap = (now - last_new_ts) * unit
                el = 0 if gap <= 0 else min(1 + _floor_log2(gap) // 2, 15)
                nt = t if t <= T_F else 2
                win = 1 if POST_OPEN[0] <= now * unit < POST_OPEN[1] else 0
                nid = _new_id(mode, st, buf, cells, limit, acc, c_new_id[i], runmax, win * 3 + nt, nt * 16 + el)
                if nid > runmax:
                    runmax = nid
            last_new_ts = now

        if mode == DECODE:
            c_type[i] = t
            c_side[i] = s
            c_dt[i] = dt
            c_off_same[i] = off_same
            c_off_opp[i] = off_opp
            c_price[i] = p
            c_sub[i] = p % TICK
            c_size[i] = q if t != T_D else 0
            c_mpid[i] = mp
            c_printable[i] = printable
            c_ref_level[i] = lvl
            c_ref_rank[i] = rank
            c_new_id[i] = nid

        # ---- apply the message to the book (ids are 1, 2, 3, ...: the book does not need the real ones)
        if t <= T_F:
            status = book_add(b, next_id, s, p, q, i, now)
            if status == ERR_FULL:
                b = grow_book(b)
                status = book_add(b, next_id, s, p, q, i, now)
            lvl = level_index(b, s, p)
        elif t == T_D:
            status = book_remove(b, slot)
        elif t == T_U:
            status = book_replace(b, slot, next_id, p, q, i, now)
            if status == ERR_FULL:
                b = grow_book(b)
                status = book_replace(b, slot, next_id, p, q, i, now)
            lvl = level_index(b, s, p)
        else:
            status = book_reduce(b, slot, q)
        if status < 0:
            return i
        chg[i] = 1 if (best_price(b, 0) != bb or best_price(b, 1) != ba) else 0
        for g in range(3):
            tparts[g] += acc[T_OCT + g]
        acc[G_TIME] = acc[T_OCT] + acc[T_MANT] + acc[T_RAW]
        for g in range(8):
            out[i, g] = acc[g]
        t2 = t1
        t1 = t
        s1 = s
        dc1 = _dt_class(dt * unit)
        lv1 = min(lvl, 7)
        sz1 = q
    return -1


@hot
def _add_size(mode, st, buf, cells, limit, acc, rung, t, s, t1, same, place, sz1, sp3, v):
    """Size of a new order (and, up to rung 3, of an X, E, C or U). From rung 2 on the
    context includes a class of the previous message's share count. (An explicit "same size
    as the previous message" flag was tried instead and cost more than it saved.)"""
    x = 0
    tl = 0
    if rung >= 1:
        x = 1 + (t * 2 + s) * 4 + place
        tl = 1 + t
    if rung >= 2:
        x = 57 + (x - 1) * 8 + _size_class8(sz1)
    if rung >= 3:
        x = 505 + (x - 57) * 3 + sp3
    return _size_value(mode, st, buf, cells, limit, acc, v, x, tl, tl)


@hot
def _ref_size(mode, st, buf, cells, limit, acc, rung, t, s, t1, same, place, sz1, sp3, rem, rank, v):
    """Share count of an X, E, C or U. Up to rung 3 exactly like a new order's size. At rung 4
    the order's remaining shares are used: first "all of them", then the size given a class
    of the remaining shares."""
    if rung <= 3:
        return _add_size(mode, st, buf, cells, limit, acc, rung, t, s, t1, same, place, sz1, sp3, v)
    x = (t - 2) * 7 + _rem_class7(rem)
    if code_bit(mode, st, buf, cells, B_FULL + x * 2 + (1 if rank == 0 else 0), 1 if v == rem else 0,
                limit, acc, G_SIZE):
        return rem
    return _size_value(mode, st, buf, cells, limit, acc, v, 1849 + x, 1 + t, 1 + t)


# ----------------------------------------------------------------------------- Python API

_FIELDS = ("type", "side", "dt", "off_same", "off_opp", "price", "sub", "size", "mpid", "printable",
           "ref_level", "ref_rank", "new_id")


def _call(mode, rung, track, limit, limit_t, c, st, buf, n, unit=1, details=None):
    if rung not in RUNGS:
        raise ValueError("rung must be 0, 1, 2, 3 or 4")
    if track not in ("A", "B"):
        raise ValueError("track must be 'A' or 'B'")
    out = np.zeros((n, 8), np.float32)
    chg = np.zeros(n, np.uint8)
    cells = kt.new_cells(N_CELLS)
    tparts = np.zeros(3)
    bad = _run(mode, rung, track == "A", limit, limit if limit_t is None else limit_t, unit,
               *[c[k] for k in _FIELDS], st, buf, cells, out, chg, tparts)
    if bad >= 0:
        raise ValueError(f"message {bad} cannot be coded (corrupt data?)")
    if details is not None:
        details["time_parts_bits"] = dict(zip(("octave", "mantissa_adaptive", "mantissa_raw"), tparts.tolist()))
        details["plugin_bits"] = plugin_bits(cells, tparts[2])
    return out, chg


def plugin_bits(cells, raw_bits=0.0):
    """In-sample entropy of the coded decisions, per field group, in bits (total, not per message).

    For every cell with final counts (n0, n1) this adds n0 log2(n/n0) + n1 log2(n/n1): what
    the same decisions in the same contexts would cost if the final frequencies had been
    known from the start. It is NOT a codelength (a decoder does not have those frequencies)
    and it only means anything for a run with limit = 0, where the counts are never halved.
    The raw mantissa bits are added to the time group as they are."""
    n0 = cells[0::2].astype(np.float64)
    n1 = cells[1::2].astype(np.float64)
    n = n0 + n1
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.where(n0 > 0, n0 * np.log2(n / n0), 0.0) + np.where(n1 > 0, n1 * np.log2(n / n1), 0.0)
    out = np.zeros(8)
    for lo, hi, g in BLOCKS:
        out[g] += h[lo:hi].sum()
    out[G_TIME] += raw_bits
    return out.tolist()


def cost(stream, rung=4, track="B", limit=0, limit_t=None, canon=None, unit=1, details=None):
    """Ideal codelength of one symbol-day without running the coder.

    Returns (bits, changed): bits is float32 (n, 8), the bits spent on each field group
    (lobzip.budget.GROUPS) of each message; changed is uint8 (n,), 1 where the message moved
    the best bid or ask. bits.sum() / 8 is within about a byte of len(compress(...)) - 9.

    unit: ns per unit of the canonical dt (pass 1000 with a stream whose ts was divided by
    1000, to cost timestamps truncated to microseconds). details: a dict that receives the
    split of the time bits and the plug-in entropies (see plugin_bits)."""
    c = book.encode_canonical(stream) if canon is None else canon
    st, buf = np.zeros(8, np.int64), np.zeros(1, np.uint8)
    return _call(COST, rung, track, limit, limit_t, c, st, buf, len(c["type"]), unit, details)


def compress(stream, rung=4, track="B", limit=0, limit_t=None, canon=None, return_bits=False):
    """One symbol-day as bytes: message count (8), rung (1), then the arithmetic code.
    `track`, `limit` and `limit_t` are not stored; pass the same values to decompress.

    limit is the forgetting limit of the count cells (kt.py; 0 = never forget); limit_t is
    the one used for the type and the time gap (default: the same as limit)."""
    c = book.encode_canonical(stream) if canon is None else canon
    n = len(c["type"])
    st, buf = ac.new_encoder(16 * n + 64)
    bits, chg = _call(ENCODE, rung, track, limit, limit_t, c, st, buf, n)
    size = ac.finish_encoder(st, buf)
    while size < 0:                                   # buffer too small: retry with what it asked for
        st, buf = ac.new_encoder(-size + 64)
        bits, chg = _call(ENCODE, rung, track, limit, limit_t, c, st, buf, n)
        size = ac.finish_encoder(st, buf)
    blob = n.to_bytes(8, "little") + bytes([rung]) + buf[:size].tobytes()
    return (blob, bits, chg) if return_bits else blob


def decompress(blob, track="B", limit=0, limit_t=None):
    """Inverse of compress, from the bytes alone. Track B: equals book.relabel_ids(stream).
    Track A: equals the stream itself."""
    n = int.from_bytes(blob[:8], "little")
    rung = blob[8]
    code = np.frombuffer(blob, dtype=np.uint8, offset=9).copy()   # writable: same array type as the encoder's
    c = {k: np.zeros(n, book.CANON_DTYPES[k]) for k in _FIELDS}
    _call(DECODE, rung, track, limit, limit_t, c, ac.new_decoder(code), code, n)
    return book.decode_canonical(c, c["new_id"] if track == "A" else None, mode="relative")
