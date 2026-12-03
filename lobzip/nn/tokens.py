"""A lossless tokenization of the canonical relative events (Track B), and the state features.

One message becomes N_SLOTS = 19 categorical symbols ("slots"). A slot that carries nothing for
this message is -1 (inactive) and costs nothing: whether a slot is active follows from the slots
before it and from the decoder's own book. Bits that are not turned into a categorical symbol
(low mantissa bits of a time gap, the remainder of an escaped value) are kept as integers in
`rawv`; a model is charged their uniform cost, which is in `rawbits`.

Slots, in decoding order (group = the reporting group of the shared contract):

    slot      group  classes  meaning
    type      type     7      A F D X E C U
    dt_oct    time    48      0 if dt = 0, else the bit length of dt (1..47)
    dt_m1     time    16      the (up to) 4 bits below the leading one of dt
    dt_m2     time    16      the (up to) 4 bits below those; the rest of dt is raw
    side      side     2      A F only: side of the new order
    ptr       ref     17      D X E C U: k < 16 = "the k-th most recently added order that is
                              still live" (both sides, a replace counts as an add); 16 = POS,
                              the order is named by position (the next four slots)
    rside     ref      2      POS only: side of the order
    level     ref     64      POS only: level index 0..62, 63 = escape
    lesc      ref     16      escape: bit length of (level - 63) + 1, minus 1; rest raw
    rank      ref     66      POS only, and only if the queue has more than one order:
                              0..31 = that many places from the FRONT, 32..63 = that many from
                              the BACK (whichever is nearer, front on a tie), 64 / 65 = escape
    resc      ref     16      escape: bit length class of (distance - 32); rest raw
    szeq      size     2      E C U: 1 if the size equals the shares the order had left
    size      size   322      A F X, and E C U with szeq = 0: 0..199 = 1..200 shares,
                              200..297 = 300, 400, ..., 10000 shares, 298.. = escape by bit length
    size_m    size    16      escape: 4 bits below the leading one; the rest raw
    poff      price  255      A F U C when the same side is not empty: off_same + 32 for
                              -32..220, 253 = below -32, 254 = above 220
    pesc      price   40      bit length class of the escaped distance; or, when the same side is
                              empty, of zigzag(off_opp); or, when both are empty, of price // 100
    sub       price    2      A F U C: 1 if the price has a sub-cent part (then 7 raw bits)
    mpid      misc    96      F: index into the MPID vocabulary, 95 = escape (32 raw bits)
    print     misc     2      C: the printable flag

The tokenizer also writes, for every message i, numbers a decoder can recompute:

    feat[i]   the book and the order-level state BEFORE message i (legal for all of message i)
    ctx[i]    facts about the referenced order: columns 0..2 (queue length, ticks from the touch,
              shares at the level) are legal once the level is known, columns 3..5 (shares left,
              age in messages, age in ns) once the order is known. See BENCHMARK.md section 4.

All numeric features are stored as small integers through `lc1`, a quasi-logarithmic code that
is exact below 16 and has 8 steps per octave above; 0 always means "missing".

Everything compiled lives in this one file on purpose: numba's cache does not notice a change
in another file of this subpackage.
"""
from __future__ import annotations

import numpy as np

from lobzip._jit import alloc, hot
from lobzip.book import (ERR_BAD, ERR_FULL, ERR_OVER, ERR_UNKNOWN, HDR, L_COUNT, L_HEAD, L_PRICE,
                         L_TOTAL, LW, M_LEV, M_MAX_LEVELS, M_MAX_ORDERS, NO_REF, O_ADD_I, O_ADD_TS,
                         OW, best_price, book_add, book_find, book_reduce, book_remove,
                         book_replace, grow_book, level_pos, new_book, order_at_level, order_id,
                         order_level, order_price, order_rank, order_rem, order_side,
                         price_offsets)
from lobzip.data import T_C, T_D, T_F, T_U, T_X, TICK

# ----------------------------------------------------------------------------- the slots

(S_TYPE, S_DT_OCT, S_DT_M1, S_DT_M2, S_SIDE, S_PTR, S_RSIDE, S_LEVEL, S_LESC, S_RANK, S_RESC,
 S_SZEQ, S_SIZE, S_SIZE_M, S_POFF, S_PESC, S_SUB, S_MPID, S_PRINT) = range(19)
N_SLOTS = 19
SLOT_NAMES = ("type", "dt_oct", "dt_m1", "dt_m2", "side", "ptr", "rside", "level", "lesc", "rank",
              "resc", "szeq", "size", "size_m", "poff", "pesc", "sub", "mpid", "print")
N_MPID = 96                      # classes of the mpid slot; the last one is the escape
VOCAB = (7, 48, 16, 16, 2, 17, 2, 64, 16, 66, 16, 2, 322, 16, 255, 40, 2, N_MPID, 2)

# reporting groups, in the order fixed by the shared contract
GROUPS = ("time", "type", "side", "price", "size", "ref", "misc", "id")
G_TIME, G_TYPE, G_SIDE, G_PRICE, G_SIZE, G_REF, G_MISC, G_ID = range(8)
SLOT_GROUP = (G_TYPE, G_TIME, G_TIME, G_TIME, G_SIDE, G_REF, G_REF, G_REF, G_REF, G_REF, G_REF,
              G_SIZE, G_SIZE, G_SIZE, G_PRICE, G_PRICE, G_PRICE, G_MISC, G_MISC)

N_PTR = 16                       # how far back the pointer slot can reach
LEVEL_ESC = 63
RANK_HALF = 32                   # exact distances from either end of a queue
SIZE_EXACT = 200                 # sizes 1..200 have their own class
SIZE_ESC0 = 298                  # first escape class (bit length 8)
POFF_LO, POFF_HI = -32, 220      # exact range of off_same
POFF_NEG, POFF_POS = 253, 254
MPID_ESC = N_MPID - 1

# raw (unmodelled) integers, one column each
R_DT, R_LESC, R_RESC, R_SIZE, R_PESC, R_SUB, R_MPID = range(7)
N_RAW = 7
SUB_BITS = 7                     # a sub-cent remainder 1..99 is sent as 7 plain bits
MPID_BITS = 32

# feature row (uint8). 0 = missing everywhere.
K_L2 = 10
F_TOD = 0                        # 5-minute bin of the previous message's time, 04:00 = 0
F_SPREAD = 1
F_NLEV = 2                       # 2 values: number of levels per side
F_L2 = 4                         # 2 sides x 10 levels x (ticks from touch, shares, orders)
F_FRONT = F_L2 + 2 * K_L2 * 3    # 2 sides x (shares, age in messages) of the front order at the touch
F_REC = F_FRONT + 4              # 16 recent live orders x 6
REC_W = 6                        # side+1, ticks behind own best, shares, age msgs, age ns, places from back
N_FEAT = F_REC + N_PTR * REC_W   # 164
L2_COLS = (F_SPREAD, F_FRONT)    # columns [1, 64): the L2 state
L3_COLS = (F_FRONT, N_FEAT)      # columns [64, 164): the order-level state
N_TOD = 192
N_CTX = 6
CTX_LEVEL = 3                    # ctx columns [0, 3) need the level, [3, 6) need the order


# ----------------------------------------------------------------------------- small helpers

@hot
def bitlen(v):
    """Number of bits of a non-negative integer (0 for 0)."""
    n = 0
    while v > 0:
        v >>= 1
        n += 1
    return n


@hot
def lc1(v):
    """Quasi-logarithmic code of a non-negative integer, plus one (so that 0 can mean missing).

    Exact for v < 16; above that 8 steps per octave. An int32 maps to at most 232."""
    if v < 0:
        v = 0
    if v < 16:
        return v + 1
    n = bitlen(v)
    return 17 + (n - 5) * 8 + ((v >> (n - 4)) & 7)


@hot
def _zig(v):
    return 2 * v if v >= 0 else -2 * v - 1


@hot
def _unzig(u):
    return u >> 1 if (u & 1) == 0 else -((u + 1) >> 1)


# The live orders in the order they were added ("recency list"): rl[2*slot] is the slot of the
# next OLDER live order, rl[2*slot+1] the next NEWER one, -1 at either end. sc[0] is the newest.
# sc = [newest slot, time of the previous message, index of the next message, last id handed out]

@hot
def _rec_push(rl, sc, slot):
    t = sc[0]
    rl[2 * slot] = t
    rl[2 * slot + 1] = -1
    if t >= 0:
        rl[2 * t + 1] = slot
    sc[0] = slot


@hot
def _rec_unlink(rl, sc, slot):
    older = rl[2 * slot]
    newer = rl[2 * slot + 1]
    if older >= 0:
        rl[2 * older + 1] = newer
    if newer >= 0:
        rl[2 * newer] = older
    else:
        sc[0] = older


@hot
def rec_index(rl, sc, slot):
    """k if `slot` is the k-th most recently added live order and k < N_PTR, else -1."""
    cur = sc[0]
    for k in range(N_PTR):
        if cur < 0:
            return -1
        if cur == slot:
            return k
        cur = rl[2 * cur]
    return -1


@hot
def rec_at(rl, sc, k):
    """Slot of the k-th most recently added live order, or -1."""
    cur = sc[0]
    for _ in range(k):
        if cur < 0:
            return -1
        cur = rl[2 * cur]
    return cur


@alloc
def _grow_rl(rl, max_orders):
    g = np.full(2 * max_orders, -1, np.int64)
    g[:len(rl)] = rl
    return g


# ----------------------------------------------------------------------------- features

@hot
def fill_feat(b, rl, sc, feat, r):
    """Write feat[r]: the state before the next message. Reads only the book and sc."""
    prev_ts = sc[1]
    i = sc[2]
    tod = (prev_ts - 14_400_000_000_000) // 300_000_000_000
    if tod < 0:
        tod = 0
    if tod >= N_TOD:
        tod = N_TOD - 1
    feat[r, F_TOD] = tod
    bb = best_price(b, 0)
    ba = best_price(b, 1)
    if bb > 0 and ba > 0:
        feat[r, F_SPREAD] = lc1(ba // TICK - bb // TICK)
    else:
        feat[r, F_SPREAD] = 0
    for s in range(2):
        n = b[s]
        feat[r, F_NLEV + s] = lc1(n)
        base = F_L2 + 3 * K_L2 * s
        rec = b[M_LEV + s] + LW * (n - 1)
        top = 0
        if n > 0:
            top = b[rec + L_PRICE] // TICK
        for k in range(K_L2):
            if k < n:
                feat[r, base + 3 * k] = lc1(abs(b[rec + L_PRICE] // TICK - top))
                feat[r, base + 3 * k + 1] = lc1(b[rec + L_TOTAL])
                feat[r, base + 3 * k + 2] = lc1(b[rec + L_COUNT])
                rec -= LW
            else:
                feat[r, base + 3 * k] = 0
                feat[r, base + 3 * k + 1] = 0
                feat[r, base + 3 * k + 2] = 0
        if n > 0:
            front = b[b[M_LEV + s] + LW * (n - 1) + L_HEAD]
            feat[r, F_FRONT + 2 * s] = lc1(order_rem(b, front))
            feat[r, F_FRONT + 2 * s + 1] = lc1(i - b[HDR + OW * front + O_ADD_I])
        else:
            feat[r, F_FRONT + 2 * s] = 0
            feat[r, F_FRONT + 2 * s + 1] = 0
    cur = sc[0]
    for k in range(N_PTR):
        base = F_REC + REC_W * k
        if cur < 0:
            for j in range(REC_W):
                feat[r, base + j] = 0
            continue
        s = order_side(b, cur)
        feat[r, base] = s + 1
        feat[r, base + 1] = lc1(abs(best_price(b, s) // TICK - order_price(b, cur) // TICK))
        feat[r, base + 2] = lc1(order_rem(b, cur))
        feat[r, base + 3] = lc1(i - b[HDR + OW * cur + O_ADD_I])
        feat[r, base + 4] = bitlen(prev_ts - b[HDR + OW * cur + O_ADD_TS]) + 1
        rank, qlen = order_rank(b, cur)
        feat[r, base + 5] = lc1(qlen - 1 - rank)
        cur = rl[2 * cur]


@hot
def fill_ctx_level(b, side, level, ctx, r):
    """ctx[r, 0:3] for the level `level` of `side`. Returns its queue length (0 = no such level)."""
    n = b[side]
    if level < 0 or level >= n:
        return 0
    rec = b[M_LEV + side] + LW * (n - 1 - level)
    top = b[b[M_LEV + side] + LW * (n - 1) + L_PRICE] // TICK
    ctx[r, 0] = lc1(b[rec + L_COUNT])
    ctx[r, 1] = lc1(abs(b[rec + L_PRICE] // TICK - top))
    ctx[r, 2] = lc1(b[rec + L_TOTAL])
    return b[rec + L_COUNT]


@hot
def fill_ctx_order(b, slot, i, ts, ctx, r):
    """ctx[r, 3:6] for a live order: shares left, age in messages, age in ns (bit length)."""
    ctx[r, 3] = lc1(order_rem(b, slot))
    ctx[r, 4] = lc1(i - b[HDR + OW * slot + O_ADD_I])
    ctx[r, 5] = bitlen(ts - b[HDR + OW * slot + O_ADD_TS]) + 1


# ----------------------------------------------------------------------------- field coders

@hot
def _put_oct(tok, rawv, i, slot, rcol, v):
    """Octave class + raw remainder of v >= 0. Returns the number of raw bits, or -1 if the
    class does not exist."""
    n = bitlen(v + 1)
    tok[i, slot] = n - 1
    rawv[i, rcol] = v + 1 - (1 << (n - 1))
    return n - 1


@hot
def _get_oct(tok, rawv, i, slot, rcol):
    c = tok[i, slot]
    if c < 0:
        return -1
    return (1 << c) + rawv[i, rcol] - 1


@hot
def _put_dt(tok, rawv, i, dt):
    """Returns the number of raw bits."""
    if dt == 0:
        tok[i, S_DT_OCT] = 0
        return 0
    n = bitlen(dt)
    tok[i, S_DT_OCT] = n
    nb = n - 1
    b1 = min(4, nb)
    b2 = min(4, nb - b1)
    low = nb - b1 - b2
    rest = dt - (1 << nb)
    if b1 > 0:
        tok[i, S_DT_M1] = rest >> (nb - b1)
    if b2 > 0:
        tok[i, S_DT_M2] = (rest >> low) & ((1 << b2) - 1)
    rawv[i, R_DT] = rest & ((1 << low) - 1)
    return low


@hot
def dt_raw_bits(octave):
    """Raw bits of a time gap whose dt_oct class is `octave`."""
    return max(octave - 9, 0)


@hot
def _get_dt(tok, rawv, i):
    n = tok[i, S_DT_OCT]
    if n < 0:
        return -1
    if n == 0:
        return 0
    nb = n - 1
    b1 = min(4, nb)
    b2 = min(4, nb - b1)
    low = nb - b1 - b2
    dt = 1 << nb
    if b1 > 0:
        if tok[i, S_DT_M1] < 0 or tok[i, S_DT_M1] >= (1 << b1):
            return -1
        dt += tok[i, S_DT_M1] << (nb - b1)
    if b2 > 0:
        if tok[i, S_DT_M2] < 0 or tok[i, S_DT_M2] >= (1 << b2):
            return -1
        dt += tok[i, S_DT_M2] << low
    return dt + rawv[i, R_DT]


@hot
def _put_size(tok, rawv, i, q):
    """Returns the number of raw bits."""
    if q <= SIZE_EXACT:
        tok[i, S_SIZE] = q - 1
        return 0
    if q <= 10000 and q % 100 == 0:
        tok[i, S_SIZE] = SIZE_EXACT + q // 100 - 3
        return 0
    n = bitlen(q)
    nb = n - 1
    tok[i, S_SIZE] = SIZE_ESC0 + n - 8
    rest = q - (1 << nb)
    tok[i, S_SIZE_M] = rest >> (nb - 4)
    rawv[i, R_SIZE] = rest & ((1 << (nb - 4)) - 1)
    return nb - 4


@hot
def size_raw_bits(cls):
    """Raw bits that follow a size class."""
    if cls < SIZE_ESC0:
        return 0
    return cls - SIZE_ESC0 + 8 - 1 - 4


@hot
def _get_size(tok, rawv, i):
    c = tok[i, S_SIZE]
    if c < 0:
        return -1
    if c < SIZE_EXACT:
        return c + 1
    if c < SIZE_ESC0:
        return (c - SIZE_EXACT + 3) * 100
    nb = c - SIZE_ESC0 + 7
    if tok[i, S_SIZE_M] < 0:
        return -1
    return (1 << nb) + (tok[i, S_SIZE_M] << (nb - 4)) + rawv[i, R_SIZE]


@hot
def _put_price(tok, rawv, i, off_same, off_opp, price):
    """Returns the number of raw bits."""
    bits = 0
    if off_same != NO_REF:
        if off_same < POFF_LO:
            tok[i, S_POFF] = POFF_NEG
            bits = _put_oct(tok, rawv, i, S_PESC, R_PESC, POFF_LO - 1 - off_same)
        elif off_same > POFF_HI:
            tok[i, S_POFF] = POFF_POS
            bits = _put_oct(tok, rawv, i, S_PESC, R_PESC, off_same - POFF_HI - 1)
        else:
            tok[i, S_POFF] = off_same - POFF_LO
    elif off_opp != NO_REF:
        bits = _put_oct(tok, rawv, i, S_PESC, R_PESC, _zig(off_opp))
    else:
        bits = _put_oct(tok, rawv, i, S_PESC, R_PESC, price // TICK)
    sub = price % TICK
    if sub != 0:
        tok[i, S_SUB] = 1
        rawv[i, R_SUB] = sub
        bits += SUB_BITS
    else:
        tok[i, S_SUB] = 0
    return bits


@hot
def _get_price(tok, rawv, i, b, s):
    """The price named by the price slots of message i for side s, or -1."""
    same = best_price(b, s)
    opp = best_price(b, 1 - s)
    sgn = 1 - 2 * s
    sub = 0
    if tok[i, S_SUB] == 1:
        sub = rawv[i, R_SUB]
    elif tok[i, S_SUB] != 0:
        return -1
    if same > 0:
        c = tok[i, S_POFF]
        if c < 0:
            return -1
        if c == POFF_NEG or c == POFF_POS:
            v = _get_oct(tok, rawv, i, S_PESC, R_PESC)
            if v < 0:
                return -1
            off = POFF_LO - 1 - v if c == POFF_NEG else POFF_HI + 1 + v
        else:
            off = c + POFF_LO
        return (same // TICK - sgn * off) * TICK + sub
    v = _get_oct(tok, rawv, i, S_PESC, R_PESC)
    if v < 0:
        return -1
    if opp > 0:
        return (opp // TICK - sgn * _unzig(v)) * TICK + sub
    return v * TICK + sub


@hot
def _mpid_class(mvocab, m):
    lo = 0
    hi = len(mvocab)
    while lo < hi:
        mid = (lo + hi) >> 1
        if mvocab[mid] < m:
            lo = mid + 1
        else:
            hi = mid
    if lo < len(mvocab) and mvocab[lo] == m:
        return lo
    return MPID_ESC


# ----------------------------------------------------------------------------- tokenizer

@alloc
def _tokenize_kernel(ts, typ, side, price, size, oid, old_oid, mpid, printable, mvocab,
                     tok, rawv, rawbits, feat, ctx, chg):
    """One pass over a stream. Returns -1, or the index of the first message that does not fit."""
    b = new_book(4096)
    rl = np.full(2 * b[M_MAX_ORDERS], -1, np.int64)
    sc = np.zeros(4, np.int64)
    sc[0] = -1
    for i in range(len(ts)):
        sc[2] = i
        fill_feat(b, rl, sc, feat, i)
        bb0 = best_price(b, 0)
        ba0 = best_price(b, 1)
        t = typ[i]
        dt = ts[i] - sc[1]
        if dt < 0 or t > T_U:
            return i
        tok[i, S_TYPE] = t
        rawbits[i, G_TIME] = _put_dt(tok, rawv, i, dt)
        if t <= T_F:
            s = side[i]
            tok[i, S_SIDE] = s
            rawbits[i, G_SIZE] = _put_size(tok, rawv, i, size[i])
            off_same, off_opp = price_offsets(b, s, price[i])
            rawbits[i, G_PRICE] = _put_price(tok, rawv, i, off_same, off_opp, price[i])
            if t == T_F:
                c = _mpid_class(mvocab, mpid[i])
                tok[i, S_MPID] = c
                if c == MPID_ESC:
                    rawv[i, R_MPID] = mpid[i]
                    rawbits[i, G_MISC] = MPID_BITS
            slot = book_add(b, oid[i], s, price[i], size[i], i, ts[i])
            if slot == ERR_FULL:
                b = grow_book(b)
                rl = _grow_rl(rl, b[M_MAX_ORDERS])
                slot = book_add(b, oid[i], s, price[i], size[i], i, ts[i])
            if slot < 0:
                return i
            _rec_push(rl, sc, slot)
        else:
            slot = book_find(b, old_oid[i] if t == T_U else oid[i])
            if slot < 0:
                return i
            s = order_side(b, slot)
            rem = order_rem(b, slot)
            level = order_level(b, slot)
            rank, qlen = order_rank(b, slot)
            fill_ctx_level(b, s, level, ctx, i)
            fill_ctx_order(b, slot, i, ts[i], ctx, i)
            k = rec_index(rl, sc, slot)
            if k >= 0:
                tok[i, S_PTR] = k
            else:
                tok[i, S_PTR] = N_PTR
                tok[i, S_RSIDE] = s
                if level < LEVEL_ESC:
                    tok[i, S_LEVEL] = level
                else:
                    tok[i, S_LEVEL] = LEVEL_ESC
                    rawbits[i, G_REF] += _put_oct(tok, rawv, i, S_LESC, R_LESC, level - LEVEL_ESC)
                    if tok[i, S_LESC] >= 16:
                        return i
                if qlen > 1:
                    back = qlen - 1 - rank
                    d = rank
                    base = 0
                    if back < rank:
                        d = back
                        base = RANK_HALF
                    if d < RANK_HALF:
                        tok[i, S_RANK] = base + d
                    else:
                        tok[i, S_RANK] = 2 * RANK_HALF + (1 if base > 0 else 0)
                        rawbits[i, G_REF] += _put_oct(tok, rawv, i, S_RESC, R_RESC, d - RANK_HALF)
                        if tok[i, S_RESC] >= 16:
                            return i
            if t == T_D:
                _rec_unlink(rl, sc, slot)
                book_remove(b, slot)
            elif t == T_U:
                if size[i] == rem:
                    tok[i, S_SZEQ] = 1
                else:
                    tok[i, S_SZEQ] = 0
                    rawbits[i, G_SIZE] = _put_size(tok, rawv, i, size[i])
                off_same, off_opp = price_offsets(b, s, price[i])
                rawbits[i, G_PRICE] = _put_price(tok, rawv, i, off_same, off_opp, price[i])
                _rec_unlink(rl, sc, slot)            # touches only the list, not the book
                new_slot = book_replace(b, slot, oid[i], price[i], size[i], i, ts[i])
                if new_slot == ERR_FULL:
                    b = grow_book(b)
                    rl = _grow_rl(rl, b[M_MAX_ORDERS])
                    new_slot = book_replace(b, slot, oid[i], price[i], size[i], i, ts[i])
                if new_slot < 0:
                    return i
                _rec_push(rl, sc, new_slot)
            else:
                if t == T_X:
                    rawbits[i, G_SIZE] = _put_size(tok, rawv, i, size[i])
                elif size[i] == rem:
                    tok[i, S_SZEQ] = 1
                else:
                    tok[i, S_SZEQ] = 0
                    rawbits[i, G_SIZE] = _put_size(tok, rawv, i, size[i])
                if t == T_C:
                    off_same, off_opp = price_offsets(b, s, price[i])
                    rawbits[i, G_PRICE] = _put_price(tok, rawv, i, off_same, off_opp, price[i])
                    tok[i, S_PRINT] = printable[i]
                left = book_reduce(b, slot, size[i])
                if left < 0:
                    return i
                if left == 0:
                    _rec_unlink(rl, sc, slot)
        chg[i] = best_price(b, 0) != bb0 or best_price(b, 1) != ba0
        sc[1] = ts[i]
    return -1


# ----------------------------------------------------------------------------- detokenizer

@hot
def resolve_pos(b, s, level, rank_cls, rank_extra):
    """Slot named by (side, level, rank class, escaped distance), or -1. rank_cls is ignored
    when the queue holds one order."""
    n = b[s]
    if level < 0 or level >= n:
        return -1
    qlen = b[b[M_LEV + s] + LW * (n - 1 - level) + L_COUNT]
    rank = 0
    if qlen > 1:
        if rank_cls < 0:
            return -1
        if rank_cls < RANK_HALF:
            rank = rank_cls
        elif rank_cls < 2 * RANK_HALF:
            rank = qlen - 1 - (rank_cls - RANK_HALF)
        elif rank_cls == 2 * RANK_HALF:
            rank = RANK_HALF + rank_extra
        else:
            rank = qlen - 1 - (RANK_HALF + rank_extra)
        if rank < 0 or rank >= qlen:
            return -1
    return order_at_level(b, s, level, rank)


@hot
def _detok_one(tok, rawv, i, b, rl, sc, strict, mvocab, canon, strm):
    """Turn the tokens of message i into a canonical event and a stream row, and apply it.

    Returns 0, or an error (< 0) with NOTHING changed. ERR_FULL: grow the book and call again.
    strict refuses what the real feed never does (an add or replace that locks or crosses, an
    X for all the shares); a generator uses it to reject bad samples."""
    t = tok[i, S_TYPE]
    if t < 0 or t > T_U:
        return ERR_BAD
    dt = _get_dt(tok, rawv, i)
    if dt < 0:
        return ERR_BAD
    ts = sc[1] + dt
    idx = sc[2]
    nid = sc[3] + 1
    p = 0
    q = 0
    m = 0
    pr = 1
    level = 0
    rank = 0
    off_same = NO_REF
    off_opp = NO_REF
    old = 0
    left = 0
    if t <= T_F:
        s = tok[i, S_SIDE]
        if s < 0 or s > 1:
            return ERR_BAD
        q = _get_size(tok, rawv, i)
        p = _get_price(tok, rawv, i, b, s)
        if q <= 0 or p <= 0:
            return ERR_BAD
        off_same, off_opp = price_offsets(b, s, p)
        if strict and off_opp != NO_REF and off_opp <= 0:
            return ERR_BAD
        if t == T_F:
            c = tok[i, S_MPID]
            if c < 0:
                return ERR_BAD
            if c == MPID_ESC:
                m = rawv[i, R_MPID]
            elif c < len(mvocab):
                m = mvocab[c]
            else:
                return ERR_BAD
        slot = book_add(b, nid, s, p, q, idx, ts)
        if slot < 0:
            return slot
        _rec_push(rl, sc, slot)
        sc[3] = nid
        left = q
        oid = nid
    else:
        k = tok[i, S_PTR]
        if k < 0 or k > N_PTR:
            return ERR_BAD
        if k < N_PTR:
            slot = rec_at(rl, sc, k)
            if slot < 0:
                return ERR_UNKNOWN
            s = order_side(b, slot)
        else:
            s = tok[i, S_RSIDE]
            if s < 0 or s > 1:
                return ERR_BAD
            lv = tok[i, S_LEVEL]
            if lv == LEVEL_ESC:
                extra_lv = _get_oct(tok, rawv, i, S_LESC, R_LESC)
                if extra_lv < 0:
                    return ERR_BAD
                lv = LEVEL_ESC + extra_lv
            extra = 0
            if tok[i, S_RANK] >= 2 * RANK_HALF:
                extra = _get_oct(tok, rawv, i, S_RESC, R_RESC)
                if extra < 0:
                    return ERR_BAD
            slot = resolve_pos(b, s, lv, tok[i, S_RANK], extra)
            if slot < 0:
                return ERR_UNKNOWN
        level = order_level(b, slot)
        rank, qlen = order_rank(b, slot)
        rem = order_rem(b, slot)
        rp = order_price(b, slot)
        oid = order_id(b, slot)
        if t == T_D:
            p = rp
            q = rem
            _rec_unlink(rl, sc, slot)
            book_remove(b, slot)
        elif t == T_U:
            q = rem
            if tok[i, S_SZEQ] == 0:
                q = _get_size(tok, rawv, i)
            elif tok[i, S_SZEQ] != 1:
                return ERR_BAD
            p = _get_price(tok, rawv, i, b, s)
            if q <= 0 or p <= 0:
                return ERR_BAD
            off_same, off_opp = price_offsets(b, s, p)
            if strict and off_opp != NO_REF and off_opp <= 0:
                return ERR_BAD
            if b[s] >= b[M_MAX_LEVELS]:
                return ERR_FULL
            _rec_unlink(rl, sc, slot)
            slot = book_replace(b, slot, nid, p, q, idx, ts)
            _rec_push(rl, sc, slot)
            sc[3] = nid
            old = oid
            oid = nid
            left = q
        else:
            q = rem
            if t == T_X or tok[i, S_SZEQ] == 0:
                q = _get_size(tok, rawv, i)
            elif tok[i, S_SZEQ] != 1:
                return ERR_BAD
            if q <= 0:
                return ERR_BAD
            if q > rem or (strict and t == T_X and q == rem):
                return ERR_OVER
            p = rp
            if t == T_C:
                p = _get_price(tok, rawv, i, b, s)
                pr = tok[i, S_PRINT]
                if p <= 0 or pr < 0 or pr > 1:
                    return ERR_BAD
                off_same, off_opp = price_offsets(b, s, p)
            left = book_reduce(b, slot, q)
            if left == 0:
                _rec_unlink(rl, sc, slot)
    sc[1] = ts
    sc[2] = idx + 1
    has_price = t <= T_F or t == T_U or t == T_C
    canon[i, 0] = dt
    canon[i, 1] = t
    canon[i, 2] = s
    canon[i, 3] = p if has_price else 0
    canon[i, 4] = off_same
    canon[i, 5] = off_opp
    canon[i, 6] = p % TICK if has_price else 0
    canon[i, 7] = 0 if t == T_D else q
    canon[i, 8] = m
    canon[i, 9] = pr
    canon[i, 10] = level
    canon[i, 11] = rank
    strm[i, 0] = ts
    strm[i, 1] = t
    strm[i, 2] = s
    strm[i, 3] = p
    strm[i, 4] = q
    strm[i, 5] = left
    strm[i, 6] = pr
    strm[i, 7] = oid
    strm[i, 8] = old
    strm[i, 9] = m
    return 0


@alloc
def _detok_kernel(tok, rawv, i0, i1, b, rl, sc, strict, mvocab, canon, strm):
    """Apply messages i0..i1-1. Returns (book, recency list, -1 or the first bad index).
    The book and the list may have been reallocated, so the caller must keep what is returned."""
    for i in range(i0, i1):
        st = _detok_one(tok, rawv, i, b, rl, sc, strict, mvocab, canon, strm)
        if st == ERR_FULL:
            b = grow_book(b)
            rl = _grow_rl(rl, b[M_MAX_ORDERS])
            st = _detok_one(tok, rawv, i, b, rl, sc, strict, mvocab, canon, strm)
        if st < 0:
            return b, rl, i
    return b, rl, -1


@alloc
def _new_state():
    b = new_book(4096)
    rl = np.full(2 * b[M_MAX_ORDERS], -1, np.int64)
    sc = np.zeros(4, np.int64)
    sc[0] = -1
    return b, rl, sc


# ----------------------------------------------------------------------------- Python wrappers

CANON_COLS = ("dt", "type", "side", "price", "off_same", "off_opp", "sub", "size", "mpid",
              "printable", "ref_level", "ref_rank")
CANON_TYPES = (np.int64, np.uint8, np.uint8, np.int64, np.int32, np.int32, np.uint8, np.int32,
               np.uint32, np.uint8, np.int32, np.int32)
STREAM_COLS = ("ts", "type", "side", "price", "size", "remaining", "printable", "order_id",
               "old_order_id", "mpid")
STREAM_TYPES = (np.int64, np.uint8, np.uint8, np.int64, np.int32, np.int32, np.uint8, np.int64,
                np.int64, np.uint32)

_VOCAB_PATH = None


def default_mpid_vocab():
    """The sorted MPID codes seen on the train days of the panel (built by build_mpid_vocab)."""
    from pathlib import Path
    path = Path(__file__).resolve().parents[2] / "data" / "nn_tokens" / "mpid_vocab.npy"
    return np.load(path)


def build_mpid_vocab():
    """Collect every MPID of the three train days of the 24 symbols. 71 codes (measured)."""
    from pathlib import Path
    from lobzip import data
    seen = set()
    for date in data.TRAIN_DATES:
        for sym in data.PANEL:
            seen.update(np.unique(data.load_stream(sym, date)["mpid"]).tolist())
    seen.discard(0)
    vocab = np.array(sorted(seen), np.int64)
    if len(vocab) >= MPID_ESC:
        raise ValueError("more MPIDs than the mpid slot has classes")
    path = Path(__file__).resolve().parents[2] / "data" / "nn_tokens"
    path.mkdir(parents=True, exist_ok=True)
    np.save(path / "mpid_vocab.npy", vocab)
    return vocab


def tokenize(stream, mpid_vocab=None):
    """Stream -> tokens, raw remainders and causal features.

    Returns a dict:
        tok      int16 (n, 19)   the categorical symbols, -1 = inactive slot
        rawv     int64 (n, 7)    the unmodelled integers (needed to rebuild the stream)
        rawbits  float32 (n, 8)  their uniform cost in bits, per reporting group
        feat     uint8 (n, 164)  state before each message
        ctx      uint8 (n, 6)    facts about the referenced order (see the module text)
        chg      bool (n,)       the message changed the best bid or the best ask price
    """
    if mpid_vocab is None:
        mpid_vocab = default_mpid_vocab()
    n = len(stream["ts"])
    out = {"tok": np.full((n, N_SLOTS), -1, np.int16), "rawv": np.zeros((n, N_RAW), np.int64),
           "rawbits": np.zeros((n, 8), np.float32), "feat": np.zeros((n, N_FEAT), np.uint8),
           "ctx": np.zeros((n, N_CTX), np.uint8), "chg": np.zeros(n, np.bool_)}
    bad = _tokenize_kernel(stream["ts"], stream["type"], stream["side"], stream["price"],
                           stream["size"], stream["order_id"], stream["old_order_id"],
                           stream["mpid"], stream["printable"],
                           np.ascontiguousarray(mpid_vocab, np.int64),
                           out["tok"], out["rawv"], out["rawbits"], out["feat"], out["ctx"],
                           out["chg"])
    if bad >= 0:
        raise ValueError(f"message {bad} cannot be tokenized")
    return out


class State:
    """The decoder's side of the tokenizer: a book, the recency list, the clock and counters."""

    def __init__(self, mpid_vocab=None):
        self.b, self.rl, self.sc = _new_state()
        self.mvocab = np.ascontiguousarray(
            default_mpid_vocab() if mpid_vocab is None else mpid_vocab, np.int64)

    def copy(self):
        other = State.__new__(State)
        other.b, other.rl, other.sc = self.b.copy(), self.rl.copy(), self.sc.copy()
        other.mvocab = self.mvocab
        return other

    def apply(self, tok, rawv, canon, strm, i0=0, i1=None, strict=False):
        """Apply rows i0..i1-1 of (tok, rawv); write canon and strm rows. Returns -1 or the
        index of the first row that is not a valid message for this book (nothing changed by
        that row)."""
        i1 = len(tok) if i1 is None else i1
        self.b, self.rl, bad = _detok_kernel(tok, rawv, i0, i1, self.b, self.rl, self.sc, strict,
                                             self.mvocab, canon, strm)
        return bad

    def feat(self, out, r=0):
        fill_feat(self.b, self.rl, self.sc, out, r)

    @property
    def n_messages(self):
        return int(self.sc[2])


def detokenize(tok, rawv, mpid_vocab=None, strict=False):
    """Tokens -> (canonical events, Track B stream). The inverse of `tokenize`.

    The canonical dict holds book.DECODE_FIELDS_RELATIVE; the stream equals
    book.relabel_ids(original). Raises ValueError on tokens that name no valid message."""
    n = len(tok)
    canon = np.zeros((n, len(CANON_COLS)), np.int64)
    strm = np.zeros((n, len(STREAM_COLS)), np.int64)
    state = State(mpid_vocab)
    bad = state.apply(np.ascontiguousarray(tok, np.int16), np.ascontiguousarray(rawv, np.int64),
                      canon, strm, strict=strict)
    if bad >= 0:
        raise ValueError(f"token row {bad} does not describe a valid message")
    return rows_to_canon(canon), rows_to_stream(strm)


def rows_to_canon(canon):
    return {k: canon[:, j].astype(t) for j, (k, t) in enumerate(zip(CANON_COLS, CANON_TYPES))}


def rows_to_stream(strm):
    return {k: strm[:, j].astype(t) for j, (k, t) in enumerate(zip(STREAM_COLS, STREAM_TYPES))}


def raw_bits_table():
    """How many raw bits follow each class of the slots that have a remainder (for coders)."""
    dt = np.array([dt_raw_bits(c) for c in range(VOCAB[S_DT_OCT])])
    size = np.array([size_raw_bits(c) for c in range(VOCAB[S_SIZE])])
    return {"dt": dt, "size": size}
