"""Token schema v2: three lossless slot changes next to lobzip.nn.tokens (v1), each with a switch.

Written for experiments/09_tokenization (read its README for what was measured). v1 is not
touched: `tokens.py`, its caches and its checkpoints stay as they are. A v2 row is a v1 row
recoded message by message with the help of state every decoder has (its own book and two short
lists of prices), so `tokenize2` is "v1, then `_to_v2_kernel`", and `detokenize2` is "back to the
v1 row, then v1's own decoder". The features (`feat`, `ctx`, `chg`) are v1's, unchanged.

The 23 slots in decoding order (new ones marked *, the rest as in tokens.py):

    slot      group  classes  meaning
    type      type     7
    dt_oct    time    48
    dt_m1     time    16
    dt_m2     time    16
    side      side     2
    ptr       ref     17
    rside     ref      2
    level     ref     64
  * lcache    ref     17      LCACHE. Only when level = 63 (the escape): k < 16 = the order rests at
                              the k-th price of its side's price list; 16 = miss, then lesc as before
    lesc      ref     16      only on a miss (or with LCACHE off)
    rank      ref     66
    resc      ref     16
    szeq      size     2
    size      size   322
    size_m    size    16
  * pmove     price  131      PMOVE. Every U, in place of poff: the new price minus the order's own
                              old price in ticks, signed so that > 0 is towards the other side of
                              the book. move + 64 for -64..64; 129 = below -64, 130 = above 64, and
                              then pesc holds the octave of |move| - 65 (rest raw)
    poff      price  255      A F C (and U with PMOVE off), as before
  * pcache    price   17      PCACHE. Only A F with poff = 253 or 254 (a price outside -32..220
                              ticks): k < 16 = the price is the k-th of its side's price list;
                              16 = miss, then pesc and pcents
    pesc      price   40      an octave with a raw remainder. Of what, follows from the slots before
                              it: the escaped distance (v1), |move| - 65 (pmove 129 / 130), or on a
                              pcache miss the whole dollars between the same-side best and the price
                              (dollars - 2 behind the best for poff 254, dollars beyond it for 253)
  * pcents    price  100      pcache miss: the price's cents, 0..99 (absolute, not relative)
    sub       price    2
    mpid      misc    96
    print     misc     2

The price lists. One per side, at most 16 distinct prices in whole ticks (price // 100), most
recently used first. After a message has been coded its prices are moved to the front of the list
of its side: an add's price; the resting order's price for D X E C; the old and then the new
price for a replace. A rank is always read BEFORE the message that carries it updates the list.
The lists exist only if PCACHE or LCACHE is on. They start empty every day.

Decisions the design note left open, all needed for a decoder to follow:
  - poff is still sent for a far add (253 = better than -32, 254 = deeper than 220) and pcache
    follows it. The side of the range is therefore known on a hit too (measured cost: 0.003 bpm).
  - A list holds ticks, not prices. A sub-cent price is its tick here plus the `sub` slot, as in
    v1. lcache may say "hit" only if the order's price is a whole tick; then the level is the one
    at exactly that price and nothing is ambiguous.
  - A price that is on the list must be sent by its rank (pcache, lcache): the decoder refuses a
    miss whose price is on the list. So every valid stream has exactly one token sequence.
  - Dollars are floor(tick / 100) of the price and of the same-side best. For poff = 254 their
    difference is at least 2 (the price is more than 220 ticks behind), for 253 at least 0.
  - Whether a list entry is still a level of the book is not looked at: the rank counts all 16.

What a decoder needs when (the proof by construction is `decode_serial`, which is handed one
symbol at a time and must itself say which slot comes next):
  lcache   the side (rside, read before) and the list as it was after the previous message
  pmove    the order's old price: the order is known from ptr, or from rside, level (lcache or
           lesc), rank and resc, all read before the size and price slots
  pcache   the side (the side slot) and the list after the previous message; on a miss also the
           same-side best of the book before the message

Raw remainders use v1's seven columns; no new raw column is needed.

Everything compiled for v2 lives in this one file, for the reason given in tokens.py. It calls
compiled helpers of tokens.py: after an edit of tokens.py (there should be none: v1 is frozen)
delete lobzip/nn/__pycache__ so that this file is compiled again.
"""
from __future__ import annotations

import numpy as np

from lobzip._jit import alloc, hot
from lobzip.book import (ERR_BAD, ERR_FULL, ERR_OVER, ERR_UNKNOWN, L_COUNT, LW, M_LEV, M_MAX_LEVELS,
                         M_MAX_ORDERS, best_price, book_add, book_reduce, book_remove, book_replace,
                         grow_book, level_index, new_book, order_at_level, order_id, order_price,
                         order_rem, order_side, price_offsets)
from lobzip.data import T_C, T_D, T_F, T_U, T_X, TICK
from . import tokens as T
from .tokens import (_detok_one, _get_oct, _grow_rl, _put_oct, _put_price, _get_price, _rec_push,
                     _rec_unlink, _unzig, rec_at, resolve_pos)

# ----------------------------------------------------------------------------- the slots

(S_TYPE, S_DT_OCT, S_DT_M1, S_DT_M2, S_SIDE, S_PTR, S_RSIDE, S_LEVEL, S_LCACHE, S_LESC, S_RANK,
 S_RESC, S_SZEQ, S_SIZE, S_SIZE_M, S_PMOVE, S_POFF, S_PCACHE, S_PESC, S_PCENTS, S_SUB, S_MPID,
 S_PRINT) = range(23)
N_SLOTS = 23
SLOT_NAMES = ("type", "dt_oct", "dt_m1", "dt_m2", "side", "ptr", "rside", "level", "lcache", "lesc",
              "rank", "resc", "szeq", "size", "size_m", "pmove", "poff", "pcache", "pesc", "pcents",
              "sub", "mpid", "print")
N_LIST = 16                      # prices per list; class 16 of lcache / pcache is "miss"
LIST_MISS = N_LIST
MOVE_MAX = 64                    # moves -64..64 have their own class
PMOVE_NEG, PMOVE_POS = 2 * MOVE_MAX + 1, 2 * MOVE_MAX + 2
DOLLAR = 100                     # ticks per dollar
VOCAB = (7, 48, 16, 16, 2, 17, 2, 64, N_LIST + 1, 16, 66, 16, 2, 322, 16, 2 * MOVE_MAX + 3, 255,
         N_LIST + 1, 40, DOLLAR, 2, T.N_MPID, 2)
SLOT_GROUP = (T.G_TYPE, T.G_TIME, T.G_TIME, T.G_TIME, T.G_SIDE, T.G_REF, T.G_REF, T.G_REF, T.G_REF,
              T.G_REF, T.G_REF, T.G_REF, T.G_SIZE, T.G_SIZE, T.G_SIZE, T.G_PRICE, T.G_PRICE,
              T.G_PRICE, T.G_PRICE, T.G_PRICE, T.G_PRICE, T.G_MISC, T.G_MISC)
NEW_SLOTS = (S_LCACHE, S_PMOVE, S_PCACHE, S_PCENTS)
# column of each v1 slot in a v2 row
V1_COL = np.array([SLOT_NAMES.index(name) for name in T.SLOT_NAMES], np.int64)

# the three switches, as bits of `flags`
PMOVE, PCACHE, LCACHE = 1, 2, 4
ALL = PMOVE | PCACHE | LCACHE

# v1's constants under local names (compiled code sees them as constants)
V1_N = T.N_SLOTS
V1_TYPE, V1_SIDE, V1_PTR, V1_RSIDE, V1_LEVEL = T.S_TYPE, T.S_SIDE, T.S_PTR, T.S_RSIDE, T.S_LEVEL
V1_LESC, V1_RANK, V1_RESC, V1_POFF, V1_PESC, V1_SUB = T.S_LESC, T.S_RANK, T.S_RESC, T.S_POFF, T.S_PESC, T.S_SUB
N_PTR, LEVEL_ESC, RANK_HALF = T.N_PTR, T.LEVEL_ESC, T.RANK_HALF
POFF_LO, POFF_HI, POFF_NEG, POFF_POS = T.POFF_LO, T.POFF_HI, T.POFF_NEG, T.POFF_POS
SIZE_EXACT, SIZE_ESC0, MPID_ESC = T.SIZE_EXACT, T.SIZE_ESC0, T.MPID_ESC
R_DT, R_LESC, R_RESC, R_SIZE, R_PESC, R_SUB, R_MPID = T.R_DT, T.R_LESC, T.R_RESC, T.R_SIZE, T.R_PESC, T.R_SUB, T.R_MPID
N_RAW, SUB_BITS, MPID_BITS = T.N_RAW, T.SUB_BITS, T.MPID_BITS
G_TIME, G_PRICE, G_SIZE, G_REF, G_MISC = T.G_TIME, T.G_PRICE, T.G_SIZE, T.G_REF, T.G_MISC
N_CANON, N_STRM = len(T.CANON_COLS), len(T.STREAM_COLS)


def flags_of(pmove=True, pcache=True, lcache=True):
    return (PMOVE if pmove else 0) | (PCACHE if pcache else 0) | (LCACHE if lcache else 0)


def variant_name(flags):
    """Short name of a set of switches, used for cache folders: "p", "pcl", "c", ... ("v1slots" = none)."""
    name = ("p" if flags & PMOVE else "") + ("c" if flags & PCACHE else "") + ("l" if flags & LCACHE else "")
    return name or "v1slots"


def variant_flags(name):
    if name == "v1slots":
        return 0
    if not name or set(name) - set("pcl"):
        raise ValueError(f"not a v2 variant: {name!r}")
    return flags_of("p" in name, "c" in name, "l" in name)


# ----------------------------------------------------------------------------- the price lists
# pl is one int64 array: for side s, pl[17 * s] = number of entries, pl[17 * s + 1 + k] = tick of rank k.

@hot
def pl_find(pl, s, tick):
    """Rank of `tick` in side s's list, or -1."""
    base = s * (N_LIST + 1)
    for k in range(pl[base]):
        if pl[base + 1 + k] == tick:
            return k
    return -1


@hot
def pl_touch(pl, s, tick):
    """Move `tick` to the front of side s's list; the oldest entry falls out of a full list."""
    base = s * (N_LIST + 1)
    n = pl[base]
    j = pl_find(pl, s, tick)
    if j < 0:
        if n < N_LIST:
            pl[base] = n + 1
            j = n
        else:
            j = N_LIST - 1
    while j > 0:
        pl[base + 1 + j] = pl[base + j]
        j -= 1
    pl[base + 1] = tick


@hot
def pl_after(pl, flags, t, s, old_tick, new_tick):
    """The list update that follows a message of type t on side s (see the module text)."""
    if flags & (PCACHE | LCACHE):
        if t > T_F:
            pl_touch(pl, s, old_tick)
        if t <= T_F or t == T_U:
            pl_touch(pl, s, new_tick)


# ----------------------------------------------------------------------------- small helpers

@hot
def _ref_slot(tok1, rawv1, i, b, rl, sc):
    """Book slot of the order that v1 row i refers to, or -1 (the lookup of tokens._detok_one)."""
    k = tok1[i, V1_PTR]
    if k < 0 or k > N_PTR:
        return -1
    if k < N_PTR:
        return rec_at(rl, sc, k)
    s = tok1[i, V1_RSIDE]
    if s < 0 or s > 1:
        return -1
    lv = tok1[i, V1_LEVEL]
    if lv == LEVEL_ESC:
        extra_lv = _get_oct(tok1, rawv1, i, V1_LESC, R_LESC)
        if extra_lv < 0:
            return -1
        lv = LEVEL_ESC + extra_lv
    extra = 0
    if tok1[i, V1_RANK] >= 2 * RANK_HALF:
        extra = _get_oct(tok1, rawv1, i, V1_RESC, R_RESC)
        if extra < 0:
            return -1
    return resolve_pos(b, s, lv, tok1[i, V1_RANK], extra)


@hot
def size_class(q):
    """Class of the size slot for q shares (the mantissa and raw bits of an escape left out)."""
    if q <= SIZE_EXACT:
        return q - 1
    if q <= 10000 and q % 100 == 0:
        return SIZE_EXACT + q // 100 - 3
    return SIZE_ESC0 + T.bitlen(q) - 8


@hot
def _fill_refx(b, slot, refx, i):
    """Test 4's two inputs for a referenced order: its ticks behind the same-side best as a class of
    the poff slot (254 beyond 220), and its shares left as a class of the size slot."""
    s = order_side(b, slot)
    off = (1 - 2 * s) * (best_price(b, s) // TICK - order_price(b, slot) // TICK)
    refx[i, 0] = off - POFF_LO if off <= POFF_HI else POFF_POS
    refx[i, 1] = size_class(order_rem(b, slot))


# ----------------------------------------------------------------------------- v1 rows -> v2 rows

@alloc
def _to_v2_kernel(tok1, rawv1, rawbits1, flags, mvocab, tok2, rawv2, rawbits2, refx):
    """Recode a symbol-day of v1 rows. The book is kept by v1's own decoder, so nothing here can
    use what a decoder would not have. Returns -1, or the first row that cannot be recoded."""
    b, rl, sc = T._new_state()
    pl = np.zeros(2 * (N_LIST + 1), np.int64)
    canon = np.zeros((len(tok1), N_CANON), np.int64)      # written by v1's decoder, not kept
    strm = np.zeros((len(tok1), N_STRM), np.int64)
    for i in range(len(tok1)):
        t = tok1[i, V1_TYPE]
        for s1 in range(V1_N):
            tok2[i, V1_COL[s1]] = tok1[i, s1]
        for c in range(N_RAW):
            rawv2[i, c] = rawv1[i, c]
        for g in range(8):
            rawbits2[i, g] = rawbits1[i, g]
        sub_bits = SUB_BITS if tok1[i, V1_SUB] == 1 else 0
        s = 0
        old_tick = 0
        new_tick = 0
        if t <= T_F:
            s = tok1[i, V1_SIDE]
            new_tick = _get_price(tok1, rawv1, i, b, s) // TICK
            if (flags & PCACHE) and tok1[i, V1_POFF] >= POFF_NEG:
                k = pl_find(pl, s, new_tick)
                tok2[i, S_PESC] = -1
                rawv2[i, R_PESC] = 0
                if k >= 0:
                    tok2[i, S_PCACHE] = k
                    rawbits2[i, G_PRICE] = sub_bits
                else:
                    tok2[i, S_PCACHE] = LIST_MISS
                    dol = (1 - 2 * s) * ((best_price(b, s) // TICK) // DOLLAR - new_tick // DOLLAR)
                    v = dol - 2 if tok1[i, V1_POFF] == POFF_POS else -dol
                    if v < 0:
                        return i
                    rawbits2[i, G_PRICE] = sub_bits + _put_oct(tok2, rawv2, i, S_PESC, R_PESC, v)
                    tok2[i, S_PCENTS] = new_tick % DOLLAR
        else:
            slot = _ref_slot(tok1, rawv1, i, b, rl, sc)
            if slot < 0:
                return i
            s = order_side(b, slot)
            old = order_price(b, slot)
            old_tick = old // TICK
            _fill_refx(b, slot, refx, i)
            if (flags & LCACHE) and tok1[i, V1_LEVEL] == LEVEL_ESC:
                k = -1
                if old % TICK == 0:
                    k = pl_find(pl, s, old_tick)
                if k >= 0:
                    tok2[i, S_LCACHE] = k
                    tok2[i, S_LESC] = -1
                    rawv2[i, R_LESC] = 0
                    rawbits2[i, G_REF] -= tok1[i, V1_LESC]      # an octave class is its number of raw bits
                else:
                    tok2[i, S_LCACHE] = LIST_MISS
            if t == T_U:
                new_tick = _get_price(tok1, rawv1, i, b, s) // TICK
                if flags & PMOVE:
                    move = (1 - 2 * s) * (new_tick - old_tick)
                    tok2[i, S_POFF] = -1
                    tok2[i, S_PESC] = -1
                    rawv2[i, R_PESC] = 0
                    rawbits2[i, G_PRICE] = sub_bits
                    if -MOVE_MAX <= move <= MOVE_MAX:
                        tok2[i, S_PMOVE] = move + MOVE_MAX
                    else:
                        tok2[i, S_PMOVE] = PMOVE_NEG if move < 0 else PMOVE_POS
                        rawbits2[i, G_PRICE] += _put_oct(tok2, rawv2, i, S_PESC, R_PESC, abs(move) - MOVE_MAX - 1)
        st = _detok_one(tok1, rawv1, i, b, rl, sc, False, mvocab, canon, strm)
        if st == ERR_FULL:
            b = grow_book(b)
            rl = _grow_rl(rl, b[M_MAX_ORDERS])
            st = _detok_one(tok1, rawv1, i, b, rl, sc, False, mvocab, canon, strm)
        if st < 0:
            return i
        pl_after(pl, flags, t, s, old_tick, new_tick)
    return -1


# ----------------------------------------------------------------------------- v2 rows -> v1 rows

@hot
def _sub_of(tok2, rawv2, i):
    """The sub-cent part named by the sub slot of v2 row i, or -1."""
    if tok2[i, S_SUB] == 1:
        return rawv2[i, R_SUB]
    if tok2[i, S_SUB] == 0:
        return 0
    return -1


@hot
def _to_v1_one(tok2, rawv2, i, flags, b, rl, sc, pl, row1, raw1, tick):
    """Write the v1 row of v2 row i into row1[0], raw1[0], using only the decoder's state before
    the message. tick[0], tick[1] receive the old and the new price in ticks (for the list
    update). Returns 0, or an error (< 0) for a row that names no valid message or is not the
    one token sequence the encoder writes for it."""
    for s1 in range(V1_N):
        row1[0, s1] = tok2[i, V1_COL[s1]]
    for c in range(N_RAW):
        raw1[0, c] = rawv2[i, c]
    tick[0] = 0
    tick[1] = 0
    t = row1[0, V1_TYPE]
    if t < 0 or t > T_U:
        return ERR_BAD
    if t <= T_F:
        if tok2[i, S_LCACHE] >= 0 or tok2[i, S_PMOVE] >= 0:
            return ERR_BAD
        s = row1[0, V1_SIDE]
        if s < 0 or s > 1:
            return ERR_BAD
        far = row1[0, V1_POFF] >= POFF_NEG
        k = tok2[i, S_PCACHE]
        if not ((flags & PCACHE) and far):
            if k >= 0 or tok2[i, S_PCENTS] >= 0:
                return ERR_BAD
            p = _get_price(row1, raw1, 0, b, s)
            if p <= 0:
                return ERR_BAD
            tick[1] = p // TICK
            return 0
        same = best_price(b, s) // TICK
        sub = _sub_of(tok2, rawv2, i)
        if best_price(b, s) <= 0 or sub < 0 or k < 0 or k > LIST_MISS:   # empty side: by the price, not by its tick
            return ERR_BAD
        if k < LIST_MISS:
            if k >= pl[s * (N_LIST + 1)]:
                return ERR_UNKNOWN
            if tok2[i, S_PESC] >= 0 or tok2[i, S_PCENTS] >= 0:
                return ERR_BAD
            new_tick = pl[s * (N_LIST + 1) + 1 + k]
        else:
            v = _get_oct(tok2, rawv2, i, S_PESC, R_PESC)
            cents = tok2[i, S_PCENTS]
            if v < 0 or cents < 0 or cents >= DOLLAR:
                return ERR_BAD
            dol = v + 2 if row1[0, V1_POFF] == POFF_POS else -v
            new_tick = (same // DOLLAR - (1 - 2 * s) * dol) * DOLLAR + cents
            if pl_find(pl, s, new_tick) >= 0:
                return ERR_BAD                       # a price on the list is sent by its rank
        want = row1[0, V1_POFF]
        price = new_tick * TICK + sub
        if new_tick < 0 or price <= 0:               # tick 0 is a price: one below a cent has only a sub part
            return ERR_BAD
        off_same, off_opp = price_offsets(b, s, price)
        row1[0, V1_PESC] = -1
        raw1[0, R_PESC] = 0
        _put_price(row1, raw1, 0, off_same, off_opp, price)
        if row1[0, V1_POFF] != want:
            return ERR_BAD                           # not on the side of the range that poff named
        tick[1] = new_tick
        return 0
    # ---- D X E C U
    if tok2[i, S_PCACHE] >= 0 or tok2[i, S_PCENTS] >= 0:
        return ERR_BAD
    k = tok2[i, S_LCACHE]
    deep = row1[0, V1_PTR] == N_PTR and row1[0, V1_LEVEL] == LEVEL_ESC
    if (flags & LCACHE) and deep:
        s = row1[0, V1_RSIDE]
        if s < 0 or s > 1 or k < 0 or k > LIST_MISS:
            return ERR_BAD
        if k < LIST_MISS:
            if k >= pl[s * (N_LIST + 1)]:
                return ERR_UNKNOWN
            if tok2[i, S_LESC] >= 0:
                return ERR_BAD
            lv = level_index(b, s, pl[s * (N_LIST + 1) + 1 + k] * TICK)
            if lv < LEVEL_ESC:
                return ERR_UNKNOWN                   # no such level, or one that `level` names itself
            _put_oct(row1, raw1, 0, V1_LESC, R_LESC, lv - LEVEL_ESC)
            if row1[0, V1_LESC] >= 16:
                return ERR_BAD
    elif k >= 0:
        return ERR_BAD
    slot = _ref_slot(row1, raw1, 0, b, rl, sc)
    if slot < 0:
        return ERR_UNKNOWN
    s = order_side(b, slot)
    old = order_price(b, slot)
    tick[0] = old // TICK
    if k == LIST_MISS and old % TICK == 0 and pl_find(pl, s, old // TICK) >= 0:
        return ERR_BAD                               # a price on the list is sent by its rank
    c = tok2[i, S_PMOVE]
    if t == T_U and (flags & PMOVE):
        sub = _sub_of(tok2, rawv2, i)
        if c < 0 or c > PMOVE_POS or sub < 0 or tok2[i, S_POFF] >= 0:
            return ERR_BAD
        if c <= 2 * MOVE_MAX:
            if tok2[i, S_PESC] >= 0:
                return ERR_BAD
            move = c - MOVE_MAX
        else:
            v = _get_oct(tok2, rawv2, i, S_PESC, R_PESC)
            if v < 0:
                return ERR_BAD
            move = MOVE_MAX + 1 + v
            if c == PMOVE_NEG:
                move = -move
        new_tick = old // TICK + (1 - 2 * s) * move
        price = new_tick * TICK + sub
        if new_tick < 0 or price <= 0:
            return ERR_BAD
        off_same, off_opp = price_offsets(b, s, price)
        row1[0, V1_PESC] = -1
        raw1[0, R_PESC] = 0
        _put_price(row1, raw1, 0, off_same, off_opp, price)
        tick[1] = new_tick
    elif c >= 0:
        return ERR_BAD
    elif t == T_U:
        p = _get_price(row1, raw1, 0, b, s)
        if p <= 0:
            return ERR_BAD
        tick[1] = p // TICK
    return 0


@hot
def _detok2_one(tok2, rawv2, i, flags, b, rl, sc, pl, strict, mvocab, row1, raw1, tick, canon1, strm1):
    """Decode v2 row i into canon1[0], strm1[0] and apply it. Returns 0 or an error with nothing
    changed (ERR_FULL: grow the book and call again)."""
    st = _to_v1_one(tok2, rawv2, i, flags, b, rl, sc, pl, row1, raw1, tick)
    if st < 0:
        return st
    st = _detok_one(row1, raw1, 0, b, rl, sc, strict, mvocab, canon1, strm1)
    if st < 0:
        return st
    pl_after(pl, flags, strm1[0, 1], strm1[0, 2], tick[0], tick[1])
    return 0


@alloc
def _detok2_kernel(tok2, rawv2, i0, i1, flags, b, rl, sc, pl, strict, mvocab, canon, strm):
    """Apply rows i0..i1-1. Returns (book, recency list, -1 or the first bad index); the book and
    the list may have been reallocated."""
    row1 = np.full((1, V1_N), -1, np.int16)
    raw1 = np.zeros((1, N_RAW), np.int64)
    tick = np.zeros(2, np.int64)
    canon1 = np.zeros((1, N_CANON), np.int64)
    strm1 = np.zeros((1, N_STRM), np.int64)
    for i in range(i0, i1):
        st = _detok2_one(tok2, rawv2, i, flags, b, rl, sc, pl, strict, mvocab, row1, raw1, tick, canon1, strm1)
        if st == ERR_FULL:
            b = grow_book(b)
            rl = _grow_rl(rl, b[M_MAX_ORDERS])
            st = _detok2_one(tok2, rawv2, i, flags, b, rl, sc, pl, strict, mvocab, row1, raw1, tick, canon1, strm1)
        if st < 0:
            return b, rl, i
        for j in range(N_CANON):
            canon[i, j] = canon1[0, j]
        for j in range(N_STRM):
            strm[i, j] = strm1[0, j]
    return b, rl, -1


# ----------------------------------------------------------------------------- the serial decoder
# A second decoder, written the way an arithmetic decoder has to work: it is handed the symbols of
# a day as one flat sequence (every active slot, message after message) and may only ask for "the
# next symbol", naming the slot it believes that symbol belongs to. If it names the wrong slot it
# has lost the stream and stops. It shares no decoding logic with the functions above: it reads v2
# slots directly and applies the message with the book's own add / remove / reduce / replace.

@hot
def _pull(sym_slot, sym_val, cur, slot):
    """The next symbol, which must belong to `slot`. -1: it does not (or the stream has ended)."""
    c = cur[0]
    if c >= len(sym_slot) or sym_slot[c] != slot:
        return -1
    cur[0] = c + 1
    return sym_val[c]


@hot
def _raw(rawv, i, col, nbits, group, used):
    """`nbits` plain bits: the raw remainder in column `col` of message i. -1 if it does not fit."""
    v = rawv[i, col]
    if v < 0 or (v >> nbits) != 0:
        return -1
    used[group] += nbits
    used[8 + col] = 1
    return v


@hot
def _pull_oct(sym_slot, sym_val, cur, rawv, i, slot, col, group, used):
    """An octave slot and its raw remainder: the value v >= 0, or -1."""
    c = _pull(sym_slot, sym_val, cur, slot)
    if c < 0:
        return -1
    r = _raw(rawv, i, col, c, group, used)
    if r < 0:
        return -1
    return (1 << c) + r - 1


@hot
def _pull_size(sym_slot, sym_val, cur, rawv, i, used):
    c = _pull(sym_slot, sym_val, cur, S_SIZE)
    if c < 0:
        return -1
    if c < SIZE_EXACT:
        return c + 1
    if c < SIZE_ESC0:
        return (c - SIZE_EXACT + 3) * 100
    nb = c - SIZE_ESC0 + 7
    m = _pull(sym_slot, sym_val, cur, S_SIZE_M)
    r = _raw(rawv, i, R_SIZE, nb - 4, G_SIZE, used)
    if m < 0 or r < 0:
        return -1
    return (1 << nb) + (m << (nb - 4)) + r


@hot
def _pull_tick(sym_slot, sym_val, cur, rawv, i, used, flags, b, pl, s, cache):
    """The tick of a price coded against the book (poff and what follows it), or -1. `cache`:
    the message is an add, so a far price may come through the price list."""
    same = best_price(b, s) // TICK
    opp = best_price(b, 1 - s) // TICK
    sgn = 1 - 2 * s
    if best_price(b, s) <= 0:                        # empty same side: no poff slot (a best under a cent has tick 0)
        v = _pull_oct(sym_slot, sym_val, cur, rawv, i, S_PESC, R_PESC, G_PRICE, used)
        if v < 0:
            return -1
        if best_price(b, 1 - s) > 0:
            return opp - sgn * _unzig(v)
        return v
    c = _pull(sym_slot, sym_val, cur, S_POFF)
    if c < 0:
        return -1
    if c < POFF_NEG:
        return same - sgn * (c + POFF_LO)
    if cache and (flags & PCACHE):
        k = _pull(sym_slot, sym_val, cur, S_PCACHE)
        if k < 0:
            return -1
        if k < LIST_MISS:
            if k >= pl[s * (N_LIST + 1)]:
                return -1
            return pl[s * (N_LIST + 1) + 1 + k]
        v = _pull_oct(sym_slot, sym_val, cur, rawv, i, S_PESC, R_PESC, G_PRICE, used)
        cents = _pull(sym_slot, sym_val, cur, S_PCENTS)
        if v < 0 or cents < 0:
            return -1
        dol = v + 2 if c == POFF_POS else -v
        return (same // DOLLAR - sgn * dol) * DOLLAR + cents
    v = _pull_oct(sym_slot, sym_val, cur, rawv, i, S_PESC, R_PESC, G_PRICE, used)
    if v < 0:
        return -1
    off = POFF_LO - 1 - v if c == POFF_NEG else POFF_HI + 1 + v
    return same - sgn * off


@hot
def _pull_sub(sym_slot, sym_val, cur, rawv, i, used):
    c = _pull(sym_slot, sym_val, cur, S_SUB)
    if c == 0:
        return 0
    if c == 1:
        return _raw(rawv, i, R_SUB, SUB_BITS, G_PRICE, used)
    return -1


@hot
def _serial_one(sym_slot, sym_val, cur, rawv, i, flags, b, rl, sc, pl, mvocab, used, strm):
    """Decode one message from the flat symbol sequence and apply it. Returns 0, ERR_FULL (nothing
    changed but the cursor, which the caller puts back), or another error."""
    t = _pull(sym_slot, sym_val, cur, S_TYPE)
    oc = _pull(sym_slot, sym_val, cur, S_DT_OCT)
    if t < 0 or t > T_U or oc < 0:
        return ERR_BAD
    dt = 0
    if oc > 0:                                       # v1's time code: octave, two mantissa slots, raw
        nb = oc - 1
        b1 = min(4, nb)
        b2 = min(4, nb - b1)
        low = nb - b1 - b2
        dt = 1 << nb
        if b1 > 0:
            m1 = _pull(sym_slot, sym_val, cur, S_DT_M1)
            if m1 < 0 or m1 >= (1 << b1):
                return ERR_BAD
            dt += m1 << (nb - b1)
        if b2 > 0:
            m2 = _pull(sym_slot, sym_val, cur, S_DT_M2)
            if m2 < 0 or m2 >= (1 << b2):
                return ERR_BAD
            dt += m2 << low
        r = _raw(rawv, i, R_DT, low, G_TIME, used)
        if r < 0:
            return ERR_BAD
        dt += r
    ts = sc[1] + dt
    idx = sc[2]
    nid = sc[3] + 1
    pr = 1
    m = 0
    old = 0
    old_tick = 0
    new_tick = 0
    if t <= T_F:
        s = _pull(sym_slot, sym_val, cur, S_SIDE)
        if s < 0:
            return ERR_BAD
        q = _pull_size(sym_slot, sym_val, cur, rawv, i, used)
        new_tick = _pull_tick(sym_slot, sym_val, cur, rawv, i, used, flags, b, pl, s, True)
        sub = _pull_sub(sym_slot, sym_val, cur, rawv, i, used)
        if q <= 0 or new_tick < 0 or sub < 0 or new_tick * TICK + sub <= 0:
            return ERR_BAD
        p = new_tick * TICK + sub
        if t == T_F:
            c = _pull(sym_slot, sym_val, cur, S_MPID)
            if c < 0:
                return ERR_BAD
            if c == MPID_ESC:
                m = _raw(rawv, i, R_MPID, MPID_BITS, G_MISC, used)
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
        k = _pull(sym_slot, sym_val, cur, S_PTR)
        if k < 0:
            return ERR_BAD
        if k < N_PTR:
            slot = rec_at(rl, sc, k)
            if slot < 0:
                return ERR_UNKNOWN
            s = order_side(b, slot)
        else:
            s = _pull(sym_slot, sym_val, cur, S_RSIDE)
            lv = _pull(sym_slot, sym_val, cur, S_LEVEL)
            if s < 0 or lv < 0:
                return ERR_BAD
            if lv == LEVEL_ESC:
                kk = LIST_MISS
                if flags & LCACHE:
                    kk = _pull(sym_slot, sym_val, cur, S_LCACHE)
                    if kk < 0:
                        return ERR_BAD
                if kk < LIST_MISS:                   # the level at a price of the list
                    if kk >= pl[s * (N_LIST + 1)]:
                        return ERR_UNKNOWN
                    lv = level_index(b, s, pl[s * (N_LIST + 1) + 1 + kk] * TICK)
                    if lv < LEVEL_ESC:
                        return ERR_UNKNOWN
                else:
                    v = _pull_oct(sym_slot, sym_val, cur, rawv, i, S_LESC, R_LESC, G_REF, used)
                    if v < 0:
                        return ERR_BAD
                    lv = LEVEL_ESC + v
            if lv >= b[s]:
                return ERR_UNKNOWN
            qlen = b[b[M_LEV + s] + LW * (b[s] - 1 - lv) + L_COUNT]
            rank = 0
            if qlen > 1:                             # the rank slot exists only for a queue of several
                rc = _pull(sym_slot, sym_val, cur, S_RANK)
                if rc < 0:
                    return ERR_BAD
                if rc < RANK_HALF:
                    rank = rc
                elif rc < 2 * RANK_HALF:
                    rank = qlen - 1 - (rc - RANK_HALF)
                else:
                    v = _pull_oct(sym_slot, sym_val, cur, rawv, i, S_RESC, R_RESC, G_REF, used)
                    if v < 0:
                        return ERR_BAD
                    rank = RANK_HALF + v if rc == 2 * RANK_HALF else qlen - 1 - (RANK_HALF + v)
            slot = order_at_level(b, s, lv, rank)
            if slot < 0:
                return ERR_UNKNOWN
        rem = order_rem(b, slot)
        rp = order_price(b, slot)
        oid = order_id(b, slot)
        old_tick = rp // TICK
        if t == T_D:
            p = rp
            q = rem
            left = 0
            _rec_unlink(rl, sc, slot)
            book_remove(b, slot)
        elif t == T_U:
            eq = _pull(sym_slot, sym_val, cur, S_SZEQ)
            if eq < 0:
                return ERR_BAD
            q = rem
            if eq == 0:
                q = _pull_size(sym_slot, sym_val, cur, rawv, i, used)
            if flags & PMOVE:                        # the new price as a move from the old one
                c = _pull(sym_slot, sym_val, cur, S_PMOVE)
                if c < 0:
                    return ERR_BAD
                if c <= 2 * MOVE_MAX:
                    move = c - MOVE_MAX
                else:
                    v = _pull_oct(sym_slot, sym_val, cur, rawv, i, S_PESC, R_PESC, G_PRICE, used)
                    if v < 0:
                        return ERR_BAD
                    move = MOVE_MAX + 1 + v
                    if c == PMOVE_NEG:
                        move = -move
                new_tick = old_tick + (1 - 2 * s) * move
            else:
                new_tick = _pull_tick(sym_slot, sym_val, cur, rawv, i, used, flags, b, pl, s, False)
            sub = _pull_sub(sym_slot, sym_val, cur, rawv, i, used)
            if q <= 0 or new_tick < 0 or sub < 0 or new_tick * TICK + sub <= 0:
                return ERR_BAD
            p = new_tick * TICK + sub
            if b[s] >= b[M_MAX_LEVELS]:
                return ERR_FULL
            _rec_unlink(rl, sc, slot)
            slot = book_replace(b, slot, nid, p, q, idx, ts)
            if slot < 0:
                return slot
            _rec_push(rl, sc, slot)
            sc[3] = nid
            old = oid
            oid = nid
            left = q
        else:
            q = rem
            if t == T_X:
                q = _pull_size(sym_slot, sym_val, cur, rawv, i, used)
            else:
                eq = _pull(sym_slot, sym_val, cur, S_SZEQ)
                if eq < 0:
                    return ERR_BAD
                if eq == 0:
                    q = _pull_size(sym_slot, sym_val, cur, rawv, i, used)
            if q <= 0 or q > rem:
                return ERR_OVER
            p = rp
            if t == T_C:
                tk = _pull_tick(sym_slot, sym_val, cur, rawv, i, used, flags, b, pl, s, False)
                sub = _pull_sub(sym_slot, sym_val, cur, rawv, i, used)
                pr = _pull(sym_slot, sym_val, cur, S_PRINT)
                if tk < 0 or sub < 0 or pr < 0 or tk * TICK + sub <= 0:
                    return ERR_BAD
                p = tk * TICK + sub
            left = book_reduce(b, slot, q)
            if left == 0:
                _rec_unlink(rl, sc, slot)
    pl_after(pl, flags, t, s, old_tick, new_tick)
    sc[1] = ts
    sc[2] = idx + 1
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
def _serial_kernel(n, sym_slot, sym_val, rawv, rawbits, flags, mvocab, strm, info):
    """Decode n messages from the flat symbols. Returns -1 or the first bad message; info[0] is
    then the error (-100: the raw bits a decoder needs differ from the bits charged; -101: a raw
    value was written that the decoder never reads; -102: symbols left over)."""
    b, rl, sc = T._new_state()
    pl = np.zeros(2 * (N_LIST + 1), np.int64)
    cur = np.zeros(1, np.int64)
    used = np.zeros(8 + N_RAW, np.int64)             # raw bits pulled per group, then: column was read
    for i in range(n):
        c0 = cur[0]
        used[:] = 0
        st = _serial_one(sym_slot, sym_val, cur, rawv, i, flags, b, rl, sc, pl, mvocab, used, strm)
        if st == ERR_FULL:
            b = grow_book(b)
            rl = _grow_rl(rl, b[M_MAX_ORDERS])
            cur[0] = c0
            used[:] = 0
            st = _serial_one(sym_slot, sym_val, cur, rawv, i, flags, b, rl, sc, pl, mvocab, used, strm)
        if st < 0:
            info[0] = st
            return i
        for g in range(8):
            if used[g] != rawbits[i, g]:
                info[0] = -100
                return i
        for c in range(N_RAW):
            if used[8 + c] == 0 and rawv[i, c] != 0:
                info[0] = -101
                return i
    if cur[0] != len(sym_slot):
        info[0] = -102
        return n
    return -1


# ----------------------------------------------------------------------------- Python wrappers

def _mvocab(mpid_vocab):
    return np.ascontiguousarray(T.default_mpid_vocab() if mpid_vocab is None else mpid_vocab, np.int64)


def from_v1(z, flags=ALL, mpid_vocab=None):
    """Recode the output of tokens.tokenize (it must include rawv). Returns the v2 dict."""
    n = len(z["tok"])
    out = {"tok": np.full((n, N_SLOTS), -1, np.int16), "rawv": np.zeros((n, N_RAW), np.int64),
           "rawbits": np.zeros((n, 8), np.float32), "refx": np.full((n, 2), -1, np.int16),
           "feat": z["feat"], "ctx": z["ctx"], "chg": z["chg"]}
    bad = _to_v2_kernel(np.ascontiguousarray(z["tok"], np.int16), np.ascontiguousarray(z["rawv"], np.int64),
                        np.ascontiguousarray(z["rawbits"], np.float32), int(flags), _mvocab(mpid_vocab),
                        out["tok"], out["rawv"], out["rawbits"], out["refx"])
    if bad >= 0:
        raise ValueError(f"message {bad} cannot be recoded")
    return out


def tokenize2(stream, pmove=True, pcache=True, lcache=True, mpid_vocab=None):
    """Stream -> v2 tokens. The same dict as tokens.tokenize, with

        tok      int16 (n, 23)   the v2 symbols, -1 = inactive slot
        rawv     int64 (n, 7)    raw remainders (v1's columns)
        rawbits  float32 (n, 8)  their uniform cost per reporting group
        refx     int16 (n, 2)    D X E C U: the referenced order's ticks behind its side's best as a
                                 class of the poff slot, and its shares left as a class of the size
                                 slot; -1 otherwise. Inputs for a model, never coded (the first is
                                 known to a decoder once the level is, the second once the order is)
        feat, ctx, chg           v1's arrays, the very same objects

    With all three switches off the active slots are v1's, in v2's columns."""
    return from_v1(T.tokenize(stream, mpid_vocab), flags_of(pmove, pcache, lcache), mpid_vocab)


class State2:
    """The decoder's side of v2: v1's state (book, recency list, clock) plus the two price lists."""

    def __init__(self, flags=ALL, mpid_vocab=None):
        self.flags = int(flags)
        self.b, self.rl, self.sc = T._new_state()
        self.pl = np.zeros(2 * (N_LIST + 1), np.int64)
        self.mvocab = _mvocab(mpid_vocab)

    def copy(self):
        other = State2.__new__(State2)
        other.flags, other.mvocab = self.flags, self.mvocab
        other.b, other.rl, other.sc, other.pl = self.b.copy(), self.rl.copy(), self.sc.copy(), self.pl.copy()
        return other

    def apply(self, tok, rawv, canon, strm, i0=0, i1=None, strict=False):
        """Apply rows i0..i1-1; write canon and strm rows. Returns -1 or the first row that is not
        a valid message for this state (nothing is changed by that row)."""
        i1 = len(tok) if i1 is None else i1
        self.b, self.rl, bad = _detok2_kernel(tok, rawv, i0, i1, self.flags, self.b, self.rl, self.sc,
                                              self.pl, strict, self.mvocab, canon, strm)
        return bad

    def price_list(self, side):
        """The list of one side as Python ints, most recent first (for tests and for reading)."""
        base = side * (N_LIST + 1)
        return [int(v) for v in self.pl[base + 1:base + 1 + self.pl[base]]]


def detokenize2(tok, rawv, flags=ALL, mpid_vocab=None, strict=False):
    """v2 tokens -> (canonical events, Track B stream). The inverse of tokenize2 for the same
    switches. Raises ValueError on tokens that name no valid message."""
    n = len(tok)
    canon = np.zeros((n, N_CANON), np.int64)
    strm = np.zeros((n, N_STRM), np.int64)
    state = State2(flags, mpid_vocab)
    bad = state.apply(np.ascontiguousarray(tok, np.int16), np.ascontiguousarray(rawv, np.int64), canon, strm,
                      strict=strict)
    if bad >= 0:
        raise ValueError(f"token row {bad} does not describe a valid message")
    return T.rows_to_canon(canon), T.rows_to_stream(strm)


def flat_symbols(tok):
    """The active slots of a day as the sequence an entropy coder would write: (slot, class) pairs,
    message after message, slots in decoding order."""
    rows, cols = np.nonzero(np.asarray(tok) >= 0)
    return cols.astype(np.int16), np.asarray(tok)[rows, cols].astype(np.int16)


def decode_serial(tok, rawv, rawbits, flags=ALL, mpid_vocab=None):
    """Rebuild the Track B stream with the serial decoder (see the comment above `_pull`): it gets
    the flat symbol sequence and the raw remainders, never the token rows, and has to know by itself
    which slot comes next. It also checks that the raw bits it needs are the bits charged in
    `rawbits`. Raises ValueError where it loses the stream."""
    sym_slot, sym_val = flat_symbols(tok)
    n = len(tok)
    strm = np.zeros((n, N_STRM), np.int64)
    info = np.zeros(1, np.int64)
    bad = _serial_kernel(n, sym_slot, sym_val, np.ascontiguousarray(rawv, np.int64),
                         np.ascontiguousarray(rawbits, np.float32), int(flags), _mvocab(mpid_vocab), strm, info)
    if bad >= 0:
        raise ValueError(f"serial decoder stopped at message {bad} (error {int(info[0])})")
    return T.rows_to_stream(strm)
