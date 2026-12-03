"""The order-book message model: which decisions a message is made of, and their contexts.

One function, run(), is the encoder, the decoder, the bit counter and the generator. It walks
the messages of one symbol, keeps the L3 book (lobzip.book), and codes each message as

    type -> [which order: pointer hits, or side / level / queue rank] -> time gap
         -> [side, price, size, mpid, printable, new order id]

Every value goes through code_bit() of lobzip.cm.mix, which in encode mode writes the bit it
is given and in decode mode ignores it and returns the bit read from the file. The same
statements therefore run in both directions, and a context can only use what has already been
through code_bit() (or the book and history before the message). A context that peeked at
the stream would make the decoder disagree, and the round-trip tests would fail.

Contexts carry an information level, the first argument after the index in ctx():
    0 none (the field's own running distribution)      4 L3: queue lengths, single orders
    1 earlier fields of the same message                5 time of day and activity
    2 earlier messages                                  6 anything else
    3 L2 book: prices, spread, level volumes
The ladder parameter P_LADDER switches off everything above a level.

Field groups for the accounting: 0 time, 1 type, 2 side, 3 price, 4 size, 5 ref, 6 misc, 7 id.
"""
from __future__ import annotations

import numpy as np

from lobzip import ac
from lobzip.book import (ERR_FULL, HDR, L_TAIL, L_HEAD, LW, M_LEV, M_MAX_ORDERS, O_NEXT, O_PREV, OW,
                         best_price, book_add, book_find, book_reduce, book_remove, book_replace,
                         grow_book, level_count, level_index, level_price, level_size, n_levels,
                         n_orders, order_add_i, order_add_ts, order_at_level, order_id, order_level,
                         order_price, order_rank, order_rem, order_side, slot_is_live)
from lobzip.data import T_A, T_C, T_D, T_E, T_F, T_U, T_X, TICK
from ._jit import alloc, hot
from .mix import (F_ACC, N_DEC, P_GEN, P_HITS, P_MODE, P_PTR, P_TRACK, TRES, Z_S, begin, bitlen,
                  code_bit, code_gamma, code_raw, code_tree, ctx, hm, sel, Z_M, Z_H, NCTX, P_LADDER,
                  P_MANT)

G_TIME, G_TYPE, G_SIDE, G_PRICE, G_SIZE, G_REF, G_MISC, G_ID = range(8)
GROUPS = ("time", "type", "side", "price", "size", "ref", "misc", "id")

# ----------------------------------------------------------------------------- fields and dids
GAMMA_SMALL = 48 + 16 * 16 + 16          # code_gamma(bbits=5, mbits=4, nbcap=15)
GAMMA_SIZE = 48 + 13 * 80 + 16           # code_gamma(bbits=5, mbits=6, nbcap=12)
GAMMA_BIG = 80 + 32 * 16 + 16            # code_gamma(bbits=6, mbits=4, nbcap=31)

_next_did = [16]
FIELD_NAMES = []


def _field(name, ndids):
    """Reserve `ndids` decision ids for a new field. Returns (field number, first did)."""
    FIELD_NAMES.append(name)
    base = _next_did[0]
    _next_did[0] += ((ndids + 15) // 16) * 16
    return len(FIELD_NAMES) - 1, base


def _alias(name, base):
    """A field with its own contexts that reuses the dids of another field."""
    FIELD_NAMES.append(name)
    return len(FIELD_NAMES) - 1, base


F_TYPE, D_TYPE = _field("type", 16)
F_PTR, D_PTR = _field("ref.pointer", 16)
F_RSIDE, D_RSIDE = _field("ref.side", 16)
F_LEVEL, D_LEVEL = _field("ref.level", 16)
F_LEVT, D_LEVT = _field("ref.level_tail", GAMMA_SMALL)
F_RANK, D_RANK = _field("ref.rank", 16)
F_RANKT, D_RANKT = _field("ref.rank_tail", GAMMA_SMALL)
F_DT, D_DT = _field("time.octave", 16 + 80)
F_DTM, D_DTM = _field("time.mantissa", 48 * 16)
F_SIDE, D_SIDE = _field("side", 16)
# price of an add (A, F)
F_PA, D_PA = _field("price.add", 16)
F_PAD, D_PAD = _field("price.add.dollars", 16 + GAMMA_SMALL)
F_PAC, D_PAC = _field("price.add.cents", 144)
F_PAI, D_PAI = _field("price.add.improve_tail", GAMMA_SMALL)
F_PAX, D_PAX = _field("price.add.no_same_side", 16 + GAMMA_BIG)
F_PAS, D_PAS = _field("price.add.subcent", 144)
# new price of a replace (U)
F_PU, D_PU = _field("price.replace", 16)
F_PUD, D_PUD = _field("price.replace.dollars", 16 + GAMMA_SMALL)
F_PUC, D_PUC = _field("price.replace.cents", 144)
F_PUI, D_PUI = _field("price.replace.improve_tail", GAMMA_SMALL)
F_PUX, D_PUX = _field("price.replace.no_same_side", 16 + GAMMA_BIG)
F_PUS, D_PUS = _field("price.replace.subcent", 144)
# execution price of a C: rare, shares the dids of the replace price
F_PC, D_PC = _alias("price.exec", D_PU)
F_PCD, D_PCD = _alias("price.exec.dollars", D_PUD)
F_PCC, D_PCC = _alias("price.exec.cents", D_PUC)
F_PCI, D_PCI = _alias("price.exec.improve_tail", D_PUI)
F_PCX, D_PCX = _alias("price.exec.no_same_side", D_PUX)
F_PCS, D_PCS = _alias("price.exec.subcent", D_PUS)
F_SZA, D_SZA = _field("size.add", 16)
F_SZAL, D_SZAL = _field("size.add.lots_tail", GAMMA_SMALL)
F_SZAO, D_SZAO = _field("size.add.odd", GAMMA_SIZE)
F_SZU, D_SZU = _field("size.replace", 16)
F_SZUL, D_SZUL = _field("size.replace.lots_tail", GAMMA_SMALL)
F_SZUO, D_SZUO = _field("size.replace.odd", GAMMA_SIZE)
F_SZE, D_SZE = _field("size.exec", 16)
F_SZEP, D_SZEP = _field("size.exec.partial", GAMMA_SIZE)
F_SZX, D_SZX = _alias("size.cancel", D_SZEP)
F_MPID, D_MPID = _field("misc.mpid", 16 + 80)
F_PRINT, D_PRINT = _field("misc.printable", 16)
F_ID, D_ID = _field("id.flags", 16)
F_IDG, D_IDG = _field("id.gap", GAMMA_BIG)
F_IDO, D_IDO = _field("id.old", GAMMA_BIG)
N_FIELDS = len(FIELD_NAMES)
N_DIDS = _next_did[0]

# ----------------------------------------------------------------------------- message state
_next_s = [Z_S]


def _state(n=1):
    base = _next_s[0]
    _next_s[0] += n
    return base


S_I = _state()            # index of the next message (also the "add index" stored with orders)
S_TS = _state()           # timestamp of the previous message
S_NEXTID = _state()       # Track B: last order number handed out
S_MAXID = _state()        # Track A: largest order id so far
S_LASTOLD = _state()      # Track A: last id that was below the maximum
S_LGAPB = _state()        # Track A: bucket of the last id gap
S_NCLAMP = _state()       # generation: messages in which an impossible value was clamped
S_T = _state(6)           # types of the last six messages (7 = none yet)
S_SD = _state(3)          # sides of the last three messages
S_O = _state(3)           # time-gap octave codes of the last three messages
S_RUN0 = _state()         # length of the current run of zero gaps (clipped)
S_FR = _state()           # length of the current run of gaps under 131 microseconds (clipped)
S_LC = _state(2)          # price / level class of the last two messages
S_ZC1 = _state()          # size class of the last message
S_SIG = _state(4)         # (type, side, class) of the last four messages
S_TC = _state(2)          # how the last two messages moved the touch (0 = not at all)
S_TS_TOUCH = _state()     # time of the last touch move
S_LAP = _state(2)         # per side: price of the last A/F
S_LAP2 = _state(2)        # per side: the one before
S_LAS = _state(2)         # per side: size of the last A/F
S_LAS2 = _state(2)
S_LUP = _state(2)         # per side: new price of the last U
S_LDP = _state(2)         # per side: price of the last order removed by D or U
S_LDS = _state(2)         # per side: its size
S_LRP = _state(2)         # per side: price of the last referenced order
S_LASIDE = _state()       # side of the last A/F
S_LASZ = _state()         # size of the last A/F
S_LDSIDE = _state()       # side of the last D/U removal
S_LDSZ = _state()
S_TS_LD = _state()        # time of the last D/U removal
S_LREF_A = _state()       # add index of the last referenced order
S_LREF_T = _state()       # type of the last reference message
S_LREF_S = _state()
S_LREF_SZ = _state()      # shares the last referenced order had
S_LREF_HIT = _state()     # which pointer (0 = none) found the last referenced order
S_LRL = _state(14)        # per (type, side): level index of the last reference
S_LRR = _state(7)         # per type: rank step of the last reference
S_LRS = _state(7)         # per type: side of the last reference
S_REC_SLOT = _state()     # the most recently added order
S_REC_I = _state()
S_TST = _state(7)         # per type: time of the last message of that type
S_EMAF = _state()         # fast and slow running mean of the gap octave (x 256)
S_EMAS = _state()
S_LES = _state()          # last execution: size, whether it took the whole order, side
S_LEF = _state()
S_LEXS = _state()
S_LXS = _state()          # last partial cancel size
S_LMPID = _state()        # last MPID seen, number of known MPIDs, the table
S_NMPID = _state()
S_MPIDTAB = _state(64)
S_LPRINT = _state()
S_TOUCHSZ = _state(2)    # touch volume per side at the start of the message
S_CLAMP = _state()        # generation: 1 if a value of the current message was clamped
S_MM_PTR = _state()       # match model: index of the message predicted to come next (-1 = none)
S_MM_LEN = _state()       # match model: how many messages in a row the prediction was right
S_END = _state()
assert S_END <= 1024

MAX_TICK = 19999999       # ITCH caps prices at 200,000.0000
LAST_NS = 86399999999999  # last nanosecond of a day
GEN_MPID = 0x47454E58      # "GENX": the MPID of a generated F when none has been seen
RING = 1 << 20            # aux[0:RING]: message index -> slot of the order added by that message
MMSZ = 1 << 16            # aux[RING:RING+MMSZ]: hash of the last four messages -> index after them
A_MM = RING               # aux[RING+MMSZ:RING+2*MMSZ]: a packed record of each recent message
A_HIST = RING + MMSZ
AUX_SIZE = RING + 2 * MMSZ
T_NONE = 7
ROUND_NS = np.array([10**8, 5 * 10**8, 10**9, 2 * 10**9, 5 * 10**9, 10**10, 3 * 10**10, 6 * 10**10], np.int64)


@hot
def lvc(k):
    """Level class: 0, 1, 2, 3-4, 5-8, 9+."""
    if k <= 2:
        return k
    if k <= 4:
        return 3
    if k <= 8:
        return 4
    return 5


@hot
def pcl(off):
    """Price class of a tick offset from the same-side best."""
    if off < 0:
        return 0
    if off <= 1:
        return 1 + off
    if off <= 3:
        return 3
    if off <= 7:
        return 4
    if off <= 31:
        return 5
    return 6


@hot
def zc(size):
    """Size class: 100, 200, other round lot below 1000, larger round lot, odd below 100, odd."""
    if size == 100:
        return 0
    if size == 200:
        return 1
    if size % 100 == 0:
        return 2 if size < 1000 else 3
    return 4 if size < 100 else 5


@hot
def rel(x, k):
    """Where the level index x sits relative to step k: 0 none, 1 passed, 2 here, 3.. ahead."""
    if x < 0:
        return 0
    if x < k:
        return 1
    return 2 + min(x - k, 5)


@hot
def offcode(price, bt, sgn):
    """A remembered price in the current coordinates: its tick offset from the same-side best,
    clipped to -16 .. 46 and shifted to 0 .. 62. 63 = no such price."""
    if price <= 0:
        return 63
    off = sgn * (bt - price // TICK)
    if off < -16:
        off = -16
    elif off > 46:
        off = 46
    return off + 16


@hot
def alive(b, slot, add_i):
    """Is `slot` still the order that was added by message `add_i`?"""
    return slot >= 0 and slot_is_live(b, slot) and order_add_i(b, slot) == add_i


@hot
def keep(Z, mask):
    """Switch the contexts in `mask` back on for another symbol with the same hashes."""
    Z[Z_M] = mask


# ----------------------------------------------------------------------------- price
@hot
def gen_price(Z, which, s, opp, tick, sub):
    """Generation only: move a decoded price to the nearest one the book allows.

    Added by the independent check (2026-11-18); never reached when coding or decoding a file.
    The binary code can spell three things that are not a price of this format: a sub-cent
    part of 100..127 (its tree has 128 leaves), a tick outside 1..MAX_TICK, and, for a new
    order (which < 2), a price at or through the opposite best. A new bid is also kept below
    MAX_TICK and a new ask above tick 1, so that the other side always has a legal price
    left: without that, an opposite best at the limit leaves no price that does not lock.
    Sets S_CLAMP when it changes anything. Returns the price.
    """
    clamp = 0
    if sub > 99:
        sub = 99
        clamp = 1
    lo = 1
    hi = MAX_TICK
    if which < 2:
        lo = 1 + s
        hi = MAX_TICK - 1 + s
    if tick < lo:
        tick = lo
        clamp = 1
    elif tick > hi:
        tick = hi
        clamp = 1
    if which < 2 and opp > 0:
        sgn = 1 - 2 * s
        room = opp // TICK - sgn                     # the last tick that does not lock
        if sgn * (room - tick) < 0 and room >= 1 and room <= MAX_TICK:
            tick = room
            clamp = 1
    if clamp:
        Z[S_CLAMP] = 1
    return tick * TICK + sub


@hot
def code_price(T, W, Z, F, st, buf, b, which, t, s, o0, now, old_off, old_cls, mm_cls, mm_len, price_true):
    """The price of an A/F (which 0), the new price of a U (1) or the execution price of a C (2).

    With a same-side best to measure from: optional "same price as the last one?" decisions,
    then join the touch / behind it / improve it. Up to 7 ticks behind is coded tick by tick;
    further away the price is coded as dollars from the best and absolute cents, because
    far prices cluster on round cents and on recently used prices rather than on offsets.
    """
    gen = Z[P_GEN]
    fbase = F_PA + 6 * which
    if which == 0:
        d0, dd, dc, di, dx, ds = D_PA, D_PAD, D_PAC, D_PAI, D_PAX, D_PAS
        cand1 = Z[S_LAP + s]
        cand2 = Z[S_LDP + s]
    else:
        d0, dd, dc, di, dx, ds = D_PU, D_PUD, D_PUC, D_PUI, D_PUX, D_PUS
        cand1 = Z[S_LUP + s]
        cand2 = Z[S_LAP + s]
    sgn = 1 - 2 * s
    best = best_price(b, s)
    opp = best_price(b, 1 - s)
    tick_true = price_true // TICK
    sub_true = price_true % TICK
    t1 = Z[S_T]
    s1 = Z[S_SD]
    if best <= 0:
        # no order on the same side: measure from the opposite best, or send the tick itself
        ctx(Z, 0, 0, 0)
        ctx(Z, 1, 1, hm(t, s))
        begin(Z, fbase + 4, G_PRICE)
        hassub = code_bit(T, W, Z, F, st, buf, dx + 1, 1 if sub_true != 0 else 0)
        if opp > 0:
            v = ac.zigzag(sgn * (opp // TICK - tick_true))
            v = code_gamma(T, W, Z, F, st, buf, dx + 16, v, 6, 4, 31, 0)
            tick = opp // TICK - sgn * ac.unzigzag(v)
        else:
            ctx(Z, 0, 0, 1)
            begin(Z, fbase + 4, G_PRICE)
            tick = code_gamma(T, W, Z, F, st, buf, dx + 16, tick_true, 6, 4, 31, 1)
        sub = 0
        if hassub:
            ctx(Z, 0, 0, 0)
            begin(Z, fbase + 5, G_PRICE)
            sub = code_tree(T, W, Z, F, st, buf, ds, 7, sub_true)
        if gen:                                       # would lock or cross, or is out of range
            return gen_price(Z, which, s, opp, tick, sub)
        return tick * TICK + sub

    bt = best // TICK
    spx = 0
    if opp > 0:
        spx = min(max(sgn * (opp // TICK - bt), 1), 31)
    la_off = offcode(cand1, bt, sgn)
    ld_off = offcode(cand2, bt, sgn)
    la2_off = offcode(Z[S_LAP2 + s], bt, sgn)
    lr_off = offcode(Z[S_LRP + s], bt, sgn)
    nl = n_levels(b, s)
    qo = min(level_count(b, s, 0), 15)
    vo = min(bitlen(level_size(b, s, 0)), 15)
    vp = 0
    if opp > 0:
        vp = min(bitlen(level_size(b, 1 - s, 0)), 15)
    g1o = 0
    bm = 0                                   # which of the offsets 1..6 already hold a level
    for k in range(1, min(nl, 7)):
        o = sgn * (bt - level_price(b, s, k) // TICK)
        if k == 1:
            g1o = min(o, 15)
        if o <= 6:
            bm |= 1 << (o - 1)
        else:
            break
    szb = level_size(b, s, 0)
    szo = level_size(b, 1 - s, 0) if opp > 0 else 0
    imbo = (szb * 8) // (szb + szo + 1)
    tc1 = Z[S_TC]
    sig1 = Z[S_SIG]
    sig2 = Z[S_SIG + 1]
    lc1 = Z[S_LC]
    oq = min(o0, 31)
    act = min(Z[S_EMAF] >> 9, 23)
    same1 = 1 if s == s1 else 0
    since_ld = min(bitlen(now - Z[S_TS_LD]), 40) >> 1
    ctx(Z, 0, 0, 0)
    ctx(Z, 1, 1, hm(t, s))
    ctx(Z, 2, 1, hm(t, oq))
    ctx(Z, 3, 2, hm(t, la_off))
    ctx(Z, 4, 2, hm(hm(t, ld_off), t1))
    ctx(Z, 5, 2, hm(hm(t, la_off), la2_off))
    ctx(Z, 6, 2, hm(hm(hm(t, t1), same1), lc1))
    ctx(Z, 7, 2, hm(hm(t, sig1), sig2))
    ctx(Z, 8, 2, hm(hm(hm(t, la_off), ld_off), 1 if s == Z[S_LDSIDE] else 0))
    ctx(Z, 9, 2, hm(hm(hm(t, oq >> 1), t1), min(la_off, 24)))
    ctx(Z, 10, 2, hm(hm(t, lr_off), la_off))
    ctx(Z, 11, 3, hm(t, spx))
    ctx(Z, 12, 3, hm(hm(t, spx), g1o))
    ctx(Z, 13, 3, hm(hm(hm(t, spx), tc1), same1))
    ctx(Z, 14, 3, hm(hm(t, min(spx, 7)), bt % 10))
    ctx(Z, 15, 3, hm(hm(hm(t, min(spx, 7)), vo), vp >> 2))
    ctx(Z, 16, 3, hm(hm(t, bm), min(spx, 3)))
    ctx(Z, 17, 3, hm(hm(t, imbo), min(spx, 7)))
    ctx(Z, 18, 4, hm(hm(t, min(spx, 3)), qo))
    ctx(Z, 19, 5, hm(hm(t, act), min(spx, 7)))
    ctx(Z, 20, 3, hm(hm(t, old_off), spx))
    ctx(Z, 21, 4, hm(hm(t, old_off), old_cls))
    ctx(Z, 22, 2, hm(hm(t, old_off), la_off))
    ctx(Z, 23, 2, hm(hm(t, ld_off), since_ld))
    ctx(Z, 24, 2, hm(hm(t, la_off), (2 if s == Z[S_LASIDE] else 0) + (1 if o0 == 0 else 0)))
    ctx(Z, 25, 6, hm(hm(t, mm_cls), mm_len))
    sel(Z, 2, hm(t, min(la_off, 24)), hm(t * 2 + same1, lc1), hm(t, la_off))
    begin(Z, fbase, G_PRICE)

    if which < 2 and Z[P_HITS]:
        # "the same price as the last add / the last removal on this side?" A remembered price
        # that would now lock or cross the other side is not offered (no real order does that;
        # if one ever did, the general path below still codes it), so a generated order cannot
        # cross the book through this shortcut.
        ot = opp // TICK
        if cand1 > 0 and (opp <= 0 or sgn * (ot - cand1 // TICK) >= 1):
            if code_bit(T, W, Z, F, st, buf, d0 + 1, 1 if price_true == cand1 else 0):
                return cand1
        if cand2 > 0 and cand2 != cand1 and (opp <= 0 or sgn * (ot - cand2 // TICK) >= 1):
            if code_bit(T, W, Z, F, st, buf, d0 + 2, 1 if price_true == cand2 else 0):
                return cand2
    hassub = code_bit(T, W, Z, F, st, buf, d0 + 15, 1 if sub_true != 0 else 0)
    off_true = sgn * (bt - tick_true)
    tick = bt
    if not code_bit(T, W, Z, F, st, buf, d0 + 3, 1 if off_true == 0 else 0):
        if code_bit(T, W, Z, F, st, buf, d0 + 4, 1 if off_true > 0 else 0):
            m = -1
            for q in range(7):
                if code_bit(T, W, Z, F, st, buf, d0 + 5 + q, 1 if off_true - 1 == q else 0):
                    m = q
                    break
            if m >= 0:
                tick = bt - sgn * (m + 1)
            else:
                # far behind the touch: dollars from the best, then absolute cents
                dol_b = bt // 100
                la_t = cand1 // TICK
                ld_t = cand2 // TICK
                lad = min(abs(la_t // 100 - dol_b), 15) if cand1 > 0 else 16
                ldd = min(abs(ld_t // 100 - dol_b), 15) if cand2 > 0 else 16
                lac = la_t % 100 if cand1 > 0 else 100
                ldc = ld_t % 100 if cand2 > 0 else 100
                la2c = (Z[S_LAP2 + s] // TICK) % 100 if Z[S_LAP2 + s] > 0 else 100
                ctx(Z, 0, 0, 0)
                ctx(Z, 1, 1, hm(t, s))
                ctx(Z, 2, 2, hm(t, lad))
                ctx(Z, 3, 2, hm(hm(t, ldd), lad))
                ctx(Z, 4, 3, hm(t, (bt % 100) // 10))
                ctx(Z, 5, 3, hm(hm(t, min(bitlen(nl), 10)), (bt % 100) // 25))
                sel(Z, 2, t, hm(t, lad), hm(t, lad))
                begin(Z, fbase + 1, G_PRICE)
                d_true = abs(tick_true // 100 - dol_b)
                dl = -1
                for q in range(4):
                    if code_bit(T, W, Z, F, st, buf, dd + 1 + q, 1 if d_true == q else 0):
                        dl = q
                        break
                if dl < 0:
                    dl = 4 + code_gamma(T, W, Z, F, st, buf, dd + 16, d_true - 4, 5, 4, 15, 0)
                dq = min(dl, 7)
                ctx(Z, 0, 0, 0)
                ctx(Z, 1, 1, hm(t, dq))
                ctx(Z, 2, 2, hm(t, lac))
                ctx(Z, 3, 2, hm(t, ldc))
                ctx(Z, 4, 2, hm(hm(t, lac), dq * 2 + (1 if lad == dl else 0)))
                ctx(Z, 5, 3, hm(hm(t, bt % 100), min(dl, 3)))
                ctx(Z, 6, 2, hm(t, la2c))
                ctx(Z, 7, 1, hm(hm(t, s), dq))
                ctx(Z, 8, 2, hm(hm(t, ldc), dq * 2 + (1 if ldd == dl else 0)))
                sel(Z, 2, hm(t, dq), hm(t, lac), hm(t, lac))
                begin(Z, fbase + 2, G_PRICE)
                cents = code_tree(T, W, Z, F, st, buf, dc, 7, tick_true % 100)
                tick = (dol_b - sgn * dl) * 100 + cents
                if gen and (sgn * (bt - tick) < 8 or tick < 1):
                    tick = max(bt - sgn * 8, 1)
                    Z[S_CLAMP] = 1
        else:
            m = -1
            for q in range(3):
                if code_bit(T, W, Z, F, st, buf, d0 + 12 + q, 1 if -off_true - 1 == q else 0):
                    m = q
                    break
            if m < 0:
                ctx(Z, 0, 0, 0)
                ctx(Z, 1, 1, hm(t, s))
                ctx(Z, 2, 3, hm(t, spx))
                ctx(Z, 3, 2, hm(t, la_off))
                ctx(Z, 4, 3, hm(hm(t, spx), bt % 10))
                sel(Z, 2, t, hm(t, la_off), hm(t, la_off))
                begin(Z, fbase + 3, G_PRICE)
                m = 3 + code_gamma(T, W, Z, F, st, buf, di, -off_true - 4, 5, 4, 15, 0)
            tick = bt + sgn * (m + 1)
            if gen and which < 2 and opp > 0 and sgn * (opp // TICK - tick) < 1:
                tick = opp // TICK - sgn              # would lock or cross: one tick inside
                if sgn * (bt - tick) > 0:
                    tick = bt
                Z[S_CLAMP] = 1
    sub = 0
    if hassub:
        ctx(Z, 0, 0, 0)
        sel(Z, 0, 0, 0, 0)
        begin(Z, fbase + 5, G_PRICE)
        sub = code_tree(T, W, Z, F, st, buf, ds, 7, sub_true)
    if gen:
        return gen_price(Z, which, s, opp, tick, sub)
    return tick * TICK + sub


# ----------------------------------------------------------------------------- sizes
@hot
def code_size(T, W, Z, F, st, buf, which, t, s, pc, o0, now, spx, lvol, lcnt, backsz, old_rem, mm_zc,
              mm_len, size_true):
    """Shares of an A/F (which 0) or the new shares of a U (which 1).

    U first asks "same as before?". Then: exactly 100? a round lot (200, 300, ... coded as a
    count of lots)? otherwise any number, with every value below 128 a symbol of its own.
    """
    if which == 0:
        fb, d0, dl, do = F_SZA, D_SZA, D_SZAL, D_SZAO
    else:
        fb, d0, dl, do = F_SZU, D_SZU, D_SZUL, D_SZUO
    t1 = Z[S_T]
    las = Z[S_LAS + s]
    lasz = Z[S_LASZ]
    lds = Z[S_LDS + s]
    ldsz = Z[S_LDSZ]
    oq = min(o0, 31)
    act = min(Z[S_EMAF] >> 9, 23)
    tod = min(Z[S_TS] // 3600000000000, 23)
    ctx(Z, 0, 0, 0)
    ctx(Z, 1, 1, hm(t, s))
    ctx(Z, 2, 1, hm(hm(t, s), pc))
    ctx(Z, 3, 1, hm(hm(t, oq >> 1), pc))
    ctx(Z, 4, 2, hm(t, las))
    ctx(Z, 5, 2, hm(t, Z[S_LAS + 1 - s]))
    ctx(Z, 6, 2, hm(hm(t, lds), 1 if s == Z[S_LDSIDE] else 0))
    ctx(Z, 7, 2, hm(hm(t, ldsz), t1))
    ctx(Z, 8, 2, hm(hm(t, lasz), t1))
    ctx(Z, 9, 2, hm(hm(t, las), Z[S_LAS2 + s]))
    ctx(Z, 10, 2, hm(hm(hm(t, Z[S_SIG]), Z[S_ZC1]), pc))
    ctx(Z, 11, 2, hm(hm(t, oq), lasz))
    ctx(Z, 12, 3, hm(hm(hm(t, min(spx, 7)), pc), s))
    ctx(Z, 13, 3, hm(hm(t, lvol), pc))
    ctx(Z, 14, 4, hm(hm(t, min(lcnt, 7)), pc))
    ctx(Z, 15, 4, hm(hm(t, backsz), pc))
    ctx(Z, 16, 5, hm(hm(t, act), pc))
    ctx(Z, 17, 5, hm(t, tod))
    ctx(Z, 18, 1, hm(hm(t, old_rem), pc))
    ctx(Z, 19, 2, hm(hm(t, ldsz), lasz))
    ctx(Z, 20, 2, hm(hm(t, ldsz), min(bitlen(now - Z[S_TS_LD]), 40) >> 1))
    ctx(Z, 21, 2, hm(hm(hm(t, las), lasz), ldsz))
    ctx(Z, 22, 6, hm(hm(t, mm_zc), mm_len))
    sel(Z, 2, hm(t, pc), hm(t, zc(las)), hm(t, zc(lasz) * 8 + pc))
    mask = Z[Z_M]
    begin(Z, fb, G_SIZE)
    if which == 1:
        if code_bit(T, W, Z, F, st, buf, d0 + 1, 1 if size_true == old_rem else 0):
            return old_rem
    if code_bit(T, W, Z, F, st, buf, d0 + 2, 1 if size_true == 100 else 0):
        return 100
    if code_bit(T, W, Z, F, st, buf, d0 + 3, 1 if size_true % 100 == 0 else 0):
        q = -1
        for k in range(6):
            if code_bit(T, W, Z, F, st, buf, d0 + 4 + k, 1 if size_true // 100 - 2 == k else 0):
                q = k
                break
        if q < 0:
            keep(Z, mask)
            begin(Z, fb + 1, G_SIZE)
            q = 6 + code_gamma(T, W, Z, F, st, buf, dl, size_true // 100 - 8, 5, 4, 15, 0)
        size = (q + 2) * 100
    else:
        keep(Z, mask)
        begin(Z, fb + 2, G_SIZE)
        size = 1 + code_gamma(T, W, Z, F, st, buf, do, size_true - 1, 5, 6, 12, 0)
    if Z[P_GEN] and size > 999999:
        size = 999999
        Z[S_CLAMP] = 1
    return size


@hot
def code_exec_size(T, W, Z, F, st, buf, t, s, o0, spx, rem, qlen, oa, size_true):
    """Shares of an E or C: "the whole order?", else the number."""
    t1 = Z[S_T]
    z0 = 1 if o0 == 0 else 0
    ctx(Z, 0, 0, 0)
    ctx(Z, 1, 1, t)
    ctx(Z, 2, 1, hm(t, min(o0, 31)))
    ctx(Z, 3, 2, hm(hm(t, t1), z0))
    ctx(Z, 4, 2, hm(hm(t, Z[S_LEF]), z0 * 2 + (1 if s == Z[S_LEXS] else 0)))
    ctx(Z, 5, 4, hm(t, rem))
    ctx(Z, 6, 4, hm(hm(t, zc(rem)), min(qlen, 7)))
    ctx(Z, 7, 3, hm(hm(t, min(spx, 7)), min(bitlen(level_size_safe(Z, s)), 15)))
    ctx(Z, 8, 4, hm(hm(t, oa), zc(rem)))
    ctx(Z, 9, 2, hm(t, Z[S_LES]))
    ctx(Z, 10, 5, hm(t, min(Z[S_EMAF] >> 9, 23)))
    ctx(Z, 11, 4, hm(hm(t, rem), Z[S_LES]))
    sel(Z, 2, hm(t, z0), hm(t, Z[S_LEF]), hm(t, z0 * 2 + Z[S_LEF]))
    mask = Z[Z_M]
    begin(Z, F_SZE, G_SIZE)
    if rem == 1:
        return 1
    if code_bit(T, W, Z, F, st, buf, D_SZE + 1, 1 if size_true == rem else 0):
        return rem
    keep(Z, mask)
    begin(Z, F_SZEP, G_SIZE)
    size = 1 + code_gamma(T, W, Z, F, st, buf, D_SZEP, size_true - 1, 5, 6, 12, 0)
    if Z[P_GEN] and size >= rem:
        size = rem - 1
        Z[S_CLAMP] = 1
    return size


@hot
def level_size_safe(Z, s):
    """Touch volume of side s as stored at the start of the message (see run())."""
    return Z[S_TOUCHSZ + s]


@hot
def code_cancel_size(T, W, Z, F, st, buf, t, rem, lvcl, oa, size_true):
    """Shares taken off by an X (partial cancel)."""
    ctx(Z, 0, 0, 0)
    ctx(Z, 1, 2, Z[S_T])
    ctx(Z, 2, 4, rem)
    ctx(Z, 3, 4, hm(zc(rem), lvcl))
    ctx(Z, 4, 4, hm(rem % 100, min(rem // 100, 20)))
    ctx(Z, 5, 2, Z[S_LXS])
    ctx(Z, 6, 4, oa)
    ctx(Z, 7, 4, hm(rem, Z[S_LXS]))
    sel(Z, 4, zc(rem), 0, zc(rem))
    begin(Z, F_SZX, G_SIZE)
    size = 1 + code_gamma(T, W, Z, F, st, buf, D_SZX, size_true - 1, 5, 6, 12, 0)
    if Z[P_GEN] and size >= rem:
        size = max(rem - 1, 1)                # an X never empties an order
        Z[S_CLAMP] = 1
    return size


# ----------------------------------------------------------------------------- small fields
@hot
def code_mpid(T, W, Z, F, st, buf, s, pc, mpid_true):
    """MPID of an F: "same as the last one?", else its index in the table of MPIDs seen so far,
    else (index 63) the 32 bits themselves."""
    last = Z[S_LMPID]
    n = Z[S_NMPID]
    ctx(Z, 0, 0, 0)
    ctx(Z, 1, 1, s)
    ctx(Z, 2, 2, last)
    ctx(Z, 3, 1, hm(s, pc))
    sel(Z, 1, s, 0, s)
    begin(Z, F_MPID, G_MISC)
    if n > 0:
        if code_bit(T, W, Z, F, st, buf, D_MPID + 1, 1 if mpid_true == last else 0):
            return last
    idx = 63
    for k in range(n):
        if Z[S_MPIDTAB + k] == mpid_true:
            idx = k
            break
    idx = code_tree(T, W, Z, F, st, buf, D_MPID + 16, 6, idx)
    if idx < n:
        mp = Z[S_MPIDTAB + idx]
    else:
        mp = code_raw(Z, F, st, buf, 32, mpid_true)
        if Z[P_GEN]:
            mp = last if n > 0 else GEN_MPID      # generation: do not invent market participants
            Z[S_CLAMP] = 1
        if n < 63 and (n == 0 or not Z[P_GEN]):
            Z[S_MPIDTAB + n] = mp
            Z[S_NMPID] = n + 1
    Z[S_LMPID] = mp
    return mp


@hot
def code_id(T, W, Z, F, st, buf, t, o0, id_true):
    """Track A: the id of a new order. Ids of one symbol grow in steps of 4 that count the
    orders of the whole market in between, except for old ids shown just after the open."""
    maxid = Z[S_MAXID]
    if maxid == 0:
        begin(Z, F_ID, G_ID)
        nid = code_raw(Z, F, st, buf, 62, id_true)
        Z[S_MAXID] = nid
        return nid
    t1 = Z[S_T]
    oq = min(o0, 40)
    lgb = Z[S_LGAPB]
    act = min(Z[S_EMAF] >> 9, 23)
    tod = min(Z[S_TS] // 900000000000, 95)
    inburst = 1 if (Z[S_TS] >= 34200000000000 and Z[S_TS] < 34245000000000) else 0
    ctx(Z, 0, 0, 0)
    ctx(Z, 1, 1, t)
    ctx(Z, 2, 5, inburst)
    ctx(Z, 3, 1, hm(t, 1 if o0 == 0 else 0))
    ctx(Z, 4, 2, hm(inburst, 1 if Z[S_LASTOLD] == -1 else 0))
    ctx(Z, 5, 2, hm(hm(t1, t), inburst))
    sel(Z, 1, t, 0, t)
    begin(Z, F_ID, G_ID)
    if code_bit(T, W, Z, F, st, buf, D_ID + 1, 1 if id_true > maxid else 0):
        d = id_true - maxid
        div4 = code_bit(T, W, Z, F, st, buf, D_ID + 2, 1 if d % 4 == 0 else 0)
        v = d // 4 - 1 if div4 else d - 1
        ctx(Z, 0, 0, 0)
        ctx(Z, 1, 1, oq)
        ctx(Z, 2, 1, hm(oq, t))
        ctx(Z, 3, 2, hm(oq, lgb))
        ctx(Z, 4, 2, lgb)
        ctx(Z, 5, 5, hm(oq, act))
        ctx(Z, 6, 5, hm(oq, tod))
        ctx(Z, 7, 2, hm(hm(oq, t), t1))
        ctx(Z, 8, 2, hm(oq, Z[S_RUN0]))
        ctx(Z, 9, 5, hm(hm(oq >> 1, tod), lgb >> 1))
        sel(Z, 1, oq, hm(oq, t), oq)
        begin(Z, F_IDG, G_ID)
        v = code_gamma(T, W, Z, F, st, buf, D_IDG, v, 6, 4, 31, 1)
        Z[S_LGAPB] = bitlen(v + 1)
        nid = maxid + (4 * (v + 1) if div4 else v + 1)
        Z[S_MAXID] = nid
        Z[S_LASTOLD] = -1
        return nid
    # an id below the running maximum: measured from the previous such id when there is one
    lastold = Z[S_LASTOLD]
    ref = lastold if lastold > 0 else maxid
    d = id_true - ref
    neg = code_bit(T, W, Z, F, st, buf, D_ID + 3, 1 if d < 0 else 0)
    a = -d if neg else d
    div4 = code_bit(T, W, Z, F, st, buf, D_ID + 4, 1 if a % 4 == 0 else 0)
    v = a // 4 if div4 else a
    ctx(Z, 0, 0, 0)
    ctx(Z, 1, 1, neg)
    ctx(Z, 2, 2, hm(neg, 1 if lastold > 0 else 0))
    ctx(Z, 3, 1, hm(neg, t))
    sel(Z, 1, neg, 0, neg)
    begin(Z, F_IDO, G_ID)
    v = code_gamma(T, W, Z, F, st, buf, D_IDO, v, 6, 4, 31, 1)
    a = 4 * v if div4 else v
    nid = ref - a if neg else ref + a
    Z[S_LASTOLD] = nid
    return nid


# ----------------------------------------------------------------------------- the kernel
@alloc
def run(n, b, om, aux, T, W, Z, F, buf, ts, typ, side, price, size, remaining, printable, oid,
        old_oid, mpid, bits):
    """Code n messages. Returns (book, per-slot order flags, status, bytes).

    Mode (Z[P_MODE]): 0 count bits, 1 encode into buf, 2 decode from buf. In modes 0 and 1 the
    stream arrays are read; in mode 2 they are written. bits[k, g] receives the bits spent on
    group g of message k. status is -1 on success, otherwise the index of the message that
    could not be coded or decoded. The book and `om` are returned because they may have grown.
    """
    mode = Z[P_MODE]
    enc = mode != 2
    gen = Z[P_GEN]
    track_a = Z[P_TRACK] == 1
    use_ptr = Z[P_PTR] == 1
    if mode == 2:
        st = ac.new_decoder(buf)
    else:
        st, _ = ac.new_encoder(1)
    i0 = Z[S_I]
    cand = np.empty(8, np.int64)
    for k in range(n):
        i = i0 + k
        ts_prev = Z[S_TS]
        Z[S_CLAMP] = 0

        # ------------------------------------------------ the book before the message
        nb_ = n_levels(b, 0)
        na_ = n_levels(b, 1)
        bbp = best_price(b, 0)
        bap = best_price(b, 1)
        bb = bbp // TICK
        ba = bap // TICK
        sp = 0
        if nb_ > 0 and na_ > 0:
            sp = min(max(ba - bb, 1), 31)
        qb = 0
        qa = 0
        szb = 0
        sza = 0
        if nb_ > 0:
            qb = min(level_count(b, 0, 0), 15)
            szb = level_size(b, 0, 0)
        if na_ > 0:
            qa = min(level_count(b, 1, 0), 15)
            sza = level_size(b, 1, 0)
        Z[S_TOUCHSZ] = szb
        Z[S_TOUCHSZ + 1] = sza
        vb = min(bitlen(szb), 15)
        va = min(bitlen(sza), 15)
        imb = (szb * 8) // (szb + sza + 1)
        live = n_orders(b)

        # ------------------------------------------------ history
        t1 = Z[S_T]
        t2 = Z[S_T + 1]
        t3 = Z[S_T + 2]
        t4 = Z[S_T + 3]
        t5 = Z[S_T + 4]
        t6 = Z[S_T + 5]
        s1 = Z[S_SD]
        s2 = Z[S_SD + 1]
        s3 = Z[S_SD + 2]
        o1 = Z[S_O]
        o2 = Z[S_O + 1]
        o3 = Z[S_O + 2]
        run0 = Z[S_RUN0]
        fr = Z[S_FR]
        lc1 = Z[S_LC]
        zc1 = Z[S_ZC1]
        sig1 = Z[S_SIG]
        sig2 = Z[S_SIG + 1]
        sig3 = Z[S_SIG + 2]
        tc1 = Z[S_TC]
        tc2 = Z[S_TC + 1]
        act = min(Z[S_EMAF] >> 9, 23)
        acts = min(Z[S_EMAS] >> 9, 23)
        tod = min(ts_prev // 900000000000, 95)
        phase = 0
        if ts_prev >= 57600000000000:
            phase = 4
        elif ts_prev >= 57000000000000:
            phase = 3
        elif ts_prev >= 34240000000000:
            phase = 2
        elif ts_prev >= 34200000000000:
            phase = 1
        rec = Z[S_REC_SLOT]
        if not alive(b, rec, Z[S_REC_I]):
            rec = -1
        rec_age = 0
        rec_side = 2
        rec_ns = 63
        if rec >= 0:
            rec_age = 1 + min(bitlen(i - Z[S_REC_I]), 14)
            rec_side = order_side(b, rec)
            rec_ns = bitlen(ts_prev - order_add_ts(b, rec))
        since_add = min(bitlen(ts_prev - max(Z[S_TST + T_A], Z[S_TST + T_U])), 40)
        since_ld0 = min(bitlen(ts_prev - Z[S_TS_LD]), 40)
        # match model: the message that followed the last occurrence of the recent history
        mm_t = 7
        mm_s = 2
        mm_cls = 15
        mm_zc = 7
        mm_o = 63
        mm_len = 0
        if Z[S_MM_PTR] >= 0:
            r = np.int64(aux[A_HIST + (Z[S_MM_PTR] & (MMSZ - 1))])
            mm_t = r & 7
            mm_s = (r >> 3) & 1
            mm_cls = (r >> 4) & 15
            mm_zc = (r >> 8) & 7
            mm_o = r >> 11
            mm_len = 1 + min(Z[S_MM_LEN], 14)
        since_exec = min(bitlen(ts_prev - Z[S_TST + T_E]), 40)

        # ------------------------------------------------ type
        t = np.int64(typ[k]) if enc else 0
        ctx(Z, 0, 0, 0)
        ctx(Z, 1, 2, t1)
        ctx(Z, 2, 2, hm(t1, t2))
        ctx(Z, 3, 2, hm(hm(t1, t2), t3))
        ctx(Z, 4, 2, hm(hm(hm(t1, t2), t3), t4 * 2 + (1 if s1 == s2 else 0)))
        ctx(Z, 5, 2, sig1)
        ctx(Z, 6, 2, hm(sig1, sig2))
        ctx(Z, 7, 2, hm(o1, t1))
        ctx(Z, 8, 2, hm(hm(run0, fr), t1))
        ctx(Z, 9, 2, hm(hm(sig1, zc1), o1 >> 2))
        ctx(Z, 10, 2, hm(since_exec, t1))
        ctx(Z, 11, 2, hm(hm(o1 >> 1, o2 >> 1), t1))
        ctx(Z, 12, 3, hm(sp, t1))
        ctx(Z, 13, 3, hm(hm(imb, t1), s1))
        ctx(Z, 14, 3, hm(hm(tc1, tc2), t1))
        ctx(Z, 15, 3, hm(hm(sp, vb >> 1), va >> 1))
        ctx(Z, 16, 4, hm(hm(min(qb, 7), min(qa, 7)), t1))
        ctx(Z, 17, 4, hm(hm(rec_age, rec_side), t1))
        ctx(Z, 18, 5, hm(tod, t1))
        ctx(Z, 19, 5, hm(hm(act, acts), t1))
        ctx(Z, 20, 5, hm(hm(phase, t1), t2))
        ctx(Z, 21, 2, hm(hm(sig1, sig2), sig3))
        ctx(Z, 22, 4, hm(hm(Z[S_LREF_HIT], Z[S_LREF_T]), t1))
        ctx(Z, 23, 4, hm(hm(rec_ns, rec_side), t1))
        ctx(Z, 24, 2, hm(hm(hm(hm(hm(t1, t2), t3), t4), t5), t6))
        ctx(Z, 25, 2, hm(hm(since_add >> 1, since_ld0 >> 1), t1))
        ctx(Z, 26, 3, hm(hm(hm(sp, imb), t1), tc1))
        ctx(Z, 27, 6, hm(mm_t, mm_len))
        ctx(Z, 28, 6, hm(hm(mm_t, mm_len), t1))
        sel(Z, 2, t1, hm(t1 * 8 + tc1, sp), hm(t1, t2))
        begin(Z, F_TYPE, G_TYPE)
        if code_bit(T, W, Z, F, st, buf, D_TYPE + 1, 1 if t == T_A else 0):
            t = T_A
        elif live == 0:
            t = T_F                                   # an empty book admits only new orders
        elif code_bit(T, W, Z, F, st, buf, D_TYPE + 2, 1 if t == T_D else 0):
            t = T_D
        elif code_bit(T, W, Z, F, st, buf, D_TYPE + 3, 1 if t == T_U else 0):
            t = T_U
        elif code_bit(T, W, Z, F, st, buf, D_TYPE + 4, 1 if t == T_E else 0):
            t = T_E
        elif code_bit(T, W, Z, F, st, buf, D_TYPE + 5, 1 if t == T_X else 0):
            t = T_X
        elif code_bit(T, W, Z, F, st, buf, D_TYPE + 6, 1 if t == T_F else 0):
            t = T_F
        else:
            t = T_C

        # ------------------------------------------------ which order (D, X, E, C, U)
        slot = -1
        s = 0
        lvl = 0
        rank = 0
        qlen = 0
        rem = 0
        rp = 0
        oa = 0
        omg = 0
        ofl = 0
        hitp = 0
        jstep = 0
        rlv = 0
        rbc = 0
        a_ref = 0
        if t >= T_D:
            true_slot = -1
            if enc:
                true_slot = book_find(b, old_oid[k] if t == T_U else oid[k])
                if true_slot < 0:
                    return b, om, k, 0
            a_last = Z[S_LREF_A]
            lrt = Z[S_LREF_T]
            lrs = Z[S_LREF_S]
            lrsz = Z[S_LREF_SZ]
            lhit = Z[S_LREF_HIT]
            # pointer candidates: the live orders added just after / before the order the
            # previous reference was about, and the most recent add
            c0 = -1
            c1 = -1
            c2 = -1
            if use_ptr:
                for d in range(1, 9):
                    j = a_last + d
                    if j >= i:
                        break
                    cs = np.int64(aux[j & (RING - 1)])
                    if alive(b, cs, j):
                        if c0 < 0:
                            c0 = cs
                        else:
                            c1 = cs
                            break
                for d in range(1, 5):
                    j = a_last - d
                    if j < 0:
                        break
                    cs = np.int64(aux[j & (RING - 1)])
                    if alive(b, cs, j):
                        c2 = cs
                        break
                cand[0] = c0
                cand[1] = c1
                cand[2] = c2
                cand[3] = rec
                cand[4] = -1
                cand[5] = -1
                nc = 4
                for d in range(1, 25):                  # two more recent adds that are still live
                    j = i - d
                    if j < 0 or nc >= 6:
                        break
                    cs = np.int64(aux[j & (RING - 1)])
                    if cs != rec and alive(b, cs, j):
                        cand[nc] = cs
                        nc += 1
                for q in range(6):
                    cs = cand[q]
                    for q2 in range(q):
                        if cand[q2] == cs:
                            cs = -1
                    if cs < 0:
                        continue
                    cside = order_side(b, cs)
                    clev = order_level(b, cs)
                    cr, cq = order_rank(b, cs)
                    cai = order_add_i(b, cs)
                    cam = bitlen(i - cai)
                    can = bitlen(ts_prev - order_add_ts(b, cs))
                    dcode = min(max(cai - a_last, -5), 9) + 5
                    csz = order_rem(b, cs)
                    cfl = np.int64(om[cs]) & 15
                    ctx(Z, 0, 0, 0)
                    ctx(Z, 1, 1, t)
                    ctx(Z, 2, 2, hm(t, t1))
                    ctx(Z, 3, 2, hm(hm(t, lrt), t1))
                    ctx(Z, 4, 4, hm(t, dcode))
                    ctx(Z, 5, 4, hm(t, cam))
                    ctx(Z, 6, 4, hm(t, can))
                    ctx(Z, 7, 4, hm(hm(hm(t, 1 if cside == lrs else 0), lvc(clev)), min(cq - 1 - cr, 3)))
                    ctx(Z, 8, 4, hm(hm(hm(t, lrt), dcode), cfl))
                    ctx(Z, 9, 4, hm(hm(hm(t, t1), o1), dcode))
                    ctx(Z, 10, 4, hm(hm(t, 1 if csz == lrsz else 0), zc(csz)))
                    ctx(Z, 11, 4, hm(hm(t, lrt), lhit))
                    ctx(Z, 12, 5, hm(t, act))
                    ctx(Z, 13, 4, hm(hm(hm(t, 1 if clev == 0 else 0), tc1), cam >> 1))
                    ctx(Z, 14, 4, hm(hm(t, can), o1))
                    ctx(Z, 15, 4, hm(hm(t, min(i - cai, 30)), q))
                    ctx(Z, 16, 4, hm(hm(hm(t, can), lvc(clev)), 1 if cq - 1 - cr == 0 else 0))
                    sel(Z, 4, t, hm(lrt * 8 + lhit, dcode), hm(t, dcode))
                    begin(Z, F_PTR, G_REF)
                    if code_bit(T, W, Z, F, st, buf, D_PTR + 1 + q, 1 if true_slot == cs else 0):
                        slot = cs
                        hitp = q + 1
                        s = cside
                        lvl = clev
                        rank = cr
                        qlen = cq
                        break
            if slot < 0:
                s_true = 0
                lvl_true = 0
                rk_true = 0
                ql_true = 0
                if enc:
                    s_true = order_side(b, true_slot)
                    lvl_true = order_level(b, true_slot)
                    rk_true, ql_true = order_rank(b, true_slot)
                # ---- side of the resting order
                if nb_ == 0:
                    s = 1
                elif na_ == 0:
                    s = 0
                else:
                    c0s = order_side(b, c0) if c0 >= 0 else 2
                    c2s = order_side(b, c2) if c2 >= 0 else 2
                    ctx(Z, 0, 0, 0)
                    ctx(Z, 1, 1, t)
                    ctx(Z, 2, 2, hm(hm(t, t1), s1))
                    ctx(Z, 3, 2, hm(hm(hm(t, s1), s2), s3))
                    ctx(Z, 4, 2, hm(hm(t, sig1), sig2))
                    ctx(Z, 5, 2, hm(hm(t, Z[S_LRS + t]), Z[S_LASIDE]))
                    ctx(Z, 6, 2, hm(hm(hm(t, o1), s1), t1))
                    ctx(Z, 7, 2, hm(hm(t, Z[S_LEXS]), since_exec))
                    ctx(Z, 8, 3, hm(t, imb))
                    ctx(Z, 9, 3, hm(hm(hm(t, tc1), s1), sp))
                    ctx(Z, 10, 3, hm(hm(t, vb >> 1), va >> 1))
                    ctx(Z, 11, 4, hm(hm(t, min(qb, 7)), min(qa, 7)))
                    ctx(Z, 12, 4, hm(hm(hm(t, c0s), c2s), rec_side))
                    ctx(Z, 13, 4, hm(hm(hm(t, rec_side), rec_age), t1))
                    ctx(Z, 14, 5, hm(hm(t, act), s1))
                    ctx(Z, 15, 2, hm(hm(t, Z[S_LDSIDE]), Z[S_LASIDE]))
                    ctx(Z, 16, 6, hm(hm(hm(t, mm_s), mm_len), mm_t))
                    sel(Z, 2, hm(t, t1 * 2 + s1), hm(t * 8 + tc1, imb), hm(t, s1))
                    begin(Z, F_RSIDE, G_REF)
                    s = code_bit(T, W, Z, F, st, buf, D_RSIDE + 1, s_true)
                # ---- level: one decision per level from the touch outwards, then a number
                nlev = n_levels(b, s)
                bests = best_price(b, s)
                la_lev = level_index(b, s, Z[S_LAP + s]) if Z[S_LAP + s] > 0 else -1
                ld_lev = level_index(b, s, Z[S_LDP + s]) if Z[S_LDP + s] > 0 else -1
                c0lev = -1
                if c0 >= 0 and order_side(b, c0) == s:
                    c0lev = order_level(b, c0)
                reclev = -1
                if rec >= 0 and rec_side == s:
                    reclev = order_level(b, rec)
                lrl = Z[S_LRL + t * 2 + s]
                same1 = 1 if s == s1 else 0
                lvl = -1
                for kk in range(8):
                    if kk == nlev - 1:
                        lvl = kk
                        break
                    pk = level_price(b, s, kk)
                    offk = min(abs(bests - pk) // TICK, 31)
                    cntk = level_count(b, s, kk)
                    volk = min(bitlen(level_size(b, s, kk)), 15)
                    gapk = min(abs(pk - level_price(b, s, kk + 1)) // TICK, 15)
                    tail = b[b[M_LEV + s] + LW * (b[s] - 1 - kk) + L_TAIL]
                    tam = bitlen(i - order_add_i(b, tail))
                    tan = bitlen(ts_prev - order_add_ts(b, tail))
                    tsz = order_rem(b, tail)
                    ctx(Z, 0, 0, 0)
                    ctx(Z, 1, 1, hm(t, s))
                    ctx(Z, 2, 2, hm(hm(hm(t, t1), same1), lc1))
                    ctx(Z, 3, 2, hm(t, rel(lrl, kk)))
                    ctx(Z, 4, 2, hm(hm(t, rel(la_lev, kk)), rel(ld_lev, kk)))
                    ctx(Z, 5, 2, hm(hm(t, sig1), sig2))
                    ctx(Z, 6, 2, hm(hm(t, o1), t1))
                    ctx(Z, 7, 3, hm(hm(t, offk), sp))
                    ctx(Z, 8, 3, hm(t, volk))
                    ctx(Z, 9, 3, hm(hm(t, gapk), min(offk, 7)))
                    ctx(Z, 10, 3, hm(hm(t, tc1), same1))
                    ctx(Z, 11, 3, hm(hm(t, s), imb))
                    ctx(Z, 12, 4, hm(t, min(cntk, 31)))
                    ctx(Z, 13, 4, hm(t, tam))
                    ctx(Z, 14, 4, hm(hm(t, tan), min(cntk, 3)))
                    ctx(Z, 15, 4, hm(hm(t, rel(c0lev, kk)), rel(reclev, kk)))
                    ctx(Z, 16, 4, hm(hm(hm(t, zc(tsz)), 1 if cntk == 1 else 0), 1 if tail == rec else 0))
                    ctx(Z, 17, 5, hm(t, act))
                    ctx(Z, 18, 4, hm(hm(t, tan), o1))
                    sel(Z, 2, t, hm(t * 2 + same1, lc1), hm(t, rel(lrl, kk)))
                    begin(Z, F_LEVEL, G_REF)
                    if code_bit(T, W, Z, F, st, buf, D_LEVEL + 1 + kk, 1 if lvl_true == kk else 0):
                        lvl = kk
                        break
                if lvl < 0:
                    ctx(Z, 0, 0, 0)
                    ctx(Z, 1, 1, hm(t, s))
                    ctx(Z, 2, 2, hm(t, min(lrl, 40)))
                    ctx(Z, 3, 3, hm(t, min(bitlen(nlev), 12)))
                    ctx(Z, 4, 4, hm(t, min(c0lev, 40) + 1))
                    ctx(Z, 5, 2, hm(t, min(la_lev, 40) + 1))
                    ctx(Z, 6, 2, hm(t, min(ld_lev, 40) + 1))
                    ctx(Z, 7, 4, hm(t, min(reclev, 40) + 1))
                    sel(Z, 2, t, hm(t, min(lrl, 40)), hm(t, min(lrl, 40)))
                    begin(Z, F_LEVT, G_REF)
                    lvl = 8 + code_gamma(T, W, Z, F, st, buf, D_LEVT, lvl_true - 8, 5, 4, 15, 0)
                    if lvl >= nlev:
                        if not gen:
                            return b, om, k, 0
                        lvl = nlev - 1
                        Z[S_CLAMP] = 1
                # ---- place in the queue: from the back for D X U, from the front for E C
                qlen = level_count(b, s, lvl)
                front = t == T_E or t == T_C
                j_true = rk_true if front else ql_true - 1 - rk_true
                rec0 = b[b[M_LEV + s] + LW * (b[s] - 1 - lvl) + (L_HEAD if front else L_TAIL)]
                lvcl = lvc(lvl)
                lvol = min(bitlen(level_size(b, s, lvl)), 15)
                loff = min(abs(bests - level_price(b, s, lvl)) // TICK, 7)
                lrr = Z[S_LRR + t]
                cs = rec0
                jj = -1
                for q in range(6):
                    if q == qlen - 1:
                        jj = q
                        break
                    cai = order_add_i(b, cs)
                    cam = bitlen(i - cai)
                    can = bitlen(ts_prev - order_add_ts(b, cs))
                    csz = order_rem(b, cs)
                    cfl = np.int64(om[cs]) & 15
                    dcode = min(max(cai - a_last, -5), 9) + 5
                    ctx(Z, 0, 0, 0)
                    ctx(Z, 1, 1, hm(t, lvcl))
                    ctx(Z, 2, 2, hm(hm(hm(t, t1), lc1), same1))
                    ctx(Z, 3, 2, hm(hm(t, lrr), lvcl))
                    ctx(Z, 4, 2, hm(hm(t, o1), t1))
                    ctx(Z, 5, 3, hm(hm(t, lvol), loff))
                    ctx(Z, 6, 4, hm(hm(t, min(qlen, 31)), lvcl))
                    ctx(Z, 7, 4, hm(t, cam))
                    ctx(Z, 8, 4, hm(hm(t, can), lvcl))
                    ctx(Z, 9, 4, hm(hm(hm(t, zc(csz)), 1 if csz == lrsz else 0), cfl))
                    ctx(Z, 10, 4, hm(hm(hm(t, 1 if cs == rec else 0), 1 if cs == c0 else 0), dcode))
                    ctx(Z, 11, 4, hm(t, min(qlen - q, 15)))
                    ctx(Z, 12, 4, hm(hm(t, can), o1))
                    ctx(Z, 13, 5, hm(hm(t, act), lvcl))
                    ctx(Z, 14, 4, hm(hm(t, csz), lvcl))
                    sel(Z, 2, hm(t, lvcl), hm(t, lrr), hm(t, lvcl))
                    begin(Z, F_RANK, G_REF)
                    if code_bit(T, W, Z, F, st, buf, D_RANK + 1 + q, 1 if j_true == q else 0):
                        jj = q
                        break
                    cs = b[HDR + OW * cs + (O_NEXT if front else O_PREV)]
                if jj < 0:
                    ctx(Z, 0, 0, 0)
                    ctx(Z, 1, 1, hm(t, lvcl))
                    ctx(Z, 2, 4, hm(t, min(bitlen(qlen), 12)))
                    ctx(Z, 3, 4, hm(hm(t, min(qlen, 40)), lvcl))
                    ctx(Z, 4, 2, hm(t, lrr))
                    sel(Z, 1, t, hm(t, lvcl), hm(t, lvcl))
                    begin(Z, F_RANKT, G_REF)
                    jj = 6 + code_gamma(T, W, Z, F, st, buf, D_RANKT, j_true - 6, 5, 4, 15, 0)
                    if jj >= qlen:
                        if not gen:
                            return b, om, k, 0
                        jj = qlen - 1
                        Z[S_CLAMP] = 1
                jstep = min(jj, 7)
                rank = jj if front else qlen - 1 - jj
                slot = order_at_level(b, s, lvl, rank)
            if slot < 0 or (enc and slot != true_slot):
                return b, om, k, 0
            rem = order_rem(b, slot)
            rp = order_price(b, slot)
            a_ref = order_add_i(b, slot)
            oa = bitlen(ts_prev - order_add_ts(b, slot))
            omg = bitlen(i - a_ref)
            ofl = np.int64(om[slot]) & 15
            rlv = lvc(lvl)
            rbc = min(qlen - 1 - rank, 3)

        # ------------------------------------------------ time gap
        dt_true = (ts[k] - ts_prev) if enc else 0
        if dt_true < 0:
            return b, om, k, 0
        sref = 2
        if t >= T_D:
            sref = 1 if s == s1 else 0
        subsec = bitlen(1000000000 - ts_prev % 1000000000)
        round_code = 0                             # time left until the order's age is a round number
        if t >= T_D:
            age = ts_prev - order_add_ts(b, slot)
            for q in range(8):
                if age < ROUND_NS[q]:
                    round_code = 1 + q * 32 + min(bitlen(ROUND_NS[q] - age), 31)
                    break
        ctx(Z, 0, 0, 0)
        ctx(Z, 1, 1, t)
        ctx(Z, 2, 1, hm(hm(t, rlv), rbc))
        ctx(Z, 3, 2, hm(t, t1))
        ctx(Z, 4, 2, hm(t, o1))
        ctx(Z, 5, 2, hm(hm(t, o1), o2))
        ctx(Z, 6, 2, hm(hm(hm(t, t1), o1), sref))
        ctx(Z, 7, 2, hm(hm(o1 >> 1, o2 >> 1), o3 >> 1))
        ctx(Z, 8, 2, hm(hm(t, run0), fr))
        ctx(Z, 9, 2, hm(t, min(bitlen(ts_prev - Z[S_TST + t]), 40)))
        ctx(Z, 10, 2, hm(hm(t, sig1), o1))
        ctx(Z, 11, 3, hm(hm(hm(t, tc1), t1), min(bitlen(ts_prev - Z[S_TS_TOUCH]), 40)))
        ctx(Z, 12, 3, hm(hm(t, sp), rlv))
        ctx(Z, 13, 4, hm(t, oa))
        ctx(Z, 14, 4, hm(hm(t, oa), o1))
        ctx(Z, 15, 4, hm(hm(t, oa), omg))
        ctx(Z, 16, 4, hm(hm(hm(t, omg), t1), hitp))
        ctx(Z, 17, 4, hm(hm(hm(t, oa), ofl), rlv))
        ctx(Z, 18, 5, hm(hm(t, act), acts))
        ctx(Z, 19, 5, hm(t, tod))
        ctx(Z, 20, 5, hm(hm(act, o1), t))
        ctx(Z, 21, 6, hm(hm(t, subsec), o1 >> 2))
        ctx(Z, 22, 2, hm(hm(hm(t, t1), t2), o1 >> 1))
        ctx(Z, 23, 2, hm(hm(t, since_ld0), o1 >> 2))
        ctx(Z, 24, 2, hm(hm(t, since_add), o1 >> 2))
        ctx(Z, 25, 6, hm(hm(t, round_code), oa >> 3))
        ctx(Z, 26, 4, hm(hm(t, rec_ns), o1 >> 1))
        ctx(Z, 27, 6, hm(hm(t, mm_o), mm_len))
        ctx(Z, 28, 6, hm(hm(hm(t, mm_o), mm_len), o1 >> 1))
        sel(Z, 2, hm(t, o1 >> 2), hm(t, t1), hm(t, o1))
        begin(Z, F_DT, G_TIME)
        o0 = 0
        dt = 0
        if not code_bit(T, W, Z, F, st, buf, D_DT + 1, 1 if dt_true == 0 else 0):
            oc = code_tree(T, W, Z, F, st, buf, D_DT + 16, 6, bitlen(dt_true) - 1)
            if oc > 46:
                if not gen:
                    return b, om, k, 0
                oc = 46
                Z[S_CLAMP] = 1
            ctx(Z, 0, 0, 0)
            ctx(Z, 1, 1, t)
            ctx(Z, 2, 2, hm(t, o1))
            ctx(Z, 3, 4, hm(t, oa))
            ctx(Z, 4, 2, hm(t, t1))
            ctx(Z, 5, 5, act)
            sel(Z, 1, t, 0, t)
            begin(Z, F_DTM, G_TIME)
            k4 = min(oc, Z[P_MANT])
            node = 1
            for q in range(k4):
                bit = (dt_true >> (oc - 1 - q)) & 1
                node = 2 * node + code_bit(T, W, Z, F, st, buf, D_DTM + oc * 16 + node, bit)
            rest = oc - k4
            low = code_raw(Z, F, st, buf, rest, dt_true & ((1 << rest) - 1))
            dt = (node << rest) | low
            o0 = oc + 1
        if gen and ts_prev + dt > LAST_NS:
            dt = max(LAST_NS - ts_prev, 0)             # a generated day does not run past midnight
            Z[S_CLAMP] = 1
        now = ts_prev + dt

        # ------------------------------------------------ the rest of the message
        p = 0
        q_sz = 0
        mp = 0
        pr = 1
        nid = 0
        full = 0
        cls = 0
        if t <= T_F:
            s_true = np.int64(side[k]) if enc else 0
            ctx(Z, 0, 0, 0)
            ctx(Z, 1, 1, hm(t, o0))
            ctx(Z, 2, 2, hm(hm(t, t1), s1))
            ctx(Z, 3, 2, hm(hm(hm(s1, s2), s3), t1))
            ctx(Z, 4, 2, hm(hm(t, sig1), sig2))
            ctx(Z, 5, 2, hm(hm(hm(t1, Z[S_LDSIDE]), Z[S_LASIDE]), 1 if o0 == 0 else 0))
            ctx(Z, 6, 2, hm(hm(hm(t, min(o0, 31)), s1), t1))
            ctx(Z, 7, 2, hm(hm(hm(t, Z[S_LDSIDE]), min(bitlen(now - Z[S_TS_LD]), 40)), zc(Z[S_LDSZ])))
            ctx(Z, 8, 3, hm(t, imb))
            ctx(Z, 9, 3, hm(hm(tc1, s1), sp))
            ctx(Z, 10, 3, hm(hm(vb >> 1, va >> 1), min(sp, 7)))
            ctx(Z, 11, 4, hm(min(qb, 7), min(qa, 7)))
            ctx(Z, 12, 5, hm(hm(act, s1), t1))
            ctx(Z, 13, 3, hm(hm(tc1, tc2), t1))
            ctx(Z, 14, 2, hm(hm(sig1, sig2), sig3))
            ctx(Z, 15, 2, hm(hm(Z[S_LASIDE], Z[S_LDSIDE]), min(o0, 31) >> 1))
            ctx(Z, 16, 6, hm(hm(mm_s, mm_len), mm_t))
            ctx(Z, 17, 2, hm(hm(hm(hm(s1, s2), s3), Z[S_LASIDE]), Z[S_LDSIDE]))
            sel(Z, 2, hm(t1, s1), hm(Z[S_LDSIDE] * 2 + Z[S_LASIDE], t1), hm(t1, s1))
            begin(Z, F_SIDE, G_SIDE)
            s = code_bit(T, W, Z, F, st, buf, D_SIDE + 1, s_true)
            p = code_price(T, W, Z, F, st, buf, b, 0, t, s, o0, now, 63, 0, mm_cls, mm_len, price[k] if enc else 0)
            bs = best_price(b, s)
            off = 64
            if bs > 0:
                off = (1 - 2 * s) * (bs // TICK - p // TICK)
            cls = pcl(off)
            lk = level_index(b, s, p)
            lvol = 0
            lcnt = 0
            backsz = 0
            if lk >= 0:
                lvol = min(bitlen(level_size(b, s, lk)), 15)
                lcnt = level_count(b, s, lk)
                backsz = order_rem(b, b[b[M_LEV + s] + LW * (b[s] - 1 - lk) + L_TAIL])
            q_sz = code_size(T, W, Z, F, st, buf, 0, t, s, cls, o0, now, sp, lvol, lcnt, backsz, 0,
                             mm_zc, mm_len, size[k] if enc else 0)
            if t == T_F:
                mp = code_mpid(T, W, Z, F, st, buf, s, cls, np.int64(mpid[k]) if enc else 0)
        elif t == T_X:
            q_sz = code_cancel_size(T, W, Z, F, st, buf, t, rem, rlv, oa, size[k] if enc else 0)
            cls = 8 + rlv
        elif t == T_E or t == T_C:
            q_sz = code_exec_size(T, W, Z, F, st, buf, t, s, o0, sp, rem, qlen, oa, size[k] if enc else 0)
            full = 1 if q_sz == rem else 0
            cls = 8 + rlv
            if t == T_C:
                p = code_price(T, W, Z, F, st, buf, b, 2, t, s, o0, now, 63, 0, mm_cls, mm_len, price[k] if enc else 0)
                ctx(Z, 0, 0, 0)
                ctx(Z, 1, 1, s)
                ctx(Z, 2, 2, Z[S_LPRINT])
                sel(Z, 1, s, 0, s)
                begin(Z, F_PRINT, G_MISC)
                pr = code_bit(T, W, Z, F, st, buf, D_PRINT + 1, np.int64(printable[k]) if enc else 0)
                Z[S_LPRINT] = pr
        elif t == T_U:
            bs = best_price(b, s)
            old_off = min(abs(bs - rp) // TICK, 62)
            p = code_price(T, W, Z, F, st, buf, b, 1, t, s, o0, now, old_off, rlv * 4 + rbc,
                           mm_cls, mm_len, price[k] if enc else 0)
            off = (1 - 2 * s) * (bs // TICK - p // TICK)
            cls = pcl(off)
            lk = level_index(b, s, p)
            lvol = 0
            lcnt = 0
            backsz = 0
            if lk >= 0:
                lvol = min(bitlen(level_size(b, s, lk)), 15)
                lcnt = level_count(b, s, lk)
                backsz = order_rem(b, b[b[M_LEV + s] + LW * (b[s] - 1 - lk) + L_TAIL])
            q_sz = code_size(T, W, Z, F, st, buf, 1, t, s, cls, o0, now, sp, lvol, lcnt, backsz, rem,
                             mm_zc, mm_len, size[k] if enc else 0)
        else:
            cls = 8 + rlv
        if t <= T_F or t == T_U:
            if track_a:
                nid = code_id(T, W, Z, F, st, buf, t, o0, oid[k] if enc else 0)
            elif enc:
                nid = oid[k]
            else:
                nid = Z[S_NEXTID] + 1
            Z[S_NEXTID] += 1

        # ------------------------------------------------ apply to the book, write the output
        new_slot = -1
        left = 0
        ref_id = 0
        if t >= T_D:
            ref_id = order_id(b, slot)
        if t <= T_F:
            new_slot = book_add(b, nid, s, p, q_sz, i, now)
            if new_slot == ERR_FULL:
                b = grow_book(b)
                new_slot = book_add(b, nid, s, p, q_sz, i, now)
            if new_slot < 0:
                return b, om, k, 0
            left = q_sz
        elif t == T_D:
            book_remove(b, slot)
        elif t == T_U:
            new_slot = book_replace(b, slot, nid, p, q_sz, i, now)
            if new_slot == ERR_FULL:
                b = grow_book(b)
                new_slot = book_replace(b, slot, nid, p, q_sz, i, now)
            if new_slot < 0:
                return b, om, k, 0
            left = q_sz
        else:
            left = book_reduce(b, slot, q_sz)
            if left < 0:
                return b, om, k, 0
            if left > 0:
                c = np.int64(om[slot])
                if (c >> 2) & 3 < 3:
                    om[slot] = c + 4
        if len(om) < b[M_MAX_ORDERS]:
            bigger = np.zeros(b[M_MAX_ORDERS], np.int32)
            bigger[:len(om)] = om
            om = bigger
        if new_slot >= 0:
            om[new_slot] = (1 if t == T_U else 0) | (2 if t == T_F else 0)
            aux[i & (RING - 1)] = new_slot
        if not enc:
            ts[k] = now
            typ[k] = t
            side[k] = s
            printable[k] = pr
            remaining[k] = left
            mpid[k] = mp
            old_oid[k] = 0
            if t <= T_F:
                price[k] = p
                size[k] = q_sz
                oid[k] = nid
            elif t == T_D:
                price[k] = rp
                size[k] = rem
                oid[k] = ref_id
            elif t == T_U:
                price[k] = p
                size[k] = q_sz
                oid[k] = nid
                old_oid[k] = ref_id
            else:
                price[k] = p if t == T_C else rp
                size[k] = q_sz
                oid[k] = ref_id

        # ------------------------------------------------ history
        nbb = best_price(b, 0)
        nba = best_price(b, 1)
        tc = 0
        if nbb > bbp:
            tc = 1
        elif nbb < bbp:
            tc = 2
        elif nba < bap:
            tc = 3
        elif nba > bap:
            tc = 4
        Z[S_TC + 1] = tc1
        Z[S_TC] = tc
        if tc != 0:
            Z[S_TS_TOUCH] = now
        Z[S_T + 5] = t5
        Z[S_T + 4] = t4
        Z[S_T + 3] = t3
        Z[S_T + 2] = t2
        Z[S_T + 1] = t1
        Z[S_T] = t
        Z[S_SD + 2] = s2
        Z[S_SD + 1] = s1
        Z[S_SD] = s
        Z[S_O + 2] = o2
        Z[S_O + 1] = o1
        Z[S_O] = o0
        Z[S_RUN0] = min(run0 + 1, 7) if dt == 0 else 0
        Z[S_FR] = min(fr + 1, 15) if o0 <= 17 else 0
        Z[S_LC + 1] = lc1
        Z[S_LC] = cls
        Z[S_ZC1] = zc(rem if t == T_D else q_sz)
        Z[S_SIG + 3] = sig3
        Z[S_SIG + 2] = sig2
        Z[S_SIG + 1] = sig1
        Z[S_SIG] = t * 32 + s * 16 + cls
        # match model: was the prediction right, remember this message, look up the new history
        record = t + 8 * s + 16 * cls + 256 * Z[S_ZC1] + 2048 * o0
        ptr = Z[S_MM_PTR]
        if ptr >= 0 and (np.int64(aux[A_HIST + (ptr & (MMSZ - 1))]) & 255) == (record & 255):
            Z[S_MM_PTR] = ptr + 1
            Z[S_MM_LEN] += 1
        else:
            ptr = -1
        aux[A_HIST + (i & (MMSZ - 1))] = record
        kh = hm(hm(hm(Z[S_SIG], Z[S_SIG + 1]), Z[S_SIG + 2]), Z[S_SIG + 3]) & (MMSZ - 1)
        if ptr < 0:
            c = np.int64(aux[A_MM + kh])
            Z[S_MM_LEN] = 0
            Z[S_MM_PTR] = c if (c > 0 and i + 1 - c < MMSZ - 8) else -1
        aux[A_MM + kh] = i + 1
        Z[S_TST + t] = now
        Z[S_EMAF] += ((o0 << 8) - Z[S_EMAF]) >> 3
        Z[S_EMAS] += ((o0 << 8) - Z[S_EMAS]) >> 6
        if t <= T_F:
            Z[S_LAP2 + s] = Z[S_LAP + s]
            Z[S_LAP + s] = p
            Z[S_LAS2 + s] = Z[S_LAS + s]
            Z[S_LAS + s] = q_sz
            Z[S_LASIDE] = s
            Z[S_LASZ] = q_sz
        if new_slot >= 0:
            Z[S_REC_SLOT] = new_slot
            Z[S_REC_I] = i
        if t >= T_D:
            Z[S_LREF_A] = a_ref
            Z[S_LREF_T] = t
            Z[S_LREF_S] = s
            Z[S_LREF_SZ] = rem
            Z[S_LREF_HIT] = hitp
            Z[S_LRL + t * 2 + s] = lvl
            Z[S_LRR + t] = jstep
            Z[S_LRS + t] = s
            Z[S_LRP + s] = rp
            if t == T_D or t == T_U:
                Z[S_LDP + s] = rp
                Z[S_LDS + s] = rem
                Z[S_LDSIDE] = s
                Z[S_LDSZ] = rem
                Z[S_TS_LD] = now
            if t == T_U:
                Z[S_LUP + s] = p
            elif t == T_X:
                Z[S_LXS] = q_sz
            elif t == T_E or t == T_C:
                Z[S_LES] = q_sz
                Z[S_LEF] = full
                Z[S_LEXS] = s
        Z[S_TS] = now
        Z[S_NCLAMP] += Z[S_CLAMP]
        for g in range(8):
            bits[k, g] = F[F_ACC + g]
            F[F_ACC + g] = 0.0
    Z[S_I] = i0 + n
    nbytes = 0
    if mode == 1:
        nbytes = ac.finish_encoder(st, buf)
    elif mode == 2:
        nbytes = st[2]
    return b, om, -1, nbytes
