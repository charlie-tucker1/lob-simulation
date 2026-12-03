"""The context-mixing machinery: one binary decision at a time (the PAQ / lpaq recipe).

Every field of a message is written as a few yes/no decisions. For one decision:

    1. each active context j looks up a cell (a probability and a use count) in one hashed
       table T; the cell's probability becomes an input x_j = stretch(p_j) = ln(p_j / (1 - p_j))
    2. up to three mixers each form p = squash(sum_j w_j x_j) with their own weight row, chosen
       by (a) the decision itself, (b) the field, depth and a small context, (c) the decision
       and another small context; a final mixer combines the three
    3. up to two SSE / APM stages correct the mixed probability
    4. the bit is coded with the final probability (lobzip.ac), and cells, weights and APM
       cells all move a little towards what happened

Everything is integer arithmetic, so encoder and decoder agree bit for bit on any machine.

Fixed point: probabilities are 16-bit (65536 = 1), the stretch domain is in units of 1/256
(so +-2047 is +-8.0 in log-odds, as in lpaq), weights have 16 fractional bits.

A "symbol" is one field (or one unary step of a field). The caller sets its context hashes
with ctx(), calls begin(), and then codes the symbol's decisions with code_bit(). A decision is
named by a small integer `did` (decision id); the 16 dids that share did >> 4 live in the same
16-cell bucket of T, i.e. on one cache line. did & 15 is never 0: cell 0 of a bucket holds a
check tag, so that a bucket claimed by another context is reset instead of being trusted.

All state lives in four arrays (so a snapshot is four array copies):
    T   uint32   hashed cells, 16 per bucket: (24-bit check tag, 8-bit use count), then 15
                 cells of (22-bit probability, 10-bit count)
    W   int32    mixer weight rows, final-mixer weights, APM tables (offsets W_* below)
    Z   int64    parameters (P_*), scratch for the current symbol (Z_*), and the message-level
                 state of lobzip.cm.model (from Z_S on)
    F   float64  codelength accumulators (F_*)
"""
from __future__ import annotations

import numpy as np

from lobzip import ac
from ._jit import hot

# ----------------------------------------------------------------------------- sizes
NCTX = 32                    # most contexts a symbol can have
NCONF = 4                    # weight columns per context: one per confidence (count) bucket
BIASCOL = NCTX * NCONF       # a constant input
CNTCOL = BIASCOL + 1         # how often this weight row was used (for the learning-rate boost)
ROW = BIASCOL + 4            # int32 per weight row
NDID = 12288                 # decision ids
SELROWS = 8192               # rows of each of the two hashed weight sets
A2ROWS = 16384               # rows of the hashed APM
NFIELD = 64

W_M0 = 0                                 # mixer 0: one row per decision id
W_M1 = W_M0 + NDID * ROW                 # mixer 1: row = hash(field, depth, selector 1)
W_M2 = W_M1 + SELROWS * ROW              # mixer 2: row = hash(decision id, selector 2)
W_FIN = W_M2 + SELROWS * ROW             # final mixer: 4 weights per decision id
W_A1 = W_FIN + NDID * 4                  # APM 1: 33 cells per decision id
W_A2 = W_A1 + NDID * 33                  # APM 2: 33 cells per hash(decision id, APM context)
W_SIZE = W_A2 + A2ROWS * 33

# ----------------------------------------------------------------------------- Z: parameters
P_MODE = 0        # 0 = count bits only, 1 = encode, 2 = decode
P_TBITS = 1       # log2 of the number of buckets in T
P_LR = 2          # mixer learning rate x 65536
P_LR2 = 3         # final-mixer learning rate x 65536
P_LIMIT = 4       # default count limit of a cell (adaptation rate 1 / (limit + 1.5))
P_NSEL = 5        # number of first-layer mixers, 1..3
P_NAPM = 6        # number of APM stages, 0..2
P_CONF = 7        # 1 = weight column chosen by the cell's count bucket
P_NOMIX = 8       # 1 = no mixer: code with the probability of the first active context
P_DIAG = 9        # 1 = also accumulate what each context alone would have cost (F_SOLO)
P_ADAPT = 10      # 1 = learn while coding, 0 = frozen
P_PTR = 11        # model.py: pointer stage for order references
P_TRACK = 12      # model.py: 0 = Track B, 1 = Track A
P_LADDER = 13     # contexts with an information level above this are switched off
P_GEN = 14        # model.py: 1 = generating (clamp impossible values instead of failing)
P_LRBOOST = 15    # a fresh weight row learns (1 + boost) times faster, decaying with use
P_APMRATE = 16    # APM cells move by 2^-rate
P_HITS = 17       # model.py: "same price as the last add / last delete" pre-decisions
P_MATCH = 18      # model.py: match model
P_APMMIX = 19     # how the APM outputs are averaged with the mixer output (see code_bit)
P_MANT = 20       # model.py: how many leading mantissa bits of a time gap are modelled (0..4)

# ----------------------------------------------------------------------------- Z: scratch
Z_FIELD = 32
Z_NACT = 33       # number of active contexts of the current symbol
Z_CURBLK = 34     # did >> 4 for which the bucket positions in Z_B are valid (-1 = none)
Z_SEL1 = 35       # selector of mixer 1
Z_SEL2 = 36       # selector of mixer 2
Z_APMC = 37       # context of APM 2
Z_GROUP = 38      # field group the bits of this symbol are charged to
Z_M = 39          # bit mask of the contexts set by ctx() since the last begin()
Z_DEPTH = 40      # decisions coded so far in this symbol
N_RESET = 41      # statistics: buckets taken over from another context
N_NEW = 42        # statistics: empty buckets claimed
N_DEC = 43        # statistics: decisions coded
Z_H = 64          # context hashes as set by ctx()
Z_HA = Z_H + NCTX     # hashes of the active contexts, salted with field and index
Z_ACT = Z_HA + NCTX   # original index of each active context
Z_B = Z_ACT + NCTX    # bucket position in T of each active context (-1 = unknown, frozen mode)
Z_X = Z_B + NCTX      # mixer inputs
Z_WI = Z_X + NCTX     # weight column of each input
Z_MASK = 256      # per field: which contexts may be used (bit mask, for ablations)
Z_LIM = Z_MASK + NFIELD   # per field: count limit (0 = P_LIMIT)
Z_S = Z_LIM + NFIELD      # lobzip.cm.model keeps its state from here on
Z_SIZE = 1024

# ----------------------------------------------------------------------------- F
F_ACC = 0                     # bits of the current message, per field group (8)
F_FIELD = 8                   # total bits per field (NFIELD)
F_NDEC = F_FIELD + NFIELD     # decisions per field
F_SOLO = F_NDEC + NFIELD      # per (field, context): bits if that context alone had coded it
F_SIZE = F_SOLO + NFIELD * NCTX

# ----------------------------------------------------------------------------- tables
STRETCH_MAX = 2047            # +-8.0
DOT_MAX = 3071                # the mixer output may reach +-12.0


def _make_tables():
    p = (np.arange(4096) + 0.5) / 4096
    stretch = np.clip(np.round(256 * np.log(p / (1 - p))), -STRETCH_MAX, STRETCH_MAX).astype(np.int32)
    d = np.arange(-DOT_MAX - 1, DOT_MAX + 2) / 256.0
    squash = np.clip(np.round(65536 / (1 + np.exp(-d))), 1, 65535).astype(np.int32)
    conf = np.zeros(1024, np.int32)          # count -> confidence bucket
    conf[2:5] = 1
    conf[5:16] = 2
    conf[16:] = 3
    cost12 = (-np.log2((np.arange(4096) + 0.5) / 4096)).astype(np.float64)
    tres = np.array([0, 16, 16, 16, 16, 48, 80, 144], np.int64)   # dids reserved by an n-bit tree
    return stretch, squash, conf, cost12, tres


STRETCH, SQUASH, CONF, COST12, TRES = _make_tables()
INIT_CELL = (1 << 21) << 10                # p = 1/2, count 0
_C1 = -7046029254386353131                 # 0x9E3779B97F4A7C15 as a signed 64-bit integer
_C2 = -4658895280553007687                 # 0xBF58476D1CE4E5B9
_C3 = -7723592293110705685                 # 0x94D049BB133111EB
W_CLAMP = 1 << 20                          # weights stay within +-16.0


@hot
def hm(h, v):
    """Mix the integer v into the hash h (64-bit, wraps)."""
    h = (h ^ v) * _C1
    return h ^ ((h >> 29) & 0x7FFFFFFFF)


@hot
def bitlen(x):
    """Number of bits of x >= 0: 0 for 0, else 1 + floor(log2 x). Integer only (exact)."""
    n = 0
    if x >= 4294967296:
        n += 32
        x >>= 32
    if x >= 65536:
        n += 16
        x >>= 16
    if x >= 256:
        n += 8
        x >>= 8
    if x >= 16:
        n += 4
        x >>= 4
    if x >= 4:
        n += 2
        x >>= 2
    if x >= 2:
        n += 1
        x >>= 1
    return n + x


@hot
def ctx(Z, j, level, h):
    """Set context j of the next symbol to the hash h. `level` is its information level
    (0 = no context ... 6); it is ignored when the ladder parameter is below that level."""
    Z[Z_H + j] = h
    if level <= Z[P_LADDER]:
        Z[Z_M] |= (1 << j)


@hot
def sel(Z, level, s1, s2, apmc):
    """Set the mixer selectors and the APM context of the next symbol (zero above the ladder)."""
    if level <= Z[P_LADDER]:
        Z[Z_SEL1] = s1
        Z[Z_SEL2] = s2
        Z[Z_APMC] = apmc
    else:
        Z[Z_SEL1] = 0
        Z[Z_SEL2] = 0
        Z[Z_APMC] = 0


@hot
def begin(Z, field, group):
    """Start a symbol of `field`: collect the contexts set by ctx() that are switched on."""
    mask = Z[Z_M] & Z[Z_MASK + field]
    Z[Z_M] = 0
    n = 0
    j = 0
    while mask != 0:
        if mask & 1:
            Z[Z_ACT + n] = j
            Z[Z_HA + n] = hm(Z[Z_H + j], field * 32 + j + 1)
            n += 1
        mask >>= 1
        j += 1
    Z[Z_NACT] = n
    Z[Z_CURBLK] = -1
    Z[Z_FIELD] = field
    Z[Z_GROUP] = group
    Z[Z_DEPTH] = 0


@hot
def _locate(T, Z, blk):
    """Find the bucket of every active context for the dids blk*16 .. blk*16 + 15.

    A context may live in bucket idx or in its neighbour idx ^ 1 (the next cache line). Cell 0
    of a bucket holds a 24-bit check tag and a use count. If neither bucket carries the tag,
    the less used of the two is cleared and taken over, and the other one loses one count, so a
    bucket survives about as many intruders as it has been used.
    """
    tbits = Z[P_TBITS]
    shift = 64 - tbits
    mask = (1 << tbits) - 1
    adapt = Z[P_ADAPT]
    for a in range(Z[Z_NACT]):
        h = (Z[Z_HA + a] + blk * _C2) * _C3
        h ^= (h >> 31) & 0x1FFFFFFFF
        idx = (h >> shift) & mask
        tag = ((h & 0xFFFFFF) | 1) << 8
        base = idx << 4
        c0 = np.int64(T[base])
        if (c0 & 0xFFFFFF00) == tag:
            if adapt and (c0 & 255) < 255:
                T[base] = c0 + 1
        else:
            base1 = (idx ^ 1) << 4
            c1 = np.int64(T[base1])
            if (c1 & 0xFFFFFF00) == tag:
                base = base1
                if adapt and (c1 & 255) < 255:
                    T[base1] = c1 + 1
            elif adapt:
                other = base1
                co = c1
                victim = c0
                if (c1 & 255) < (c0 & 255):
                    other = base
                    co = c0
                    victim = c1
                    base = base1
                if (co & 255) > 0:
                    T[other] = co - 1
                if victim != 0:
                    Z[N_RESET] += 1
                else:
                    Z[N_NEW] += 1
                T[base] = tag | 1
                for q in range(1, 16):
                    T[base + q] = INIT_CELL
            else:
                base = -1                    # frozen and never seen: no opinion
        Z[Z_B + a] = base
    Z[Z_CURBLK] = blk


@hot
def _dot(W, Z, row, n):
    d = np.int64(W[row + BIASCOL]) * 256
    for a in range(n):
        d += np.int64(W[row + Z[Z_WI + a]]) * Z[Z_X + a]
    d >>= 16
    if d > DOT_MAX:
        d = DOT_MAX
    elif d < -DOT_MAX:
        d = -DOT_MAX
    return d


@hot
def _train(W, Z, row, n, err, lr):
    """Gradient step of one mixer: w_j += lr * err * x_j, with err = bit - p."""
    cnt = np.int64(W[row + CNTCOL])
    boost = Z[P_LRBOOST]
    if boost > 0:
        lr = lr + (lr * boost * 16) // (16 + cnt)
        if cnt < 1000000:
            W[row + CNTCOL] = cnt + 1
    g = err * lr
    for a in range(n):
        x = Z[Z_X + a]
        if x != 0:
            c = row + Z[Z_WI + a]
            w = np.int64(W[c]) + ((x * g + 8388608) >> 24)
            if w > W_CLAMP:
                w = W_CLAMP
            elif w < -W_CLAMP:
                w = -W_CLAMP
            W[c] = w
    W[row + BIASCOL] += (256 * g + 8388608) >> 24


@hot
def code_bit(T, W, Z, F, st, buf, did, bit):
    """Predict, code and learn one binary decision. Returns the bit (decoded in mode 2)."""
    blk = did >> 4
    if blk != Z[Z_CURBLK]:
        _locate(T, Z, blk)
    off = did & 15
    n = Z[Z_NACT]
    field = Z[Z_FIELD]
    conf_on = Z[P_CONF]
    for a in range(n):
        base = Z[Z_B + a]
        x = 0
        cf = 0
        if base >= 0:
            c = np.int64(T[base + off])
            x = np.int64(STRETCH[c >> 20])
            if conf_on:
                cf = np.int64(CONF[c & 1023])
        Z[Z_X + a] = x
        Z[Z_WI + a] = Z[Z_ACT + a] * NCONF + cf

    nsel = Z[P_NSEL]
    nomix = Z[P_NOMIX]
    p0 = 32768
    p1 = 32768
    p2 = 32768
    r0 = W_M0 + did * ROW
    r1 = 0
    r2 = 0
    rf = W_FIN + did * 4
    s0 = 0
    s1 = 0
    s2 = 0
    if nomix:
        pmix = 32768
        if n > 0 and Z[Z_B] >= 0:
            pmix = np.int64(T[Z[Z_B] + off]) >> 16
    else:
        p0 = np.int64(SQUASH[_dot(W, Z, r0, n) + DOT_MAX + 1])
        pmix = p0
        if nsel > 1:
            depth = Z[Z_DEPTH]
            if depth > 7:
                depth = 7
            r1 = W_M1 + (hm(Z[Z_SEL1], field * 8 + depth) & (SELROWS - 1)) * ROW
            p1 = np.int64(SQUASH[_dot(W, Z, r1, n) + DOT_MAX + 1])
            s0 = np.int64(STRETCH[p0 >> 4])
            s1 = np.int64(STRETCH[p1 >> 4])
            d = np.int64(W[rf]) * s0 + np.int64(W[rf + 1]) * s1
            if nsel > 2:
                r2 = W_M2 + (hm(Z[Z_SEL2], did) & (SELROWS - 1)) * ROW
                p2 = np.int64(SQUASH[_dot(W, Z, r2, n) + DOT_MAX + 1])
                s2 = np.int64(STRETCH[p2 >> 4])
                d += np.int64(W[rf + 2]) * s2
            d >>= 16
            if d > DOT_MAX:
                d = DOT_MAX
            elif d < -DOT_MAX:
                d = -DOT_MAX
            pmix = np.int64(SQUASH[d + DOT_MAX + 1])

    # ---- SSE / APM: tables indexed by the stretched probability, interpolated between cells
    napm = Z[P_NAPM]
    p = pmix
    lo = 0
    wt = 0
    a1 = 0
    a2 = 0
    if napm > 0:
        s = np.int64(STRETCH[pmix >> 4]) + 2048
        lo = s >> 7
        wt = s & 127
        a1 = W_A1 + did * 33 + lo
        pa1 = (np.int64(W[a1]) * (128 - wt) + np.int64(W[a1 + 1]) * wt) >> 13
        if napm > 1:
            a2 = W_A2 + (hm(Z[Z_APMC], did) & (A2ROWS - 1)) * 33 + lo
            pa2 = (np.int64(W[a2]) * (128 - wt) + np.int64(W[a2 + 1]) * wt) >> 13
            if Z[P_APMMIX] == 0:
                p = (2 * pmix + 3 * pa1 + 3 * pa2 + 4) >> 3
            else:
                p = (2 * pmix + pa1 + pa2 + 2) >> 2
        else:
            p = (pmix + pa1 + 1) >> 1
    if p < 1:
        p = 1
    elif p > 65535:
        p = 65535

    # ---- code
    mode = Z[P_MODE]
    if mode == 1:
        ac.encode_bit(st, buf, bit, p)
    elif mode == 2:
        bit = ac.decode_bit(st, buf, p)
    cost = -np.log2(p / 65536.0) if bit else -np.log2(1.0 - p / 65536.0)
    F[F_ACC + Z[Z_GROUP]] += cost
    F[F_FIELD + field] += cost
    F[F_NDEC + field] += 1.0
    Z[Z_DEPTH] += 1
    Z[N_DEC] += 1

    if Z[P_DIAG]:
        for a in range(n):
            base = Z[Z_B + a]
            p12 = 2048
            if base >= 0:
                p12 = np.int64(T[base + off]) >> 20
            F[F_SOLO + field * NCTX + Z[Z_ACT + a]] += COST12[p12] if bit else COST12[4095 - p12]

    # ---- learn
    if Z[P_ADAPT]:
        limit = Z[Z_LIM + field]
        if limit == 0:
            limit = Z[P_LIMIT]
        for a in range(n):
            base = Z[Z_B + a]
            if base >= 0:
                ac.counted_update(T, base + off, bit, limit)
        target = bit << 16
        if not nomix:
            lr = Z[P_LR]
            _train(W, Z, r0, n, target - p0, lr)
            if nsel > 1:
                _train(W, Z, r1, n, target - p1, lr)
                if nsel > 2:
                    _train(W, Z, r2, n, target - p2, lr)
                g = (target - pmix) * Z[P_LR2]
                W[rf] += (s0 * g + 8388608) >> 24
                W[rf + 1] += (s1 * g + 8388608) >> 24
                if nsel > 2:
                    W[rf + 2] += (s2 * g + 8388608) >> 24
        if napm > 0:
            rate = Z[P_APMRATE]
            t22 = 4194240 if bit else 0          # 65535 << 6
            W[a1] += (t22 - np.int64(W[a1])) >> rate
            W[a1 + 1] += (t22 - np.int64(W[a1 + 1])) >> rate
            if napm > 1:
                W[a2] += (t22 - np.int64(W[a2])) >> rate
                W[a2 + 1] += (t22 - np.int64(W[a2 + 1])) >> rate
    return bit


@hot
def code_raw(Z, F, st, buf, nbits, value):
    """nbits bits of `value` at probability 1/2 each (no model). Returns the value."""
    mode = Z[P_MODE]
    out = 0
    for j in range(nbits - 1, -1, -1):
        bit = (value >> j) & 1
        if mode == 1:
            ac.encode_bit(st, buf, bit, 32768)
        elif mode == 2:
            bit = ac.decode_bit(st, buf, 32768)
        out = (out << 1) | bit
    F[F_ACC + Z[Z_GROUP]] += nbits
    F[F_FIELD + Z[Z_FIELD]] += nbits
    return out


@hot
def code_tree(T, W, Z, F, st, buf, base, nbits, value):
    """An integer 0 <= value < 2^nbits as nbits decisions, most significant first, each with
    the earlier bits as part of its identity (a binary tree). Uses TRES[nbits] dids from base."""
    node = 1
    for k in range(nbits - 1, -1, -1):
        bit = (value >> k) & 1
        bit = code_bit(T, W, Z, F, st, buf, base + node + (node - 1) // 15, bit)
        node = 2 * node + bit
    return node - (1 << nbits)


@hot
def gamma_dids(bbits, mbits, nbcap):
    """Number of dids code_gamma uses."""
    return TRES[bbits] + (nbcap + 1) * TRES[mbits] + 16


@hot
def code_gamma(T, W, Z, F, st, buf, base, v, bbits, mbits, nbcap, rawlow):
    """An integer v >= 0, Elias-gamma style: u = v + 1 has nb + 1 bits.

    nb is coded with a bbits-bit tree. The top min(nb, mbits) bits below the leading one are
    coded with a tree of their own per value of nb (buckets above nbcap share one), so every
    small value has its own learned probability. The remaining low bits get one decision per
    bit position, or, with rawlow, cost exactly one bit each.
    """
    u = v + 1
    nb = bitlen(u) - 1
    nb = code_tree(T, W, Z, F, st, buf, base, bbits, nb)
    mres = TRES[mbits]
    mb = base + TRES[bbits] + min(nb, nbcap) * mres
    k = min(nb, mbits)
    node = 1
    for j in range(k):
        bit = (u >> (nb - 1 - j)) & 1
        bit = code_bit(T, W, Z, F, st, buf, mb + node + (node - 1) // 15, bit)
        node = 2 * node + bit
    rest = nb - k
    low = u & ((1 << rest) - 1)
    if rest > 0:
        if rawlow:
            low = code_raw(Z, F, st, buf, rest, low)
        else:
            pb = base + TRES[bbits] + (nbcap + 1) * mres
            out = 0
            for j in range(rest - 1, -1, -1):
                bit = (low >> j) & 1
                bit = code_bit(T, W, Z, F, st, buf, pb + 1 + min(j, 14), bit)
                out = (out << 1) | bit
            low = out
    return ((node << rest) | low) - 1
