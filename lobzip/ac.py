"""A binary arithmetic coder in numba, and small adaptive models built on it.

Why this file exists: a model that says "the next bit is 1 with probability p" can be turned
into a file. Coding a bit that had probability q costs -log2(q) bits, so the file length is the
sum of -log2 of the probabilities the model gave to what actually happened (plus about one
byte). A decoder running the same model reads the bits back. That is the whole link between
prediction and compression used in this project.

The coder is a range coder with carry propagation (the LZMA construction) widened to a 40-bit
range: the interval [low, low + rng) is split in proportion p : 1-p with a 64-bit multiply, so
the split is off by at most one part in 2^32. Measured, the output is within about one byte of
the ideal sum of -log2 q: up to 1.13 bytes longer, and in one adversarial case 0.98 bytes
SHORTER (20 million zeros at P(0) = 3/65536). Shorter is possible because the split
bound = floor(rng * p / 65536) rounds the "1" part down, which hands the "0" part a sliver
more than 1 - p/65536. What is exact is this: every continuation of the bytes written lies
inside the coder's own final interval (checked with unbounded integers in
experiments/00b_foundation_check/ac_attack.py and tests/test_checker.py).

All functions are @njit and take the coder state as two plain arrays, so they can be called
from any other @njit loop:

    st, buf = new_encoder(capacity_bytes)
    encode_bit(st, buf, bit, p)            # p = P(bit == 1) * 65536, an integer in 1..65535
    n = finish_encoder(st, buf)            # buf[:n] is the compressed data

    st = new_decoder(code)                 # code = a uint8 array holding buf[:n]
    bit = decode_bit(st, code, p)          # the same p the encoder used

Probabilities are 16-bit. A 12-bit probability p12 is passed as p12 << 4.
"""
from __future__ import annotations

import numpy as np
from ._jit import alloc, hot

PROB_BITS = 16
PROB_ONE = 1 << PROB_BITS          # 65536 stands for probability 1
PROB_MAX = PROB_ONE - 1            # probabilities are clamped to 1 .. 65535
PROB_HALF = PROB_ONE >> 1

_TOP = 1 << 40                     # low and rng live below 2^40 (plus one carry bit in low)
_BOT = 1 << 32                     # rng is kept at or above 2^32, so its top byte is known
_FF = 0xFF << 32

# encoder state (int64[8])
_E_LOW, _E_RNG, _E_CACHE, _E_PEND, _E_POS, _E_HAVE, _E_OVER = range(7)
# decoder state (int64[4])
_D_CODE, _D_RNG, _D_POS = range(3)


# ----------------------------------------------------------------------------- encoder

@alloc
def new_encoder(capacity):
    """(st, buf): a fresh encoder writing into a uint8 buffer of `capacity` bytes.

    The buffer does not grow. A coded bit costs at most 16 bits, so capacity = 2 * n_bits + 16
    always suffices; in practice use a generous multiple of the size you expect and check the
    value returned by finish_encoder.
    """
    st = np.zeros(8, np.int64)
    st[_E_RNG] = _TOP
    return st, np.empty(max(capacity, 1), np.uint8)


@hot
def _put(st, buf, byte):
    pos = st[_E_POS]
    if pos < len(buf):
        buf[pos] = byte
    else:
        st[_E_OVER] = 1
    st[_E_POS] = pos + 1


@hot
def _shift_low(st, buf):
    """Move the top byte of `low` out of the 40-bit window.

    A byte cannot be written the moment it leaves, because a later carry may still add 1 to
    it. So the last byte is held back in `cache`; a run of 0xFF bytes after it (which a carry
    would turn into 0x00 while incrementing the cache) is only counted in `pend`.
    """
    low = st[_E_LOW]
    if low < _FF or low >= _TOP:           # top byte is not 0xFF, or a carry has arrived
        carry = low >> 40
        if st[_E_HAVE]:
            _put(st, buf, st[_E_CACHE] + carry)
        for _ in range(st[_E_PEND]):
            _put(st, buf, (0xFF + carry) & 0xFF)
        st[_E_PEND] = 0
        st[_E_CACHE] = (low >> 32) & 0xFF
        st[_E_HAVE] = 1
    else:
        st[_E_PEND] += 1
    st[_E_LOW] = (low & 0xFFFFFFFF) << 8


@hot
def encode_bit(st, buf, bit, p):
    """Code one bit. p = P(bit == 1) scaled to 16 bits (clamped to 1 .. 65535)."""
    if p < 1:
        p = 1
    elif p > PROB_MAX:
        p = PROB_MAX
    rng = st[_E_RNG]
    bound = (rng * p) >> PROB_BITS         # size of the part of the interval that means "1"
    if bit:
        rng = bound
    else:
        st[_E_LOW] += bound
        rng -= bound
    while rng < _BOT:                      # the top byte of the interval is settled: emit it
        rng <<= 8
        _shift_low(st, buf)
    st[_E_RNG] = rng


@hot
def finish_encoder(st, buf):
    """Flush the encoder. Returns n, the compressed size in bytes: the data is buf[:n].

    Just enough bytes are written to pin the code inside the final interval whatever bytes
    might follow, so the output is self-contained and its length is within about one byte of
    the ideal sum of -log2 p (see the module docstring). If the buffer was too small the
    return value is -(bytes needed) and the buffer content is not usable.
    """
    low = st[_E_LOW]
    last = low + st[_E_RNG] - 1
    k = 0
    v = low
    while True:                            # k = number of bytes of the 40-bit window to keep
        mask = (1 << (40 - 8 * k)) - 1
        v = (low + mask) & ~mask           # first value at or above low whose other bytes are 0
        if v + mask <= last:               # every completion of those k bytes is in the interval
            break
        k += 1
    st[_E_LOW] = v
    for _ in range(k + 1):                 # k bytes, plus one push to release the held-back byte
        _shift_low(st, buf)
    n = st[_E_POS]
    if st[_E_OVER]:
        return -n
    return n


@hot
def encoder_bytes(st):
    """Bytes written so far (the bits still inside the coder state are not counted)."""
    return st[_E_POS]


# ----------------------------------------------------------------------------- decoder

@hot
def _next_byte(st, code):
    pos = st[_D_POS]
    st[_D_POS] = pos + 1
    if pos < len(code):
        return np.int64(code[pos])
    return np.int64(0)


@alloc
def new_decoder(code):
    """st: decoder state for the uint8 array `code` produced by an encoder."""
    st = np.zeros(4, np.int64)
    st[_D_RNG] = _TOP
    c = 0
    for _ in range(5):
        c = (c << 8) | _next_byte(st, code)
    st[_D_CODE] = c
    return st


@hot
def decode_bit(st, code, p):
    """Decode one bit; p must be the probability the encoder used for this bit."""
    if p < 1:
        p = 1
    elif p > PROB_MAX:
        p = PROB_MAX
    rng = st[_D_RNG]
    c = st[_D_CODE]
    bound = (rng * p) >> PROB_BITS
    if c < bound:
        bit = 1
        rng = bound
    else:
        bit = 0
        c -= bound
        rng -= bound
    while rng < _BOT:
        rng <<= 8
        c = (c << 8) | _next_byte(st, code)
    st[_D_RNG] = rng
    st[_D_CODE] = c
    return bit


@hot
def cost_bits(bit, p):
    """Ideal cost in bits of coding `bit` when P(1) = p / 65536 (after the same clamping)."""
    if p < 1:
        p = 1
    elif p > PROB_MAX:
        p = PROB_MAX
    q = p / PROB_ONE
    return -np.log2(q) if bit else -np.log2(1.0 - q)


# ----------------------------------------------------------------------------- adaptive bits
#
# Two estimators of P(bit == 1) that learn as they code. Both keep one cell per context in an
# array; the caller chooses the context index. Encoder and decoder update identically, so no
# probabilities are ever transmitted.
#
# 1. Shift update (cells: uint16, new_probs). p moves a fixed fraction 2^-shift towards the bit
#    just seen. Simple and fast; shift 4 adapts within ~16 bits, shift 7 is slow and precise.
#    shift must be at least 1 (with 0 the 16-bit cell would overflow to probability 0).
# 2. Counted update (cells: uint32, new_counted). The cell also counts how often it was used,
#    and the step is 1/(n + 1.5): big steps while the context is new, small steps later. This
#    is the estimate (ones + 1/4) / (n + 1/2). Once n reaches `limit` the step stays
#    1/(limit + 1.5), so the estimate keeps following a drifting source. The count has 10
#    bits, so a limit above 1023 behaves as 1023.

@alloc
def new_probs(n):
    """n shift-update cells, all starting at P(1) = 1/2."""
    return np.full(n, PROB_HALF, np.uint16)


@hot
def _shift_update(probs, i, bit, shift):
    p = np.int64(probs[i])
    if bit:
        p += (PROB_ONE - p) >> shift
    else:
        p -= p >> shift
    probs[i] = p


@hot
def abit_encode(st, buf, probs, i, bit, shift):
    """Code `bit` with the shift-update cell probs[i], then update the cell."""
    encode_bit(st, buf, bit, np.int64(probs[i]))
    _shift_update(probs, i, bit, shift)


@hot
def abit_decode(st, code, probs, i, shift):
    bit = decode_bit(st, code, np.int64(probs[i]))
    _shift_update(probs, i, bit, shift)
    return bit


_RECIP = np.array([int(65536 / (n + 1.5)) for n in range(1024)], dtype=np.int64)
_P22_ONE = 1 << 22


@alloc
def new_counted(n):
    """n counted cells (uint32: 22-bit probability, 10-bit count), starting at P(1) = 1/2."""
    return np.full(n, (_P22_ONE >> 1) << 10, np.uint32)


@hot
def counted_p(cells, i):
    """Current P(1) of a counted cell as a 16-bit probability."""
    return np.int64(cells[i]) >> 16


@hot
def counted_update(cells, i, bit, limit):
    s = np.int64(cells[i])
    n = s & 1023
    p = s >> 10
    target = _P22_ONE if bit else 0
    p += ((target - p) * _RECIP[n]) >> 16
    if p < 64:
        p = 64
    elif p > _P22_ONE - 64:
        p = _P22_ONE - 64
    if n < limit and n < 1023:             # the count has 10 bits: never let it wrap
        n += 1
    cells[i] = (p << 10) | n


@hot
def cbit_encode(st, buf, cells, i, bit, limit):
    """Code `bit` with the counted cell cells[i], then update the cell."""
    encode_bit(st, buf, bit, np.int64(cells[i]) >> 16)
    counted_update(cells, i, bit, limit)


@hot
def cbit_decode(st, code, cells, i, limit):
    bit = decode_bit(st, code, np.int64(cells[i]) >> 16)
    counted_update(cells, i, bit, limit)
    return bit


# ----------------------------------------------------------------------------- small alphabets

@hot
def tree_encode(st, buf, cells, base, nbits, value, limit):
    """Code an integer 0 <= value < 2^nbits as nbits binary decisions, most significant first.

    Each decision has its own counted cell, chosen by the bits already coded (a binary tree),
    so the model learns the full distribution over the 2^nbits symbols. Uses the cells
    cells[base + 1 : base + 2^nbits]; reserve 2^nbits cells per tree (see tree_cells).
    A value outside 0 .. 2^nbits - 1 raises ValueError (it used to be coded modulo 2^nbits,
    so the decoder returned a different number without any sign of trouble).
    """
    if value < 0 or (value >> nbits) != 0:
        raise ValueError("tree_encode: value does not fit in nbits")
    node = 1
    for k in range(nbits - 1, -1, -1):
        bit = (value >> k) & 1
        cbit_encode(st, buf, cells, base + node, bit, limit)
        node = 2 * node + bit


@hot
def tree_decode(st, code, cells, base, nbits, limit):
    node = 1
    for _ in range(nbits):
        node = 2 * node + cbit_decode(st, code, cells, base + node, limit)
    return node - (1 << nbits)


def tree_cells(nbits):
    """Number of cells one tree_encode model occupies."""
    return 1 << nbits


# ----------------------------------------------------------------------------- unbounded integers
#
# An adaptive Elias-gamma code ("bucket plus offset"). For v >= 0 let u = v + 1 and
# nb = floor(log2 u). First nb (the bucket, 0..62) is coded with a 6-bit tree. Then the nb
# bits of u below its leading 1 follow, most significant first. The first UINT_TREE_BITS of
# them use a per-bucket tree, so every value below 2^(UINT_TREE_BITS+1) - 1 = 127 gets its own
# exactly learned probability (a size of 100 shares is one symbol, not seven coin flips). The
# lower bits of larger values each get one cell per (bucket, bit position).

UINT_TREE_BITS = 6
_UINT_PER_BUCKET = (1 << UINT_TREE_BITS) + 64
UINT_CELLS = 64 + 64 * _UINT_PER_BUCKET        # cells one integer model occupies (8256)


@hot
def _bucket(u):
    nb = 0
    while (u >> (nb + 1)) > 0:
        nb += 1
    return nb


@hot
def uint_encode(st, buf, cells, base, v, limit):
    """Code an integer v >= 0 (v < 2^62) with the model in cells[base : base + UINT_CELLS].

    A negative v raises ValueError: pass signed values through zigzag() first. (It used to be
    coded as 0, so the decoder returned 0 without any sign of trouble.)"""
    if v < 0:
        raise ValueError("uint_encode: negative value (use zigzag for signed values)")
    u = v + 1
    nb = _bucket(u)
    tree_encode(st, buf, cells, base, 6, nb, limit)
    bbase = base + 64 + nb * _UINT_PER_BUCKET
    node = 1
    for j in range(nb - 1, -1, -1):
        bit = (u >> j) & 1
        if nb - 1 - j < UINT_TREE_BITS:
            cbit_encode(st, buf, cells, bbase + node, bit, limit)
            node = 2 * node + bit
        else:
            cbit_encode(st, buf, cells, bbase + (1 << UINT_TREE_BITS) + j, bit, limit)


@hot
def uint_decode(st, code, cells, base, limit):
    nb = tree_decode(st, code, cells, base, 6, limit)
    bbase = base + 64 + nb * _UINT_PER_BUCKET
    u = 1
    node = 1
    for j in range(nb - 1, -1, -1):
        if nb - 1 - j < UINT_TREE_BITS:
            bit = cbit_decode(st, code, cells, bbase + node, limit)
            node = 2 * node + bit
        else:
            bit = cbit_decode(st, code, cells, bbase + (1 << UINT_TREE_BITS) + j, limit)
        u = (u << 1) | bit
    return u - 1


@hot
def zigzag(v):
    """Map a signed integer to a non-negative one: 0, -1, 1, -2, 2 -> 0, 1, 2, 3, 4."""
    return (v << 1) ^ (v >> 63)


@hot
def unzigzag(u):
    return (u >> 1) ^ -(u & 1)


# ----------------------------------------------------------------------------- array helpers

@hot
def _encode_bits(bits, probs, st, buf):
    for i in range(len(bits)):
        encode_bit(st, buf, bits[i], probs[i])
    return finish_encoder(st, buf)


@alloc
def _decode_bits(code, probs, out):
    st = new_decoder(code)
    for i in range(len(probs)):
        out[i] = decode_bit(st, code, probs[i])


@hot
def _ideal_bits(bits, probs):
    total = 0.0
    for i in range(len(bits)):
        total += cost_bits(bits[i], probs[i])
    return total


def _same_length(bits, probs):
    # the compiled loops do not check array bounds: a short `probs` would be read past its end
    if bits.ndim != 1 or probs.ndim != 1 or len(bits) != len(probs):
        raise ValueError(f"bits and probs must be 1-d arrays of equal length ({bits.shape} vs {probs.shape})")


def encode_bits(bits, probs):
    """Code an array of bits with the given per-bit probabilities P(1) * 65536. Returns bytes."""
    bits = np.ascontiguousarray(bits, dtype=np.uint8)
    probs = np.ascontiguousarray(probs, dtype=np.int64)
    _same_length(bits, probs)
    st, buf = new_encoder(2 * len(bits) + 16)
    n = _encode_bits(bits, probs, st, buf)
    return buf[:n].tobytes()


def decode_bits(code, probs):
    """Inverse of encode_bits: the bits, given the same probabilities."""
    probs = np.ascontiguousarray(probs, dtype=np.int64)
    out = np.zeros(len(probs), np.uint8)
    _decode_bits(np.frombuffer(code, dtype=np.uint8), probs, out)
    return out


def ideal_bits(bits, probs):
    """Sum of -log2 of the probability given to each bit: the ideal codelength in bits. A
    file from this coder is within about one byte of it (see the module docstring)."""
    bits = np.ascontiguousarray(bits, dtype=np.uint8)
    probs = np.ascontiguousarray(probs, dtype=np.int64)
    _same_length(bits, probs)
    return float(_ideal_bits(bits, probs))
