"""Adaptive-count probability cells and the binary codes built on them.

The whole "model" of the bit-budget experiment is this one estimator. A cell holds two
counts, n0 and n1: how often the bit coded in that cell's context was 0 and how often 1.
Before the next bit it predicts

    P(1) = (n1 + 1/2) / (n0 + n1 + 1)          (Krichevsky-Trofimov, "add one half")

and afterwards the count of the bit that occurred goes up by one. A cell that has never been
used predicts 1/2. Coding a bit that had probability q costs -log2(q) bits, and because the
estimate only uses bits already coded, a decoder holding the same counts computes the same q:
the sum of the costs is a real (prequential) codelength, not an entropy estimate.

If `limit` > 0, both counts are halved when n0 + n1 exceeds it, so old data is forgotten
(the estimate follows a drifting source). limit = 0 never forgets.

Larger alphabets are coded as a few binary decisions:

    code_tree    0 <= v < 2^k, k decisions, each in the cell chosen by the bits already coded
                 (a binary tree), so the full distribution over the 2^k values is learned
    code_uint    any v >= 0: the bit length of v+1 with a 6-bit tree, then the bits below the
                 leading one (an adaptive Elias-gamma code, same layout as lobzip.ac.uint_encode)
    code_small   any v >= 0: values 0..14 are one symbol of a 16-symbol tree; 15 means
                 "escape", followed by code_uint(v - 15) in a second, usually coarser, context
    code_raw     k bits at probability 1/2 each (exactly k bits)

Every function works in three modes, so that one piece of model code serves as cost
calculator, encoder and decoder:

    COST    nothing is written; the cost of the given value is added to acc[g]
    ENCODE  the value is also written with the range coder of lobzip.ac
    DECODE  the value is READ from the code (the `value` argument is ignored) and returned

The cost uses the same 16-bit probability the coder is given, so a file is within about one
byte of the summed cost (measured in tests/test_budget.py).
"""
from __future__ import annotations

import numpy as np

from .. import ac
from .._jit import alloc, hot

COST, ENCODE, DECODE = 0, 1, 2

SMALL = 16                              # cells of one code_small head (a 4-bit tree)
ESC = SMALL - 1                         # the escape symbol
_TREE_BITS = 6
_PER_BUCKET = (1 << _TREE_BITS) + 64
UINT_CELLS = 64 + 64 * _PER_BUCKET      # cells of one code_uint model (8256)

# _LOG[p] = -log2(p / 65536): the cost in bits of an event the coder was told has probability p
_LOG = -np.log2(np.maximum(np.arange(65537), 1) / 65536.0)


@alloc
def new_cells(n):
    """n fresh cells (two uint32 counts each, both zero)."""
    return np.zeros(2 * n, np.uint32)


@hot
def cell_p16(cells, i):
    """P(1) of cell i as the 16-bit integer handed to the range coder (1 .. 65535)."""
    n0 = np.int64(cells[2 * i])
    n1 = np.int64(cells[2 * i + 1])
    p = ((2 * n1 + 1) << 15) // (n0 + n1 + 1)          # 65536 * (n1 + 1/2) / (n0 + n1 + 1)
    if p < 1:
        p = 1
    elif p > 65535:
        p = 65535
    return p


@hot
def code_bit(mode, st, buf, cells, i, bit, limit, acc, g):
    """Code one bit in cell i; returns the bit (the decoded one in DECODE mode)."""
    if i < 0 or 2 * i + 1 >= len(cells):
        raise IndexError("kt.code_bit: cell index outside the cell array")
    p = cell_p16(cells, i)
    if mode == DECODE:
        bit = ac.decode_bit(st, buf, p)
    elif mode == ENCODE:
        ac.encode_bit(st, buf, bit, p)
    if bit:
        acc[g] += _LOG[p]
        cells[2 * i + 1] += 1
    else:
        acc[g] += _LOG[65536 - p]
        cells[2 * i] += 1
    if limit > 0 and np.int64(cells[2 * i]) + np.int64(cells[2 * i + 1]) > limit:
        cells[2 * i] >>= 1
        cells[2 * i + 1] >>= 1
    return bit


@hot
def code_raw(mode, st, buf, nbits, value, acc, g):
    """nbits bits of `value` (most significant first) at probability 1/2: exactly nbits bits."""
    out = 0
    for k in range(nbits - 1, -1, -1):
        bit = (value >> k) & 1
        if mode == DECODE:
            bit = ac.decode_bit(st, buf, 32768)
        elif mode == ENCODE:
            ac.encode_bit(st, buf, bit, 32768)
        out = (out << 1) | bit
    acc[g] += nbits
    return out


@hot
def code_tree(mode, st, buf, cells, base, nbits, value, limit, acc, g):
    """0 <= value < 2^nbits with the tree in cells[base + 1 : base + 2^nbits]."""
    if mode != DECODE and (value < 0 or (value >> nbits) != 0):
        raise ValueError("kt.code_tree: value does not fit in nbits")
    node = 1
    for k in range(nbits - 1, -1, -1):
        bit = code_bit(mode, st, buf, cells, base + node, (value >> k) & 1, limit, acc, g)
        node = 2 * node + bit
    return node - (1 << nbits)


@hot
def code_uint(mode, st, buf, cells, base, v, limit, acc, g):
    """Any v >= 0 with the model in cells[base : base + UINT_CELLS].

    u = v + 1 has nb + 1 binary digits. nb is coded with a 6-bit tree. The nb digits below
    the leading one follow: the first six through a tree that belongs to nb, the rest with
    one cell per (nb, digit position)."""
    u = 1
    nb = 0
    if mode != DECODE:
        if v < 0:
            raise ValueError("kt.code_uint: negative value")
        u = v + 1
        while (u >> (nb + 1)) > 0:
            nb += 1
    nb = code_tree(mode, st, buf, cells, base, 6, nb, limit, acc, g)
    bbase = base + 64 + nb * _PER_BUCKET
    node = 1
    out = 1
    for j in range(nb - 1, -1, -1):
        bit = (u >> j) & 1
        if nb - 1 - j < _TREE_BITS:
            bit = code_bit(mode, st, buf, cells, bbase + node, bit, limit, acc, g)
            node = 2 * node + bit
        else:
            bit = code_bit(mode, st, buf, cells, bbase + (1 << _TREE_BITS) + j, bit, limit, acc, g)
        out = (out << 1) | bit
    return out - 1


@hot
def code_small(mode, st, buf, cells, base, tail, v, limit, acc, g):
    """Any v >= 0: 0..14 exactly (16-symbol tree at `base`), larger ones through the escape
    symbol 15 and code_uint(v - 15) at `tail`."""
    s = 0
    if mode != DECODE:
        if v < 0:
            raise ValueError("kt.code_small: negative value")
        s = v if v < ESC else ESC
    s = code_tree(mode, st, buf, cells, base, 4, s, limit, acc, g)
    if s < ESC:
        return s
    return ESC + code_uint(mode, st, buf, cells, tail, v - ESC, limit, acc, g)


# ----------------------------------------------------------------------------- whole arrays
#
# Prequential codelengths of a whole column: out[i] = bits spent on element i when the cells
# have seen elements 0 .. i-1 only. ctx[i] picks the context of element i and must be
# something a decoder knows before it decodes element i.

@alloc
def _dummy_coder():
    return np.zeros(8, np.int64), np.zeros(1, np.uint8)


@alloc
def seq_tree_cost(sym, ctx, nbits, n_ctx, limit, out):
    """Symbols 0 <= sym < 2^nbits, one tree per context. Returns the total in bits."""
    st, buf = _dummy_coder()
    cells = new_cells(n_ctx << nbits)
    acc = np.zeros(1)
    total = 0.0
    for i in range(len(sym)):
        acc[0] = 0.0
        code_tree(COST, st, buf, cells, ctx[i] << nbits, nbits, sym[i], limit, acc, 0)
        out[i] = acc[0]
        total += acc[0]
    return total


@alloc
def seq_small_cost(v, ctx, tail_ctx, n_ctx, n_tail, limit, out):
    """Non-negative integers with code_small: head context ctx[i], escape context tail_ctx[i]."""
    st, buf = _dummy_coder()
    cells = new_cells(SMALL * n_ctx + UINT_CELLS * n_tail)
    acc = np.zeros(1)
    total = 0.0
    for i in range(len(v)):
        acc[0] = 0.0
        code_small(COST, st, buf, cells, SMALL * ctx[i], SMALL * n_ctx + UINT_CELLS * tail_ctx[i],
                   v[i], limit, acc, 0)
        out[i] = acc[0]
        total += acc[0]
    return total


@alloc
def seq_uint_cost(v, ctx, n_ctx, limit, out):
    """Non-negative integers with code_uint, one model per context."""
    st, buf = _dummy_coder()
    cells = new_cells(UINT_CELLS * n_ctx)
    acc = np.zeros(1)
    total = 0.0
    for i in range(len(v)):
        acc[0] = 0.0
        code_uint(COST, st, buf, cells, UINT_CELLS * ctx[i], v[i], limit, acc, 0)
        out[i] = acc[0]
        total += acc[0]
    return total


def tree_cost(sym, ctx=None, nbits=None, limit=0):
    """Per-element prequential bits of a small-alphabet column (numpy in, float64 array out)."""
    sym = np.ascontiguousarray(sym, dtype=np.int64)
    ctx, n_ctx = _contexts(ctx, len(sym))
    if nbits is None:
        nbits = max(1, int(sym.max()).bit_length()) if len(sym) else 1
    out = np.zeros(len(sym))
    seq_tree_cost(sym, ctx, nbits, n_ctx, limit, out)
    return out


def small_cost(v, ctx=None, tail_ctx=None, limit=0):
    """Per-element prequential bits of a non-negative integer column under code_small."""
    v = np.ascontiguousarray(v, dtype=np.int64)
    ctx, n_ctx = _contexts(ctx, len(v))
    tail_ctx, n_tail = _contexts(tail_ctx, len(v))
    out = np.zeros(len(v))
    seq_small_cost(v, ctx, tail_ctx, n_ctx, n_tail, limit, out)
    return out


def uint_cost(v, ctx=None, limit=0):
    """Per-element prequential bits of a non-negative integer column under code_uint."""
    v = np.ascontiguousarray(v, dtype=np.int64)
    ctx, n_ctx = _contexts(ctx, len(v))
    out = np.zeros(len(v))
    seq_uint_cost(v, ctx, n_ctx, limit, out)
    return out


def _contexts(ctx, n):
    if ctx is None:
        return np.zeros(n, np.int64), 1
    ctx = np.ascontiguousarray(ctx, dtype=np.int64)
    if len(ctx) != n or (n and ctx.min() < 0):
        raise ValueError("context array must be non-negative and as long as the data")
    return ctx, (int(ctx.max()) + 1 if n else 1)


def combine(*parts):
    """One context index from several small non-negative integer columns (mixed radix)."""
    key = np.zeros(len(parts[0]), np.int64)
    for p in parts:
        p = np.asarray(p).astype(np.int64)
        key = key * (int(p.max()) + 1 if len(p) else 1) + p
    return key


def plugin_entropy(sym, ctx=None):
    """In-sample (plug-in) conditional entropy H(sym | ctx) in bits per element.

    NOT a codelength: the probabilities are the final frequencies, which a decoder does not
    have. It is biased low, the more so the more contexts there are. Reported next to the
    prequential codelengths only to show the size of that gap."""
    def h(key):
        _, cnt = np.unique(key, return_counts=True)
        p = cnt / cnt.sum()
        return float(-(p * np.log2(p)).sum())

    sym = np.asarray(sym)
    if len(sym) == 0:
        return 0.0
    if ctx is None:
        return h(sym)
    return h(combine(ctx, sym)) - h(np.asarray(ctx))
