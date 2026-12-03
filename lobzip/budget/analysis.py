"""Measurement kernels for the bit budget: timestamp bits, order recency, order lifetimes.

    dt_bit_tables(dt, typ)      counts for the "is the mantissa of the gap uniform" question
    recency_ranks(stream)       how many live orders are NEWER than the referenced one
    lifetime_expert(...)        what a second way of coding the time of a D/X/E/C/U would save

All compiled code of this file calls kt.py, hence the guard_cache line.
"""
from __future__ import annotations

import numpy as np

from .._jit import alloc, hot
from ..book import (ERR_FULL, apply_message, book_find, grow_book, new_book, order_add_i, order_side)
from ..data import T_D, T_F, T_U
from . import guard_cache, kt
from .kt import COST, code_bit, code_tree

guard_cache(__file__, [kt.__file__])

MAX_OCT = 48        # a gap inside one day is below 2^47 ns


# ----------------------------------------------------------------------------- gap bits

@hot
def _bit_tables(dt, typ, bits, top6):
    for i in range(len(dt)):
        d = dt[i]
        if d <= 0:
            continue
        k = 0
        while (d >> (k + 1)) > 0:
            k += 1
        t = typ[i]
        mant = d - (1 << k)
        for p in range(k):
            bits[t, k, p, (mant >> p) & 1] += 1
        top6[t, k, (mant >> (k - 6)) if k >= 6 else (mant << (6 - k))] += 1


def dt_bit_tables(dt, typ):
    """Counts behind the mantissa tests. A gap d > 0 is 2^k + mantissa, k its octave.

    bits[t, k, p, v]  number of gaps of type t and octave k whose bit p (value 2^p ns) is v
    top6[t, k, m]     histogram of the six highest mantissa bits (left-aligned if k < 6)
    """
    bits = np.zeros((7, MAX_OCT, MAX_OCT, 2), np.int64)
    top6 = np.zeros((7, MAX_OCT, 64), np.int64)
    _bit_tables(np.ascontiguousarray(dt, np.int64), np.ascontiguousarray(typ, np.int64), bits, top6)
    return bits, top6


def entropy_deficit(counts):
    """Count vectors along the last axis -> (n, D).

    n is the number of observations and D = n * (log2(m) - H) the total bits that a code
    fitted to these m frequencies would save against a uniform code (H = their plug-in
    entropy). If the data really are uniform, 2 ln(2) D is distributed as chi-square with
    m - 1 degrees of freedom (the G-test), so D is about (m - 1) / (2 ln 2) bits in total,
    however large n is."""
    counts = np.asarray(counts, dtype=np.float64)
    n = counts.sum(-1)
    m = counts.shape[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.where(counts > 0, counts * np.log2(counts / n[..., None]), 0.0).sum(-1)
    return n, np.where(n > 0, n * np.log2(m) - h, 0.0)


# ----------------------------------------------------------------------------- recency

@hot
def _fen_add(fen, base, pos, delta, size):
    pos += 1
    while pos <= size:
        fen[base + pos] += delta
        pos += pos & (-pos)


@hot
def _fen_prefix(fen, base, pos):
    """Sum of the entries at positions 0 .. pos."""
    pos += 1
    total = 0
    while pos > 0:
        total += fen[base + pos]
        pos -= pos & (-pos)
    return total


@alloc
def _recency_kernel(ts, typ, side, price, size, oid, old_oid, rank_side, rank_all, live_side, live_all):
    """Replay the book with one Fenwick tree per side over "index of the message that added
    the order"; the number of live orders added after a given one is then a prefix sum."""
    n = len(ts)
    b = new_book(4096)
    fen = np.zeros(2 * (n + 1), np.int32)
    live = np.zeros(2, np.int64)
    for i in range(n):
        t = typ[i]
        s = np.int64(side[i])
        a = i
        if t > T_F:
            slot = book_find(b, old_oid[i] if t == T_U else oid[i])
            if slot < 0:
                return i
            s = order_side(b, slot)
            a = order_add_i(b, slot)
            newer_same = live[s] - _fen_prefix(fen, s * (n + 1), a)
            newer_opp = live[1 - s] - _fen_prefix(fen, (1 - s) * (n + 1), a)
            rank_side[i] = newer_same
            rank_all[i] = newer_same + newer_opp
            live_side[i] = live[s]
            live_all[i] = live[0] + live[1]
        left = apply_message(b, t, side[i], price[i], size[i], oid[i], old_oid[i], i, ts[i])
        if left == ERR_FULL:
            b = grow_book(b)
            left = apply_message(b, t, side[i], price[i], size[i], oid[i], old_oid[i], i, ts[i])
        if left < 0:
            return i
        if t <= T_F:
            _fen_add(fen, s * (n + 1), i, 1, n)
            live[s] += 1
        elif t == T_U:                                   # the new order is the newest on its side
            _fen_add(fen, s * (n + 1), a, -1, n)
            _fen_add(fen, s * (n + 1), i, 1, n)
        elif t == T_D or left == 0:                      # the order has left the book
            _fen_add(fen, s * (n + 1), a, -1, n)
            live[s] -= 1
    return -1


def recency_ranks(stream):
    """For every D, X, E, C, U: how many live orders were added (or replaced) AFTER the order
    it refers to. 0 = the newest live order.

    Returns dict: rank_side (among the live orders of its side), rank_all (both sides),
    live_side, live_all (how many live orders there were, i.e. the size of the choice).
    Entries of A and F messages are 0. A decoder that keeps the same list can turn a rank
    back into an order, so (side, rank_side) or rank_all alone identify the order."""
    n = len(stream["ts"])
    out = {k: np.zeros(n, np.int64) for k in ("rank_side", "rank_all", "live_side", "live_all")}
    bad = _recency_kernel(stream["ts"], stream["type"], stream["side"], stream["price"], stream["size"],
                          stream["order_id"], stream["old_order_id"], out["rank_side"], out["rank_all"],
                          out["live_side"], out["live_all"])
    if bad >= 0:
        raise ValueError(f"message {bad} cannot be applied to the book")
    return out


# ----------------------------------------------------------------------------- lifetimes

LIFE_TREE = 11       # mantissa bits of the lifetime that get adaptive cells


@alloc
def _lifetime_kernel(life, typ5, flag_ctx, cost1, limit, cost2, total, mixed):
    """Second opinion on the time of a reference message: code the order's LIFETIME
    (ns since it was added) instead of the gap since the previous message.

    Expert 1 is whatever model produced cost1[i] (the ladder's time bits). Expert 2 codes the
    lifetime: octave symbol given the type, then LIFE_TREE mantissa bits with a tree per
    octave, then raw bits. A decoder knows the order's age at the previous message, so
    lifetime and gap determine each other: both experts are probability distributions over
    the same gap, and both can be updated with the truth after every message.

    Two ways of combining them, both causal:
      total[i]  a flag (adaptive, context flag_ctx[i]) says which expert is used and the
                encoder takes the cheaper: flag + min(cost1, cost2)
      mixed[i]  the mixture w P2 + (1 - w) P1, i.e. -log2 of the mixed probability of the
                true gap, with w = (r + 1/2) / (m + 1), where m counts the earlier messages of
                the context and r adds up their posterior weights of expert 2"""
    st = np.zeros(8, np.int64)
    buf = np.zeros(1, np.uint8)
    width = 1 << LIFE_TREE
    n_flag = 0
    for i in range(len(life)):
        if flag_ctx[i] >= n_flag:
            n_flag = flag_ctx[i] + 1
    cells = kt.new_cells(5 * 64 + 64 * width + n_flag)
    resp = np.zeros(n_flag)
    seen = np.zeros(n_flag)
    acc = np.zeros(1)
    for i in range(len(life)):
        acc[0] = 0.0
        v = life[i]
        o = 0
        if v > 0:
            while (v >> o) > 0:
                o += 1                                   # o = floor(log2 v) + 1
        code_tree(COST, st, buf, cells, 64 * typ5[i], 6, o, limit, acc, 0)
        if o > 0:
            k = o - 1
            mant = v - (1 << k)
            top = min(k, LIFE_TREE)
            code_tree(COST, st, buf, cells, 5 * 64 + o * width, top, mant >> (k - top), limit, acc, 0)
            acc[0] += k - top
        cost2[i] = acc[0]
        acc[0] = 0.0
        use2 = 1 if cost2[i] < cost1[i] else 0
        code_bit(COST, st, buf, cells, 5 * 64 + 64 * width + flag_ctx[i], use2, limit, acc, 0)
        total[i] = acc[0] + (cost2[i] if use2 else cost1[i])
        w = (resp[flag_ctx[i]] + 0.5) / (seen[flag_ctx[i]] + 1.0)
        p1 = (1.0 - w) * 2.0 ** (-cost1[i])
        p2 = w * 2.0 ** (-cost2[i])
        mixed[i] = -np.log2(p1 + p2)
        resp[flag_ctx[i]] += p2 / (p1 + p2)
        seen[flag_ctx[i]] += 1.0


def lifetime_expert(life, typ, flag_ctx, cost1, limit=0):
    """See _lifetime_kernel. life, typ (2..6), flag_ctx, cost1: one entry per reference
    message, in stream order. Returns (cost2, total, mixed), float64 arrays of bits."""
    life = np.ascontiguousarray(life, np.int64)
    cost2 = np.zeros(len(life))
    total = np.zeros(len(life))
    mixed = np.zeros(len(life))
    _lifetime_kernel(life, np.ascontiguousarray(typ, np.int64) - 2, np.ascontiguousarray(flag_ctx, np.int64),
                     np.ascontiguousarray(cost1, np.float64), limit, cost2, total, mixed)
    return cost2, total, mixed
