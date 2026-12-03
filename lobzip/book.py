"""An order-by-order (L3) limit order book in numba, and the canonical event representation.

Everything here is a plain @njit function, so a codec can call it from inside its own @njit
encode and decode loops. A book is ONE int64 numpy array `b`; its regions are described below.
(A first version kept sixteen arrays in a namedtuple. numba reference-counts every array of a
tuple on every call, which cost about 500 ns per message; one array costs nothing.)

Layout of the array
    b[0:16]   header: level counts, free list, capacities, region offsets (indices M_* below)
    orders    one record of 8 int64 per slot: id, price, remaining, side, prev, next, add_i, add_ts
    levels    per side, one record of 5 int64 per non-empty price level: price, total shares,
              order count, head slot, tail slot. Sorted from the WORST price (position 0) to the
              BEST (position n-1). Most activity is near the touch, so creating or destroying a
              level shifts only the few records that are better than it, and "level k from the
              best" (level index, 0 = touch) is simply position n-1-k.
    id map    order id -> slot: an open-addressing hash table (linear probing with backward-shift
              deletion, so there are no tombstones), two int64 per cell.

Each level is a FIFO queue: a doubly linked list of order slots (prev, next) with the head
(oldest, first to execute) and tail kept in the level record. Free slots are recycled LIFO.

Costs (L = levels on the side, d = level index from the best, q = queue length, r = queue rank)
    find by id           O(1) expected
    add / remove         O(log L) to find the level (O(1) within the best 8), plus O(d) record
                         moves only when a level is created or destroyed
    queue rank           O(min(r, q-1-r)): the list is walked from the order towards both ends
                         at once and stops at whichever end comes first
    order at (level, r)  O(min(r, q-1-r)): walked from the nearer end
The worst case of a rank query is therefore half the longest queue. README.md has the measured
walk lengths and throughput.

Sides are 0 = bid, 1 = ask. Prices are int64 (dollars x 10,000). An empty side has best price 0.
A "slot" is the handle of a live order: a small non-negative integer, -1 = none.
"""
from __future__ import annotations

import numpy as np
from ._jit import alloc, hot

from .data import TICK, T_A, T_F, T_D, T_X, T_E, T_C, T_U, CODED_COLUMNS

# Header. b[0] and b[1] are the number of non-empty levels on the bid and ask side, so b[side]
# works directly.
M_FREE = 2         # head of the free-slot list (-1 = none)
M_UNUSED = 3       # next never-used slot
M_LIVE = 4         # number of live orders
M_HMASK = 5        # hash table size - 1
M_MAX_ORDERS = 6
M_MAX_LEVELS = 7
M_WALK = 8         # total list steps taken by rank / order_at queries (instrumentation)
M_WALK_MAX = 9     # longest single walk
M_LEV = 10         # b[M_LEV + side] = offset of that side's level records
M_HASH = 12        # offset of the hash table
HDR = 16           # the order records start here

OW = 8             # int64 per order record
O_ID, O_PRICE, O_REM, O_SIDE, O_PREV, O_NEXT, O_ADD_I, O_ADD_TS = range(8)
LW = 5             # int64 per level record
L_PRICE, L_TOTAL, L_COUNT, L_HEAD, L_TAIL = range(5)

EMPTY = -1                 # empty hash cell
ERR_UNKNOWN = -1           # the message refers to an order that is not in the book
ERR_FULL = -2              # out of order slots or level slots: b = grow_book(b) and retry
ERR_DUP = -3               # an add with an order id that is already live
ERR_OVER = -4              # cancel/execute for more shares than the order has
ERR_BAD = -5               # non-positive size or price, a side other than 0/1, an unknown
                           # message type, or the reserved order id -1

NO_REF = -(2 ** 31)        # offset sentinel: that side of the book is empty


# ----------------------------------------------------------------------------- construction

@alloc
def new_book(max_orders=4096, max_levels=0):
    """An empty book with room for `max_orders` live orders and `max_levels` levels per side.

    max_levels = 0 means max_orders (a side cannot have more levels than orders). Capacity is
    fixed; when an add returns ERR_FULL do `b = grow_book(b)` and retry. Memory is reserved but
    only the hash table is written, so a generous capacity costs little.
    """
    if max_orders < 8:
        max_orders = 8
    if max_levels <= 0:
        max_levels = max_orders
    hsize = 16
    while hsize < 2 * max_orders:
        hsize *= 2
    lev_bid = HDR + OW * max_orders
    lev_ask = lev_bid + LW * max_levels
    hbase = lev_ask + LW * max_levels
    b = np.empty(hbase + 2 * hsize, np.int64)
    b[:HDR] = 0
    b[M_FREE] = -1
    b[M_HMASK] = hsize - 1
    b[M_MAX_ORDERS] = max_orders
    b[M_MAX_LEVELS] = max_levels
    b[M_LEV] = lev_bid
    b[M_LEV + 1] = lev_ask
    b[M_HASH] = hbase
    b[hbase:] = EMPTY
    return b


@alloc
def grow_book(b):
    """A copy of the book with twice the order and level capacity. Slots keep their numbers."""
    g = new_book(2 * b[M_MAX_ORDERS], 2 * b[M_MAX_LEVELS])
    used = OW * b[M_UNUSED]
    g[HDR:HDR + used] = b[HDR:HDR + used]
    for side in range(2):
        n = LW * b[side]
        g[g[M_LEV + side]:g[M_LEV + side] + n] = b[b[M_LEV + side]:b[M_LEV + side] + n]
    for k in (0, 1, M_FREE, M_UNUSED, M_LIVE, M_WALK, M_WALK_MAX):
        g[k] = b[k]
    hb = b[M_HASH]
    for h in range(b[M_HMASK] + 1):            # rehash the live orders into the larger table
        if b[hb + 2 * h] != EMPTY:
            cell = _hash_probe(g, b[hb + 2 * h])
            g[cell] = b[hb + 2 * h]
            g[cell + 1] = b[hb + 2 * h + 1]
    return g


# ----------------------------------------------------------------------------- the id map

@hot
def _hash_home(oid, mask):
    # Fibonacci hashing: multiply by 2^64 / golden ratio and keep well-mixed bits. ITCH ids of
    # one symbol are all equal mod 4 and nearly sequential, so the raw low bits would cluster.
    h = np.uint64(oid) * np.uint64(0x9E3779B97F4A7C15)
    return np.int64(h >> np.uint64(24)) & mask


@hot
def _hash_probe(b, oid):
    """Offset of the hash cell holding `oid`, or of the empty cell where it would go."""
    mask = b[M_HMASK]
    hb = b[M_HASH]
    h = _hash_home(oid, mask)
    while True:
        k = b[hb + 2 * h]
        if k == oid or k == EMPTY:
            return hb + 2 * h
        h = (h + 1) & mask


@hot
def _hash_delete(b, oid):
    """Remove `oid` and shift later entries of its probe run back so lookups stay correct."""
    mask = b[M_HMASK]
    hb = b[M_HASH]
    i = (_hash_probe(b, oid) - hb) >> 1
    j = i
    while True:
        j = (j + 1) & mask
        k = b[hb + 2 * j]
        if k == EMPTY:
            break
        home = _hash_home(k, mask)
        # entry j may move into the hole i only if its home is not inside (i, j]
        if ((j - home) & mask) >= ((j - i) & mask):
            b[hb + 2 * i] = k
            b[hb + 2 * i + 1] = b[hb + 2 * j + 1]
            i = j
    b[hb + 2 * i] = EMPTY


@hot
def book_find(b, oid):
    """Slot of the live order with this id, or -1."""
    cell = _hash_probe(b, oid)
    if b[cell] == EMPTY:
        return -1
    return b[cell + 1]


# ----------------------------------------------------------------------------- order fields
#
# A slot is the handle of ONE live order and is valid only until that order leaves the book
# (after that the slot is recycled for a new order). The readers below do not check it. The
# functions that change the book, and order_rank / order_level, do: a negative slot (what a
# failed lookup returns), a slot never handed out, or the slot of an order that has left gives
# ERR_UNKNOWN instead of a crash or a quietly damaged book. A stale handle whose slot has
# already been given to another order cannot be told apart from that order.

@hot
def slot_is_live(b, slot):
    """True when `slot` is the handle of an order that is in the book now."""
    return slot >= 0 and slot < b[M_UNUSED] and b[HDR + OW * slot + O_REM] > 0


@hot
def order_id(b, slot):
    return b[HDR + OW * slot + O_ID]


@hot
def order_price(b, slot):
    return b[HDR + OW * slot + O_PRICE]


@hot
def order_rem(b, slot):
    """Shares the order still has."""
    return b[HDR + OW * slot + O_REM]


@hot
def order_side(b, slot):
    return b[HDR + OW * slot + O_SIDE]


@hot
def order_add_i(b, slot):
    """The message index passed to book_add when the order entered the book."""
    return b[HDR + OW * slot + O_ADD_I]


@hot
def order_add_ts(b, slot):
    """The timestamp passed to book_add when the order entered the book."""
    return b[HDR + OW * slot + O_ADD_TS]


# ----------------------------------------------------------------------------- levels

@hot
def level_pos(b, side, price):
    """Position of the level at `price` in the side's sorted records, or -(insert position) - 1.

    Positions run from the worst level (0) to the best (b[side] - 1).
    """
    n = b[side]
    base = b[M_LEV + side]
    sgn = 1 - 2 * side                 # +1 bid, -1 ask: larger sgn*price is the better price
    key = sgn * price
    pos = n - 1
    stop = max(n - 8, 0)               # look at the best 8 levels first
    while pos >= stop:
        q = sgn * b[base + LW * pos]
        if q == key:
            return pos
        if q < key:                    # this level is worse: the price belongs just above it
            return -(pos + 1) - 1
        pos -= 1
    lo, hi = 0, pos + 1                # binary search the rest for the first level not worse
    while lo < hi:
        mid = (lo + hi) >> 1
        if sgn * b[base + LW * mid] < key:
            lo = mid + 1
        else:
            hi = mid
    if lo <= pos and b[base + LW * lo] == price:
        return lo
    return -lo - 1


@hot
def _insert_level(b, side, pos, price):
    n = b[side]
    base = b[M_LEV + side]
    for j in range(base + LW * n + LW - 1, base + LW * pos + LW - 1, -1):
        b[j] = b[j - LW]               # move the better levels up by one record
    rec = base + LW * pos
    b[rec + L_PRICE] = price
    b[rec + L_TOTAL] = 0
    b[rec + L_COUNT] = 0
    b[rec + L_HEAD] = -1
    b[rec + L_TAIL] = -1
    b[side] = n + 1


@hot
def _delete_level(b, side, pos):
    n = b[side]
    base = b[M_LEV + side]
    for j in range(base + LW * pos, base + LW * (n - 1)):
        b[j] = b[j + LW]
    b[side] = n - 1


# ----------------------------------------------------------------------------- queries

@hot
def n_levels(b, side):
    """Number of non-empty price levels on a side."""
    return b[side]


@hot
def n_orders(b):
    """Number of live orders in the book."""
    return b[M_LIVE]


@hot
def best_price(b, side):
    """Best price of a side (highest bid, lowest ask), or 0 if the side is empty."""
    n = b[side]
    if n == 0:
        return 0
    return b[b[M_LEV + side] + LW * (n - 1)]


@hot
def best_bid(b):
    return best_price(b, 0)


@hot
def best_ask(b):
    return best_price(b, 1)


@hot
def level_price(b, side, k):
    """Price of the k-th best non-empty level (k = 0 is the touch). Requires k < n_levels."""
    return b[b[M_LEV + side] + LW * (b[side] - 1 - k) + L_PRICE]


@hot
def level_size(b, side, k):
    """Total shares resting at the k-th best level."""
    return b[b[M_LEV + side] + LW * (b[side] - 1 - k) + L_TOTAL]


@hot
def level_count(b, side, k):
    """Number of orders queued at the k-th best level."""
    return b[b[M_LEV + side] + LW * (b[side] - 1 - k) + L_COUNT]


@hot
def level_index(b, side, price):
    """Index among the non-empty levels (0 = best) of the level at `price`, or -1."""
    pos = level_pos(b, side, price)
    if pos < 0:
        return -1
    return b[side] - 1 - pos


@hot
def snapshot(b, K, out):
    """Fill out[side, k] = (price, total shares, order count) for the best K levels per side.

    `out` is an int64 array of shape (2, K, 3). Missing levels are written as zeros.
    """
    for side in range(2):
        n = b[side]
        m = min(n, K)
        rec = b[M_LEV + side] + LW * (n - 1)
        for k in range(m):
            out[side, k, 0] = b[rec + L_PRICE]
            out[side, k, 1] = b[rec + L_TOTAL]
            out[side, k, 2] = b[rec + L_COUNT]
            rec -= LW
        for k in range(m, K):
            out[side, k, 0] = 0
            out[side, k, 1] = 0
            out[side, k, 2] = 0


@hot
def _count_walk(b, steps):
    b[M_WALK] += steps
    if steps > b[M_WALK_MAX]:
        b[M_WALK_MAX] = steps


@hot
def _rank_in_queue(b, slot, qlen):
    """Queue rank of an order (0 = front) given the length of its queue.

    Walks towards the front and the back at the same time and stops at the first end reached,
    so the cost is min(rank, qlen - 1 - rank) steps.
    """
    front = b[HDR + OW * slot + O_PREV]
    back = b[HDR + OW * slot + O_NEXT]
    r = 0
    while True:
        if front < 0:
            _count_walk(b, r)
            return r
        if back < 0:
            _count_walk(b, r)
            return qlen - 1 - r
        front = b[HDR + OW * front + O_PREV]
        back = b[HDR + OW * back + O_NEXT]
        r += 1


@hot
def order_rank(b, slot):
    """(queue rank from the front, queue length) of a live order. Rank 0 executes first.
    (-1, 0) if the slot is not a live order."""
    if not slot_is_live(b, slot):
        return -1, 0
    side = order_side(b, slot)
    pos = level_pos(b, side, order_price(b, slot))
    qlen = b[b[M_LEV + side] + LW * pos + L_COUNT]
    return _rank_in_queue(b, slot, qlen), qlen


@hot
def order_level(b, slot):
    """Level index (0 = best) of the level a live order rests at; -1 if the slot is not live."""
    if not slot_is_live(b, slot):
        return -1
    return level_index(b, order_side(b, slot), order_price(b, slot))


@hot
def _order_at_pos(b, side, pos, rank):
    rec = b[M_LEV + side] + LW * pos
    qlen = b[rec + L_COUNT]
    if rank < 0 or rank >= qlen:
        return -1
    from_back = qlen - 1 - rank
    if rank <= from_back:
        slot = b[rec + L_HEAD]
        for _ in range(rank):
            slot = b[HDR + OW * slot + O_NEXT]
        _count_walk(b, rank)
    else:
        slot = b[rec + L_TAIL]
        for _ in range(from_back):
            slot = b[HDR + OW * slot + O_PREV]
        _count_walk(b, from_back)
    return slot


@hot
def order_at(b, side, price, rank):
    """Slot of the order at queue position `rank` of the level at `price`, or -1.

    This is the lookup a decoder needs: it is told where the order sits, not its id.
    """
    if side < 0 or side > 1:
        return -1
    pos = level_pos(b, side, price)
    if pos < 0:
        return -1
    return _order_at_pos(b, side, pos, rank)


@hot
def order_at_level(b, side, k, rank):
    """Slot of the order at queue position `rank` of the k-th best level, or -1."""
    if side < 0 or side > 1:
        return -1
    n = b[side]
    if k < 0 or k >= n:
        return -1
    return _order_at_pos(b, side, n - 1 - k, rank)


@hot
def price_offsets(b, side, price):
    """(off_same, off_opp): where `price` sits relative to the current book, in whole ticks.

    Prices are compared by their tick number price // TICK (the rare sub-cent remainder
    price % TICK is carried separately as `sub`).
      off_same  ticks behind the same-side best. 0 = joins the touch, > 0 = deeper in the
                book, < 0 = improves the best. NO_REF if the same side is empty.
      off_opp   ticks short of the opposite best. 1 = one tick away from locking the market,
                <= 0 locks or crosses it. NO_REF if the opposite side is empty.
    """
    tk = price // TICK
    sgn = 1 - 2 * side
    off_same = NO_REF
    off_opp = NO_REF
    same = best_price(b, side)
    if same > 0:
        off_same = sgn * (same // TICK - tk)
    opp = best_price(b, 1 - side)
    if opp > 0:
        off_opp = sgn * (opp // TICK - tk)
    return off_same, off_opp


@hot
def price_from_offsets(b, side, off_same, off_opp, sub):
    """Inverse of price_offsets: the price, or 0 when both sides are empty (no reference).

    Uses off_same when the same side is non-empty, otherwise off_opp.
    """
    sgn = 1 - 2 * side
    same = best_price(b, side)
    if same > 0:
        return (same // TICK - sgn * off_same) * TICK + sub
    opp = best_price(b, 1 - side)
    if opp > 0:
        return (opp // TICK - sgn * off_opp) * TICK + sub
    return 0


# ----------------------------------------------------------------------------- updates

@hot
def book_add(b, oid, side, price, size, i, ts):
    """Add a new order at the back of the queue at `price`. Returns its slot or an error (< 0).

    `i` and `ts` are the message index and timestamp; they are stored so that an order's age
    can be read later with order_add_i / order_add_ts. Nothing is changed on error.

    Order id -1 is refused: it is the marker of an empty cell in the id map, so an order
    carrying it could be added but never found again. A side other than 0 or 1 is refused
    too: b[side] would address the wrong part of the array.
    """
    if size <= 0 or price <= 0 or oid == EMPTY or side < 0 or side > 1:
        return ERR_BAD
    cell = _hash_probe(b, oid)
    if b[cell] != EMPTY:
        return ERR_DUP
    pos = level_pos(b, side, price)
    if pos < 0 and b[side] >= b[M_MAX_LEVELS]:
        return ERR_FULL
    slot = b[M_FREE]
    if slot >= 0:
        b[M_FREE] = b[HDR + OW * slot + O_NEXT]
    else:
        slot = b[M_UNUSED]
        if slot >= b[M_MAX_ORDERS]:
            return ERR_FULL
        b[M_UNUSED] = slot + 1
    if pos < 0:
        pos = -pos - 1
        _insert_level(b, side, pos, price)
    b[cell] = oid
    b[cell + 1] = slot
    rec = b[M_LEV + side] + LW * pos
    tail = b[rec + L_TAIL]
    o = HDR + OW * slot
    b[o + O_ID] = oid
    b[o + O_PRICE] = price
    b[o + O_REM] = size
    b[o + O_SIDE] = side
    b[o + O_PREV] = tail
    b[o + O_NEXT] = -1
    b[o + O_ADD_I] = i
    b[o + O_ADD_TS] = ts
    if tail >= 0:
        b[HDR + OW * tail + O_NEXT] = slot
    else:
        b[rec + L_HEAD] = slot
    b[rec + L_TAIL] = slot
    b[rec + L_TOTAL] += size
    b[rec + L_COUNT] += 1
    b[M_LIVE] += 1
    return slot


@hot
def _remove_at(b, slot, pos):
    """Take the order out of its queue (level position known) and free its slot."""
    o = HDR + OW * slot
    side = b[o + O_SIDE]
    rec = b[M_LEV + side] + LW * pos
    prev = b[o + O_PREV]
    nxt = b[o + O_NEXT]
    if prev >= 0:
        b[HDR + OW * prev + O_NEXT] = nxt
    else:
        b[rec + L_HEAD] = nxt
    if nxt >= 0:
        b[HDR + OW * nxt + O_PREV] = prev
    else:
        b[rec + L_TAIL] = prev
    b[rec + L_TOTAL] -= b[o + O_REM]
    b[rec + L_COUNT] -= 1
    if b[rec + L_COUNT] == 0:
        _delete_level(b, side, pos)
    _hash_delete(b, b[o + O_ID])
    b[o + O_REM] = 0                   # marks the slot as dead (see slot_is_live)
    b[o + O_NEXT] = b[M_FREE]
    b[M_FREE] = slot
    b[M_LIVE] -= 1


@hot
def _reduce_at(b, slot, pos, qty):
    """Take `qty` shares off an order; it leaves the book when nothing remains."""
    o = HDR + OW * slot
    rem = b[o + O_REM]
    if qty <= 0:
        return ERR_BAD
    if qty > rem:
        return ERR_OVER
    if qty == rem:
        _remove_at(b, slot, pos)
        return 0
    b[o + O_REM] = rem - qty
    b[b[M_LEV + b[o + O_SIDE]] + LW * pos + L_TOTAL] -= qty
    return rem - qty


@hot
def book_remove(b, slot):
    """Remove a live order (an ITCH delete). Returns the shares it still had, or ERR_UNKNOWN
    if `slot` is not a live order (nothing changed)."""
    if not slot_is_live(b, slot):
        return ERR_UNKNOWN
    rem = order_rem(b, slot)
    _remove_at(b, slot, level_pos(b, order_side(b, slot), order_price(b, slot)))
    return rem


@hot
def book_reduce(b, slot, qty):
    """Cancel or execute `qty` shares of a live order (ITCH X, E, C).

    Returns the shares left (0 means the order has left the book) or an error (< 0). The order
    keeps its place in the queue. ERR_UNKNOWN if `slot` is not a live order.
    """
    if not slot_is_live(b, slot):
        return ERR_UNKNOWN
    return _reduce_at(b, slot, level_pos(b, order_side(b, slot), order_price(b, slot)), qty)


@hot
def book_replace(b, slot, new_oid, new_price, new_size, i, ts):
    """ITCH replace: remove the old order, add a new one with the old side at the back of the
    queue at the new price. Returns the new slot or an error (< 0; nothing changed on error).
    ERR_UNKNOWN if `slot` is not a live order."""
    if not slot_is_live(b, slot):
        return ERR_UNKNOWN
    side = order_side(b, slot)
    if new_size <= 0 or new_price <= 0 or new_oid == EMPTY:
        return ERR_BAD
    if b[side] >= b[M_MAX_LEVELS]:
        return ERR_FULL                 # conservative: checked before anything is removed
    if new_oid != order_id(b, slot) and book_find(b, new_oid) >= 0:
        return ERR_DUP
    book_remove(b, slot)
    return book_add(b, new_oid, side, new_price, new_size, i, ts)


@hot
def apply_message(b, mtype, side, price, size, oid, old_oid, i, ts):
    """Apply one stream message to the book.

    mtype is the stream type code. For A/F: side, price, size, oid. For U: price, size (new),
    oid (new), old_oid. For X/E/C: size, oid. For D: oid. Other arguments are ignored.
    Returns the shares left in the order after the message (the table's `remaining` column),
    or an error code (< 0). On ERR_FULL nothing has changed: b = grow_book(b) and call again.
    A type code outside 0..6 is ERR_BAD (it used to be treated as an execution).
    """
    if mtype < 0 or mtype > T_U:
        return ERR_BAD
    if mtype <= T_F:
        slot = book_add(b, oid, side, price, size, i, ts)
        if slot < 0:
            return slot
        return size
    if mtype == T_U:
        slot = book_find(b, old_oid)
        if slot < 0:
            return ERR_UNKNOWN
        slot = book_replace(b, slot, oid, price, size, i, ts)
        if slot < 0:
            return slot
        return size
    slot = book_find(b, oid)
    if slot < 0:
        return ERR_UNKNOWN
    if mtype == T_D:
        book_remove(b, slot)
        return 0
    return book_reduce(b, slot, size)


@alloc
def _replay_kernel(ts, typ, side, price, size, oid, old_oid, stop, info):
    b = new_book(4096)
    for i in range(stop):
        st = apply_message(b, typ[i], side[i], price[i], size[i], oid[i], old_oid[i], i, ts[i])
        if st == ERR_FULL:
            b = grow_book(b)
            st = apply_message(b, typ[i], side[i], price[i], size[i], oid[i], old_oid[i], i, ts[i])
        if st < 0:
            info[0] = i + 1
            return b
    return b


_REPLAY_COLUMNS = ("ts", "type", "side", "price", "size", "order_id", "old_order_id")


def _length(arrays, names, what="stream"):
    """Common length of the named columns. The compiled kernels do not check array bounds, so
    a column shorter than the others would be read past its end; refuse it here instead."""
    n = len(arrays[names[0]])
    for name in names:
        a = arrays[name]
        if getattr(a, "ndim", 1) != 1 or len(a) != n:
            raise ValueError(f"{what}: column {name!r} has shape {np.shape(a)}, expected ({n},)")
    return n


def replay(stream, stop=None):
    """The book after the first `stop` messages of a stream (all of them by default)."""
    n = _length(stream, _REPLAY_COLUMNS)
    stop = n if stop is None else min(int(stop), n)
    info = np.zeros(2, np.int64)
    b = _replay_kernel(stream["ts"], stream["type"], stream["side"], stream["price"],
                       stream["size"], stream["order_id"], stream["old_order_id"], stop, info)
    if info[0]:
        raise ValueError(f"message {info[0] - 1} cannot be applied to the book")
    return b


@hot
def dump_side(b, side, out):
    """Write every live order of a side into out[j] = (price, rank, id, remaining), levels from
    the best outwards and each queue front to back. Returns the number of rows written.
    Used by tests to compare two books order by order."""
    j = 0
    n = b[side]
    for k in range(n):
        rec = b[M_LEV + side] + LW * (n - 1 - k)
        slot = b[rec + L_HEAD]
        r = 0
        while slot >= 0:
            out[j, 0] = b[rec + L_PRICE]
            out[j, 1] = r
            out[j, 2] = order_id(b, slot)
            out[j, 3] = order_rem(b, slot)
            slot = b[HDR + OW * slot + O_NEXT]
            r += 1
            j += 1
    return j


# ----------------------------------------------------------------------------- canonical events
#
# The canonical representation re-expresses each message against the book as it stood BEFORE
# the message. A reference to an existing order is written as "the order at queue position r
# of the level at price p on side s" instead of an order id, which is what makes the stream
# independent of the market-wide id counter (Track B).
#
# Fields the decoder reads (a codec must transmit these, or an equivalent set, see below):
#   dt          int64   ns since the previous message of this symbol (first message: since midnight)
#   type        uint8   stream type code
#   side        uint8   A/F: side of the new order. D/X/E/C/U: side of the referenced order.
#   price       int64   A/F: limit price. U: new limit price. C: execution price. Else 0.
#   size        int32   A/F: shares. U: new shares. X: cancelled. E/C: executed. D: 0.
#   mpid        uint32  F only, else 0
#   printable   uint8   C only (1 for every other type)
#   ref_price   int64   D/X/E/C/U: limit price of the referenced order. Else 0.
#   ref_rank    int32   D/X/E/C/U: its queue position counted from the front (0 = next to execute)
#   new_id      int64   A/F/U: the new order id (Track A only). Else 0.
#
# Equivalent "relative" fields (decode_canonical(mode="relative") reads these instead of
# price and ref_price, which proves they are sufficient):
#   off_same    int32   for `price` (A/F/U/C): ticks behind the same-side best, see price_offsets
#   off_opp     int32   for `price`: ticks short of the opposite best
#   sub         uint8   price % TICK, the sub-cent part (0 except for a handful of orders)
#   ref_level   int32   index of the referenced order's level among the side's non-empty levels
#
# Context a decoder can recompute itself from its own book (never needs transmitting):
#   ref_off       int32  ticks between the referenced order's level and the same-side best
#   ref_qlen      int32  orders queued at that level before the message
#   ref_rem       int32  shares the order had before the message
#   ref_age_msgs  int32  messages of this symbol since the order was added
#   ref_age_ns    int64  nanoseconds since the order was added
#
# For U the offsets describe the NEW price against the book before the message, i.e. with the
# old order still resting. For C they describe the execution price, on the resting order's side.

CANON_DTYPES = {
    "dt": np.int64, "type": np.uint8, "side": np.uint8, "price": np.int64, "size": np.int32,
    "mpid": np.uint32, "printable": np.uint8, "ref_price": np.int64, "ref_rank": np.int32,
    "new_id": np.int64,
    "off_same": np.int32, "off_opp": np.int32, "sub": np.uint8, "ref_level": np.int32,
    "ref_off": np.int32, "ref_qlen": np.int32, "ref_rem": np.int32, "ref_age_msgs": np.int32,
    "ref_age_ns": np.int64,
}
CANON_FIELDS = tuple(CANON_DTYPES)
# What decode_canonical reads in each mode (new ids are passed separately).
DECODE_FIELDS_PRICE = ("dt", "type", "side", "price", "size", "mpid", "printable", "ref_price", "ref_rank")
DECODE_FIELDS_RELATIVE = ("dt", "type", "side", "price", "off_same", "off_opp", "sub", "size", "mpid",
                          "printable", "ref_level", "ref_rank")


@alloc
def _encode_kernel(ts, typ, side, price, size, oid, old_oid, mpid, printable,
                   dt, c_side, c_price, c_size, c_mpid, c_printable, ref_price, ref_rank, new_id,
                   off_same, off_opp, sub, ref_level, ref_off, ref_qlen, ref_rem, ref_age_msgs,
                   ref_age_ns, info):
    """Fill the canonical arrays. Returns -1 on success or the index of the first bad message
    (its error code goes to info[0]). info[1:] receives book statistics."""
    b = new_book(4096)
    prev_ts = 0
    max_live = 0
    max_lev = 0
    for i in range(len(ts)):
        t = typ[i]
        if t < 0 or t > T_U:                                # not one of the seven message types
            info[0] = ERR_BAD
            return i
        dt[i] = ts[i] - prev_ts
        prev_ts = ts[i]
        if t <= T_F:                                        # A, F: a new order
            s = side[i]
            c_side[i] = s
            c_price[i] = price[i]
            c_size[i] = size[i]
            c_mpid[i] = mpid[i]
            new_id[i] = oid[i]
            off_same[i], off_opp[i] = price_offsets(b, s, price[i])
            sub[i] = price[i] % TICK
            st = book_add(b, oid[i], s, price[i], size[i], i, ts[i])
            if st == ERR_FULL:
                b = grow_book(b)
                st = book_add(b, oid[i], s, price[i], size[i], i, ts[i])
        else:                                               # D, X, E, C, U: an existing order
            slot = book_find(b, old_oid[i] if t == T_U else oid[i])
            if slot < 0:
                info[0] = ERR_UNKNOWN
                return i
            s = order_side(b, slot)
            rp = order_price(b, slot)
            n = b[s]
            pos = level_pos(b, s, rp)
            qlen = b[b[M_LEV + s] + LW * pos + L_COUNT]
            c_side[i] = s
            ref_price[i] = rp
            ref_rank[i] = _rank_in_queue(b, slot, qlen)
            ref_level[i] = n - 1 - pos
            ref_off[i] = abs(best_price(b, s) // TICK - rp // TICK)
            ref_qlen[i] = qlen
            ref_rem[i] = order_rem(b, slot)
            ref_age_msgs[i] = i - order_add_i(b, slot)
            ref_age_ns[i] = ts[i] - order_add_ts(b, slot)
            if t == T_D:
                _remove_at(b, slot, pos)
                st = 0
            elif t == T_U:
                c_price[i] = price[i]
                c_size[i] = size[i]
                new_id[i] = oid[i]
                off_same[i], off_opp[i] = price_offsets(b, s, price[i])
                sub[i] = price[i] % TICK
                st = book_replace(b, slot, oid[i], price[i], size[i], i, ts[i])
                if st == ERR_FULL:
                    b = grow_book(b)
                    st = book_replace(b, slot, oid[i], price[i], size[i], i, ts[i])
            else:                                           # X, E, C
                c_size[i] = size[i]
                if t == T_C:
                    c_price[i] = price[i]
                    c_printable[i] = printable[i]
                    off_same[i], off_opp[i] = price_offsets(b, s, price[i])
                    sub[i] = price[i] % TICK
                st = _reduce_at(b, slot, pos, size[i])
        if st < 0:
            info[0] = st
            return i
        if b[M_LIVE] > max_live:
            max_live = b[M_LIVE]
        if b[0] > max_lev:
            max_lev = b[0]
        if b[1] > max_lev:
            max_lev = b[1]
    info[1] = max_live
    info[2] = max_lev
    info[3] = b[M_WALK]
    info[4] = b[M_WALK_MAX]
    info[5] = b[M_LIVE]
    return -1


def _check_fits(arrays, names, what):
    """Raise if a column holds a value its canonical dtype cannot represent.

    The kernels copy these columns into fixed-width arrays (size int32, mpid uint32, ...). A
    stream from load_stream always fits; one assembled by hand from wider arrays might not,
    and numba would wrap the value silently."""
    for name in names:
        a = np.asarray(arrays[name])
        if a.size == 0 or a.dtype == CANON_DTYPES[name]:
            continue
        info = np.iinfo(CANON_DTYPES[name])
        if int(a.min()) < info.min or int(a.max()) > info.max:
            raise ValueError(f"{what}: column {name!r} has a value outside {CANON_DTYPES[name].__name__}")


def encode_canonical(stream, return_info=False):
    """Stream (dict of arrays from lobzip.data.load_stream) -> canonical events (dict of arrays).

    Reads only the free columns of the stream: ts, type, order_id, old_order_id, and side /
    price / size / mpid / printable where they carry information. The derivable columns
    (remaining, the side and price of a D/X/E, ...) are not read; decode_canonical regenerates
    them, and the round trip is the proof that they are derivable.

    With return_info=True also returns {'max_live_orders', 'max_levels', 'walk_steps',
    'walk_max', 'live_at_end'} measured during the pass.
    """
    n = _length(stream, _REPLAY_COLUMNS + ("mpid", "printable"))
    _check_fits(stream, ("type", "side", "size", "mpid", "printable"), "stream")
    if n and int(stream["price"].max()) // TICK - int(stream["price"].min()) // TICK >= 2**31 - 1:
        raise ValueError("stream: prices span 2^31 ticks or more; tick offsets would not fit int32")
    c = {k: np.zeros(n, dtype=d) for k, d in CANON_DTYPES.items()}
    c["type"] = np.array(stream["type"], dtype=np.uint8)
    c["printable"][:] = 1
    c["off_same"][:] = NO_REF
    c["off_opp"][:] = NO_REF
    info = np.zeros(8, np.int64)
    bad = _encode_kernel(
        stream["ts"], stream["type"], stream["side"], stream["price"], stream["size"],
        stream["order_id"], stream["old_order_id"], stream["mpid"], stream["printable"],
        c["dt"], c["side"], c["price"], c["size"], c["mpid"], c["printable"], c["ref_price"],
        c["ref_rank"], c["new_id"], c["off_same"], c["off_opp"], c["sub"], c["ref_level"],
        c["ref_off"], c["ref_qlen"], c["ref_rem"], c["ref_age_msgs"], c["ref_age_ns"], info)
    if bad >= 0:
        raise ValueError(f"message {bad} cannot be applied to the book (error {info[0]})")
    if return_info:
        return c, {"max_live_orders": int(info[1]), "max_levels": int(info[2]),
                   "walk_steps": int(info[3]), "walk_max": int(info[4]), "live_at_end": int(info[5])}
    return c


@alloc
def _decode_kernel(relative, dt, typ, c_side, c_price, c_size, c_mpid, c_printable, ref_price,
                   ref_rank, off_same, off_opp, sub, ref_level, new_id, have_ids,
                   ts, side, price, size, remaining, printable, order_id_out, old_order_id, mpid,
                   info):
    """Rebuild the stream from canonical events, maintaining the same book as the encoder."""
    b = new_book(4096)
    now = 0
    next_id = 0
    for i in range(len(dt)):
        t = typ[i]
        s = c_side[i]
        if t < 0 or t > T_U or s < 0 or s > 1:   # garbage in: stop instead of guessing
            info[0] = ERR_BAD
            return i
        now += dt[i]
        ts[i] = now
        side[i] = s
        printable[i] = 1
        nid = 0
        p = 0
        if t <= T_F or t == T_U:                 # every new order gets an id
            next_id += 1
            nid = new_id[i] if have_ids else next_id
        if t <= T_F or t == T_U or t == T_C:     # messages that carry a price of their own
            p = c_price[i]
            if relative and (b[0] > 0 or b[1] > 0):
                p = price_from_offsets(b, s, off_same[i], off_opp[i], sub[i])
        if t <= T_F:
            st = book_add(b, nid, s, p, c_size[i], i, now)
            if st == ERR_FULL:
                b = grow_book(b)
                st = book_add(b, nid, s, p, c_size[i], i, now)
            price[i] = p
            size[i] = c_size[i]
            remaining[i] = c_size[i]
            order_id_out[i] = nid
            mpid[i] = c_mpid[i]
        else:
            if relative:
                slot = order_at_level(b, s, ref_level[i], ref_rank[i])
            else:
                slot = order_at(b, s, ref_price[i], ref_rank[i])
            if slot < 0:
                info[0] = ERR_UNKNOWN
                return i
            rp = order_price(b, slot)
            rem = order_rem(b, slot)
            order_id_out[i] = order_id(b, slot)
            if t == T_D:
                price[i] = rp
                size[i] = rem
                remaining[i] = 0
                book_remove(b, slot)
                st = 0
            elif t == T_U:
                old_order_id[i] = order_id(b, slot)
                order_id_out[i] = nid
                price[i] = p
                size[i] = c_size[i]
                remaining[i] = c_size[i]
                st = book_replace(b, slot, nid, p, c_size[i], i, now)
                if st == ERR_FULL:
                    b = grow_book(b)
                    st = book_replace(b, slot, nid, p, c_size[i], i, now)
            else:                                # X, E, C
                price[i] = rp
                if t == T_C:
                    price[i] = p
                    printable[i] = c_printable[i]
                size[i] = c_size[i]
                st = book_reduce(b, slot, c_size[i])
                if st >= 0:
                    remaining[i] = st
        if st < 0:
            info[0] = st
            return i
    return -1


def decode_canonical(canon, new_ids=None, mode="price"):
    """Canonical events -> stream (the ten coded columns; `seq` is not part of the benchmark).

    new_ids   None (Track B): new orders are numbered 1, 2, 3, ... in order of appearance, so the
              result equals relabel_ids(original stream). Otherwise an int64 array of length n
              holding the order id of every A/F/U message (canon['new_id']; Track A): the result
              equals the original stream exactly.
    mode      "price": reads DECODE_FIELDS_PRICE (absolute prices).
              "relative": reads DECODE_FIELDS_RELATIVE (tick offsets, level index); `price` is
              then used only for a message that arrives while both sides are empty.
    The dict only needs to contain the fields of the chosen mode.
    """
    if mode not in ("price", "relative"):
        raise ValueError("mode must be 'price' or 'relative'")
    relative = mode == "relative"
    need = DECODE_FIELDS_RELATIVE if relative else DECODE_FIELDS_PRICE
    missing = [k for k in need if k not in canon]
    if missing:
        raise ValueError(f"canonical events: mode {mode!r} needs the fields {missing}")
    n = _length(canon, [k for k in CANON_FIELDS if k in canon], "canonical events")
    if new_ids is not None and np.shape(new_ids) != (n,):
        raise ValueError(f"new_ids has shape {np.shape(new_ids)}, expected ({n},): one entry per event")
    _check_fits(canon, [k for k in ("type", "side", "size", "mpid", "printable", "ref_rank", "off_same",
                                    "off_opp", "sub", "ref_level") if k in canon], "canonical events")
    z32 = np.zeros(n, np.int32)
    z64 = np.zeros(n, np.int64)
    z8 = np.zeros(n, np.uint8)
    get = lambda k, z: canon[k] if k in canon else z
    have_ids = new_ids is not None
    ids = np.ascontiguousarray(new_ids, dtype=np.int64) if have_ids else z64
    out = {
        "ts": np.zeros(n, np.int64), "type": np.array(canon["type"], dtype=np.uint8),
        "side": np.zeros(n, np.uint8), "price": np.zeros(n, np.int64), "size": np.zeros(n, np.int32),
        "remaining": np.zeros(n, np.int32), "printable": np.zeros(n, np.uint8),
        "order_id": np.zeros(n, np.int64), "old_order_id": np.zeros(n, np.int64),
        "mpid": np.zeros(n, np.uint32),
    }
    info = np.zeros(8, np.int64)
    bad = _decode_kernel(
        relative, canon["dt"], canon["type"], canon["side"], canon["price"], canon["size"],
        canon["mpid"], canon["printable"], get("ref_price", z64), canon["ref_rank"],
        get("off_same", z32), get("off_opp", z32), get("sub", z8), get("ref_level", z32),
        ids, have_ids,
        out["ts"], out["side"], out["price"], out["size"], out["remaining"], out["printable"],
        out["order_id"], out["old_order_id"], out["mpid"], info)
    if bad >= 0:
        raise ValueError(f"canonical event {bad} cannot be applied to the book (error {info[0]})")
    return out


# ----------------------------------------------------------------------------- stream helpers

@alloc
def _relabel_kernel(typ, side, price, size, oid, old_oid, ts, new_oid, new_old):
    """Replay the book and hand out labels 1, 2, 3, ... to new orders in order of appearance.

    The label of a live order is kept in an array indexed by its book slot."""
    b = new_book(4096)
    label = np.zeros(b[M_MAX_ORDERS], np.int64)
    next_id = 0
    for i in range(len(typ)):
        t = typ[i]
        old_label = 0
        if t > T_F:
            slot = book_find(b, old_oid[i] if t == T_U else oid[i])
            if slot < 0:
                return i
            old_label = label[slot]
        st = apply_message(b, t, side[i], price[i], size[i], oid[i], old_oid[i], i, ts[i])
        if st == ERR_FULL:
            b = grow_book(b)
            st = apply_message(b, t, side[i], price[i], size[i], oid[i], old_oid[i], i, ts[i])
        if st < 0:
            return i
        if t <= T_F or t == T_U:
            if len(label) < b[M_MAX_ORDERS]:               # the book grew: grow the label array
                bigger = np.zeros(b[M_MAX_ORDERS], np.int64)
                bigger[:len(label)] = label
                label = bigger
            next_id += 1
            label[book_find(b, oid[i])] = next_id
            new_oid[i] = next_id
            new_old[i] = old_label                          # 0 unless this is a replace
        else:
            new_oid[i] = old_label
    return -1


def relabel_ids(stream):
    """A copy of the stream with order ids replaced by 1, 2, 3, ... in order of appearance.

    Two streams describe the same L3 book trajectory exactly when their relabelled versions are
    equal, so this is the comparison to use for Track B:
        streams_equal(relabel_ids(original), decode_canonical(canon))
    """
    n = _length(stream, CODED_COLUMNS)
    out = {k: np.array(stream[k]) for k in CODED_COLUMNS}
    new_oid = np.zeros(n, np.int64)
    new_old = np.zeros(n, np.int64)
    bad = _relabel_kernel(stream["type"], stream["side"], stream["price"], stream["size"],
                          stream["order_id"], stream["old_order_id"], stream["ts"], new_oid, new_old)
    if bad >= 0:
        raise ValueError(f"message {bad} cannot be applied to the book")
    out["order_id"], out["old_order_id"] = new_oid, new_old
    return out


def streams_equal(a, b, columns=CODED_COLUMNS):
    """True when two streams agree exactly on every listed column."""
    return all(np.array_equal(a[k], b[k]) for k in columns)


def first_difference(a, b, columns=CODED_COLUMNS):
    """(column, index) of the first disagreement between two streams, or None."""
    best = None
    for k in columns:
        if len(a[k]) != len(b[k]):
            return k, min(len(a[k]), len(b[k]))
        d = np.flatnonzero(a[k] != b[k])
        if len(d) and (best is None or d[0] < best[1]):
            best = (k, int(d[0]))
    return best


# ----------------------------------------------------------------------------- derivable columns

@alloc
def _derivable_kernel(ts, typ, side, price, size, remaining, printable, oid, old_oid, mpid, bad):
    b = new_book(4096)
    for i in range(len(ts)):
        t = typ[i]
        if printable[i] != 1 and t != T_C:
            bad[5] += 1
        if old_oid[i] != 0 and t != T_U:
            bad[6] += 1
        if mpid[i] != 0 and t != T_F:
            bad[7] += 1
        if t > T_F:
            slot = book_find(b, old_oid[i] if t == T_U else oid[i])
            if slot < 0:
                return i
            if side[i] != order_side(b, slot):
                bad[0] += 1                               # side of a reference
            if (t == T_D or t == T_X or t == T_E) and price[i] != order_price(b, slot):
                bad[1] += 1                               # price of D / X / E
            if t == T_D and size[i] != order_rem(b, slot):
                bad[2] += 1                               # size of D
            if t == T_C and price[i] == order_price(b, slot):
                bad[8] += 1                               # informational: C at the resting price
        st = apply_message(b, t, side[i], price[i], size[i], oid[i], old_oid[i], i, ts[i])
        if st == ERR_FULL:
            b = grow_book(b)
            st = apply_message(b, t, side[i], price[i], size[i], oid[i], old_oid[i], i, ts[i])
        if st < 0:
            return i
        if remaining[i] != st:
            if t <= T_F or t == T_U:
                bad[4] += 1                               # remaining of an add or replace
            else:
                bad[3] += 1                               # remaining of D / X / E / C
    bad[9] = b[M_LIVE]
    return -1


def check_derivable(stream):
    """Count, for one stream, how often each "derivable" column disagrees with the book replay.

    Every count is 0 on the 120 panel symbol-days (measured), which is the evidence that these
    columns need not be transmitted. `c_at_resting_price` and `live_at_end` are informational.
    """
    _length(stream, CODED_COLUMNS)
    bad = np.zeros(10, np.int64)
    err = _derivable_kernel(stream["ts"], stream["type"], stream["side"], stream["price"],
                            stream["size"], stream["remaining"], stream["printable"],
                            stream["order_id"], stream["old_order_id"], stream["mpid"], bad)
    if err >= 0:
        raise ValueError(f"message {err} cannot be applied to the book")
    names = ("ref_side", "ref_price_DXE", "size_D", "remaining_DXEC", "remaining_AFU",
             "printable_nonC", "old_order_id_nonU", "mpid_nonF", "c_at_resting_price", "live_at_end")
    return dict(zip(names, bad.tolist()))


# ----------------------------------------------------------------------------- features

@alloc
def _features_kernel(ts, typ, side, price, size, oid, old_oid, K, best, off, lsize, lcount):
    b = new_book(4096)
    for i in range(len(ts)):
        for s in range(2):
            n = b[s]
            if n > 0:
                rec = b[M_LEV + s] + LW * (n - 1)
                top = b[rec + L_PRICE]
                best[i, s] = top
                tk = top // TICK
                for k in range(min(n, K)):
                    if b[rec + L_TOTAL] > 2147483647:
                        return -(i + 2)                   # would not fit the int32 output
                    off[i, s, k] = abs(b[rec + L_PRICE] // TICK - tk)
                    lsize[i, s, k] = b[rec + L_TOTAL]
                    lcount[i, s, k] = b[rec + L_COUNT]
                    rec -= LW
        st = apply_message(b, typ[i], side[i], price[i], size[i], oid[i], old_oid[i], i, ts[i])
        if st == ERR_FULL:
            b = grow_book(b)
            st = apply_message(b, typ[i], side[i], price[i], size[i], oid[i], old_oid[i], i, ts[i])
        if st < 0:
            return i
    return -1


def book_features(stream, K=10):
    """The book as it stood BEFORE every message, for use as model inputs. One pass.

    Returns a dict of arrays (n = number of messages; axis 1 is the side, 0 bid, 1 ask):
        best   int64 (n, 2)     best bid and best ask price, 0 if the side is empty
        off    int32 (n, 2, K)  ticks between level k and the touch (level 0 is always 0);
                                -1 where the side has fewer than k+1 levels
        size   int32 (n, 2, K)  total shares at level k (0 where missing)
        count  int32 (n, 2, K)  number of orders at level k (0 where missing)
    Row i depends only on messages 0 .. i-1, so it is legal context for coding message i.
    Memory is 24*K + 16 bytes per message (256 bytes at K = 10).
    """
    n = _length(stream, _REPLAY_COLUMNS)
    best = np.zeros((n, 2), np.int64)
    off = np.full((n, 2, K), -1, np.int32)
    lsize = np.zeros((n, 2, K), np.int32)
    lcount = np.zeros((n, 2, K), np.int32)
    bad = _features_kernel(stream["ts"], stream["type"], stream["side"], stream["price"],
                           stream["size"], stream["order_id"], stream["old_order_id"], K,
                           best, off, lsize, lcount)
    if bad >= 0:
        raise ValueError(f"message {bad} cannot be applied to the book")
    if bad < -1:
        raise OverflowError(f"before message {-bad - 2} a level holds more than 2^31 - 1 shares, "
                            "which the int32 `size` output cannot hold")
    return {"best": best, "off": off, "size": lsize, "count": lcount}
