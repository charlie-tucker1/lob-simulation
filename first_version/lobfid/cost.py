# Author: Claude Code (fallback, 2026-11-30) for T4, not committed by Fri Nov 6 12:15; reviewed-by: unreviewed; see ATTRIBUTION.md
"""T4, the price of one child order against one book row (directive §5.5 T4; SPEC S-4). The cost in bps that
this returns is the unit every cost table of the project is written in.

A child of `size` shares takes liquidity: a buy (side +1) walks the asks, a sell (side -1) walks the bids. It
starts at the best level of that resting side and goes deeper, taking as much as each level holds, until it is
filled or the row has no more levels. Levels are walked in row order: the row is trusted to be sorted best first.

    avg_price     = sum over the levels touched of (price * shares taken there) / shares filled
    cost_bps      = 10,000 * (avg_price - mid) / mid        for a buy
                    10,000 * (mid - avg_price) / mid        for a sell
    fill_fraction = shares filled / size

Sign, stated once: cost_bps > 0 means the child paid worse than the arrival mid (a buy above it, a sell below
it). Against the row the mid was taken from, a child that fits inside the best queue costs the half-spread.

Worked case: asks 100 @ 50100 and 100 @ 50200, bids from 50000, so mid = 50050. Buy 150:
    100 @ 50100 + 50 @ 50200 = 7,520,000;  avg = 7,520,000 / 150 = 50133.33;  cost = 10,000 * 83.33 / 50050 = 16.65 bps

Book row (SPEC S-1): 40 integers, [ask_px, ask_sz, bid_px, bid_sz] x 10 levels, level 0 = the touch, prices in
dollars x 10,000. A missing level carries the sentinel price 9999999999 (ask) or -9999999999 (bid) and size 0.
arrival_mid is the caller's (best ask + best bid) / 2 just before the moment. It is taken as given and never
recomputed from `book`, because the caller prices a later row against the mid at arrival.

The fills are added up in Python integers, so the sums are exact; the only rounding is in the one division
that makes avg_price and in the bps formula after it.

Decided here, where the spec leaves the behaviour open:
    partial fill     the row holds fewer than `size` shares: cost_bps is NaN and fill_fraction < 1 (decided on
                     the integers). avg_price is then the average over the shares that did fill; the spec's
                     "/ s" equals this on a full fill.
    nothing to fill  the resting side has no usable level: (NaN, NaN, 0.0).
    levels skipped   a level whose price is a sentinel, or whose size is 0 or negative, has nothing to take.
                     A sentinel is recognised by its price, so it cannot enter the sum whatever its size.
    depth            "the visible side" is the 10 levels of the row; the function takes no K.
    exhausted_book   no counter is kept here; the caller counts the children with fill_fraction < 1.
    bad arguments    a size that is not a whole number >= 1, a side other than +1 or -1, an arrival_mid that
                     is not finite and > 0, or a row that is not 40 values raises ValueError.
Returns a plain 3-tuple of Python floats in the order of SPEC S-1 ChildFill.
"""
from __future__ import annotations

import math

SENT_ASK, SENT_BID = 9999999999, -9999999999
N_LEVELS = 10


def price_child(book, side, size, arrival_mid):
    """Price a child of `size` shares, aggressor `side` (+1 buy, -1 sell), against the 40-int row `book`.
    Returns (avg_price, cost_bps, fill_fraction)."""
    if side not in (1, -1):
        raise ValueError(f"side must be +1 (buy) or -1 (sell), got {side}")
    if len(book) != 4 * N_LEVELS:
        raise ValueError(f"a book row has {4 * N_LEVELS} integers, got {len(book)}")
    if not 1 <= size < math.inf or int(size) != size:
        raise ValueError(f"size must be a whole number >= 1, got {size}")
    wanted = int(size)
    mid = float(arrival_mid)
    if not (math.isfinite(mid) and mid > 0.0):
        raise ValueError(f"arrival_mid must be finite and > 0, got {arrival_mid}")

    price_col = 0 if side == 1 else 2               # a buy walks the asks (price at 4i), a sell the bids (4i + 2)

    filled = 0                                      # shares taken so far
    notional = 0                                    # sum of price * shares taken, an exact integer
    for level in range(N_LEVELS):                   # level 0 is the touch, then deeper
        if filled == wanted:
            break
        price = int(book[4 * level + price_col])
        resting = int(book[4 * level + price_col + 1])
        if price in (SENT_ASK, SENT_BID) or resting <= 0:   # no level here, or nothing resting on it
            continue
        take = min(wanted - filled, resting)
        filled += take
        notional += price * take

    fill_fraction = filled / wanted
    if filled == 0:
        return math.nan, math.nan, fill_fraction
    avg_price = notional / filled                   # the one division; filled == wanted on a full fill
    if filled < wanted:                             # the row ran out: a price for what filled, no cost
        return avg_price, math.nan, fill_fraction
    if side == 1:
        cost_bps = 10_000.0 * (avg_price - mid) / mid
    else:
        cost_bps = 10_000.0 * (mid - avg_price) / mid
    return avg_price, cost_bps, fill_fraction
