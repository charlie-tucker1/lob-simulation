# Author: Claude Code, 2026-10-27; revised 2026-11-09; reviewed-by: unreviewed; see ATTRIBUTION.md
"""The simulator loop (directive §12.1–12.3): sample five positions under structural masking -> decode -> Book.apply
-> append the LOBSTER rows -> slide the context. The sampler is injected (lobfid.sample for the transformer; a
deterministic stand-in in tests). Imports lobfid.book and lobfid.tokenizer at top level, honestly.

Also the three conventions that sit between order-level LOBSTER rows and the level-level engine (SPEC S-11):
engine_message (a delete of one order is a cancel of its size at the level), replace_pair_first_rows /
pre_state_rows (an ITCH replace is two rows sharing one book row), and assign_order_ids (which order a
level-addressed cancel or execution is attributed to when a rollout is exported)."""
from __future__ import annotations

import json
import pathlib
import re
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from lobfid.book import Book
from lobfid.tokenizer import decode, encode, field_ranges

GEN_RE = re.compile(r"^(?P<symbol>[A-Z]+)_(?P<date>\d{4}-\d{2}-\d{2})_(?P<kind>message|orderbook)_real_id_(?P<rid>\d{5})_gen_id_(?P<gid>\d+)\.csv$")
COLS = ["time", "event_type", "order_id", "size", "price", "direction"]
SENT_ASK, SENT_BID = 9999999999, -9999999999


def counters_template():
    return {"steps": 0, "samples": 0, "invalid": 0, "invalid_cancel_at_empty": 0, "invalid_market_at_empty": 0,
            "invalid_offset_beyond_k": 0, "invalid_crossing": 0, "crossing_attempts": 0, "empty_touch_steps": 0,
            "cancel_clipped": 0, "skipped_steps": 0, "market_exhausted": 0, "messages_written": 0}


@dataclass
class RolloutResult:
    msgs: list = field(default_factory=list)
    book_rows: np.ndarray = None
    times: list = field(default_factory=list)
    counters: dict = field(default_factory=counters_template)
    wall_s: float = 0.0
    seed_row: np.ndarray = None      # the book the rollout started from (order-id attribution at export)


def engine_message(msg):
    """Order-level message -> level-level engine message (SPEC S-11). A real or sampled type 3 deletes ONE order of
    `size`; at level resolution that is a cancel of `size` at the level, which is the engine's type 2. The engine's
    own type 3 empties the whole level and is reached only when the cancel is at least as large as the level."""
    return (2,) + tuple(msg[1:]) if msg[0] == 3 else tuple(msg)


def replace_pair_first_rows(msgs, books):
    """Boolean mask of the delete row of each replace pair (SPEC S-11). itch-book writes an ITCH replace as a
    delete row and an add row at one timestamp, and both rows carry the book AFTER the whole replace; so the
    delete row's book is not the state after the delete, and the add row's predecessor is not its pre-state."""
    et = msgs["event_type"].to_numpy()
    dt = msgs["dt_ns"].to_numpy()
    mask = np.zeros(len(msgs), dtype=bool)
    if len(msgs) > 1:
        mask[:-1] = (et[:-1] == 3) & (et[1:] == 1) & (dt[1:] == 0) & np.all(books[:-1] == books[1:], axis=1)
    return mask


def pre_state_rows(msgs, books, K):
    """pre[i] = the 40-int book row message i arrived on. That is books[i-1], except for the add row of a replace
    pair, whose pre-state is rebuilt by applying the pair's delete to the row before the pair (SPEC S-11).
    pre[0] = books[0]: the state before the first trimmed message is not in the trimmed files."""
    pre = np.vstack([books[:1], books[:-1]]).copy()
    first = np.flatnonzero(replace_pair_first_rows(msgs, books))
    et = msgs["event_type"].to_numpy(); side = msgs["direction"].to_numpy(); px = msgs["price"].to_numpy(); sz = msgs["size"].to_numpy()
    rebuilt = 0
    for i in first:
        if i == 0:
            continue
        try:
            applied = Book.from_snapshot(books[i - 1], K).apply(engine_message((3, int(side[i]), int(px[i]), int(sz[i]), 0)))
        except ValueError:
            continue
        if applied[0]:
            pre[i + 1] = applied[1]
            rebuilt += 1
    return pre, {"replace_pairs": int(len(first)), "pre_states_rebuilt": rebuilt}


def gen_name(symbol, date, kind, real_id, gen_id):
    return f"{symbol}_{date}_{kind}_real_id_{int(real_id):05d}_gen_id_{int(gen_id)}.csv"


def _levels(row, side):
    p, s = (row[2::4], row[3::4]) if side == 1 else (row[0::4], row[1::4])
    keep = (p != (SENT_BID if side == 1 else SENT_ASK)) & (s > 0)
    return p[keep], s[keep]


def _classify_invalid(msg, row, K):
    """Semantic invalidity against the current row (SPEC S-2 rules); returns a counter name or None."""
    et, side, price, size, dt = msg
    p, s = _levels(row, side)
    po, _ = _levels(row, -side)
    ref = int(p[0]) if len(p) else (int(po[0]) - side * 100 if len(po) else None)
    if ref is None:
        return "invalid_market_at_empty" if et == 4 else "invalid_cancel_at_empty" if et in (2, 3) else None
    off = (ref - price) // 100 if side == 1 else (price - ref) // 100
    if off >= K or off <= -K:
        return "invalid_offset_beyond_k"
    if et == 4:
        return None if len(p) else "invalid_market_at_empty"
    if et in (2, 3):
        return None if np.any(p == price) else "invalid_cancel_at_empty"
    if et == 1 and len(po):
        if (side == 1 and price >= po[0]) or (side == -1 and price <= po[0]):
            return "invalid_crossing"
    return None


def prefix_tokens(book_row, bins):
    """The 40-token book-snapshot prefix (SPEC S-6): per level x side an (offset bin, size bin) pair, 10 levels, asks then bids."""
    fr = field_ranges(bins)
    off_lo, off_hi = fr["offset"]
    size_lo = fr["size"][0]
    K = bins[2]
    toks = []
    for side in (-1, 1):
        p, s = _levels(book_row, side)
        ref = int(p[0]) if len(p) else None
        for lvl in range(10):
            if lvl < len(p) and ref is not None:
                off = (ref - int(p[lvl])) // 100 if side == 1 else (int(p[lvl]) - ref) // 100
                off = max(-K, min(K, off))
                sb = int(np.searchsorted(np.asarray(bins[0]), int(s[lvl]), side="right"))
                sb = min(sb, len(bins.size_values) - 1)
                toks += [off_lo + off + K, size_lo + sb]
            else:
                toks += [off_hi - 1, size_lo]  # empty level: the +K offset token and the smallest size bin
    return toks


def prefix_tokens_many(book_rows, bins):
    """prefix_tokens for an (n, 40) array of rows at once -> (n, 40) uint16. Same rule, vectorised for the dataset build."""
    rows = np.asarray(book_rows, dtype=np.int64)
    fr = field_ranges(bins)
    off_lo, off_hi = fr["offset"]
    size_lo = fr["size"][0]
    K = bins[2]
    out = np.zeros((len(rows), 40), dtype=np.uint16)
    col = 0
    for side, px, sz, sentinel in ((-1, rows[:, 0::4], rows[:, 1::4], SENT_ASK), (1, rows[:, 2::4], rows[:, 3::4], SENT_BID)):
        live = (px != sentinel) & (sz > 0)
        order = np.argsort(~live, axis=1, kind="stable")              # live levels first, in book order (as _levels does)
        px, sz, live = np.take_along_axis(px, order, 1), np.take_along_axis(sz, order, 1), np.take_along_axis(live, order, 1)
        ref = px[:, :1]
        off = (ref - px) // 100 if side == 1 else (px - ref) // 100
        off = np.clip(off, -K, K)
        sb = np.minimum(np.searchsorted(np.asarray(bins[0]), sz, side="right"), len(bins.size_values) - 1)
        out[:, col:col + 20:2] = np.where(live, off_lo + off + K, off_hi - 1)
        out[:, col + 1:col + 20:2] = np.where(live, size_lo + sb, size_lo)
        col += 20
    return out


def _context_tokens(ctx, row, bins):
    """Prefix (the book the oldest context message arrived on; the current book if the context is empty) + messages."""
    start_row = ctx[0][1] if ctx else row
    return prefix_tokens(start_row, bins) + [t for toks, _ in ctx for t in toks]


ENGINE_REJECTS = {"cancel_at_empty": "invalid_cancel_at_empty", "market_at_empty": "invalid_market_at_empty",
                  "offset_beyond_k": "invalid_offset_beyond_k", "crossing_attempts": "invalid_crossing"}


def rollout(prefix_msgs, prefix_book, bins, sampler, n_steps, K, k_resample=3, clock0=0.0, context_messages=100, stop_time=None,
            prefix_pre_rows=None, max_messages=None):
    """prefix_msgs: the real Msg tuples before the rollout; prefix_book: the 40-int row the rollout starts from (the
    state after the last prefix message); prefix_pre_rows: for each prefix message, the row it arrived on (None =
    encode every prefix message against prefix_book). sampler(context_tokens, book_row) -> five tokens.

    The context is the last (context_messages - 1) messages, so that with the message being sampled the model
    sees context_messages messages = 40 + 5 * context_messages tokens, as in training; the 40 prefix tokens are
    the book at the start of that window and move with it."""
    t0 = time.time()
    book = Book.from_snapshot(np.asarray(prefix_book, dtype=np.int64), K)
    row = book.row()
    ctx = deque(maxlen=max(1, context_messages - 1))
    n_ctx = ctx.maxlen
    for j in range(max(0, len(prefix_msgs) - n_ctx), len(prefix_msgs)):
        pre = row if prefix_pre_rows is None else np.asarray(prefix_pre_rows[j], dtype=np.int64)
        ctx.append((tuple(encode(prefix_msgs[j], pre, bins)), pre))
    res = RolloutResult()
    rows_out = []
    clock = float(clock0)
    c = res.counters
    for step in range(n_steps):
        c["steps"] += 1
        applied = None
        for attempt in range(k_resample + 1):
            toks = tuple(int(x) for x in sampler(_context_tokens(ctx, row, bins), row))
            c["samples"] += 1
            msg = decode(toks, row, bins)
            reason = _classify_invalid(msg, row, K)
            if reason is None:
                applied = book.apply(engine_message(msg))
                if not applied[0]:                       # the engine refused what the 10-level row allowed
                    reason = next((v for k, v in ENGINE_REJECTS.items() if applied[2].get(k)), "invalid_cancel_at_empty")
                    applied = None
            if reason is not None:
                c["invalid"] += 1
                c[reason] += 1
                if reason == "invalid_crossing":
                    c["crossing_attempts"] += 1
                continue
            break
        if applied is None:
            c["skipped_steps"] += 1
            continue
        pre_row = row
        rows_applied, row, inc = applied[0], applied[1], applied[2]
        c["cancel_clipped"] += inc.get("cancel_clipped", 0)
        c["market_exhausted"] += inc.get("market_exhausted", 0)
        if inc.get("empty_touch", 0):
            c["empty_touch_steps"] += 1
        clock += msg[4] / 1e9
        for r in rows_applied:
            label = 3 if (msg[0] == 3 and r[0] == 2) else r[0]   # a sampled delete stays a delete in the export
            res.msgs.append((label,) + tuple(r[1:]))
            res.times.append(clock)
            rows_out.append(np.asarray(row, dtype=np.int64).copy())
        ctx.append((toks, pre_row))
        if stop_time is not None and clock > stop_time:
            break
        if max_messages is not None and len(res.msgs) >= max_messages:
            break
    if max_messages is not None and len(res.msgs) > max_messages:
        res.msgs, res.times, rows_out = res.msgs[:max_messages], res.times[:max_messages], rows_out[:max_messages]
    res.book_rows = np.stack(rows_out) if rows_out else np.zeros((0, 40), dtype=np.int64)
    res.seed_row = np.asarray(prefix_book, dtype=np.int64).copy()
    c["messages_written"] = len(res.msgs)
    res.wall_s = time.time() - t0
    return res


def assign_order_ids(msgs, seed_row=None):
    """Order ids for the rows of a level-addressed rollout (SPEC S-11). LOB-Bench's time-to-cancel joins a cancel
    to its add by order id, and the engine has none, so the export attributes each row to an order:
      add       a fresh id (1, 2, 3, ...);
      cancel or delete of size s at a level   the newest live order at that level whose remaining size is s; if
                there is none, the newest live order at that level;
      execution the oldest live order at that level (price-time priority).
    The volume in the seed book is one order per level with id 0. It has no add row, so the library ignores its
    cancels, as it ignores real cancels of orders older than the window."""
    live = {}                                   # (side, price) -> list of [order_id, remaining], oldest first
    if seed_row is not None:
        row = np.asarray(seed_row, dtype=np.int64)
        for side, prices, sizes, sentinel in ((-1, row[0::4], row[1::4], SENT_ASK), (1, row[2::4], row[3::4], SENT_BID)):
            for p, z in zip(prices, sizes):
                if p != sentinel and z > 0:
                    live[(side, int(p))] = [[0, int(z)]]
    ids, next_id = [], 1
    for event_type, side, price, size, _ in msgs:
        queue = live.setdefault((side, price), [])
        if event_type == 1:
            queue.append([next_id, size])
            ids.append(next_id)
            next_id += 1
            continue
        if not queue:
            ids.append(0)
            continue
        if event_type == 4:
            order = 0
        else:
            match = [k for k in range(len(queue) - 1, -1, -1) if queue[k][1] == size]
            order = match[0] if match else len(queue) - 1
        ids.append(queue[order][0])
        left = size
        while left > 0 and queue:                # consume the chosen order, then spill to the next in the same direction
            take = min(left, queue[order][1])
            queue[order][1] -= take
            left -= take
            if queue[order][1] == 0:
                queue.pop(order)
                order = 0 if event_type == 4 else len(queue) - 1
    return ids


def export_rollout(res, out_dir, symbol, date, real_id, gen_id):
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = assign_order_ids(res.msgs, getattr(res, "seed_row", None))
    m = pd.DataFrame([(f"{t:.9f}", r[0], oid, r[3], r[2], r[1]) for oid, t, r in zip(ids, res.times, res.msgs)], columns=COLS)
    m.to_csv(out_dir / gen_name(symbol, date, "message", real_id, gen_id), header=False, index=False)
    pd.DataFrame(np.asarray(res.book_rows)).to_csv(out_dir / gen_name(symbol, date, "orderbook", real_id, gen_id), header=False, index=False)
    return out_dir


def aggregate_failures(results, horizons=(50, 100, 200, 400), real_mid_paths=None):
    """results: list of RolloutResult -> results/<variant>/failures.json payload (directive §12.2)."""
    tot = counters_template()
    for r in results:
        for k, v in r.counters.items():
            tot[k] = tot.get(k, 0) + v
    samples = max(1, tot["samples"])
    steps = max(1, tot["steps"])
    return {"n_rollouts": len(results), "counters": tot,
            "invalid_rate": tot["invalid"] / samples,
            "invalid_rate_by_reason": {k: tot[k] / samples for k in ("invalid_cancel_at_empty", "invalid_market_at_empty", "invalid_offset_beyond_k", "invalid_crossing")},
            "crossing_attempts": tot["crossing_attempts"], "applied_crossed_books": 0,
            "empty_touch_steps": tot["empty_touch_steps"], "cancel_clipped": tot["cancel_clipped"],
            "skipped_steps": tot["skipped_steps"], "skipped_rate": tot["skipped_steps"] / steps,
            "exhausted_book": tot["market_exhausted"], "latency": {"wall_s_total": sum(r.wall_s for r in results),
            "messages": tot["messages_written"], "note": "measured wall-clock per generated message is wall_s_total / messages; batch size stated in the manifest"}}
