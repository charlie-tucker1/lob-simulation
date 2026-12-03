# Author: Claude Code, 2026-12-01
"""Rollouts kept as lobzip stream messages -> the csv files the scorecard reads.

    ../../.venv/bin/python convert.py --npz <rollouts.npz> --out <folder>

rollouts.npz holds, for W windows of starts.json: `real_id` int (W,), and the stream columns
ts, type, side, price, size, order_id, old_order_id, each (W, n) with n >= 400: the n messages
generated after message g0 - 1 of the real day. Order ids refer to the real past in the
renumbered stream (common.real_stream: ids 1, 2, 3, ... in order of appearance); a new order
takes any id that is not live. Each rollout is applied to the real book at g0, turned into
LOBSTER rows (lobster.py) and cut at 400 rows.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import lobster as L
from common import N_ROWS, SYMBOL, load_starts_of, log, real_stream_of

NEEDED = ("ts", "type", "side", "price", "size", "order_id", "old_order_id")


def convert(rollouts, out, stream=None, symbol=SYMBOL):
    """rollouts: dict as in rollouts.npz. Writes 2 files per window into `out`; returns counts.
    symbol: INTC unless said (added 2026-12-01 08:00: its windows are starts/<SYMBOL>.json and the
    stream is that symbol's)."""
    stream = real_stream_of(symbol) if stream is None else stream
    g0 = {w["real_id"]: w["g0"] for w in load_starts_of(symbol)["windows"]}
    day = L.DayBook(stream)
    order = np.argsort([g0[int(r)] for r in rollouts["real_id"]])
    info = {"windows": 0, "messages_used": 0, "rows": 0, "replace_cut_at_end": 0}
    for j in order:
        rid = int(rollouts["real_id"][j])
        cont = {k: rollouts[k][j] for k in NEEDED}
        if (np.diff(cont["ts"]) < 0).any() or cont["ts"][0] < stream["ts"][g0[rid] - 1]:
            raise ValueError(f"window {rid}: the clock runs backwards")
        msg, books, src, _ = L.rows_from_stream(cont, day.at(g0[rid]))
        if len(msg) < N_ROWS:
            raise ValueError(f"window {rid}: {len(msg)} rows, {N_ROWS} needed")
        info["replace_cut_at_end"] += int(len(msg) > N_ROWS and src[N_ROWS] == src[N_ROWS - 1])
        info["messages_used"] += int(src[N_ROWS - 1]) + 1
        L.write_pair(out, rid, msg[:N_ROWS], books[:N_ROWS], symbol=symbol)
        info["windows"] += 1
        info["rows"] += N_ROWS
    return info


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--symbol", default=SYMBOL, help="the symbol the rollouts are of (default INTC)")
    a = ap.parse_args()
    with np.load(a.npz) as z:
        roll = {k: z[k] for k in z.files}
    log(str(convert(roll, Path(a.out), symbol=a.symbol)))
