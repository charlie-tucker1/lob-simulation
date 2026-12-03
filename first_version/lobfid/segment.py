# Author: Claude Code, 2026-10-27; reviewed-by: unreviewed; see ATTRIBUTION.md
"""Segmentation and naming (directive §8.5): non-overlapping windows of L_seq = 500 (100 prefix + 400 scored),
N_seq = min(200, floor(rows / 500)) at evenly spaced deterministic offsets; LOB-Bench's file names. No core import."""
from __future__ import annotations

import hashlib
import pathlib
import re

import numpy as np
import pandas as pd

NAME_RE = re.compile(r"^(?P<symbol>[A-Z]+)_(?P<date>\d{4}-\d{2}-\d{2})_(?P<kind>message|orderbook)_real_id_(?P<rid>\d{5})(?:_gen_id_(?P<gid>\d+))?\.csv$")
COLS = ["time", "event_type", "order_id", "size", "price", "direction"]


def plan_windows(n_rows, L_seq=500, max_windows=200):
    n_seq = min(max_windows, n_rows // L_seq)
    if n_seq <= 0:
        return []
    stride = n_rows // n_seq           # >= L_seq, so windows never overlap
    return [(k * stride, k * stride + L_seq) for k in range(n_seq)]


def window_name(symbol, date, kind, real_id, gen_id=None):
    base = f"{symbol}_{date}_{kind}_real_id_{int(real_id):05d}"
    return base + (f"_gen_id_{int(gen_id)}.csv" if gen_id is not None else ".csv")


def format_time(t):
    return f"{float(t):.9f}"


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def write_pair(msgs, books, out_dir, name_m, name_b):
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m = msgs[COLS].copy()
    m["time"] = [format_time(x) for x in m["time"].to_numpy()]
    m.to_csv(out_dir / name_m, header=False, index=False)
    pd.DataFrame(np.asarray(books)).to_csv(out_dir / name_b, header=False, index=False)
    return out_dir / name_m, out_dir / name_b


def write_segments(msgs, books, out_dir, date, symbol="INTC", L_seq=500, n_prefix=100, max_windows=200):
    out_dir = pathlib.Path(out_dir)
    books = np.asarray(books)
    windows = plan_windows(len(msgs), L_seq=L_seq, max_windows=max_windows)
    files = {}
    for k, (s, e) in enumerate(windows, start=1):
        p = s + n_prefix
        cm, cb = write_pair(msgs.iloc[s:p], books[s:p], out_dir / "cond", window_name(symbol, date, "message", k), window_name(symbol, date, "orderbook", k))
        rm, rb = write_pair(msgs.iloc[p:e], books[p:e], out_dir / "real", window_name(symbol, date, "message", k), window_name(symbol, date, "orderbook", k))
        for q in (cm, cb, rm, rb):
            files[f"{q.parent.name}/{q.name}"] = _sha(q)   # cond/<name> and real/<name> share names: key by relative path
    return {"date": date, "symbol": symbol, "L_seq": L_seq, "n_prefix": n_prefix, "n_scored": L_seq - n_prefix,
            "N_seq": len(windows), "rows": int(len(msgs)), "offsets": [s for s, _ in windows], "files": files,
            "layout": {"cond": "the 100 prefix rows per window", "real": "the 400 scored rows per window"}}
