# Author: Claude Code, 2026-12-01
"""Proof of the converter (lobster.py): the real lobzip stream of INTC 2019-12-30, converted,
against the first_version files of the same day, row by row.

    ../../.venv/bin/python check_converter.py

1. The whole day 09:45 to 15:45 against the day's LOBSTER files (hidden executions dropped):
   every row, every column of the message file and of the 10-level book file.
2. The 200 windows against the segment files (context and real rows).
3. The rollout path: the real continuation of each window, cut out by starts.json from the
   renumbered stream and written by convert.py (folder data/sim12/gen/real), against the real
   segment file.
4. Writes data/sim12/gen/real_next400: for each window the 400 real rows that follow the scored
   ones, as if generated: a second real sample of the same day, for the noise floor.
Numbers go to results.json under `converter_check`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from lobzip import book, data

import convert
import lobster as L
from common import (DATE, LOBFID, N_CONTEXT_ROWS, N_ROWS, OUT, SYMBOL, T_HI, T_LO, load_starts, log, real_stream,
                    seg_file, update_results)

DAY = LOBFID / "data" / "lobster" / DATE / f"{SYMBOL}_{DATE}_34200000_57600000"
COLS = ("event_type", "order_id", "size", "price", "direction")


def read_messages(path):
    m = pd.read_csv(path, header=None, dtype=str)
    return m[0].to_numpy(), m[[1, 2, 3, 4, 5]].astype(np.int64).to_numpy()


def compare(t_a, m_a, b_a, t_b, m_b, b_b):
    """Counts of differing rows, per column group."""
    out = {"rows": int(len(t_a)), "time_text": int((np.asarray(t_a) != np.asarray(t_b)).sum())}
    for j, name in enumerate(COLS):
        out[name] = int((m_a[:, j] != m_b[:, j]).sum())
    out["book_rows"] = int((b_a != b_b).any(1).sum())
    out["rows_with_any_difference"] = int(((np.asarray(t_a) != np.asarray(t_b)) | (m_a != m_b).any(1) | (b_a != b_b).any(1)).sum())
    return out


def main():
    res = {"script": "check_converter.py"}
    s = data.load_stream(SYMBOL, DATE)                    # original order ids, as the real files have them
    msg, books, src, _ = L.rows_from_stream(s, book.new_book(4096))
    keep = (msg[:, 0] >= T_LO) & (msg[:, 0] < T_HI)
    msg, books, src = msg[keep], books[keep], src[keep]
    text = np.array(L.time_text(msg[:, 0]))
    res["stream"] = {"messages": int(len(s["ts"])), "rows_0945_1545": int(len(msg)),
                     "replaces_in_those_rows": int((s["type"][np.unique(src)] == data.T_U).sum()),
                     "executions_at_a_price_C": int((s["type"][src] == data.T_C).sum())}

    # 1. the whole day
    t_d, m_d = read_messages(f"{DAY}_message_10.csv")
    b_d = pd.read_csv(f"{DAY}_orderbook_10.csv", header=None, dtype=np.int64).to_numpy()
    sec = t_d.astype(np.float64)
    types_all = np.bincount(m_d[:, 0], minlength=8)
    sel = (sec >= T_LO / 1e9) & (sec < T_HI / 1e9) & np.isin(m_d[:, 0], (1, 2, 3, 4))
    dropped5 = int(((sec >= T_LO / 1e9) & (sec < T_HI / 1e9) & (m_d[:, 0] == 5)).sum())
    t_d, m_d, b_d = t_d[sel], m_d[sel], b_d[sel]
    if len(t_d) != len(msg):
        raise SystemExit(f"row counts differ: day file {len(t_d)}, converted stream {len(msg)}")
    t_d9 = np.array([x.split(".")[0] + "." + x.split(".")[1].ljust(9, "0") for x in t_d])
    res["day"] = compare(text, msg[:, 1:], books, t_d9, m_d, b_d)
    res["day"]["hidden_executions_dropped_from_the_day_file"] = dropped5
    res["day"]["event_types_in_the_whole_day_file"] = {str(k): int(v) for k, v in enumerate(types_all) if v}
    log(f"day: {res['day']}")

    # 2. the segment files
    starts = load_starts()["windows"]
    tot = {"rows": 0, "time_text": 0, **{c: 0 for c in COLS}, "book_rows": 0, "rows_with_any_difference": 0}
    for w in starts:
        for part, lo, hi in (("cond", w["seg_row"], w["seg_row"] + N_CONTEXT_ROWS),
                             ("real", w["seg_row"] + N_CONTEXT_ROWS, w["seg_row"] + N_CONTEXT_ROWS + N_ROWS)):
            t_s, m_s = read_messages(seg_file(part, "message", w["real_id"]))
            b_s = pd.read_csv(seg_file(part, "orderbook", w["real_id"]), header=None, dtype=np.int64).to_numpy()
            one = compare(text[lo:hi], msg[lo:hi, 1:], books[lo:hi], t_s, m_s, b_s)
            for k in tot:
                tot[k] += one[k]
    res["segments"] = tot
    log(f"segments: {tot}")

    # 3. the rollout path on the real continuation (renumbered ids, starts.json, convert.py)
    r = real_stream()
    roll = {"real_id": np.array([w["real_id"] for w in starts])}
    for k in convert.NEEDED:
        roll[k] = np.stack([r[k][w["g0"]:w["g0"] + N_ROWS] for w in starts])
    info = convert.convert(roll, OUT / "gen" / "real", r)
    same = {"windows": 0, "identical_but_for_order_id": 0, "split_windows": 0, "split_identical_after_shift_by_one_row": 0,
            "rows_compared": 0, "rows_differing_outside_order_id": 0, "order_ids_one_to_one_with_the_real_ids": 0}
    for w in starts:
        t_g, m_g, b_g = L.read_pair(OUT / "gen" / "real", w["real_id"])
        t_s, m_s = read_messages(seg_file("real", "message", w["real_id"]))
        b_s = pd.read_csv(seg_file("real", "orderbook", w["real_id"]), header=None, dtype=np.int64).to_numpy()
        k = 1 if w["split_replace"] else 0                # my row j is the real file's row j + k
        n = N_ROWS - k
        cols = [0, 2, 3, 4]                               # all but order_id
        bad = (np.array(t_g[:n]) != t_s[k:]) | (m_g[:n][:, cols] != m_s[k:][:, cols]).any(1) | (b_g[:n] != b_s[k:]).any(1)
        pairs = set(zip(m_g[:n, 1].tolist(), m_s[k:, 1].tolist()))
        one_to_one = len({a for a, _ in pairs}) == len(pairs) == len({b for _, b in pairs})
        same["windows"] += 1
        same["rows_compared"] += n
        same["rows_differing_outside_order_id"] += int(bad.sum())
        same["order_ids_one_to_one_with_the_real_ids"] += int(one_to_one)
        if k:
            same["split_windows"] += 1
            same["split_identical_after_shift_by_one_row"] += int(not bad.any())
        else:
            same["identical_but_for_order_id"] += int(not bad.any())
    res["rollout_path_on_real"] = {**same, "convert": info}
    span = np.array([(r["ts"][w["g0"] + N_ROWS - 1] - w["t0_ns"]) / 1e9 for w in starts])
    res["real_seconds_spanned_by_400_messages"] = {"median": float(np.median(span)), "mean": float(span.mean()),
                                                   "min": float(span.min()), "max": float(span.max())}
    log(f"rollout path: {res['rollout_path_on_real']}")

    # 4. a second real sample: the 400 rows after each scored window
    for w in starts:
        lo = w["seg_row"] + N_CONTEXT_ROWS + N_ROWS
        L.write_pair(OUT / "gen" / "real_next400", w["real_id"], msg[lo:lo + N_ROWS], books[lo:lo + N_ROWS])
    res["real_next400"] = {"folder": "data/sim12/gen/real_next400",
                           "what": "rows seg_row+500 .. seg_row+899 of the day for each window (real, original ids)",
                           "overlap_with_the_next_window": bool(max(np.diff([w["seg_row"] for w in starts])) < 900)}
    update_results("converter_check", res)


if __name__ == "__main__":
    main()
