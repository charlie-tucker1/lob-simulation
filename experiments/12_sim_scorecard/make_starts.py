# Author: Claude Code, 2026-12-01
"""Write starts.json: the 200 windows of INTC 2019-12-30 that the first_version segments define,
each given as rows of those segment files and as indices into the lobzip stream of the day.

    ../../.venv/bin/python make_starts.py

The segments are rows s .. s+499 of the day's LOBSTER rows between 09:45 and 15:45 (hidden
executions dropped): 100 context rows, then 400 real rows. A stream message is one row, a
replace is two (delete, add). Row s+100, where generation starts, is the first row of stream
message g0, except where the cut falls between the two rows of a replace: then the whole
replace is context (the last context book row already shows the book after it) and g0 is the
message after it.
"""
from __future__ import annotations

import json

import numpy as np

from lobzip import book, data

import lobster as L
from common import DATE, HERE, N_CONTEXT_ROWS, N_ROWS, SEG_MANIFEST, SYMBOL, T_HI, T_LO, log, write_json


def main():
    s = data.load_stream(SYMBOL, DATE)
    msg, _, src, _ = L.rows_from_stream(s, book.new_book(4096))
    keep = (msg[:, 0] >= T_LO) & (msg[:, 0] < T_HI)
    src = src[keep]
    man = json.loads(SEG_MANIFEST.read_text())
    assert man["rows"] == int(keep.sum()), "the stream does not give the day's rows of the segment manifest"
    windows = []
    for k, off in enumerate(man["offsets"], start=1):
        p = off + N_CONTEXT_ROWS
        split = bool(src[p] == src[p - 1])
        g0 = int(src[p]) + (1 if split else 0)
        windows.append({"real_id": k, "seg_row": int(off), "c0": int(src[off]), "g0": g0,
                        "t0_ns": int(s["ts"][g0 - 1]), "split_replace": split})
    out = {"symbol": SYMBOL, "date": DATE, "n_windows": len(windows), "context_rows": N_CONTEXT_ROWS,
           "generate_rows": N_ROWS, "book_levels": L.LEVELS, "stream_messages": int(len(s["ts"])),
           "day_rows_0945_1545": int(keep.sum()),
           "fields": {"real_id": "window number, the RRRRR of the file names",
                      "seg_row": "first context row of the window among the day's rows (09:45 to 15:45)",
                      "c0": "stream index of the message of that first context row",
                      "g0": "stream index of the first message to GENERATE: messages 0 .. g0-1 are the real past",
                      "t0_ns": "time of message g0-1 in ns since midnight: the clock generation continues from",
                      "split_replace": "the cut fell inside a replace; the whole replace is context"},
           "windows": windows}
    write_json(HERE / "starts.json", out)
    log(f"starts.json: {len(windows)} windows, {sum(w['split_replace'] for w in windows)} with a split replace, "
        f"g0 from {windows[0]['g0']} to {windows[-1]['g0']}")


# ----------------------------------------------------------------------------- any symbol
# Added 2026-12-01 08:00. The same rule, written without the first_version manifest:
#   rows      the LOBSTER rows of the day between 09:45 and 15:45 (a message is one row, a replace two)
#   windows   n = min(200, rows // 900), evenly spaced: window k starts at row k * (rows // n)
#             (first_version: min(200, rows // 500). 900 = 100 context + 400 scored + the 400 rows after
#             them, which are the second real sample `real_next400`; so that sample never overlaps
#             another window. For INTC both rules give the same 200 windows: checked below.)

STRIDE_MIN = 900
MAX_WINDOWS = 200


def plan(symbol):
    """(raw stream, windows list, facts) of one symbol by the general rule."""
    from common import raw_stream_of
    s = raw_stream_of(symbol)
    ts = s["ts"]
    m_lo, m_hi = int(np.searchsorted(ts, T_LO)), int(np.searchsorted(ts, T_HI))
    n_rows = 1 + (s["type"][m_lo:m_hi] == data.T_U).astype(np.int64)
    first_row = np.concatenate([[0], np.cumsum(n_rows)])           # first row of message m_lo + j; last entry = rows
    rows = int(first_row[-1])
    n = min(MAX_WINDOWS, rows // STRIDE_MIN)
    if n < 1:
        raise ValueError(f"{symbol}: only {rows} rows between 09:45 and 15:45")
    stride = rows // n
    msg_of = lambda r: int(np.searchsorted(first_row, r, side="right") - 1)   # index (from m_lo) of the message of row r
    windows = []
    for k in range(n):
        off = k * stride
        p = off + N_CONTEXT_ROWS
        jc, jp = msg_of(off), msg_of(p)
        split = bool(first_row[jp] != p)
        g0 = m_lo + jp + (1 if split else 0)
        windows.append({"real_id": k + 1, "seg_row": off, "c0": m_lo + jc, "g0": g0,
                        "t0_ns": int(ts[g0 - 1]), "split_replace": split})
    facts = {"symbol": symbol, "stream_messages": int(len(ts)), "day_rows_0945_1545": rows, "n_windows": n,
             "stride_rows": stride, "windows_with_a_split_replace": int(sum(w["split_replace"] for w in windows)),
             "first_message_in_span": m_lo, "first_row": first_row}
    return s, windows, facts


def window_rows(stream, day, w, m_lo, first_row, n_rows):
    """Rows seg_row .. seg_row + n_rows - 1 of the day for window w: (msg, books). `day` is a
    lobster.DayBook of `stream`, asked in increasing order."""
    j0 = w["c0"] - m_lo
    skip = w["seg_row"] - int(first_row[j0])               # 1 if the window starts on the add row of a replace
    last = int(np.searchsorted(first_row, w["seg_row"] + n_rows - 1, side="right") - 1)
    msg, books, _, _ = L.rows_from_stream(stream, day.at(w["c0"]), w["c0"], m_lo + last + 1)
    return msg[skip:skip + n_rows], books[skip:skip + n_rows]


def _read_ref(symbol, real_id):
    """(times in seconds, None, book rows) of the real rows of one window, from its files."""
    from common import ref_file
    t = np.array([float(line.split(",")[0]) for line in open(ref_file(symbol, "real", "message", real_id))])
    books = np.loadtxt(ref_file(symbol, "real", "orderbook", real_id), dtype=np.int64, delimiter=",", ndmin=2)
    return t, None, books


def make_symbol(symbol):
    """starts/<SYMBOL>.json, the real rows of every window (context, scored) and the second real
    sample, for a symbol other than INTC. For INTC: only the check that this rule gives starts.json."""
    from lobzip import book as B

    from common import load_starts, ref_file, starts_path, sym_root, update_results_at
    raw, windows, facts = plan(symbol)
    first_row, m_lo = facts.pop("first_row"), facts.pop("first_message_in_span")
    if symbol == SYMBOL:
        same = windows == load_starts()["windows"]
        log(f"INTC: the general rule gives the windows of starts.json: {same}")
        if not same:
            raise SystemExit("the general window rule does not reproduce starts.json")
        facts["general_rule_reproduces_starts_json"] = True
        mids, spreads, spans = [], [], []                  # the same facts as for the other symbols, from the segment files
        for w in windows:
            t, _, books = _read_ref(symbol, w["real_id"])
            ask, bid = books[:, 0], books[:, 2]
            mids.append(np.median((ask + bid) / 2))
            spreads.append(np.median(ask - bid))
            spans.append(t[-1] - t[0])
        facts.update({"median_mid_price_dollars": float(np.median(mids)) / 1e4,
                      "median_spread_ticks": float(np.median(spreads)) / 100,
                      "median_spread_basis_points": float(np.median(np.array(spreads) / np.array(mids))) * 1e4,
                      "median_seconds_spanned_by_400_rows": float(np.median(spans)), "one_sided_book_rows_in_real": 0})
        update_results_at(["by_symbol", symbol, "windows"], {**facts, "script": "make_starts.py --symbols"})
        return facts
    s = B.relabel_ids(raw)                                 # ids 1, 2, 3, ...: always below 2^31, and what rollouts use
    day = L.DayBook(s)
    root = sym_root(symbol)
    mids, spreads, spans, one_sided = [], [], [], 0
    for w in windows:
        msg, books = window_rows(s, day, w, m_lo, first_row, N_CONTEXT_ROWS + 2 * N_ROWS)
        a, b = N_CONTEXT_ROWS, N_CONTEXT_ROWS + N_ROWS
        rid = w["real_id"]
        L.write_files(ref_file(symbol, "cond", "message", rid), ref_file(symbol, "cond", "orderbook", rid), msg[:a], books[:a])
        L.write_files(ref_file(symbol, "real", "message", rid), ref_file(symbol, "real", "orderbook", rid), msg[a:b], books[a:b])
        L.write_pair(root / "gen" / "real_next400", rid, msg[b:b + N_ROWS], books[b:b + N_ROWS], symbol=symbol, date=DATE)
        if len(msg) < b + N_ROWS:
            raise SystemExit(f"{symbol} window {rid}: the day ends inside the window")
        ask, bid = books[a:b, 0], books[a:b, 2]
        both = (ask != L.SENT_ASK) & (bid != L.SENT_BID)
        one_sided += int((~both).sum())
        mids.append(np.median((ask[both] + bid[both]) / 2) if both.any() else np.nan)
        spreads.append(np.median(ask[both] - bid[both]) if both.any() else np.nan)
        spans.append((msg[b - 1, 0] - msg[a, 0]) / 1e9)
    facts.update({"median_mid_price_dollars": float(np.nanmedian(mids)) / 1e4,
                  "median_spread_ticks": float(np.nanmedian(spreads)) / 100,
                  "median_spread_basis_points": float(np.nanmedian(np.array(spreads) / np.array(mids))) * 1e4,
                  "median_seconds_spanned_by_400_rows": float(np.median(spans)),
                  "one_sided_book_rows_in_real": one_sided})
    out = {"symbol": symbol, "date": DATE, "n_windows": len(windows), "context_rows": N_CONTEXT_ROWS,
           "generate_rows": N_ROWS, "book_levels": L.LEVELS, "stream_messages": facts["stream_messages"],
           "day_rows_0945_1545": facts["day_rows_0945_1545"], "stride_rows": facts["stride_rows"],
           "rule": "n = min(200, rows // 900) windows, window k starts at row k * (rows // n)",
           "windows": windows}
    starts_path(symbol).parent.mkdir(exist_ok=True)
    write_json(starts_path(symbol), out)
    update_results_at(["by_symbol", symbol, "windows"], {**facts, "script": "make_starts.py --symbols"})
    log(f"{symbol}: {facts}")
    return facts


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="the windows of the scorecard")
    ap.add_argument("--symbols", nargs="+", default=None, help="other symbols (default: INTC's starts.json only)")
    a = ap.parse_args()
    if a.symbols is None:
        main()
    else:
        for sym in a.symbols:
            make_symbol(sym)
