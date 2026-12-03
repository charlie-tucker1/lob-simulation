# Author: Claude Code, 2026-12-01
"""The converter proof of check_converter.py, for the other symbols of the scorecard.

    ../../.venv/bin/python check_converter_symbols.py SYM [SYM ...]

For each symbol the real stream of the validation day is converted (lobster.py) and compared,
row by row over the whole span 09:45 to 15:45, with an independent LOBSTER-format export of the
same day made by the parser's own exporter:
  a panel symbol     first_version/data/lobster-panel/2019-12-30/ (read only)
  any other symbol   data/sim12/lobster_check/ (written by make_lobster_check.sh from the raw file)
Then the real rows this experiment wrote for the windows (data/sim12/sym/SYM/ref and the second
real sample) are compared with the same day rows at the offsets of starts/SYM.json (all columns
but the order id, which is renumbered there). Numbers: results.json, by_symbol.SYM.converter_check.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from lobzip import book, data

import lobster as L
from check_converter import compare, read_messages
from common import (DATE, LOBFID, N_CONTEXT_ROWS, N_ROWS, OUT, T_HI, T_LO, load_starts_of, log, raw_stream_of, ref_file,
                    sym_root, update_results_at)


def day_file(symbol):
    stem = f"{symbol}_{DATE}_34200000_57600000"
    for d in (LOBFID / "data" / "lobster-panel" / DATE, OUT / "lobster_check"):
        if (d / f"{stem}_message_10.csv").exists():
            return d / stem
    return None


def check(symbol):
    res = {"script": "check_converter_symbols.py"}
    s = raw_stream_of(symbol)
    msg, books, src, _ = L.rows_from_stream(s, book.new_book(4096))
    keep = (msg[:, 0] >= T_LO) & (msg[:, 0] < T_HI)
    msg, books, src = msg[keep], books[keep], src[keep]
    text = np.array(L.time_text(msg[:, 0]))
    stem = day_file(symbol)
    if stem is None:
        res["day"] = "no independent export of this symbol-day on disk"
    else:
        t_d, m_d = read_messages(f"{stem}_message_10.csv")
        b_d = pd.read_csv(f"{stem}_orderbook_10.csv", header=None, dtype=np.int64).to_numpy()
        sec = t_d.astype(np.float64)
        span = (sec >= T_LO / 1e9) & (sec < T_HI / 1e9)
        sel = span & np.isin(m_d[:, 0], (1, 2, 3, 4))
        res["export"] = str(stem.parent)
        res["other_event_types_dropped_from_the_export"] = {str(k): int(v) for k, v in
                                                            zip(*np.unique(m_d[span & ~sel, 0], return_counts=True))}
        t_d, m_d, b_d = t_d[sel], m_d[sel], b_d[sel]
        if len(t_d) != len(msg):
            res["day"] = {"rows_export": int(len(t_d)), "rows_converted": int(len(msg)), "row_counts_differ": True}
        else:
            t9 = np.array([x.split(".")[0] + "." + x.split(".")[1].ljust(9, "0") for x in t_d])
            res["day"] = compare(text, msg[:, 1:], books, t9, m_d, b_d)
    # the files written for the windows against the day rows (ids are renumbered in the files)
    starts = load_starts_of(symbol)["windows"]
    cols = [0, 2, 3, 4]
    tot = {"windows": len(starts), "rows": 0, "rows_differing_outside_order_id": 0}
    for w in starts:
        r0 = w["seg_row"]
        parts = (("cond", r0, r0 + N_CONTEXT_ROWS, ref_file(symbol, "cond", "message", w["real_id"]), ref_file(symbol, "cond", "orderbook", w["real_id"])),
                 ("real", r0 + N_CONTEXT_ROWS, r0 + N_CONTEXT_ROWS + N_ROWS, ref_file(symbol, "real", "message", w["real_id"]), ref_file(symbol, "real", "orderbook", w["real_id"])),
                 ("next", r0 + N_CONTEXT_ROWS + N_ROWS, r0 + N_CONTEXT_ROWS + 2 * N_ROWS,
                  sym_root(symbol) / "gen" / "real_next400" / L.gen_name("message", w["real_id"], symbol=symbol),
                  sym_root(symbol) / "gen" / "real_next400" / L.gen_name("orderbook", w["real_id"], symbol=symbol)))
        for _, lo, hi, mf, bf in parts:
            t_f, m_f = read_messages(mf)
            b_f = pd.read_csv(bf, header=None, dtype=np.int64).to_numpy()
            bad = (t_f != text[lo:hi]) | (m_f[:, cols] != msg[lo:hi, 1:][:, cols]).any(1) | (b_f != books[lo:hi]).any(1)
            tot["rows"] += hi - lo
            tot["rows_differing_outside_order_id"] += int(bad.sum())
    res["window_files"] = tot
    res["replaces"] = int((s["type"][np.unique(src)] == data.T_U).sum())
    log(f"{symbol}: {res}")
    update_results_at(["by_symbol", symbol, "converter_check"], res)


if __name__ == "__main__":
    for sym in sys.argv[1:]:
        check(sym.upper())
