# Author: Claude Code, 2026-10-27; reviewed-by: unreviewed; see ATTRIBUTION.md
"""Validation checks V1-V10 (directive §8.4) on a trimmed, type-filtered day. Imports no core module.
Each check prints one line `CHECK V<n> PASS|FAIL|PRINT <value>`; a FAIL stops the day and is reported, never patched."""
from __future__ import annotations

import pathlib
from dataclasses import dataclass, field

import numpy as np

SENT_ASK, SENT_BID = 9999999999, -9999999999
REQUIRED_PASS = ("V1", "V2", "V3", "V4", "V5", "V6", "V9")
PRINT_ONLY = ("V7", "V8", "V10")


@dataclass
class Check:
    id: str
    status: str          # PASS | FAIL | PRINT
    value: str
    detail: list = field(default_factory=list)

    def line(self):
        return f"CHECK {self.id} {self.status} {self.value}"


def _hist(values, keys):
    v = np.asarray(values)
    return {int(k): int((v == k).sum()) for k in keys}


def run_checks(msgs, books, raw_msgs=None, raw_books=None, tick=100, max_detail=20):
    n = len(msgs)
    books = np.asarray(books)
    et = msgs["event_type"].to_numpy()
    t = msgs["time"].to_numpy(dtype=np.float64)
    price = msgs["price"].to_numpy()
    size = msgs["size"].to_numpy()
    direction = msgs["direction"].to_numpy()
    out = []

    # V1 rows equal
    out.append(Check("V1", "PASS" if n == len(books) else "FAIL", f"message_rows={n} orderbook_rows={len(books)}"))
    # V2 columns
    ok2 = (len(msgs.columns) >= 6 and all(c in msgs.columns for c in ["time", "event_type", "order_id", "size", "price", "direction"])
           and books.ndim == 2 and books.shape[1] == 40)
    out.append(Check("V2", "PASS" if ok2 else "FAIL", f"message_cols={list(msgs.columns)[:6]} book_cols={books.shape[1] if books.ndim == 2 else '?'}"))
    # V3 time non-decreasing
    dec = int((np.diff(t) < 0).sum()) if n > 1 else 0
    out.append(Check("V3", "PASS" if dec == 0 else "FAIL", f"decreases={dec}"))
    # V4 crossed books
    ba, bb = books[:, 0], books[:, 2]
    crossed = (ba <= bb) & (ba != SENT_ASK) & (bb != SENT_BID)
    rows = np.nonzero(crossed)[0]
    out.append(Check("V4", "PASS" if len(rows) == 0 else "FAIL", f"crossed_rows={len(rows)}", [int(r) for r in rows[:max_detail]]))
    # V5 executions reconcile against the previous book row on the resting side (direction)
    exec_idx = np.nonzero(et == 4)[0]
    ok5 = 0
    classes = {"C_execution_price_not_a_resting_level": 0, "level_smaller_than_size": 0, "level_did_not_shrink": 0, "first_row_no_prior": 0}
    detail = []
    for i in exec_idx:
        if i == 0:
            classes["first_row_no_prior"] += 1
            continue
        prev, cur = books[i - 1], books[i]
        if direction[i] == 1:
            pp, ps, cp, cs = prev[2::4], prev[3::4], cur[2::4], cur[3::4]
        else:
            pp, ps, cp, cs = prev[0::4], prev[1::4], cur[0::4], cur[1::4]
        hit = np.nonzero(pp == price[i])[0]
        if len(hit) == 0:
            classes["C_execution_price_not_a_resting_level"] += 1
            if len(detail) < max_detail:
                detail.append(f"row {i}: price {price[i]} not on side {direction[i]} of prior book")
            continue
        before = int(ps[hit[0]])
        if before < size[i]:
            classes["level_smaller_than_size"] += 1
            if len(detail) < max_detail:
                detail.append(f"row {i}: level {price[i]} had {before} < size {size[i]}")
            continue
        after_hit = np.nonzero(cp == price[i])[0]
        after = int(cs[after_hit[0]]) if len(after_hit) else 0
        if after == before - size[i] or (len(after_hit) == 0 and before == size[i]):
            ok5 += 1
        else:
            classes["level_did_not_shrink"] += 1
            if len(detail) < max_detail:
                detail.append(f"row {i}: level {price[i]} {before} -> {after}, size {size[i]}")
    n4 = len(exec_idx)
    unexplained = classes["level_smaller_than_size"] + classes["level_did_not_shrink"]
    pct = 100.0 * ok5 / n4 if n4 else 100.0
    out.append(Check("V5", "PASS" if unexplained == 0 else "FAIL",
                     f"type4_rows={n4} reconciled={ok5} ({pct:.3f}%) classes={classes}", detail))
    # V6 sizes >= 0 and sentinel levels carry size 0
    neg = int((size < 0).sum()) + int((books[:, 1::2] < 0).sum())
    sent_ask_bad = int(((books[:, 0::4] == SENT_ASK) & (books[:, 1::4] != 0)).sum())
    sent_bid_bad = int(((books[:, 2::4] == SENT_BID) & (books[:, 3::4] != 0)).sum())
    out.append(Check("V6", "PASS" if neg + sent_ask_bad + sent_bid_bad == 0 else "FAIL",
                     f"negative={neg} sentinel_with_size={sent_ask_bad + sent_bid_bad}"))
    # V7 event-type histogram 1-7 before the filter, dropped by type and by trim (printed)
    if raw_msgs is not None:
        ret = raw_msgs["event_type"].to_numpy()
        rt = raw_msgs["time"].to_numpy(dtype=np.float64)
        in_win = (rt >= 35100.0) & (rt < 56700.0)
        h_all = _hist(ret, range(1, 8))
        h_win = _hist(ret[in_win], range(1, 8))
        dropped_by_type = {k: h_win[k] for k in (5, 6, 7)}
        out.append(Check("V7", "PRINT", f"types_all_day={h_all} types_in_window={h_win} dropped_by_trim={int((~in_win).sum())} dropped_by_type_in_window={dropped_by_type}"))
    else:
        out.append(Check("V7", "PRINT", f"types_in_window={_hist(et, range(1, 8))} (raw frame not supplied)"))
    # V8 INTC counts inside the window (printed; §7.6 decides)
    out.append(Check("V8", "PRINT", f"rows_in_window_types_1_4={n} N_seq_at_L500={min(200, n // 500)}"))
    # V9 first trimmed book row has <= 10 non-sentinel levels per side
    if n:
        r0 = books[0]
        na, nb = int((r0[0::4] != SENT_ASK).sum()), int((r0[2::4] != SENT_BID).sum())
        out.append(Check("V9", "PASS" if na <= 10 and nb <= 10 else "FAIL", f"first_row_levels ask={na} bid={nb}"))
    else:
        out.append(Check("V9", "FAIL", "no rows"))
    # V10 price mod tick histogram (printed)
    mods = np.unique(price % tick, return_counts=True)
    out.append(Check("V10", "PRINT", f"price_mod_{tick}=" + str({int(a): int(b) for a, b in zip(*mods)})))
    return out


def write_report(checks, path, label):
    lines = [f"# Validation report — {label}", "", "```"]
    for c in checks:
        lines.append(c.line())
    lines.append("```")
    for c in checks:
        if c.detail:
            lines += ["", f"## {c.id} detail (first {len(c.detail)})", ""] + [f"- {d}" for d in c.detail]
    text = "\n".join(lines) + "\n"
    if path is not None:
        pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(path).write_text(text, encoding="utf-8")
    return text
