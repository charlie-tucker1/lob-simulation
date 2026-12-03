# Author: Claude Code, 2026-10-27; revised 2026-11-09; reviewed-by: unreviewed; see ATTRIBUTION.md
"""The two bracket simulators (directive §10.2, §3.7 A3; SPEC S-5): the merge rule, the moment set, the two
reference books per moment (t0^- = last real book row with time < t0; t0^+ = first real book row after the last
row of the merged market order), and the degenerate scores entry. Imports lobfid.book at top level (honestly): every
reference book is passed through Book.from_snapshot(...).row() so it is in the engine's export representation."""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd

from lobfid.book import Book
from lobfid.bench import empty_stream_entry, validate_scores

K_DEFAULT = 15
SENT_ASK, SENT_BID = 9999999999, -9999999999
MERGE_GAP_S = 1e-6


def merge_market_orders(msgs):
    """One row per merged market order: t0, t_last, direction, price, size, i_first, i_last (SPEC S-5)."""
    et = msgs["event_type"].to_numpy()
    t = msgs["time"].to_numpy(dtype=np.float64)
    d = msgs["direction"].to_numpy()
    p = msgs["price"].to_numpy()
    s = msgs["size"].to_numpy()
    rows = []
    i = 0
    n = len(msgs)
    while i < n:
        if et[i] != 4:
            i += 1
            continue
        j = i
        while j + 1 < n and et[j + 1] == 4 and d[j + 1] == d[i] and p[j + 1] == p[i] and (t[j + 1] - t[j]) <= MERGE_GAP_S:
            j += 1
        rows.append((t[i], t[j], int(d[i]), int(p[i]), int(s[i:j + 1].sum()), i, j))
        i = j + 1
    return pd.DataFrame(rows, columns=["t0", "t_last", "direction", "price", "size", "i_first", "i_last"])


def _level1_size(row, side):
    return int(row[3]) if side == 1 else int(row[1])


def bucket_of(size, queue):
    """0: <= 50 %, 1: 50-100 %, 2: > 100 % of the resting side's level-1 queue at t0^- (G4 default)."""
    if queue <= 0:
        return 2
    r = size / queue
    return 0 if r <= 0.5 else (1 if r <= 1.0 else 2)


def market_order_moments(msgs, books, t_start, t_end, tau_max=60.0, min_gap=60.0):
    """Every merged real market order with t0^- available and t0 + tau_max inside the window, spaced >= min_gap."""
    t = msgs["time"].to_numpy(dtype=np.float64)
    merged = merge_market_orders(msgs)
    out = []
    last_t0 = -np.inf
    for r in merged.itertuples(index=False):
        if r.t0 - last_t0 < min_gap:
            continue
        i_minus = int(np.searchsorted(t, r.t0, side="left")) - 1    # last row with time < t0
        i_plus = int(r.i_last) + 1
        if i_minus < 0 or i_plus >= len(msgs) or r.t0 + tau_max > t_end or r.t0 < t_start:
            continue
        resting = r.direction
        row_minus = books[i_minus]
        queue = _level1_size(row_minus, resting)
        out.append({"t0": float(r.t0), "t_last": float(r.t_last), "resting_side": int(resting), "side_child": int(-resting),
                    "size": int(r.size), "price": int(r.price), "i_first": int(r.i_first), "i_last": int(r.i_last),
                    "i_minus": i_minus, "i_plus": i_plus, "queue_l1": queue, "bucket": bucket_of(r.size, queue),
                    "mid_ref": (int(row_minus[0]) + int(row_minus[2])) / 2.0})
        last_t0 = r.t0
    return out


def reference_books(books, msgs, moment, K=K_DEFAULT):
    """(t0^- row, t0^+ row), each passed through the engine's seeding and export (a representation check, not a change)."""
    bm = Book.from_snapshot(np.asarray(books[moment["i_minus"]], dtype=np.int64), K).row()
    bp = Book.from_snapshot(np.asarray(books[moment["i_plus"]], dtype=np.int64), K).row()
    return bm, bp


def extract_bracket_books(msgs, books, t_start, t_end, out_dir, date, tau_grid=(1.0, 10.0, 60.0), min_gap=60.0, K=K_DEFAULT):
    """A3: results/{never-refills,fully-refills}/books.json with a manifest; costs belong to B1."""
    out_dir = pathlib.Path(out_dir)
    moments = market_order_moments(msgs, books, t_start, t_end, tau_max=max(tau_grid), min_gap=min_gap)
    never, fully = [], []
    for m in moments:
        bm, bp = reference_books(books, msgs, m, K)
        base = {k: m[k] for k in ("t0", "side_child", "size", "bucket", "mid_ref", "i_minus", "i_plus")}
        never.append({**base, "book": bp.tolist(), "rule": "t0+ : first real book row after the last row of the merged market order; no flow for tau"})
        fully.append({**base, "book": bm.tolist(), "rule": "t0- : last real book row with time < t0; reset at tau"})
    for name, payload in (("never-refills", never), ("fully-refills", fully)):
        d = out_dir / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "books.json").write_text(json.dumps({"variant": name, "date": date, "K": K, "tau_grid": list(tau_grid), "n_moments": len(payload), "moments": payload}, indent=1))
    return {"n_moments": len(moments), "dirs": [str(out_dir / "never-refills"), str(out_dir / "fully-refills")]}


def write_degenerate_scores(out_dir, variant, period, n_real, L_seq=500):
    """The brackets emit no messages by construction: the library's empty-side rule, labelled degenerate (directive §10.2)."""
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    entry = empty_stream_entry(variant, period, n_real, L_seq=L_seq)
    validate_scores(entry)
    (out_dir / "scores.json").write_text(json.dumps(entry, indent=2) + "\n")
    return entry


def main(argv=None):
    """J5, bracket half (directive §3.7 A3): the two reference books per moment of the test day, with manifests and
    the degenerate LOB-Bench entry. No cost is computed here; bracket cost numbers belong to B1."""
    import argparse
    import sys
    ap = argparse.ArgumentParser(description="bracket reference books for the test day's market-order moments")
    ap.add_argument("--test-date", default="2020-01-30")
    ap.add_argument("--K", type=int, default=K_DEFAULT)
    ap.add_argument("--tau", nargs="+", type=float, default=[1.0, 10.0, 60.0])
    ap.add_argument("--min-gap", type=float, default=60.0)
    a = ap.parse_args(argv)
    from lobfid.bench import segment_files
    from lobfid.pipeline import ROOT, T_HI, T_LO, add_dt_ns, filter_types, load_lobster_day, now_pair, sha256_file, trim, write_manifest
    m, b = load_lobster_day(ROOT / "data" / "lobster" / a.test_date)
    m, b, _ = trim(m, b)
    m, b, _ = filter_types(m, b)
    m = add_dt_ns(m)
    info = extract_bracket_books(m, b, T_LO, T_HI, ROOT / "results", a.test_date, tau_grid=tuple(a.tau), min_gap=a.min_gap, K=a.K)
    n_real = len([p for p in segment_files(a.test_date)[0] if "_message_" in p.name])
    merged = merge_market_orders(m)
    for name in ("never-refills", "fully-refills"):
        d = ROOT / "results" / name
        write_degenerate_scores(d, variant=name, period=a.test_date, n_real=n_real)
        moments = json.loads((d / "books.json").read_text())["moments"]
        buckets = {str(k): sum(1 for x in moments if x["bucket"] == k) for k in (0, 1, 2)}
        write_manifest(d / "manifest.json", {
            "variant": name, "job": "J5 bracket reference books", "test_date": a.test_date, "K": a.K, "tau_grid": a.tau, "min_gap_s": a.min_gap,
            "merged_market_orders_on_the_day": int(len(merged)), "n_moments": info["n_moments"],
            "moments_by_bucket": buckets, "bucket_rule": "size / resting level-1 queue at t0-: 0 = <= 50 %, 1 = 50-100 %, 2 = > 100 % (G4 default, not frozen)",
            "moment_rule": "every merged market order (SPEC S-5), taken in time order, at least min_gap after the previous kept one, with t0 + max tau inside the window",
            "files": {"books.json": sha256_file(d / "books.json"), "scores.json": sha256_file(d / "scores.json")}, **now_pair()})
        print(name, "moments", info["n_moments"], "by bucket", buckets)
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
