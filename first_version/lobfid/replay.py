# Author: Claude Code, 2026-11-09; reviewed-by: unreviewed; see ATTRIBUTION.md
"""Engine replay over a whole real day (directive §15.2, a reporting gate): seed lobfid.book.Book from the first
trimmed book row, apply every real type 1-4 message, and compare the engine's 40-int row with the itch-book row
after each message. A mismatch is classified and the engine is re-seeded from the real row so one divergence does
not cascade.

Real rows are order-level; the engine is level-level. `engine_message` (lobfid.simulate) is the one mapping:
a real type 3 deletes ONE order of `size`, which at level resolution is a cancel of that size (engine type 2);
the engine's own type 3 empties the whole level (SPEC S-3, S-11).

Writes reports/replay-full-<date>.md and results/replay/<date>.json (+ manifest.json)."""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

from lobfid.book import Book
from lobfid.pipeline import ROOT, T_HI, T_LO, add_dt_ns, filter_types, load_lobster_day, now_pair, sha256_file, trim, write_manifest
from lobfid.simulate import engine_message, replace_pair_first_rows

SENT_ASK, SENT_BID = 9999999999, -9999999999

CLASSES = ["deepest_visible_level_only", "depth_beyond_the_seed_snapshot", "execution_not_at_engine_touch",
           "level_unknown_to_engine", "beyond_K_message", "off_grid_price", "other"]


def _first_diff_level(a, b):
    """Smallest level index (0 = touch) at which the two 40-int rows differ, on either side."""
    d = np.flatnonzero(a != b)
    return int(d[0] // 4) if len(d) else -1


def _n_levels(row, side):
    p = row[2::4] if side == 1 else row[0::4]
    return int(np.sum(p != (SENT_BID if side == 1 else SENT_ASK)))


def _same_prefix(a, b, n_levels):
    """True when the two rows agree on the first n_levels levels of both sides."""
    return bool(np.array_equal(a[:4 * n_levels], b[:4 * n_levels]))


def replay_day(msgs, books, K, raw_types=False, limit=None):
    """Returns the summary dict. raw_types=True feeds real type-3 rows to the engine unchanged (the reading the
    shipped tests/test_book.py replay uses), for the comparison line in the report."""
    et = msgs["event_type"].to_numpy(); side = msgs["direction"].to_numpy(); px = msgs["price"].to_numpy()
    sz = msgs["size"].to_numpy(); dt = msgs["dt_ns"].to_numpy()
    n = len(msgs) if limit is None else min(len(msgs), limit + 1)
    book = Book.from_snapshot(books[0], K)
    out = {"messages": n - 1, "compared_rows": 0, "replace_pairs": 0, "mismatch_rows": 0, "classes": {c: 0 for c in CLASSES},
           "by_event_type": {1: 0, 2: 0, 3: 0, 4: 0}, "first_diff_level": {i: 0 for i in range(10)}, "engine_counters": {}, "reseeds": 0}
    shared = replace_pair_first_rows(msgs, books)
    t0 = time.time()
    for i in range(1, n):
        msg = (int(et[i]), int(side[i]), int(px[i]), int(sz[i]), int(dt[i]))
        touch_before = book.best(msg[1])
        seeded_levels = _n_levels(book.row(), msg[1])
        try:
            rows, row, inc = book.apply(msg if raw_types else engine_message(msg))
        except ValueError:
            out["mismatch_rows"] += 1; out["classes"]["off_grid_price"] += 1; out["by_event_type"][msg[0]] += 1
            book = Book.from_snapshot(books[i], K); out["reseeds"] += 1
            continue
        for k, v in inc.items():
            out["engine_counters"][k] = out["engine_counters"].get(k, 0) + v
        if shared[i] and not raw_types:      # the delete row of a replace pair: its book row already holds the add (SPEC S-11)
            out["replace_pairs"] += 1
            continue
        out["compared_rows"] += 1
        if np.array_equal(row, books[i]):
            continue
        out["mismatch_rows"] += 1
        out["by_event_type"][msg[0]] += 1
        lvl = _first_diff_level(row, books[i])
        out["first_diff_level"][lvl] += 1
        if lvl == 9:                                         # the rows agree on the nine best levels of both sides
            cls = "deepest_visible_level_only"
        elif inc.get("offset_beyond_k"):
            cls = "beyond_K_message"
        elif msg[0] == 4 and touch_before is not None and msg[2] != touch_before:
            cls = "execution_not_at_engine_touch"
        elif inc.get("cancel_at_empty"):
            cls = "level_unknown_to_engine"
        elif _n_levels(row, msg[1]) < 10 <= seeded_levels and _same_prefix(row, books[i], _n_levels(row, msg[1])):
            cls = "depth_beyond_the_seed_snapshot"
        else:
            cls = "other"
        out["classes"][cls] += 1
        book = Book.from_snapshot(books[i], K)
        out["reseeds"] += 1
    out["wall_s"] = round(time.time() - t0, 2)
    out["messages_per_s"] = round((n - 1) / max(out["wall_s"], 1e-9), 1)
    out["match_fraction"] = 1.0 - out["mismatch_rows"] / max(1, out["compared_rows"])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="full-day engine replay against the real book rows")
    ap.add_argument("--dates", nargs="+", required=True)
    ap.add_argument("--K", type=int, default=15)
    a = ap.parse_args(argv)
    out_dir = ROOT / "results" / "replay"
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for d in a.dates:
        m, b = load_lobster_day(ROOT / "data" / "lobster" / d)
        m, b, _ = trim(m, b); m, b, _ = filter_types(m, b); m = add_dt_ns(m)
        mapped = replay_day(m, b, a.K)
        raw = replay_day(m, b, a.K, raw_types=True, limit=10_000)
        payload = {"date": d, "K": a.K, "window": [T_LO, T_HI], "mapped": mapped, "raw_types_first_10000": raw, **now_pair()}
        p = out_dir / f"{d}.json"
        p.write_text(json.dumps(payload, indent=2) + "\n")
        files[p.name] = sha256_file(p)
        lines = [f"# Engine replay over the whole day {d} (reporting gate, directive §15.2)", "",
                 f"K = {a.K}. Seeded from the first trimmed book row; re-seeded from the real row after each mismatch.", "",
                 "## Real deletes mapped to level reductions (`lobfid.simulate.engine_message`)", "",
                 f"- messages replayed: {mapped['messages']}",
                 f"- replace pairs (delete + add at one timestamp sharing one book row; compared after the add only): {mapped['replace_pairs']}",
                 f"- rows compared: {mapped['compared_rows']}",
                 f"- rows whose 40 ints equal the itch-book row: {mapped['compared_rows'] - mapped['mismatch_rows']} ({mapped['match_fraction']:.4%})",
                 f"- rows with a top-10 mismatch: {mapped['mismatch_rows']}",
                 f"- engine speed, measured, one book, CPython: {mapped['messages_per_s']} messages/s over {mapped['wall_s']} s", "",
                 "Mismatch classes (each is defined in SPEC S-11):", ""]
        lines += [f"- {c}: {v}" for c, v in mapped["classes"].items()]
        lines += ["", "First level (0 = touch) at which the two rows differ:", ""]
        lines += [f"- level {k}: {v}" for k, v in mapped["first_diff_level"].items() if v]
        lines += ["", "Mismatch rows by the message's event type:", ""] + [f"- type {k}: {v}" for k, v in mapped["by_event_type"].items()]
        lines += ["", "Engine counters over the day:", ""] + [f"- {k}: {v}" for k, v in sorted(mapped["engine_counters"].items())]
        lines += ["", "## Real type-3 rows fed to the engine unchanged, first 10,000 messages (the reading in `tests/test_book.py`)", "",
                  f"- rows with a top-10 mismatch: {raw['mismatch_rows']} of {raw['messages']}", ""]
        (ROOT / "reports" / f"replay-full-{d}.md").write_text("\n".join(lines) + "\n")
        print(d, "match", f"{mapped['match_fraction']:.4%}", "mismatch", mapped["mismatch_rows"], mapped["classes"], "raw10k", raw["mismatch_rows"], flush=True)
    write_manifest(out_dir / "manifest.json", {"job": "replay", "K": a.K, "dates": a.dates, "files": files, **now_pair()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
