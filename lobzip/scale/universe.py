"""Which symbols to train on: message counts of whole day files, and the universe rule.

    count_day(date)                  one pass over a raw day file -> data/universe/counts_<date>.json
    load_counts(date)                that file
    fix_universe(n)                  the training universe of n symbols (see the rule below)

The rule. Rank every symbol by its number of visible-book messages (A F D X E C U) summed over
the TRAIN days. Keep only symbols that have messages on every train day and that are not
excluded (EXCLUDE_RULES below: test symbols). The 24 panel symbols come first, in panel
order, so that a panel symbol keeps the number it always had; the list is then filled up to n
with the highest-ranked other symbols. Nothing but the train days is read, so the validation
and test days have no say in what the model is trained on.

The counting pass uses the same parser as everything else (itch_book.Feed, the core of the
itch2parquet command) with every symbol switched on. It takes about a minute and a half per
day on one core and holds one batch of messages in memory at a time.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import time
from pathlib import Path

import numpy as np

from lobzip import data

UNIVERSE_DIR = data.DATA_DIR / "universe"
N_LOC = 65536                       # stock locate codes are 16 bits
DIRECTORY_FIELDS = ("market_category", "financial_status", "round_lot_size", "issue_classification",
                    "issue_subtype", "authenticity", "etp_flag", "etp_leverage", "inverse")

# Symbol classes that never enter a universe, each with its reason (see the README of
# experiments/08_scale_up for the measurements behind them).
EXCLUDE_RULES = {
    "test_symbol": "authenticity 'T' in the stock directory: Nasdaq's own test issues (ZVZZT, "
                   "ZXZZT, ...); their order flow is scripted, not a market",
}


def raw_file(date: str, raw=None) -> Path:
    """The raw day file of `date`: `raw` if given, else what the index in the raw directory
    says (written by `job.py fetch`, for file names that do not follow MMDDYYYY), else the
    usual name."""
    if raw is not None:
        return Path(raw)
    index = data.RAW_DIR / "raw_index.json"
    if index.exists():
        entry = json.loads(index.read_text()).get(date)
        if entry:
            return data.RAW_DIR / entry["name"]
    return data.raw_path(date)


def counts_path(date: str) -> Path:
    return UNIVERSE_DIR / f"counts_{date}.json"


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)


def count_day(date: str, raw=None, out=None, log=print) -> dict:
    """Count the visible-book messages of every symbol in one raw day file and save them.

    The file holds, besides the counts, what the stock directory says about each symbol, the
    range of its add prices, how many adds are not on a whole cent, and its trading halts:
    enough to pick out the awkward symbol classes without a second pass.
    """
    import itch_book

    path = raw_file(date, raw)
    t0 = time.time()
    feed = itch_book.Feed(str(path), date=dt.date.fromisoformat(date), price_type="fixed")
    type_code = np.full(256, 7, np.int64)
    for ch, code in data.TYPE_CODE.items():
        type_code[ord(ch)] = code
    counts = np.zeros((8, N_LOC), np.int64)             # row 7 collects anything unexpected
    px_min = np.full(N_LOC, np.iinfo(np.int64).max, np.int64)
    px_max = np.zeros(N_LOC, np.int64)
    px_sum = np.zeros(N_LOC, np.float64)
    subcent = np.zeros(N_LOC, np.int64)
    size_max = np.zeros(N_LOC, np.int64)
    halts = {}                                          # locate -> list of [seconds, state, reason]
    directory = {}                                      # locate -> dict
    midnight = data.midnight_utc_ns(date)
    for batch in feed.batches(tables=("messages", "symbols", "halts"), rows=2_000_000, symbols=()):
        sym = batch.symbols
        for i, loc in enumerate(sym["locate"]):
            directory[int(loc)] = {"symbol": sym["symbol"][i], **{k: sym[k][i] for k in DIRECTORY_FIELDS}}
        h = batch.halts
        for loc, ts, state, reason in zip(h["locate"].tolist(), h["ts_event"].tolist(), h["state"].tolist(),
                                          h["reason"].tolist()):
            if state != b"T":                           # 'T' = trading: the normal state
                halts.setdefault(loc, []).append([round((ts - midnight) / 1e9, 3), state.decode(),
                                                  reason.decode().strip()])
        m = batch.messages
        loc = m["locate"].astype(np.int64)
        code = type_code[m["type"].view(np.uint8)]
        counts += np.bincount(code * N_LOC + loc, minlength=8 * N_LOC).reshape(8, N_LOC)
        add = code <= data.T_F
        la, pa = loc[add], m["price"][add]
        np.minimum.at(px_min, la, pa)
        np.maximum.at(px_max, la, pa)
        px_sum += np.bincount(la, weights=pa.astype(np.float64), minlength=N_LOC)
        subcent += np.bincount(la[pa % data.TICK != 0], minlength=N_LOC)
        np.maximum.at(size_max, loc, m["size"].astype(np.int64))
    stats = feed.stats
    book = counts[:7].sum(0)
    adds = counts[data.T_A] + counts[data.T_F]
    order = np.argsort(-book, kind="stable")
    per_symbol, info = [], {}
    for loc in order.tolist():
        if book[loc] == 0:
            break
        d = directory.get(loc, {"symbol": f"?{loc}"})
        name = d["symbol"]
        per_symbol.append([name, int(book[loc])])
        info[name] = {
            "locate": loc, "by_type": dict(zip(data.TYPE_CHARS, counts[:7, loc].tolist())),
            "add_px_min": int(px_min[loc]) if adds[loc] else 0, "add_px_max": int(px_max[loc]),
            "add_px_mean": round(float(px_sum[loc] / max(adds[loc], 1)), 1),
            "subcent_adds": int(subcent[loc]), "size_max": int(size_max[loc]),
            "halts": halts.get(loc, []), **{k: d.get(k) for k in DIRECTORY_FIELDS},
        }
    out_obj = {
        "date": date, "file": path.name, "total_messages": int(stats["messages"]),
        "book_messages": int(book.sum()), "unexpected_type_rows": int(counts[7].sum()),
        "by_type": dict(zip(data.TYPE_CHARS, counts[:7].sum(1).tolist())),
        "symbols_in_directory": len(directory), "symbols_with_book_messages": len(per_symbol),
        "n_mpids": len(feed.mpids) - 1,
        "feed_stats": {k: stats[k] for k in ("missing_ref", "crossed_books", "unknown", "malformed", "rejected",
                                             "dup_ref", "clamped") if k in stats},
        "seconds": round(time.time() - t0, 1), "per_symbol": per_symbol, "info": info,
    }
    _write_json(Path(out) if out else counts_path(date), out_obj)
    log(f"counted {date}: {out_obj['book_messages']:,} book messages, {len(per_symbol):,} symbols, "
        f"{out_obj['seconds']:.0f} s")
    return out_obj


def load_counts(date: str) -> dict:
    return json.loads(counts_path(date).read_text())


def excluded(info_row: dict) -> str | None:
    """The name of the exclusion rule a symbol falls under, or None."""
    if info_row.get("authenticity") == "T":
        return "test_symbol"
    return None


def fix_universe(n: int, train_dates=data.TRAIN_DATES, panel=data.PANEL, counts=None) -> dict:
    """The training universe of `n` symbols, fixed from the train days only.

    counts: {date: the dict made by count_day} (read from disk when None).
    Returns {"symbols": [...], "n": n, "train_dates": [...], "messages": {date: count of the
    universe}, "share_of_day": {date: fraction of all book messages}, "smallest": [symbol,
    summed count], "excluded": {symbol: rule}, "rule": text}. The panel symbols come first.
    """
    if any(d in (data.VAL_DATE, data.TEST_DATE) for d in train_dates):
        raise ValueError("the universe is fixed from train days only")
    counts = counts or {d: load_counts(d) for d in train_dates}
    per_day = {d: dict(map(tuple, counts[d]["per_symbol"])) for d in train_dates}
    total, dropped = {}, {}
    for sym in set.intersection(*(set(v) for v in per_day.values())):       # present on every train day
        rule = next((r for r in (excluded(counts[d]["info"][sym]) for d in train_dates) if r), None)
        if rule:
            dropped[sym] = rule
        else:
            total[sym] = sum(per_day[d][sym] for d in train_dates)
    missing = [s for s in panel if s not in total]
    if missing:
        raise ValueError(f"panel symbols without messages on every train day: {missing}")
    if n < len(panel):
        raise ValueError(f"a universe holds at least the {len(panel)} panel symbols")
    ranked = sorted(total, key=lambda s: (-total[s], s))                    # ties broken by name
    rest = [s for s in ranked if s not in set(panel)]
    symbols = list(panel) + rest[:n - len(panel)]
    chosen = set(symbols)
    out = {
        "n": len(symbols), "symbols": symbols, "train_dates": list(train_dates),
        "messages": {d: int(sum(per_day[d][s] for s in symbols)) for d in train_dates},
        "share_of_day": {d: round(sum(per_day[d][s] for s in symbols) / counts[d]["book_messages"], 5)
                         for d in train_dates},
        "smallest": min(([s, total[s]] for s in symbols), key=lambda r: r[1]),
        "panel_rank_worst": max(ranked.index(s) + 1 for s in panel),
        "excluded": {s: r for s, r in sorted(dropped.items())},
        "excluded_that_would_have_ranked": sorted(
            s for s in dropped if sum(per_day[d][s] for d in train_dates) >= min(total[x] for x in chosen)),
        "rule": "panel first, then the symbols with the most visible-book messages summed over the train "
                "days; a symbol must have messages on every train day; " + "; ".join(
                    f"excluded: {k} ({v})" for k, v in EXCLUDE_RULES.items()),
    }
    return out


if __name__ == "__main__":
    import sys

    if len(sys.argv) >= 3 and sys.argv[1] == "count":
        for d in sys.argv[2:]:
            count_day(d)
    elif len(sys.argv) == 3 and sys.argv[1] == "fix":
        u = fix_universe(int(sys.argv[2]))
        print(json.dumps({k: v for k, v in u.items() if k not in ("symbols", "excluded")}, indent=1))
    else:
        print("usage: python -m lobzip.scale.universe count <YYYY-MM-DD> [...]   or   fix <N>")
