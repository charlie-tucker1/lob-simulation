# Author: Claude Code, 2026-12-01
"""One day of the 400-message scorecard, made from a raw Nasdaq day file on a rented CPU machine.

    python t17_prep.py --date D --raw FILE --old-score-bundle DIR --out OUT [--work WORK]

A copy, for experiment 17, of what experiments/12_sim_scorecard does on the laptop for the
validation day (make_pack.py / make_cloud_bundle.py, make_starts.py, make_score_bundle.py) and of
experiments/13_dbn_days/vendor_view_packs.py, with the day as an argument and NO guard against
the test day: this folder is the one place that may read it. The shared scripts are not changed.

Writes, all under OUT (whole files only; the work is done on local disk):
    bundle/streams_<D>.pack, .json     the day's streams of the 17 symbols (lobzip.scale.wide)
    bundle/starts_all.json             the windows: n = min(200, rows // 900) per symbol, window k
                                       starts at row k * (rows // n) of the rows between 09:45 and 15:45
    bundle_dbn/...                     the same pack in vendor view (MPID attribution removed) and the windows
    real/real_as_generated/<SYM>/      the real continuation of every window in rollout form (the zero point)
    real/real_next400/DONE             a marker: the floor's rows are csv files inside the score bundle
    score_bundle/                      code.tar.gz, lob_bench.tar.gz, data.tar.gz, requirements.txt, MANIFEST.json
    floor_hashes.json                  sha256 of every csv file of the floor sample (for a check against a laptop copy)
    prep.json                          the facts of the day per symbol, hashes, times; written LAST

Every symbol goes one way, INTC included: the real rows of a window come from this folder's
copy of the converter (lobster.py), with order ids renumbered 1, 2, 3, ... (on the laptop INTC's
real rows are the files of another repository; they are not used here).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))                  # the lobzip package
sys.path.insert(0, str(HERE))                             # lobster.py

SYMBOLS = ("INTC", "CSCO", "MSFT", "AAPL", "AMZN", "BKNG", "SPY", "QQQ", "SIRI",        # list A of symbols.json
           "NIO", "TLT", "C", "ROKU", "ADBE", "COG", "PTON", "VIAC")                    # list B
N_CONTEXT_ROWS, N_ROWS = 100, 400                         # experiments/12_sim_scorecard/common.py
T_LO, T_HI = 35_100 * 10**9, 56_700 * 10**9               # 09:45 to 15:45
STRIDE_MIN, MAX_WINDOWS = 900, 200                        # make_starts.py
NEEDED = ("ts", "type", "side", "price", "size", "order_id", "old_order_id")
RULE = "n = min(200, rows // 900) windows, window k starts at row k * (rows // n)"


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def add_bytes(tf, name, data, mode=0o644):
    ti = tarfile.TarInfo(name)
    ti.size, ti.mode, ti.mtime = len(data), mode, int(time.time())
    tf.addfile(ti, io.BytesIO(data))


def copy_plain(src, dst):
    """Copy a folder file by file, data only (a mounted bucket may refuse times and modes)."""
    src, dst = Path(src), Path(dst)
    for p in sorted(src.rglob("*")):
        q = dst / p.relative_to(src)
        if p.is_dir():
            q.mkdir(parents=True, exist_ok=True)
        else:
            q.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p, q)
            if q.stat().st_size != p.stat().st_size:
                raise SystemExit(f"{q}: the copy has another size than {p}")


def plan(raw):
    """(windows, facts, first_row, m_lo) of one symbol's raw stream: make_starts.plan, word for word."""
    from lobzip import data
    ts = raw["ts"]
    m_lo, m_hi = int(np.searchsorted(ts, T_LO)), int(np.searchsorted(ts, T_HI))
    n_rows = 1 + (raw["type"][m_lo:m_hi] == data.T_U).astype(np.int64)
    first_row = np.concatenate([[0], np.cumsum(n_rows)])           # first row of message m_lo + j; last entry = rows
    rows = int(first_row[-1])
    n = min(MAX_WINDOWS, rows // STRIDE_MIN)
    if n < 1:
        raise ValueError(f"only {rows} rows between 09:45 and 15:45")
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
    facts = {"stream_messages": int(len(ts)), "day_rows_0945_1545": rows, "n_windows": n, "stride_rows": stride,
             "windows_with_a_split_replace": int(sum(w["split_replace"] for w in windows))}
    return windows, facts, first_row, m_lo


def window_rows(L, stream, day, w, m_lo, first_row, n_rows):
    """Rows seg_row .. seg_row + n_rows - 1 of the day for window w (make_starts.window_rows)."""
    j0 = w["c0"] - m_lo
    skip = w["seg_row"] - int(first_row[j0])               # 1 if the window starts on the add row of a replace
    last = int(np.searchsorted(first_row, w["seg_row"] + n_rows - 1, side="right") - 1)
    msg, books, _, _ = L.rows_from_stream(stream, day.at(w["c0"]), w["c0"], m_lo + last + 1)
    return msg[skip:skip + n_rows], books[skip:skip + n_rows]


def vendor_pack(date, src, dst):
    """vendor_view_packs.view_day without its guard, one process: every stream through dbn.vendor_view."""
    from lobzip.scale import dbn, wide
    t0 = time.time()
    pack = wide.Pack(date, src)
    writer = dbn._Writer(date, dst, True)
    totals = {"attribution": 0, "mpid_nonzero": 0, "cancel_to_zero": 0, "c_at_resting_price": 0}
    for sym in pack.symbols:
        s = pack.read(sym)
        v, counts = dbn.vendor_view(s)
        n = len(v["ts"])
        blob = wide.pack_stream(v)
        back = wide.unpack_stream(blob, n)
        if not all(np.array_equal(back[k], v[k]) and back[k].dtype == wide.DTYPES[k] for k in wide.DTYPES):
            raise RuntimeError(f"{sym} {date}: the compressed stream does not read back")
        if not all(np.array_equal(v[k], s[k]) for k in s if k not in ("type", "mpid")):
            raise RuntimeError(f"{sym} {date}: a column other than type and mpid changed")
        writer.add_packed(sym, blob, n)
        for k in totals:
            totals[k] += counts[k]
    keep = {k: v for k, v in pack.index.items() if k not in ("version", "date", "columns", "delta", "n_symbols",
            "n_messages", "pack_bytes", "pack_sha256", "symbols", "mpids", "source", "vendor_view")}
    index = writer.close(**keep, mpids=[""], source="itch, vendor view",
                         vendor_view={**totals, "from_pack_sha256": pack.index["pack_sha256"],
                                      "seconds": round(time.time() - t0, 1)})
    if index["n_messages"] != pack.index["n_messages"] or list(index["symbols"]) != list(pack.symbols):
        raise RuntimeError(f"{date}: the vendor-view pack does not hold the symbols and messages of its source")
    return index


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--date", required=True)
    ap.add_argument("--raw", required=True, help="the raw day file on local disk")
    ap.add_argument("--old-score-bundle", required=True,
                    help="the validation day's score bundle folder: its lob_bench.tar.gz, requirements.txt, wrapper files, "
                         "lobster.py and lobzip modules are taken over unchanged")
    ap.add_argument("--out", required=True, help="where the finished files go (the bucket folder of this day)")
    ap.add_argument("--work", default="/work/prep")
    ap.add_argument("--pack-from", default=None,
                    help="(tests only) take the day's pack from this folder instead of reading the raw file; --raw is then only a name")
    ap.add_argument("--symbols", nargs="+", default=None, help="(tests only) fewer symbols")
    a = ap.parse_args()
    global SYMBOLS
    if a.symbols:
        SYMBOLS = tuple(a.symbols)
    from lobzip import book as B
    from lobzip.scale import wide
    import lobster as L
    date, out, work = a.date, Path(a.out), Path(a.work)
    shutil.rmtree(work, ignore_errors=True)
    for d in ("bundle", "bundle_dbn", "score_bundle", "sb", "real"):
        (work / d).mkdir(parents=True)
    t_all = time.time()

    # 1. the pack: one pass over the raw file
    if a.pack_from is None:
        index = wide.convert_day(date, list(SYMBOLS), raw=a.raw, pack_dir=work / "bundle", log=log)
    else:                                                 # a test: the wanted symbols of an existing pack, written again
        src = wide.Pack(date, a.pack_from)
        writer = wide.PackWriter(date, work / "bundle")
        for sym in SYMBOLS:
            if sym in src:
                writer.add(sym, src.read(sym))
        index = writer.close(raw_file=Path(a.raw).name, absent=[s for s in SYMBOLS if s not in src], failed={}, feed_stats={}, seconds={},
                             source=f"TEST: copied from the pack in {a.pack_from}")
    pack = wide.Pack(date, work / "bundle")
    symbols = [s for s in SYMBOLS if s in pack]
    log(f"pack: {len(symbols)} of {len(SYMBOLS)} symbols; absent {index['absent']}; failed {index['failed']}")

    # 2. windows, real rows, the floor sample, the real continuation in rollout form
    starts_all = {"date": date, "symbols": {}}
    facts_all, floor_hashes, no_windows = {}, {}, {}
    data_root = work / "sb" / "data"
    def one_symbol(sym, raw, windows, facts, first_row, m_lo):
        s = B.relabel_ids(raw)                             # ids 1, 2, 3, ...: always below 2^31, and what rollouts use
        day = L.DayBook(s)
        ref = lambda part, kind, rid: data_root / "ref" / sym / part / f"{sym}_{date}_{kind}_real_id_{int(rid):05d}.csv"
        mids, spreads, spans, one_sided = [], [], [], 0
        for w in windows:
            msg, books = window_rows(L, s, day, w, m_lo, first_row, N_CONTEXT_ROWS + 2 * N_ROWS)
            a0, b0 = N_CONTEXT_ROWS, N_CONTEXT_ROWS + N_ROWS
            rid = w["real_id"]
            if len(msg) < b0 + N_ROWS:
                raise SystemExit(f"{sym} window {rid}: the day ends inside the window")
            L.write_files(ref("cond", "message", rid), ref("cond", "orderbook", rid), msg[:a0], books[:a0])
            L.write_files(ref("real", "message", rid), ref("real", "orderbook", rid), msg[a0:b0], books[a0:b0])
            L.write_pair(data_root / "floor" / sym, rid, msg[b0:b0 + N_ROWS], books[b0:b0 + N_ROWS], symbol=sym, date=date)
            ask, bid = books[a0:b0, 0], books[a0:b0, 2]
            both = (ask != L.SENT_ASK) & (bid != L.SENT_BID)
            one_sided += int((~both).sum())
            mids.append(np.median((ask[both] + bid[both]) / 2) if both.any() else np.nan)
            spreads.append(np.median(ask[both] - bid[both]) if both.any() else np.nan)
            spans.append((msg[b0 - 1, 0] - msg[a0, 0]) / 1e9)
        facts.update({"median_mid_price_dollars": float(np.nanmedian(mids)) / 1e4,
                      "median_spread_ticks": float(np.nanmedian(spreads)) / 100,
                      "median_spread_basis_points": float(np.nanmedian(np.array(spreads) / np.array(mids))) * 1e4,
                      "median_seconds_spanned_by_400_rows": float(np.median(spans)),
                      "one_sided_book_rows_in_real": one_sided,
                      "messages_before_the_first_window": int(windows[0]["g0"]),
                      "messages_after_the_last_start": int(len(raw["ts"]) - windows[-1]["g0"])})
        starts_all["symbols"][sym] = {
            "symbol": sym, "date": date, "n_windows": len(windows), "context_rows": N_CONTEXT_ROWS, "generate_rows": N_ROWS,
            "book_levels": L.LEVELS, "stream_messages": facts["stream_messages"],
            "day_rows_0945_1545": facts["day_rows_0945_1545"], "stride_rows": facts["stride_rows"], "rule": RULE,
            "windows": windows}
        facts_all[sym] = facts
        (data_root / "streams").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(data_root / "streams" / f"{sym}.npz", **{k: s[k] for k in NEEDED})
        # the real continuation as a rollout (what check_converter.py calls real_as_generated): 400 messages from g0
        roll = {"real_id": np.array([w["real_id"] for w in windows])}
        for k in NEEDED:
            roll[k] = np.stack([s[k][w["g0"]:w["g0"] + N_ROWS] for w in windows])
        folder = work / "real" / "real_as_generated" / sym
        folder.mkdir(parents=True)
        np.savez(folder / "rollouts.npz", **roll)
        (folder / "sample.json").write_text(json.dumps({
            "label": "real_as_generated", "symbol": sym, "date": date, "windows": len(windows), "messages_per_rollout": N_ROWS,
            "what": "the 400 real messages from g0 of every window, in rollout form: no model", "script": "t17_prep.py"}, indent=1))
        floor_hashes[sym] = {p.name: sha(p) for p in sorted((data_root / "floor" / sym).iterdir())}

    for sym in symbols:
        t0 = time.time()
        raw = pack.read(sym)
        try:
            windows, facts, first_row, m_lo = plan(raw)
        except ValueError as exc:
            no_windows[sym] = str(exc)
            log(f"{sym}: NO WINDOWS ({exc})")
            continue
        try:
            one_symbol(sym, raw, windows, facts, first_row, m_lo)
        except ValueError as exc:                          # the book cannot follow the stream: no windows for this stock
            no_windows[sym] = f"rows: {exc}"
            starts_all["symbols"].pop(sym, None)
            facts_all.pop(sym, None)
            floor_hashes.pop(sym, None)
            for d in (data_root / "ref" / sym, data_root / "floor" / sym, work / "real" / "real_as_generated" / sym):
                shutil.rmtree(d, ignore_errors=True)
            (data_root / "streams" / f"{sym}.npz").unlink(missing_ok=True)
            log(f"{sym}: NO WINDOWS ({exc})")
            continue
        log(f"{sym}: {facts_all[sym]} ({time.time() - t0:.0f} s)")
    symbols = [s for s in symbols if s in facts_all]
    (work / "real" / "real_as_generated" / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    (work / "real" / "real_next400").mkdir()
    (work / "real" / "real_next400" / "DONE").write_text(time.strftime("%Y-%m-%d %H:%M:%S\n"))
    (work / "bundle" / "starts_all.json").write_text(json.dumps(starts_all, indent=1))

    # 3. the vendor view of the same pack, with the same windows
    v_index = vendor_pack(date, work / "bundle", work / "bundle_dbn")
    shutil.copyfile(work / "bundle" / "starts_all.json", work / "bundle_dbn" / "starts_all.json")
    log(f"vendor view: {v_index['vendor_view']}")

    # 4. the score bundle
    old = Path(a.old_score_bundle)
    old_man = json.loads((old / "MANIFEST.json").read_text())
    sb = work / "score_bundle"
    for f in ("lob_bench.tar.gz", "requirements.txt"):
        shutil.copyfile(old / f, sb / f)
        if sha(sb / f) != old_man["files"][f]:
            raise SystemExit(f"{f} of the old score bundle does not have the hash of its manifest")
    old_code = work / "old_code"
    old_code.mkdir()
    with tarfile.open(old / "code.tar.gz") as tf:
        tf.extractall(old_code, filter="data")
    if sha(old_code / "lobster.py") != sha(HERE / "lobster.py"):
        raise SystemExit("this folder's lobster.py is not the one of the validation day's score bundle")
    with tarfile.open(sb / "code.tar.gz", "w:gz") as tf:
        tf.add(HERE / "t17_remote_score.py", arcname="remote_score.py")              # this folder's copy, with the day as data
        tf.add(old_code / "lobster.py", arcname="lobster.py")
        for name in ("__init__.py", "_jit.py", "book.py", "data.py"):
            tf.add(old_code / "pylib" / "lobzip" / name, arcname=f"pylib/lobzip/{name}")
        tf.add(old_code / "runner" / "run_scores.py", arcname="runner/run_scores.py")
        tf.add(old_code / "runner" / "custom_scores.py", arcname="runner/custom_scores.py")
        add_bytes(tf, "starts_all.json", json.dumps(starts_all).encode())
        tf.add(old_code / "lob_bench_commit.txt", arcname="lob_bench_commit.txt")
        tf.add(old_code / "bin" / "git", arcname="bin/git")
    t0 = time.time()
    with tarfile.open(sb / "data.tar.gz", "w:gz", compresslevel=4) as tf:
        tf.add(data_root, arcname="data")
    log(f"data.tar.gz: {(sb / 'data.tar.gz').stat().st_size / 1e6:.0f} MB in {time.time() - t0:.0f} s")
    files = ("code.tar.gz", "lob_bench.tar.gz", "data.tar.gz", "requirements.txt")
    man = {"made": time.strftime("%Y-%m-%d %H:%M:%S"), "date": date, "symbols": symbols,
           "windows": {s: facts_all[s]["n_windows"] for s in symbols},
           "python": old_man["python"], "lob_bench_commit": old_man["lob_bench_commit"], "lob_bench_files": old_man["lob_bench_files"],
           "runner_sha256": sha(old_code / "runner" / "run_scores.py"), "custom_scores_sha256": sha(old_code / "runner" / "custom_scores.py"),
           "starts_sha256": {s: hashlib.sha256(json.dumps(starts_all["symbols"][s]["windows"]).encode()).hexdigest() for s in symbols},
           "files": {f: sha(sb / f) for f in files}, "bytes": {f: (sb / f).stat().st_size for f in files},
           "taken_from_the_validation_bundle_of": old_man["made"], "script": "t17_prep.py"}
    if (man["runner_sha256"], man["custom_scores_sha256"]) != (old_man["runner_sha256"], old_man["custom_scores_sha256"]):
        raise SystemExit("the wrapper files of the old score bundle do not have the hashes of its manifest")
    (sb / "MANIFEST.json").write_text(json.dumps(man, indent=1))

    # 5. everything to OUT as whole files; prep.json last
    out.mkdir(parents=True, exist_ok=True)
    for d in ("bundle", "bundle_dbn", "score_bundle", "real"):
        copy_plain(work / d, out / d)
    (out / "floor_hashes.json").write_text(json.dumps(floor_hashes))
    prep = {"date": date, "raw_file": Path(a.raw).name, "symbols_requested": list(SYMBOLS), "symbols": symbols,
            "absent": index["absent"], "failed": index["failed"], "no_windows": no_windows, "rule": RULE,
            "pack": {k: index[k] for k in ("n_symbols", "n_messages", "pack_bytes", "pack_sha256", "feed_stats", "seconds")},
            "pack_messages": {s: pack.n(s) for s in symbols},
            "vendor_pack": {"pack_sha256": v_index["pack_sha256"], "pack_bytes": v_index["pack_bytes"], **v_index["vendor_view"]},
            "facts": facts_all, "score_bundle": man, "seconds": round(time.time() - t_all, 1),
            "when": time.strftime("%Y-%m-%d %H:%M:%S"), "script": "t17_prep.py"}
    (out / "prep.json").write_text(json.dumps(prep, indent=1))
    log(f"prep done in {time.time() - t_all:.0f} s: {len(symbols)} symbols, {sum(man['windows'].values())} windows")


if __name__ == "__main__":
    main()
