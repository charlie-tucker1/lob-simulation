# Author: Claude Code, 2026-10-27; reviewed-by: unreviewed; see ATTRIBUTION.md
"""Project-owned pipeline steps around itch-book (directive §8.1, §8.3, §7.9): parse (subprocess), trim, filter,
validate, segment, manifests. Imports no core module. Owns every file under data/ together with segment.py."""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import pathlib
import subprocess
import sys
import time

import numpy as np
import pandas as pd

COLS = ["time", "event_type", "order_id", "size", "price", "direction"]
T_LO, T_HI = 35100.0, 56700.0          # 09:45 .. 15:45, seconds after midnight (directive §8.3 (a))
KEEP_TYPES = (1, 2, 3, 4)              # directive §8.3 (b)
TICK = 100
ROOT = pathlib.Path(__file__).resolve().parent.parent


def now_pair():
    loc = _dt.datetime.now().astimezone()
    return {"written": loc.strftime("%a %b %d %H:%M:%S %Z %Y"), "written_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%a %b %d %H:%M:%S UTC %Y")}  # never the key "date": the manifests use it for the calendar day


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def digest_dir(path, pattern="*.csv"):
    """One sha256 over the sorted (name, file sha256) pairs of a directory: pins a set of generated files in a manifest."""
    h = hashlib.sha256()
    files = sorted(pathlib.Path(path).glob(pattern))
    for f in files:
        h.update(f.name.encode() + b"\0" + sha256_file(f).encode() + b"\n")
    return {"n_files": len(files), "sha256_of_sorted_name_and_file_sha256": h.hexdigest()}


def write_manifest(path, payload):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    return path


def lobster_date(day_mmddyyyy: str) -> str:
    return f"{day_mmddyyyy[4:8]}-{day_mmddyyyy[0:2]}-{day_mmddyyyy[2:4]}"


def load_lobster_pair(message_csv, orderbook_csv):
    msgs = pd.read_csv(message_csv, header=None, names=COLS,
                       dtype={"time": np.float64, "event_type": np.int64, "order_id": np.int64,
                              "size": np.int64, "price": np.int64, "direction": np.int64})
    books = pd.read_csv(orderbook_csv, header=None, dtype=np.int64).to_numpy()
    if books.ndim != 2 or books.shape[1] != 40:
        raise ValueError(f"orderbook file has {books.shape[1] if books.ndim == 2 else '?'} columns, expected 40")
    return msgs, books


def load_lobster_day(day_dir, symbol="INTC"):
    d = pathlib.Path(day_dir)
    m = sorted(d.glob(f"{symbol}_*_message_10.csv"))
    b = sorted(d.glob(f"{symbol}_*_orderbook_10.csv"))
    if not m or not b:
        raise FileNotFoundError(f"no {symbol} LOBSTER pair under {d}")
    return load_lobster_pair(m[0], b[0])


def trim(msgs, books, t_lo=T_LO, t_hi=T_HI):
    t = msgs["time"].to_numpy()
    keep = (t >= t_lo) & (t < t_hi)
    info = {"t_lo": t_lo, "t_hi": t_hi, "rows_before": int(len(msgs)), "rows_after": int(keep.sum()),
            "dropped_before_t_lo": int((t < t_lo).sum()), "dropped_at_or_after_t_hi": int((t >= t_hi).sum())}
    return msgs.loc[keep].reset_index(drop=True), books[keep], info


def filter_types(msgs, books, keep=KEEP_TYPES):
    et = msgs["event_type"].to_numpy()
    mask = np.isin(et, keep)
    dropped = {int(k): int(((et == k) & ~mask).sum()) for k in np.unique(et[~mask])}
    info = {"keep": list(keep), "kept": int(mask.sum()), "dropped_by_type": dropped}
    return msgs.loc[mask].reset_index(drop=True), books[mask], info


def add_dt_ns(msgs):
    t = msgs["time"].to_numpy(dtype=np.float64)
    dt = np.diff(t, prepend=t[0]) if len(t) else np.zeros(0)
    out = msgs.copy()
    out["dt_ns"] = np.rint(dt * 1e9).astype(np.int64)
    return out


def format_time_col(t):
    return np.char.mod("%.9f", np.asarray(t, dtype=np.float64))


def write_lobster(msgs, books, out_dir, stem):
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mp, bp = out_dir / f"{stem}_message_10.csv", out_dir / f"{stem}_orderbook_10.csv"
    m = msgs[COLS].copy()
    m["time"] = format_time_col(m["time"].to_numpy())
    m.to_csv(mp, header=False, index=False)
    pd.DataFrame(books).to_csv(bp, header=False, index=False)
    return mp, bp


# ---------------- the per-day driver ----------------

def parse_day(raw_gz, out_dir, symbol="INTC", levels=10, itch2parquet="itch2parquet"):
    """itch-book 0.2.1 (inherited, cited): itch2parquet lobster RAW OUT --symbols SYM --levels N."""
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [itch2parquet, "lobster", str(raw_gz), str(out_dir), "--symbols", symbol, "--levels", str(levels)]
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.time() - t0
    if r.returncode != 0:
        raise RuntimeError(f"itch2parquet lobster failed ({r.returncode}): {r.stderr[-2000:]}")
    files = sorted(p.name for p in out_dir.glob(f"{symbol}_*_10.csv"))
    return {"command": " ".join(cmd), "wall_s": round(wall, 2), "stdout_tail": r.stdout[-2000:], "files": files}


def process_day(day_mmddyyyy, repo_root=ROOT, symbol="INTC", do_parse=True, itch2parquet="itch2parquet",
                L_seq=500, n_prefix=100, max_windows=200, resume=False):
    from lobfid.segment import write_segments  # pipeline.py and segment.py own data/ together; no core import
    from lobfid.validate import REQUIRED_PASS, run_checks, write_report

    repo_root = pathlib.Path(repo_root)
    date = lobster_date(day_mmddyyyy)
    raw = repo_root / "data" / "raw" / f"{day_mmddyyyy}.NASDAQ_ITCH50.gz"
    lob_dir = repo_root / "data" / "lobster" / date
    man_dir = repo_root / "data" / "manifests"
    seg_dir = repo_root / "data" / "segments" / date
    rep_dir = repo_root / "reports"
    man_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)
    result = {"day": day_mmddyyyy, "date": date, "symbol": symbol, "started": now_pair()}

    # 1. parse
    lob_manifest = man_dir / f"lobster-{date}.json"
    if do_parse and not (resume and lob_manifest.exists()):
        if not raw.exists():
            raise FileNotFoundError(f"{raw} missing; fetch it first (see data/README.md)")
        info = parse_day(raw, lob_dir, symbol=symbol, itch2parquet=itch2parquet)
        ver = subprocess.run([itch2parquet, "--version"], capture_output=True, text=True).stdout.strip()
        files = {p.name: {"sha256": sha256_file(p), "rows": int(sum(1 for _ in open(p, "rb"))), "bytes": p.stat().st_size}
                 for p in sorted(lob_dir.glob(f"{symbol}_*_10.csv"))}
        write_manifest(lob_manifest, {"tool": "itch-book (itch2parquet)", "tool_version": ver, "raw": str(raw.relative_to(repo_root)),
                                      "raw_sha256": sha256_file(raw), **info, "files": files, **now_pair()})
    msgs_raw, books_raw = load_lobster_day(lob_dir, symbol)

    # 2. trim, 3. filter (message and book rows together)
    msgs, books, tinfo = trim(msgs_raw, books_raw)
    msgs, books, finfo = filter_types(msgs, books)
    msgs = add_dt_ns(msgs)
    write_manifest(man_dir / f"trimmed-{date}.json", {"date": date, "trim": tinfo, "filter": finfo, "rows_final": int(len(msgs)),
                                                      "T_seconds": T_HI - T_LO, **now_pair()})
    # 4. validate
    checks = run_checks(msgs, books, raw_msgs=msgs_raw, raw_books=books_raw)
    report = write_report(checks, rep_dir / f"validate-{date}.md", date)
    status = {c.id: c.status for c in checks}
    failed = [v for v in REQUIRED_PASS if status.get(v) != "PASS"]
    result.update({"rows_raw": int(len(msgs_raw)), "rows_trimmed_filtered": int(len(msgs)), "checks": status, "failed_required": failed})
    if failed:
        result["stopped"] = f"validation FAIL on {failed}; reported, never patched (directive §8.3)"
        result["ended"] = now_pair()
        print(json.dumps(result, indent=2))
        return result
    # 5. segment
    seg_manifest = write_segments(msgs, books, seg_dir, date, symbol=symbol, L_seq=L_seq, n_prefix=n_prefix, max_windows=max_windows)
    write_manifest(man_dir / f"segments-{date}.json", {**seg_manifest, **now_pair()})
    result.update({"N_seq": seg_manifest["N_seq"], "L_seq": seg_manifest["L_seq"], "ended": now_pair()})
    print(json.dumps({k: v for k, v in result.items() if k != "checks"}, indent=2))
    return result


def record_raw(day_mmddyyyy, repo_root=ROOT, fetch_wall_s=None, started=None, listed_bytes=None, gzip_t_exit=None):
    """Append or update data/manifests/raw.json for one raw file (directive §7.4): URL, listed and received bytes,
    md5 (published value when fetchable) and computed, sha256, timing and the measured rate."""
    import hashlib
    repo_root = pathlib.Path(repo_root)
    name = f"{day_mmddyyyy}.NASDAQ_ITCH50.gz"
    raw = repo_root / "data" / "raw" / name
    man = repo_root / "data" / "manifests" / "raw.json"
    d = json.loads(man.read_text()) if man.exists() else {"option": "A", "files": {}}
    h5, h256 = hashlib.md5(), hashlib.sha256()
    with open(raw, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h5.update(b); h256.update(b)
    size = raw.stat().st_size
    entry = {"url": f"https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/{name}", "content_length_listed": listed_bytes or size, "received_bytes": size,
             "md5_published": "none fetched: the .md5sum URL returned HTTP 404 on 2026-10-27", "md5_computed": h5.hexdigest(), "sha256_computed": h256.hexdigest(),
             "gzip_t": f"exit {gzip_t_exit}" if gzip_t_exit is not None else "see the day log", "started": started, "wall_s": fetch_wall_s,
             "measured_MB_per_s": round(size / 1e6 / fetch_wall_s, 1) if fetch_wall_s else None, "recorded": now_pair()}
    d["files"][name] = {**d["files"].get(name, {}), **{k: v for k, v in entry.items() if v is not None}}
    write_manifest(man, d)
    return d["files"][name]


def main(argv=None):
    ap = argparse.ArgumentParser(description="parse -> trim -> filter -> validate -> segment one ITCH day for INTC")
    ap.add_argument("--day", required=True, help="MMDDYYYY, e.g. 12302019")
    ap.add_argument("--record-raw", action="store_true", help="only record the raw file in data/manifests/raw.json")
    ap.add_argument("--fetch-wall-s", type=float, default=None)
    ap.add_argument("--fetch-started", default=None)
    ap.add_argument("--listed-bytes", type=int, default=None)
    ap.add_argument("--gzip-t-exit", type=int, default=None)
    ap.add_argument("--no-parse", action="store_true", help="skip itch2parquet (LOBSTER files already present)")
    ap.add_argument("--resume", action="store_true", help="skip the parse if its manifest exists")
    ap.add_argument("--itch2parquet", default="itch2parquet")
    a = ap.parse_args(argv)
    if a.record_raw:
        e = record_raw(a.day, fetch_wall_s=a.fetch_wall_s, started=a.fetch_started, listed_bytes=a.listed_bytes, gzip_t_exit=a.gzip_t_exit)
        print(json.dumps(e, indent=1)); return 0
    r = process_day(a.day, do_parse=not a.no_parse, itch2parquet=a.itch2parquet, resume=a.resume)
    return 1 if r.get("failed_required") else 0


if __name__ == "__main__":
    sys.exit(main())
