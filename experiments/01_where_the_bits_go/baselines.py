"""Reference sizes and general-purpose compressors on five representations of a symbol-day.

    .venv/bin/python experiments/01_where_the_bits_go/baselines.py dev  [workers]
    .venv/bin/python experiments/01_where_the_bits_go/baselines.py test [workers] [tools] [symbols]

tools and symbols are optional comma-separated subsets ("all" = no restriction), used to run
the tools that matter first when time is short; a later call fills in the rest.
A fifth argument, a comma-separated list of representations (canonB,canonA,delta,columns,
packed,csv), runs those representations in that order over all symbols (the important ones
first) instead of symbol by symbol. It needs the reference rows to be in the file already.

dev  = INTC on the three train days and the validation day, and all 24 symbols on the
       validation day. test = all 24 symbols on the test day (run once, at the end).

Every (symbol-day, representation, column, compressor) is one job: the bytes are piped through
the command-line tool, the output is counted, and (except for 7z, see VERIFY_7Z) piped back
through the tool's decompressor and compared with the input. Results are appended to
baselines_<scope>.jsonl one line per job, so an interrupted run resumes where it stopped.

Representations (lobzip/budget/columns.py): csv, packed, columns (c), delta (d), canon-B and
canon-A (e). For c, d and e each column is also compressed on its own ("column" field; "*" is
all columns concatenated), which gives every compressor a per-field budget.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

from lobzip import book, data  # noqa: E402
from lobzip.budget import CODED_FIELD_BYTES, columns  # noqa: E402

TMP = ROOT / "data/budget/tmp"

# name -> (compress command, decompress command). {n} is the input size in bytes.
# All single-threaded: threads change the output of xz and zstd (they split the input).
COMPRESSORS = {
    "gzip-9": (["gzip", "-9", "-c"], ["gzip", "-dc"]),
    "bzip2-9": (["bzip2", "-9", "-c"], ["bzip2", "-dc"]),
    "zstd-19": (["zstd", "-19", "-T1", "-q", "-c", "--stream-size={n}"], ["zstd", "-dc", "-q"]),
    "zstd-22-long31": (["zstd", "--ultra", "-22", "--long=31", "-T1", "-q", "-c", "--stream-size={n}"],
                       ["zstd", "-dc", "-q", "--long=31"]),
    "xz-9e": (["xz", "-9e", "-T1", "-c"], ["xz", "-dc"]),
    "7z-ppmd-o32-2g": None,                      # needs files, see ppmd()
}
PPMD_ARGS = ["-t7z", "-m0=PPMd:mem=2g:o=32", "-mmt=1", "-bso0", "-bsp0"]
PPMD_SLOTS = threading.Semaphore(6)              # each may take up to 2 GB
VERIFY_7Z = {("INTC", data.VAL_DATE)}            # 7z archives are tested (7z t) only here


def ppmd(blob: bytes, verify: bool):
    """7z a with the PPMd method. Returns (archive bytes, verified or None). The archive
    includes the 7z container (about 130 bytes of headers and a CRC)."""
    d = TMP / uuid.uuid4().hex
    d.mkdir(parents=True)
    try:
        (d / "x").write_bytes(blob)
        with PPMD_SLOTS:
            subprocess.run(["7z", "a", *PPMD_ARGS, str(d / "x.7z"), str(d / "x")], check=True,
                           stdout=subprocess.DEVNULL)
            ok = None
            if verify:
                ok = subprocess.run(["7z", "t", "-bso0", "-bsp0", str(d / "x.7z")],
                                    stdout=subprocess.DEVNULL).returncode == 0
        return (d / "x.7z").stat().st_size, ok
    finally:
        shutil.rmtree(d, ignore_errors=True)


def run_job(job):
    symbol, date, rep, column, comp, blob = job
    t0 = time.time()
    n = len(blob)
    if n == 0:                                   # an empty column costs nothing
        size, ok = 0, True
    elif COMPRESSORS[comp] is None:
        size, ok = ppmd(blob, (symbol, date) in VERIFY_7Z)
    else:
        enc, dec = COMPRESSORS[comp]
        z = subprocess.run([a.format(n=n) for a in enc], input=blob, stdout=subprocess.PIPE,
                           check=True).stdout
        size = len(z)
        ok = subprocess.run(dec, input=z, stdout=subprocess.PIPE, check=True).stdout == blob
    return {"symbol": symbol, "date": date, "rep": rep, "column": column, "compressor": comp,
            "raw_bytes": n, "bytes": size, "verified": ok, "seconds": round(time.time() - t0, 2)}


def representations(symbol, date):
    """({(rep, column): bytes}, reference-size row) for one symbol-day."""
    s = data.load_stream(symbol, date)
    c = book.encode_canonical(s)
    reps = {("csv", "*"): data.csv_bytes(s), ("packed", "*"): data.packed_bytes(s)}
    for rep, cols in (("columns", columns.raw_columns(s)), ("delta", columns.delta_columns(s)),
                      ("canonB", columns.canon_bytes(c, "B"))):
        reps[(rep, "*")] = b"".join(cols.values())
        for name, blob in cols.items():
            reps[(rep, name)] = blob
    a = columns.canon_columns(c, "A")
    reps[("canonA", "*")] = b"".join(v.tobytes() for v in a.values())
    reps[("canonA", "new_id")] = a["new_id"].tobytes()
    # representation e really is enough to rebuild the stream (both tracks)
    c2, ids = columns.canon_from_columns(a)
    ok_a = book.streams_equal(s, book.decode_canonical(c2, ids, mode="relative"))
    ok_b = book.streams_equal(book.relabel_ids(s), book.decode_canonical(c2, mode="relative"))
    ok_d = book.streams_equal(s, columns.undelta_columns(columns.delta_columns(s)))
    ref = {"symbol": symbol, "date": date, "rep": "reference", "n": len(s["ts"]),
           "native_bytes": data.native_itch_bytes(s),
           "coded_field_bytes": int(CODED_FIELD_BYTES[s["type"]].sum()),
           "packed_bytes": len(reps[("packed", "*")]), "csv_bytes": len(reps[("csv", "*")]),
           "canonB_bytes": len(reps[("canonB", "*")]), "canonA_bytes": len(reps[("canonA", "*")]),
           "canon_roundtrip_A": bool(ok_a), "canon_roundtrip_B": bool(ok_b),
           "delta_roundtrip": bool(ok_d),
           "canon_widths": {k: v.dtype.itemsize for k, v in a.items()}}
    return reps, ref


def blobs(symbol, date, rep):
    """{(rep, column): bytes} of ONE representation, the same bytes as representations() gives,
    without building the others and without the round-trip checks."""
    s = data.load_stream(symbol, date)
    if rep == "csv":
        return {("csv", "*"): data.csv_bytes(s)}
    if rep == "packed":
        return {("packed", "*"): data.packed_bytes(s)}
    if rep == "canonA":
        a = columns.canon_columns(book.encode_canonical(s), "A")
        return {("canonA", "*"): b"".join(v.tobytes() for v in a.values()), ("canonA", "new_id"): a["new_id"].tobytes()}
    if rep == "canonB":
        cols = columns.canon_bytes(book.encode_canonical(s), "B")
    elif rep == "columns":
        cols = columns.raw_columns(s)
    elif rep == "delta":
        cols = columns.delta_columns(s)
    else:
        raise ValueError(rep)
    out = {(rep, "*"): b"".join(cols.values())}
    out.update({(rep, name): blob for name, blob in cols.items()})
    return out


def main():
    scope = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    tools = list(COMPRESSORS) if len(sys.argv) <= 3 or sys.argv[3] == "all" else sys.argv[3].split(",")
    only = None if len(sys.argv) <= 4 or sys.argv[4] == "all" else set(sys.argv[4].split(","))
    if not set(tools) <= set(COMPRESSORS):
        raise SystemExit("unknown tool")
    if scope == "dev":
        days = [(sym, data.VAL_DATE) for sym in data.PANEL] + [("INTC", d) for d in data.TRAIN_DATES]
    elif scope == "test":
        days = [(sym, data.TEST_DATE) for sym in data.PANEL]
    elif scope == "smoke":                       # a quick check of the plumbing
        days = [("SIRI", data.VAL_DATE)]
    else:
        raise SystemExit("scope must be dev or test")
    out_path = (TMP if scope == "smoke" else HERE) / f"baselines_{scope}.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            r = json.loads(line)
            done.add((r.get("symbol"), r.get("date"), r["rep"], r.get("column"), r.get("compressor")))
    TMP.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    t0 = time.time()
    out = out_path.open("a")

    def record(row):
        with lock:
            out.write(json.dumps(row) + "\n")
            out.flush()

    if only is not None:
        days = [sd for sd in days if sd[0] in only]
    # biggest symbol-days first, so the long jobs are not left for the end
    days.sort(key=lambda sd: -os.path.getsize(data.stream_path(*sd)))
    futures = []
    rep_order = sys.argv[5].split(",") if len(sys.argv) > 5 else None
    with ThreadPoolExecutor(workers) as pool:
        for rep_name in rep_order or []:                 # priority mode: one representation at a time, all symbols
            for symbol, date in days:
                if (symbol, date, "reference", None, None) not in done:
                    raise SystemExit(f"no reference row for {symbol} {date}: run without the fifth argument first")
                for (rep, column), blob in sorted(blobs(symbol, date, rep_name).items(), key=lambda kv: -len(kv[1])):
                    for comp in tools:
                        if (symbol, date, rep, column, comp) not in done:
                            f = pool.submit(run_job, (symbol, date, rep, column, comp, blob))
                            f.add_done_callback(lambda fut: fut.exception() or record(fut.result()))
                            futures.append(f)
            print(f"queued {rep_name}: {len(futures)} jobs, {time.time() - t0:.0f} s", flush=True)
        for symbol, date in ([] if rep_order else days):
            reps, ref = representations(symbol, date)
            if (symbol, date, "reference", None, None) not in done:
                record(ref)
            for (rep, column), blob in sorted(reps.items(), key=lambda kv: -len(kv[1])):
                for comp in tools:
                    if (symbol, date, rep, column, comp) not in done:
                        f = pool.submit(run_job, (symbol, date, rep, column, comp, blob))
                        f.add_done_callback(lambda fut: fut.exception() or record(fut.result()))
                        futures.append(f)
            print(f"queued {symbol} {date}: {len(futures)} jobs, {time.time() - t0:.0f} s", flush=True)
    bad = [f for f in futures if f.exception() is not None]
    print(f"done: {len(futures)} jobs, {len(bad)} failed, {time.time() - t0:.0f} s wall", flush=True)
    record({"rep": "run", "scope": scope, "workers": workers, "tools": tools, "symbols": sorted(only) if only else "all", "jobs": len(futures),
            "failed": len(bad), "wall_seconds": round(time.time() - t0, 1)})


if __name__ == "__main__":
    main()
