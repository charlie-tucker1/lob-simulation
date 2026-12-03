"""Second pass over the 7z PPMd rows of baselines.py: do the archives decode to the input?

    .venv/bin/python experiments/01_where_the_bits_go/verify_7z.py dev  [workers] [representations]
    .venv/bin/python experiments/01_where_the_bits_go/verify_7z.py test [workers] [representations]

representations: a comma-separated subset of canonB,canonA,delta,columns,csv,packed (default: all).

baselines.py pipes gzip, bzip2, zstd and xz output straight back through the decompressor and
compares it with the input, but 7z works on files and its archives were only tested
(`7z t`) for INTC on the validation day. This script closes that gap after the fact: for
every (symbol-day, representation, column) it builds the same bytes again, makes the archive
with the same arguments, extracts it with `7z x -so` and compares the extracted bytes with
the input. It also checks that the archive has the size baselines.py recorded.

It computes no new compression number; it only confirms the 7z numbers already in
baselines_<scope>.jsonl. One line per archive is appended to baselines_7z_check_<scope>.jsonl,
so an interrupted run resumes. The representations a 7z row is competitive on (canonical and
delta columns) are done first.
"""
from __future__ import annotations

import json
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
sys.path.insert(0, str(HERE))

from lobzip import data  # noqa: E402
import baselines  # noqa: E402

NAME = "7z-ppmd-o32-2g"
PRIORITY = {"canonB": 0, "canonA": 1, "delta": 2, "columns": 3, "csv": 4, "packed": 5}


def check(job):
    symbol, date, rep, column, blob, recorded = job
    if len(blob) == 0:                                   # baselines.py counts an empty column as 0 bytes
        return {"symbol": symbol, "date": date, "rep": rep, "column": column, "bytes": 0,
                "recorded_bytes": recorded, "extracted_equal": True}
    d = baselines.TMP / uuid.uuid4().hex
    d.mkdir(parents=True)
    try:
        (d / "x").write_bytes(blob)
        subprocess.run(["7z", "a", *baselines.PPMD_ARGS, str(d / "x.7z"), str(d / "x")], check=True,
                       stdout=subprocess.DEVNULL)
        back = subprocess.run(["7z", "x", "-so", "-bso0", "-bsp0", str(d / "x.7z")], check=True,
                              stdout=subprocess.PIPE).stdout
        return {"symbol": symbol, "date": date, "rep": rep, "column": column,
                "bytes": (d / "x.7z").stat().st_size, "recorded_bytes": recorded,
                "extracted_equal": back == blob}
    finally:
        shutil.rmtree(d, ignore_errors=True)


def main():
    scope = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    wanted_reps = set(sys.argv[3].split(",")) if len(sys.argv) > 3 else set(PRIORITY)
    if not wanted_reps <= set(PRIORITY):
        raise SystemExit("unknown representation")
    if scope == "dev":
        days = [(sym, data.VAL_DATE) for sym in data.PANEL] + [("INTC", d) for d in data.TRAIN_DATES]
    elif scope == "test":
        days = [(sym, data.TEST_DATE) for sym in data.PANEL]
    else:
        raise SystemExit("scope must be dev or test")
    recorded = {}
    for line in (HERE / f"baselines_{scope}.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("compressor") == NAME and r["rep"] in wanted_reps:
            recorded[(r["symbol"], r["date"], r["rep"], r["column"])] = r["bytes"]
    out_path = HERE / f"baselines_7z_check_{scope}.jsonl"
    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["symbol"], r["date"], r["rep"], r["column"]))
    lock = threading.Lock()
    out = out_path.open("a")

    def record(row):
        with lock:
            out.write(json.dumps(row) + "\n")
            out.flush()

    t0 = time.time()
    futures = []
    with ThreadPoolExecutor(workers) as pool:
        for wanted in sorted(set(PRIORITY.values())):   # one pass over the days per representation
            for symbol, date in days:
                todo = [k for k in recorded if k[:2] == (symbol, date) and PRIORITY[k[2]] == wanted and k not in done]
                if not todo:
                    continue
                reps = {}                                # only the representation needed, without the other checks
                for rep_name in {k[2] for k in todo}:
                    reps.update(baselines.blobs(symbol, date, rep_name))
                for k in todo:
                    f = pool.submit(check, (*k, reps[(k[2], k[3])], recorded[k]))
                    f.add_done_callback(lambda fut: fut.exception() or record(fut.result()))
                    futures.append(f)
                del reps
            # keep at most one representation's worth of blobs queued in memory
            for f in futures:
                f.exception()
    bad = [f for f in futures if f.exception() is not None]
    print(f"{scope}: {len(futures)} archives checked now, {len(bad)} failed to run, {time.time() - t0:.0f} s wall", flush=True)


if __name__ == "__main__":
    main()
