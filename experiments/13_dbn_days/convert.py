# Author: Claude Code, 2026-12-01
"""Vendor records of one day (XNAS.ITCH, MBO, DBN) -> the packed streams the training pipeline reads.

    convert.py --dbn FILE_OR_FOLDER --date YYYY-MM-DD --symbols LIST --out PREP_FOLDER [--workers 4]

writes PREP_FOLDER/streams_<date>.pack and PREP_FOLDER/streams_<date>.json, the two files
lobzip.scale.wide.convert_day writes from a raw ITCH day file (README.md says what
differs inside: the attribution). PREP_FOLDER is the training pipeline's prep/u<N>/ folder, or any folder.

--symbols   A,B,C | a universe.json (its "symbols" list, as job.py prep writes it) | a text
            file with one symbol per line | ALL (every symbol the mapping names that day)
--symbology the file fetch.py saved (needed for a download of ALL symbols, whose DBN header
            carries no symbol mapping); without it the mapping in the DBN header is used
--workers   processes for the second pass (records of one symbol -> its stream), at most 4
            here. The first pass (reading and sorting by symbol) is one process.
--tmp       where the sorted chunks go while it runs: 35 bytes per record of the chosen
            symbols (about 14 GB for a whole market day), deleted at the end. Default: OUT.

Memory is bounded by --read-rows (56 bytes each) and --spill-rows (about 100 bytes each while
a chunk is sorted): 2 to 3 GB with the defaults, whatever the size of the day.
The test day is refused. Nothing here touches the network.
"""
import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))


def read_symbols(arg: str):
    """The --symbols argument -> "ALL" or a list of symbols."""
    if arg.upper() == "ALL":
        return "ALL"
    path = Path(arg)
    if path.is_file():
        text = path.read_text()
        if path.suffix == ".json":
            obj = json.loads(text)
            return list(obj["symbols"] if isinstance(obj, dict) else obj)
        return [line.strip() for line in text.splitlines() if line.strip()]
    return [s.strip() for s in arg.split(",") if s.strip()]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--dbn", required=True, help="a .dbn or .dbn.zst file, or a folder of them")
    p.add_argument("--date", required=True, metavar="YYYY-MM-DD", help="the Eastern trading day to convert")
    p.add_argument("--symbols", required=True)
    p.add_argument("--out", required=True, help="the folder for streams_<date>.pack and .json")
    p.add_argument("--symbology", default=None, help="symbology_<date>.json from fetch.py")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--tmp", default=None)
    p.add_argument("--spill-rows", type=int, default=16_000_000)
    p.add_argument("--read-rows", type=int, default=4_000_000)
    a = p.parse_args(argv)

    from lobzip import data
    from lobzip.scale import dbn
    if a.date == data.TEST_DATE:
        raise SystemExit(f"{a.date} is the TEST day. It is not converted from a second source.")
    most = int(os.environ.get("DBN13_MAX_WORKERS", "4"))    # 4 by default; a larger machine sets the variable
    if not 1 <= a.workers <= most:
        raise SystemExit(f"--workers must be 1 to {most} on this machine")
    t0 = time.time()
    index = dbn.convert_day(a.date, read_symbols(a.symbols), a.dbn, pack_dir=a.out, symbology=a.symbology,
                            tmp_dir=a.tmp, workers=a.workers, spill_rows=a.spill_rows, read_rows=a.read_rows)
    d = index["dbn"]
    print(json.dumps({
        "date": a.date, "symbols": index["n_symbols"], "messages": index["n_messages"],
        "pack_bytes": index["pack_bytes"], "absent": len(index["absent"]), "failed": len(index["failed"]),
        "records_read": d["records_read"], "records_kept": d["records_kept"],
        "snapshot_records_dropped": d["snapshot_records"], "records_outside_the_day": d["outside_the_day"],
        "seconds": round(time.time() - t0, 1), "seconds_reading": index["seconds"]["parse"],
        "records_per_second": round(d["records_read"] / max(time.time() - t0, 1e-9)),
        "peak_memory_gb_this_process": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2),
        "peak_memory_gb_largest_worker": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6, 2),
    }, indent=1))
    c = d["counters"]
    if index["failed"]:
        print(f"FAILED symbols ({len(index['failed'])}): they have no stream. First reasons:")
        for sym, why in list(index["failed"].items())[:5]:
            print(f"  {sym}: {why[:300]}")
    if c["live_at_end"]:
        print(f"WARNING: {c['live_at_end']:,} orders are still in the books after the last record. On the days parsed "
              "from Nasdaq's files every book is empty at the end: is the file cut before 20:00 Eastern?")
    odd = {k: v for k, v in c.items() if v and k in dbn.STATS[dbn.ST_CLEAR_EMPTY:dbn.ST_LIVE_AT_END]}
    odd.update({k: c[k] for k in ("none_records", "records_out_of_sequence", "clear_after_first_record") if c.get(k)})
    if odd:
        print("vendor fields that disagree with our book or with the documentation (counted, not used; see the "
              f"assumptions in lobzip/scale/dbn.py): {odd}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
