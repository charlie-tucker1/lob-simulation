# Author: Claude Code, 2026-12-01
"""How big is a vendor file: records, bytes, ITCH messages.

    sizes.py FILE_OR_FOLDER [--json OUT.json]

One pass over each .dbn / .dbn.zst file, in bounded memory; records are also counted per
Eastern day (by the UTC offset at the file's first record). The vendor measures a request by
the uncompressed binary size of its records (56 bytes per MBO record; its client calls this
the "billable size"), so `records` x 56 is the size of a similar request.
"""
import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))


def measure(path) -> dict:
    """Counts of one DBN file."""
    from lobzip.scale import dbn

    path = Path(path)
    head = dbn.read_header(path)
    t0 = time.time()
    records = snapshot = messages = 0
    by_action = np.zeros(256, np.int64)
    ids = set()
    ts_lo, ts_hi, last_seq = None, None, -1
    per_day, shift = {}, None
    for arr in dbn.iter_records(path, header=head):
        records += len(arr)
        by_action += np.bincount(arr["action"], minlength=256)
        live = arr[(arr["flags"] & dbn.F_SNAPSHOT) == 0]
        snapshot += len(arr) - len(live)
        if len(live):
            if shift is None:                             # Eastern time's offset from UTC at the file's first record
                first = dt.datetime.fromtimestamp(int(live["ts_event"][0]) // 10**9, ZoneInfo("America/New_York"))
                shift = int(first.utcoffset().total_seconds()) * 10**9
            day, count = np.unique((live["ts_event"].astype(np.int64) + shift) // dbn.DAY_NS, return_counts=True)
            for d, c in zip(day.tolist(), count.tolist()):
                per_day[d] = per_day.get(d, 0) + c
            seq = live["sequence"]
            messages += int(np.count_nonzero(np.diff(seq))) + int(int(seq[0]) != last_seq)
            last_seq = int(seq[-1])
            lo, hi = int(live["ts_event"].min()), int(live["ts_event"].max())
            ts_lo, ts_hi = (lo if ts_lo is None else min(ts_lo, lo)), (hi if ts_hi is None else max(ts_hi, hi))
        ids.update(np.unique(arr["instrument_id"]).tolist())
    size = dbn.MBO_DTYPE.itemsize + (8 if head["ts_out"] else 0)
    stamp = lambda ns: None if ns is None else str(np.datetime64(ns, "ns")) + "Z"
    return {
        "file": path.name, "file_bytes": path.stat().st_size, "header_bytes": head["header_bytes"],
        "records": records, "bytes_per_record": size, "uncompressed_bytes": head["header_bytes"] + records * size,
        "billable_bytes_if_billed_by_record": records * size,
        "compression_ratio": round((head["header_bytes"] + records * size) / max(path.stat().st_size, 1), 2),
        "by_action": {chr(c): int(v) for c, v in enumerate(by_action) if v},
        "snapshot_records": snapshot, "itch_messages": messages,
        "records_by_eastern_day": {dt.date.fromordinal(719163 + d).isoformat(): c for d, c in sorted(per_day.items())},
        "records_per_itch_message": round((records - snapshot) / max(messages, 1), 3),
        "instruments": len(ids), "symbols_in_header_mapping": len(head["mappings"]),
        "first_ts_event_utc": stamp(ts_lo), "last_ts_event_utc": stamp(ts_hi),
        "header_start_utc": stamp(head["start"]), "header_end_utc": stamp(head["end"]),
        "dataset": head["dataset"], "schema": head["schema"], "dbn_version": head["version"],
        "seconds_to_read": round(time.time() - t0, 1),
        "records_per_second": round(records / max(time.time() - t0, 1e-9)),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("path")
    p.add_argument("--json", default=None, help="also save the numbers here")
    a = p.parse_args(argv)
    from lobzip.scale import dbn

    rows = [measure(f) for f in dbn.dbn_files(a.path)]
    for r in rows:
        print(f"{r['file']}: {r['records']:,} records ({r['itch_messages']:,} ITCH messages, "
              f"{r['records_per_itch_message']} records each), {r['uncompressed_bytes'] / 1e9:.3f} GB uncompressed, "
              f"{r['file_bytes'] / 1e9:.3f} GB on disk (x{r['compression_ratio']}), {r['instruments']:,} instruments, "
              f"{r['first_ts_event_utc']} to {r['last_ts_event_utc']}, read in {r['seconds_to_read']} s")
        print(f"  by action: {r['by_action']}; snapshot records: {r['snapshot_records']:,}")
        print(f"  records by Eastern day (without snapshot records): {r['records_by_eastern_day']}")
    total = {"files": len(rows), "records": sum(r["records"] for r in rows),
             "uncompressed_bytes": sum(r["uncompressed_bytes"] for r in rows),
             "file_bytes": sum(r["file_bytes"] for r in rows),
             "itch_messages": sum(r["itch_messages"] for r in rows)}
    print(json.dumps(total, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps({"total": total, "files": rows}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
