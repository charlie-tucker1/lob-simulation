# Author: Claude Code, 2026-12-01
"""Packs made from Nasdaq's own files -> the same packs in "vendor view".

    vendor_view_packs.py --src DIR --dst DIR --dates 2019-07-30 2019-08-30 [--workers 4]

The vendor's records drop the MPID attribution (lobzip.scale.dbn.vendor_view: type F becomes A,
mpid becomes 0; an X that leaves nothing becomes D; a printable C at the order's own limit
price becomes E). A model trained on vendor days and a model trained on Nasdaq-file days can
only be compared when the Nasdaq-file days, and the day both are tested on, are reduced to the
same information. This writes streams_<date>.pack/.json into DST with every stream passed
through vendor_view: same symbols, same order, same message counts. DST must not be SRC.
The index keeps what the source index recorded and adds "source": "itch, vendor view" and
"vendor_view" (how many rows changed, and the SHA-256 of the pack it was made from).
The test day is refused.
"""
import argparse
import json
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

_packs = {}                                               # per process: (folder, date) -> wide.Pack


def _one(job):
    """One symbol (in a worker): read, reduce, compress, read back."""
    from lobzip.scale import dbn, wide
    src, date, sym = job
    if (src, date) not in _packs:
        _packs[(src, date)] = wide.Pack(date, src)
    s = _packs[(src, date)].read(sym)
    v, counts = dbn.vendor_view(s)
    n = len(v["ts"])
    blob = wide.pack_stream(v)
    back = wide.unpack_stream(blob, n)
    if not all(np.array_equal(back[k], v[k]) and back[k].dtype == wide.DTYPES[k] for k in wide.DTYPES):
        raise RuntimeError(f"{sym} {date}: the compressed stream does not read back")
    same = all(np.array_equal(v[k], s[k]) for k in s if k not in ("type", "mpid"))
    return sym, blob, n, counts, same


def view_day(date: str, src, dst, workers: int = 4, log=print) -> dict:
    from lobzip import data
    from lobzip.scale import dbn, wide
    if date == data.TEST_DATE:
        raise SystemExit(f"{date} is the TEST day: no second copy of it is made")
    src, dst = Path(src), Path(dst)
    if src.resolve() == dst.resolve():
        raise SystemExit("--dst must not be --src: the source packs are never replaced")
    t0 = time.time()
    pack = wide.Pack(date, src)
    if pack.index.get("source") in ("dbn", "itch, vendor view"):
        raise SystemExit(f"{date} in {src} is in vendor view already ({pack.index['source']})")
    jobs = [(str(src), date, sym) for sym in pack.symbols]
    writer = dbn._Writer(date, dst, True)
    totals = {"attribution": 0, "mpid_nonzero": 0, "cancel_to_zero": 0, "c_at_resting_price": 0}
    pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) if workers > 1 else None
    try:
        for sym, blob, n, counts, same in (pool.map(_one, jobs, chunksize=8) if pool else map(_one, jobs)):
            if not same:
                raise RuntimeError(f"{sym} {date}: a column other than type and mpid changed")
            writer.add_packed(sym, blob, n)
            for k in totals:
                totals[k] += counts[k]
    finally:
        if pool:
            pool.shutdown()
    keep = {k: v for k, v in pack.index.items() if k not in ("version", "date", "columns", "delta", "n_symbols",
            "n_messages", "pack_bytes", "pack_sha256", "symbols", "mpids", "source", "vendor_view")}
    index = writer.close(**keep, mpids=[""], source="itch, vendor view",
                         vendor_view={**totals, "from_pack_sha256": pack.index["pack_sha256"],
                                      "seconds": round(time.time() - t0, 1)})
    if index["n_messages"] != pack.index["n_messages"] or list(index["symbols"]) != list(pack.symbols):
        raise RuntimeError(f"{date}: the vendor-view pack does not hold the symbols and messages of its source")
    n = max(index["n_messages"], 1)
    log(f"vendor view {date}: {index['n_symbols']:,} symbols, {index['n_messages']:,} messages, "
        f"{index['pack_bytes'] / 1e9:.2f} GB in {time.time() - t0:.0f} s; rows changed: attribution "
        f"{totals['attribution']:,} ({100 * totals['attribution'] / n:.3f} %), X that cancels everything "
        f"{totals['cancel_to_zero']:,}, printable C at the limit price {totals['c_at_resting_price']:,}")
    return index


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--src", required=True, help="folder with streams_<date>.pack/.json made from Nasdaq's files")
    p.add_argument("--dst", required=True, help="another folder; it gets the vendor-view packs")
    p.add_argument("--dates", nargs="+", required=True, metavar="YYYY-MM-DD")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args(argv)
    out = {}
    for d in a.dates:
        index = view_day(d, a.src, a.dst, a.workers)
        out[d] = {"symbols": index["n_symbols"], "messages": index["n_messages"], **index["vendor_view"]}
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
