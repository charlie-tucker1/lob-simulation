"""Rungs 0 to 3 are reported as ideal codelengths. Are they decodable on real data?

    .venv/bin/python experiments/01_where_the_bits_go/check_rungs.py

run_ladder.py writes a real file only for rung 4 ("ladder4"). The lower rungs run the same
code with fewer contexts, so their sum of -log2 p should be a real file size too; this script
checks it on two validation symbol-days (INTC and SIRI), for every rung and both count
settings: compress, decompress from the bytes alone, compare with the relabelled stream, and
compare the file size with the ideal codelength. Writes rung_roundtrip_dev.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))

from lobzip import book, data  # noqa: E402
from lobzip.budget import ladder  # noqa: E402

CONFIGS = {"kt": (0, 0), "fast": (64, 256)}


def main():
    t0 = time.time()
    rows = []
    for symbol in ("INTC", "SIRI"):
        s = data.load_stream(symbol, data.VAL_DATE)
        want = book.relabel_ids(s)
        c = book.encode_canonical(s)
        for name, (limit, limit_t) in CONFIGS.items():
            for rung in ladder.RUNGS:
                blob, bits, _ = ladder.compress(s, rung, "B", limit, limit_t, canon=c, return_bits=True)
                back = ladder.decompress(blob, "B", limit, limit_t)
                ideal = float(bits.sum(dtype=np.float64) / 8)
                rows.append({"symbol": symbol, "date": data.VAL_DATE, "counts": name, "rung": rung,
                             "bytes": len(blob), "ideal_bytes": ideal, "header_bytes": 9,
                             "decoded_exactly": bool(book.streams_equal(want, back)),
                             "bpm": 8 * len(blob) / len(s["ts"])})
                print(symbol, name, "rung", rung, len(blob), "bytes; ideal", round(ideal, 1), "exact", rows[-1]["decoded_exactly"])
    out = {"rows": rows, "all_decoded_exactly": all(r["decoded_exactly"] for r in rows),
           "largest_file_minus_header_minus_ideal_bytes": max(r["bytes"] - 9 - r["ideal_bytes"] for r in rows),
           "smallest_file_minus_header_minus_ideal_bytes": min(r["bytes"] - 9 - r["ideal_bytes"] for r in rows),
           "wall_seconds": round(time.time() - t0, 1), "run_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    (HERE / "rung_roundtrip_dev.json").write_text(json.dumps(out, indent=1))
    print("all decoded exactly:", out["all_decoded_exactly"])


if __name__ == "__main__":
    main()
