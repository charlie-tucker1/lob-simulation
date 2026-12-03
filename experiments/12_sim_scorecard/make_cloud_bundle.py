# Author: Claude Code, 2026-12-01
"""What cloud_sample.py needs besides the code bundle and a checkpoint, in one folder:

    ../../.venv/bin/python make_cloud_bundle.py            -> data/sim12/cloud/

    streams_2019-12-30.pack, .json   the validation-day streams of the scorecard's symbols (lists A
                                     and B of symbols.json), cut from the raw day file in one pass
    starts_all.json                  their windows (starts.json and starts/<SYMBOL>.json together)
    cloud_sample.py, api2.py         copies of the script and of lobzip/nn/api2.py
The pack is checked against the streams the scorecard itself uses (every column equal).
"""
from __future__ import annotations

import json
import shutil

import numpy as np

from lobzip.scale import wide

from common import DATE, HERE, OUT, ROOT, load_starts_of, log, raw_stream_of, update_results, write_json

if __name__ == "__main__":
    lists = json.loads((HERE / "symbols.json").read_text())
    symbols = [s for g in ("A", "B") for s in lists[g]["symbols"]]
    out = OUT / "cloud"
    index = wide.convert_day(DATE, symbols, pack_dir=out, log=log)
    pack = wide.Pack(DATE, out)
    same = {}
    for s in symbols:
        a, b = pack.read(s), raw_stream_of(s)
        same[s] = bool(all(np.array_equal(a[k], b[k]) for k in b))
    write_json(out / "starts_all.json", {"date": DATE, "symbols": {s: load_starts_of(s) for s in symbols}})
    shutil.copy(HERE / "cloud_sample.py", out / "cloud_sample.py")
    shutil.copy(ROOT / "lobzip" / "nn" / "api2.py", out / "api2.py")
    res = {"folder": "data/sim12/cloud", "symbols": symbols, "pack_bytes": index["pack_bytes"], "messages": index["n_messages"],
           "pack_sha256": index["pack_sha256"], "absent": index["absent"], "failed": index["failed"],
           "streams_equal_to_the_scorecards_own": same, "all_equal": all(same.values()),
           "windows": {s: load_starts_of(s)["n_windows"] for s in symbols}, "script": "make_cloud_bundle.py"}
    update_results("cloud_bundle", res)
    log(str({k: v for k, v in res.items() if k != "streams_equal_to_the_scorecards_own"}))
