# Author: Claude Code, 2026-12-01
"""Put what the clock repair's fit needs into the sampling bundle (data/sim12/cloud/), beside what is there.

    ../../.venv/bin/python make_fit_bundle.py

Adds  streams_2019-10-30.pack, .json   the TRAIN day's streams of INTC, AAPL, AMZN, SPY, from the
                                       laptop's stream cache (a pack as cloud_sample.py reads them)
      fit_windows.json                 their windows on that day (the scorecard's rule: diag_clock.windows_of)
      cloud_fit_tilt.py                the fit, and fresh copies of cloud_sample.py and api2.py
Nothing of the validation day's files in the bundle is touched. The pack is read back and
compared with the cache. The test day is not in the bundle and cannot be asked for.
"""
from __future__ import annotations

import shutil

import numpy as np

from lobzip import data
from lobzip.scale import wide

import diag_clock as D
from common import HERE, OUT, ROOT, log, update_results, write_json

FIT_DATE, FIT_SYMBOLS = "2019-10-30", ("INTC", "AAPL", "AMZN", "SPY")

if __name__ == "__main__":
    assert FIT_DATE in data.TRAIN_DATES
    out = OUT / "cloud"
    writer = wide.PackWriter(FIT_DATE, out)
    for s in FIT_SYMBOLS:
        writer.add(s, data.load_stream(s, FIT_DATE))
    index = writer.close(source="the laptop's stream cache (lobzip.data.load_stream)")
    pack = wide.Pack(FIT_DATE, out)
    same = {s: bool(all(np.array_equal(pack.read(s)[k], v) for k, v in data.load_stream(s, FIT_DATE).items())) for s in FIT_SYMBOLS}
    plan = {"date": FIT_DATE, "rule": "the scorecard's window rule on the train day (n = min(200, rows // 900))",
            "symbols": {s: {"windows": D.windows_of(s, FIT_DATE)[1]} for s in FIT_SYMBOLS}}
    write_json(out / "fit_windows.json", plan)
    for src, name in ((HERE / "cloud_fit_tilt.py", "cloud_fit_tilt.py"), (HERE / "cloud_sample.py", "cloud_sample.py"),
                      (ROOT / "lobzip" / "nn" / "api2.py", "api2.py")):
        shutil.copyfile(src, out / (name + ".new"))
        (out / (name + ".new")).replace(out / name)
    res = {"folder": "data/sim12/cloud", "fit_date": FIT_DATE, "symbols": list(FIT_SYMBOLS), "pack_bytes": index["pack_bytes"],
           "messages": index["n_messages"], "streams_equal_to_the_cache": same,
           "windows": {s: len(v["windows"]) for s, v in plan["symbols"].items()},
           "files": sorted(p.name for p in out.iterdir() if p.is_file()),
           "total_bytes": sum(p.stat().st_size for p in out.iterdir() if p.is_file()), "script": "make_fit_bundle.py"}
    update_results("fit_bundle", res)
    log(str(res))
