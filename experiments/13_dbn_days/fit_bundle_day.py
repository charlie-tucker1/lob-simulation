# Author: Claude Code, 2026-12-01
"""What the scorecard's clock fit (cloud_fit_tilt.py) needs to fit on ANOTHER train day, made from that day's pack.

    fit_bundle_day.py --pack-dir DIR --date 2019-12-27 --out OUT [--symbols INTC AAPL AMZN SPY]

The fit of the existing runs is made on 2019-10-30, their last train day (experiments/12_sim_scorecard/
make_fit_bundle.py puts that day's four streams and windows into the sampling bundle). A run that did not train
on 2019-10-30 must be fitted on one of ITS train days, or the fit is made on a day the model has not seen.
Writes OUT/streams_<date>.pack and .json (the four symbols, read from DIR's pack of the day and written
unchanged) and OUT/fit_windows.json, with the scorecard's window rule: a copy of diag_clock.windows_of and the
constants of common.py in experiments/12_sim_scorecard (windows between 09:45 and 15:45; a message is one row, a
replace two; n = min(200, rows // 900) windows, evenly spaced, each after 100 rows of context). The copy is
checked against the bundle's own fit_windows.json of 2019-10-30 by tests/test_dbn.py.
Then:  cloud_fit_tilt.py --ckpt RUN.pt --bundle OUT --date <date> --out fit.json
The validation day and the test day are refused.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
N_CONTEXT_ROWS = 100                                      # experiments/12_sim_scorecard/common.py
T_LO, T_HI = 35_100 * 10**9, 56_700 * 10**9               # 09:45 to 15:45
FIT_SYMBOLS = ("INTC", "AAPL", "AMZN", "SPY")             # make_fit_bundle.py
RULE = "the scorecard's window rule on the train day (n = min(200, rows // 900))"


def windows_of(raw: dict) -> list:
    """The windows of one symbol-day (diag_clock.windows_of, for a day that is not the validation day)."""
    from lobzip import data
    ts = raw["ts"]
    m_lo, m_hi = int(np.searchsorted(ts, T_LO)), int(np.searchsorted(ts, T_HI))
    first_row = np.concatenate([[0], np.cumsum(1 + (raw["type"][m_lo:m_hi] == data.T_U).astype(np.int64))])
    rows = int(first_row[-1])
    n = min(200, rows // 900)
    stride = rows // n
    windows = []
    for k in range(n):
        p = k * stride + N_CONTEXT_ROWS
        j = int(np.searchsorted(first_row, p, side="right") - 1)
        g0 = m_lo + j + (1 if first_row[j] != p else 0)
        windows.append({"real_id": k + 1, "g0": g0, "t0_ns": int(ts[g0 - 1])})
    return windows


def make(pack_dir, date, out, symbols=FIT_SYMBOLS) -> dict:
    from lobzip import data
    from lobzip.scale import wide
    if date in (data.VAL_DATE, data.TEST_DATE):
        raise SystemExit(f"{date}: the clock is fitted on a train day, never on the validation or the test day")
    out = Path(out)
    if out.resolve() == Path(pack_dir).resolve():
        raise SystemExit("--out must be another folder than --pack-dir")
    src = wide.Pack(date, pack_dir)
    writer = wide.PackWriter(date, out)
    plan = {"date": date, "rule": RULE, "symbols": {}}
    for s in symbols:
        stream = src.read(s)
        writer.add(s, stream)
        plan["symbols"][s] = {"windows": windows_of(stream)}
    index = writer.close(source=f"four symbols of the day's pack ({src.index.get('source', 'itch')})")
    (out / "fit_windows.json").write_text(json.dumps(plan, indent=1))
    return {"date": date, "folder": str(out), "messages": index["n_messages"],
            "windows": {s: len(v["windows"]) for s, v in plan["symbols"].items()}}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--pack-dir", required=True)
    p.add_argument("--date", required=True, metavar="YYYY-MM-DD")
    p.add_argument("--out", required=True)
    p.add_argument("--symbols", nargs="+", default=list(FIT_SYMBOLS))
    a = p.parse_args(argv)
    print(json.dumps(make(a.pack_dir, a.date, a.out, a.symbols)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
