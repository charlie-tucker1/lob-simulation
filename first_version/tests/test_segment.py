# Author: Claude Code, 2026-10-27; reviewed-by: unreviewed; see ATTRIBUTION.md
"""lobfid.segment (directive §8.5): windows, names, the loader's globs."""
import re

import numpy as np
import pandas as pd
from hypothesis import given, strategies as st

from lobfid.segment import NAME_RE, format_time, plan_windows, window_name, write_segments

from conftest import make_book

LOADER_RE = re.compile(r"^INTC_\d{4}-\d{2}-\d{2}_(message|orderbook)_real_id_\d{5}\.csv$")


@given(st.integers(0, 2_000_000))
def test_window_counts(n_rows):
    w = plan_windows(n_rows)
    assert len(w) == min(200, n_rows // 500)
    for s, e in w:
        assert e - s == 500 and 0 <= s and e <= n_rows
    for (s1, e1), (s2, e2) in zip(w, w[1:]):
        assert s2 >= e1  # non-overlapping, ascending
    assert w == plan_windows(n_rows)  # deterministic


def test_names_match_the_loader_pattern_and_date_token_rule():
    for kind in ("message", "orderbook"):
        n = window_name("INTC", "2019-12-30", kind, 7)
        assert NAME_RE.match(n) and LOADER_RE.match(n)
        assert n.split("_")[1] == "2019-12-30"  # Simple_Loader reads the date from the second token
        before, _, after = n.partition("real_id_")
        assert after.split("_")[0].split(".")[0] == "00007"
        g = window_name("INTC", "2019-12-30", kind, 7, gen_id=0)
        assert g == f"INTC_2019-12-30_{kind}_real_id_00007_gen_id_0.csv"


@given(st.floats(35100.0, 56700.0))
def test_time_format_nine_decimals(t):
    s = format_time(t)
    assert re.match(r"^\d+\.\d{9}$", s)
    assert abs(float(s) - t) < 1e-9


def test_write_segments_splits_prefix_and_scored(tmp_path):
    n = 1700
    msgs = pd.DataFrame({"time": np.linspace(36000.0, 36100.0, n), "event_type": 1, "order_id": np.arange(n),
                         "size": 100, "price": 50000, "direction": 1})
    books = np.tile(make_book(asks=[(50100, 100)], bids=[(50000, 100)]), (n, 1))
    man = write_segments(msgs, books, tmp_path, "2019-12-30")
    assert man["L_seq"] == 500 and man["N_seq"] == 3 and len(man["offsets"]) == 3
    real = sorted((tmp_path / "real").glob("*.csv"))
    cond = sorted((tmp_path / "cond").glob("*.csv"))
    assert len(real) == 6 and len(cond) == 6
    for p in real + cond:
        assert LOADER_RE.match(p.name)
    for rid in range(1, 4):
        rm = pd.read_csv(tmp_path / "real" / window_name("INTC", "2019-12-30", "message", rid), header=None)
        rb = pd.read_csv(tmp_path / "real" / window_name("INTC", "2019-12-30", "orderbook", rid), header=None)
        cm = pd.read_csv(tmp_path / "cond" / window_name("INTC", "2019-12-30", "message", rid), header=None)
        assert len(rm) == 400 and len(rb) == 400 and len(cm) == 100 and rb.shape[1] == 40 and rm.shape[1] == 6
    assert set(man["files"]) == {f"real/{p.name}" for p in real} | {f"cond/{p.name}" for p in cond}
    assert len(man["files"]) == 12
    assert all(len(v) == 64 for v in man["files"].values())
