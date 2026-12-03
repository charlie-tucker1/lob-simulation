# Author: Claude Code, 2026-10-27; reviewed-by: unreviewed; see ATTRIBUTION.md
"""Shared fixtures and strategies. Imports nothing from lobfid (directive §15.4).

Markers: gpu (skipped without CUDA), data (skipped without data/segments/2019-12-30/).
Hypothesis profile: max_examples=200, deadline=None.
"""
import os
import pathlib

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, settings, strategies as st

settings.register_profile("lobfid", max_examples=200, deadline=None,
                          suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large])
settings.load_profile("lobfid")

ROOT = pathlib.Path(__file__).resolve().parent.parent
DAY1 = "2019-12-30"
TICK = 100
SENT_ASK = 9999999999
SENT_BID = -9999999999
T_LO, T_HI = 35100.0, 56700.0


def _has_cuda():
    try:
        import torch  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


def pytest_collection_modifyitems(config, items):
    skip_gpu = pytest.mark.skip(reason="no CUDA device")
    skip_data = pytest.mark.skip(reason=f"data/segments/{DAY1}/ absent")
    has_cuda = _has_cuda()
    has_data = (ROOT / "data" / "segments" / DAY1).is_dir()
    for item in items:
        if "gpu" in item.keywords and not has_cuda:
            item.add_marker(skip_gpu)
        if "data" in item.keywords and not has_data:
            item.add_marker(skip_data)


# ---------- book construction helpers (plain data, no engine) ----------

def make_book(asks, bids):
    """asks: list of (price, size) ascending; bids: list of (price, size) descending. Returns the 40-int row."""
    row = np.zeros(40, dtype=np.int64)
    for i in range(10):
        if i < len(asks):
            row[4 * i], row[4 * i + 1] = asks[i]
        else:
            row[4 * i], row[4 * i + 1] = SENT_ASK, 0
        if i < len(bids):
            row[4 * i + 2], row[4 * i + 3] = bids[i]
        else:
            row[4 * i + 2], row[4 * i + 3] = SENT_BID, 0
    return row


def book_levels(row, side):
    """(prices, sizes) of the visible non-sentinel levels on side (+1 bid, -1 ask)."""
    if side == 1:
        p, s = row[2::4], row[3::4]
        keep = p != SENT_BID
    else:
        p, s = row[0::4], row[1::4]
        keep = p != SENT_ASK
    return p[keep], s[keep]


@st.composite
def books(draw, n_ask=st.integers(1, 10), n_bid=st.integers(1, 10), dense=st.booleans()):
    """A legal 40-int row: ascending asks above descending bids on the penny grid, sizes > 0."""
    na, nb = draw(n_ask), draw(n_bid)
    mid_ticks = draw(st.integers(2000, 8000))  # 20.00 .. 80.00 dollars
    spread = draw(st.integers(1, 3))
    is_dense = draw(dense)
    best_ask = mid_ticks * TICK + spread * TICK
    best_bid = mid_ticks * TICK
    asks, bids = [], []
    pa, pb = best_ask, best_bid
    for i in range(na):
        if i > 0:
            pa += TICK * (1 if is_dense else draw(st.integers(1, 3)))
        asks.append((pa, draw(st.integers(1, 5000))))
    for i in range(nb):
        if i > 0:
            pb -= TICK * (1 if is_dense else draw(st.integers(1, 3)))
        bids.append((pb, draw(st.integers(1, 5000))))
    return make_book(asks, bids)


@st.composite
def train_frames(draw, n=st.integers(50, 400)):
    """A synthetic train_msgs frame with the six LOBSTER columns plus dt_ns; round lots dominate."""
    m = draw(n)
    sizes = draw(st.lists(st.sampled_from([100, 100, 100, 200, 200, 300, 400, 500, 1000, 1, 7, 50, 150, 2500]), min_size=m, max_size=m))
    dts = draw(st.lists(st.one_of(st.just(0), st.integers(1, 10**10)), min_size=m, max_size=m))
    types = draw(st.lists(st.sampled_from([1, 1, 1, 2, 3, 4]), min_size=m, max_size=m))
    dirs = draw(st.lists(st.sampled_from([-1, 1]), min_size=m, max_size=m))
    t = np.cumsum(np.array(dts, dtype=np.float64) / 1e9) + T_LO
    return pd.DataFrame({
        "time": t, "event_type": np.array(types, dtype=np.int64), "order_id": np.arange(m, dtype=np.int64),
        "size": np.array(sizes, dtype=np.int64), "price": np.full(m, 5000 * TICK, dtype=np.int64),
        "direction": np.array(dirs, dtype=np.int64), "dt_ns": np.array(dts, dtype=np.int64),
    })


# ---------- the one data fixture: day 1's parsed export (never data/raw/) ----------

def _lobster_paths():
    d = ROOT / "data" / "lobster" / DAY1
    m = sorted(d.glob("INTC_*_message_10.csv"))
    b = sorted(d.glob("INTC_*_orderbook_10.csv"))
    return (m[0], b[0]) if m and b else (None, None)


@pytest.fixture(scope="session")
def day1_trimmed():
    """Day 1 parsed, trimmed to [35100, 56700), types 1-4, with dt_ns; (msgs DataFrame, books ndarray)."""
    mp, bp = _lobster_paths()
    if mp is None:
        pytest.skip("day 1 LOBSTER export absent")
    msgs = pd.read_csv(mp, header=None, names=["time", "event_type", "order_id", "size", "price", "direction"],
                       dtype={"time": np.float64, "event_type": np.int64, "order_id": np.int64, "size": np.int64,
                              "price": np.int64, "direction": np.int64})
    books = pd.read_csv(bp, header=None, dtype=np.int64).to_numpy()
    keep = (msgs["time"].to_numpy() >= T_LO) & (msgs["time"].to_numpy() < T_HI) & msgs["event_type"].isin([1, 2, 3, 4]).to_numpy()
    msgs = msgs.loc[keep].reset_index(drop=True)
    books = books[keep]
    t = msgs["time"].to_numpy()
    dt = np.diff(t, prepend=t[0])
    msgs["dt_ns"] = np.rint(dt * 1e9).astype(np.int64)
    return msgs, books
