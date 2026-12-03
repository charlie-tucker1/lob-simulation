"""Shared test helpers: the project root on sys.path, a naive reference book, and a generator
of random but valid message streams."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hypothesis import settings  # noqa: E402

from lobzip import data  # noqa: E402

# hypothesis would otherwise write its files into whatever directory pytest is started from
from hypothesis.configuration import set_hypothesis_home_dir  # noqa: E402

set_hypothesis_home_dir(str(ROOT / ".hypothesis"))
settings.register_profile("lobzip", database=None)
settings.load_profile("lobzip")


class RefBook:
    """A deliberately naive L3 book: dict of price -> list of [order id, shares] per side."""

    def __init__(self):
        self.levels = ({}, {})          # side -> price -> queue (front first)
        self.orders = {}                # order id -> (side, price)

    def add(self, oid, side, price, size):
        self.levels[side].setdefault(price, []).append([oid, size])
        self.orders[oid] = (side, price)

    def _queue(self, oid):
        side, price = self.orders[oid]
        return side, price, self.levels[side][price]

    def remaining(self, oid):
        _, _, q = self._queue(oid)
        return next(e[1] for e in q if e[0] == oid)

    def rank(self, oid):
        _, _, q = self._queue(oid)
        return [e[0] for e in q].index(oid), len(q)

    def remove(self, oid):
        side, price, q = self._queue(oid)
        q[:] = [e for e in q if e[0] != oid]
        if not q:
            del self.levels[side][price]
        del self.orders[oid]

    def reduce(self, oid, qty):
        _, _, q = self._queue(oid)
        entry = next(e for e in q if e[0] == oid)
        entry[1] -= qty
        left = entry[1]
        if left == 0:
            self.remove(oid)
        return left

    def replace(self, old, new, price, size):
        side = self.orders[old][0]
        self.remove(old)
        self.add(new, side, price, size)

    def prices(self, side):
        """Non-empty prices of a side, best first."""
        return sorted(self.levels[side], reverse=(side == 0))

    def best(self, side):
        p = self.prices(side)
        return p[0] if p else 0

    def top(self, K):
        out = np.zeros((2, K, 3), np.int64)
        for side in range(2):
            for k, p in enumerate(self.prices(side)[:K]):
                q = self.levels[side][p]
                out[side, k] = (p, sum(e[1] for e in q), len(q))
        return out

    def dump(self, side):
        rows = []
        for p in self.prices(side):
            for r, (oid, rem) in enumerate(self.levels[side][p]):
                rows.append((p, r, oid, rem))
        return np.array(rows, np.int64).reshape(-1, 4)


def random_stream(n, seed, mid=500_000, id_step=4):
    """A valid random stream of n messages (dict of arrays like load_stream, without seq)
    together with the reference book it leaves behind. Mixes every message type, deep and
    sub-cent prices, long queues and emptied sides."""
    rng = np.random.default_rng(seed)
    ref = RefBook()
    cols = {k: [] for k in data.CODED_COLUMNS}
    next_id = 1000 + rng.integers(0, 4)
    ts = 34_200 * 10**9
    live = []                                        # ids, for O(1) random choice

    def emit(t, side, price, size, rem, printable, oid, old, mpid):
        for k, v in zip(data.CODED_COLUMNS, (ts, t, side, price, size, rem, printable, oid, old, mpid)):
            cols[k].append(v)

    def new_price(side):
        u = rng.random()
        if u < 0.02:                                 # a stub quote far away, sometimes sub-cent
            return int(rng.integers(1, 99)) if side == 0 else 1_999_999_900
        if u < 0.04:                                 # sub-cent price below one dollar
            return int(rng.integers(100, 9_999))
        off = int(rng.geometric(0.25)) - 1           # ticks behind a slowly moving mid
        return mid - 100 * (1 + off) if side == 0 else mid + 100 * (1 + off)

    while len(cols["ts"]) < n:
        ts += int(rng.choice([0, 1, 250, 10_000, 3_000_000]))
        mid += 100 * int(rng.integers(-1, 2)) if rng.random() < 0.02 else 0
        u = rng.random()
        if not live or u < 0.42:
            side = int(rng.integers(0, 2))
            price, size = new_price(side), int(rng.choice([1, 50, 100, 100, 200, 1234]))
            is_f = rng.random() < 0.05
            next_id += id_step * int(rng.integers(1, 5))
            ref.add(next_id, side, price, size)
            live.append(next_id)
            emit(data.T_F if is_f else data.T_A, side, price, size, size, 1, next_id, 0,
                 int(rng.choice([0x4E495445, 0x4C45484D, 0xFFFFFFFF, 1])) if is_f else 0)
            continue
        k = int(rng.integers(0, len(live)))
        if rng.random() < 0.5:                       # favour the newest orders, as real flow does
            k = len(live) - 1 - int(min(rng.geometric(0.3) - 1, len(live) - 1))
        oid = live[k]
        side, price = ref.orders[oid]
        rem = ref.remaining(oid)
        if u < 0.72:                                 # delete
            ref.remove(oid)
            live.pop(k)
            emit(data.T_D, side, price, rem, 0, 1, oid, 0, 0)
        elif u < 0.78 and rem > 1:                   # partial cancel
            qty = int(rng.integers(1, rem))
            emit(data.T_X, side, price, qty, ref.reduce(oid, qty), 1, oid, 0, 0)
        elif u < 0.88:                               # execution, partial or full
            qty = int(rng.integers(1, rem + 1))
            left = ref.reduce(oid, qty)
            if left == 0:
                live.pop(k)
            if rng.random() < 0.2:                   # C: its own price, maybe non-printable
                emit(data.T_C, side, max(1, price + 50 * int(rng.integers(-3, 4))), qty, left,
                     int(rng.random() < 0.8), oid, 0, 0)
            else:
                emit(data.T_E, side, price, qty, left, 1, oid, 0, 0)
        else:                                        # replace
            next_id += id_step * int(rng.integers(1, 5))
            price2, size2 = new_price(side), int(rng.choice([1, 100, 300]))
            ref.replace(oid, next_id, price2, size2)
            live[k] = next_id
            emit(data.T_U, side, price2, size2, size2, 1, next_id, oid, 0)
    dtypes = {"ts": np.int64, "type": np.uint8, "side": np.uint8, "price": np.int64,
              "size": np.int32, "remaining": np.int32, "printable": np.uint8,
              "order_id": np.int64, "old_order_id": np.int64, "mpid": np.uint32}
    return {k: np.array(v[:n], dtype=dtypes[k]) for k, v in cols.items()}, ref


@pytest.fixture(scope="session")
def have_data():
    if not data.stream_path("SIRI", "2019-12-30").exists():
        pytest.skip("cached streams are missing: run `python -m lobzip.data streams` first")
    return True
