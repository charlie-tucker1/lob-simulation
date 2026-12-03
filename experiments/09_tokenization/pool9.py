"""The 72 pooled train symbol-days for this experiment's training runs, memory-mapped.

    pool9.py build        write data/tok09/pool/*.npy (tokens of each schema, refx, clock, positions)
                          and check the feat / ctx pool of experiment 06 against the v1 caches

Row layout as lobzip.nn.prep.TokData: each day is one start-of-day row followed by its messages,
days in the order [(symbol, date) for date in TRAIN_DATES for symbol in PANEL]. That is the order
experiment 03 trained its pooled runs in, so with the same seed `sample` draws the same windows.

`feat` and `ctx` do not depend on the token schema. They are read (never written) from
data/scale/pools/train72, the pool experiment 06 built from the v1 caches; `build` compares all of
it, day by day, with those caches, so nothing is copied and nothing is taken on trust.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import BIG, PANEL3, ROOT, model_extra_key
from lobzip import data
from lobzip.nn import prep

POOL = BIG / "pool"
TRAIN72 = ROOT / "data" / "scale" / "pools" / "train72"
#        file         source of one day                                             start-of-day row
KINDS = {"tok_v1": (lambda s, d: prep.load_tokens(s, d)["tok"], -1),
         "tok_p": (lambda s, d: prep.load_tokens(s, d, variant="p")["tok"], -1),
         "tok_pcl": (lambda s, d: prep.load_tokens(s, d, variant="pcl")["tok"], -1),
         "refx": (lambda s, d: prep.load_tokens(s, d, variant="pcl")["refx"], -1),
         "clock": (lambda s, d: _clock(s, d)["clock"], 0),
         "pos_time": (lambda s, d: _clock(s, d)["pos"][:, 0], 0),
         "pos_volume": (lambda s, d: _clock(s, d)["pos"][:, 1], 0),
         "pos_count": (lambda s, d: np.arange(1, len(prep.load_tokens(s, d)["tok"]) + 1, dtype=np.float64), 0)}


def _clock(s, d):
    from clocks import load_clock
    return load_clock(s, d)


def layout():
    """Rows per day (start row included) and the first row of each day."""
    rows = np.array([len(prep.load_tokens(s, d)["tok"]) + 1 for s, d in PANEL3], np.int64)
    return rows, np.concatenate([[0], np.cumsum(rows)[:-1]])


def build(kind, log=print):
    out = POOL / f"{kind}.npy"
    if out.exists():
        return
    POOL.mkdir(parents=True, exist_ok=True)
    source, fill = KINDS[kind]
    rows, start = layout()
    first = source(*PANEL3[0])
    tmp = POOL / f"{kind}.tmp.npy"
    m = np.lib.format.open_memmap(tmp, mode="w+", dtype=first.dtype, shape=(int(rows.sum()),) + first.shape[1:])
    for (s, d), n, s0 in zip(PANEL3, rows, start):
        m[s0] = fill
        m[s0 + 1:s0 + n] = source(s, d)
    m.flush()
    del m
    tmp.rename(out)
    log(f"pool: wrote {kind} {first.dtype} {(int(rows.sum()),) + first.shape[1:]}")


def check_train72(log=print):
    """The feat / ctx pool of experiment 06 against the v1 caches: same days, same rows, same bytes."""
    meta = json.loads((TRAIN72 / "meta.json").read_text())
    rows, start = layout()
    assert [tuple(p) for p in meta["pairs"]] == [tuple(p) for p in PANEL3], "train72 holds other days"
    assert list(meta["rows"]) == rows.tolist(), "train72 has other row counts"
    for k in ("feat", "ctx"):
        pool = np.load(TRAIN72 / f"{k}.npy", mmap_mode="r")
        assert len(pool) == rows.sum()
        for (s, d), n, s0 in zip(PANEL3, rows, start):
            assert not pool[s0].any(), (k, s, d, "start row")
            assert np.array_equal(pool[s0 + 1:s0 + n], prep.load_tokens(s, d)[k]), (k, s, d)
        log(f"pool: train72 {k} equals the v1 caches on all {len(PANEL3)} days ({int(rows.sum()):,} rows)")
    (POOL / "train72_checked.json").write_text(json.dumps({"rows": int(rows.sum()), "days": len(PANEL3), "equal": True}))


class Pool9:
    """What lobzip.nn.train.train needs of a data set: tok / feat / ctx / extra tensors over the
    mapped files, and `sample`."""

    def __init__(self, variant=None, extra=()):
        import torch
        self.pairs = list(PANEL3)
        self.rows, self.start = layout()
        load = lambda path: torch.from_numpy(np.load(path, mmap_mode="c"))     # "c": never written back
        self.tok = load(POOL / f"tok_{variant or 'v1'}.npy")
        self.feat, self.ctx = load(TRAIN72 / "feat.npy"), load(TRAIN72 / "ctx.npy")
        self.extra = {model_extra_key(k): load(POOL / f"{k}.npy") for k in extra}
        assert len(self.tok) == len(self.feat) == len(self.ctx) == self.rows.sum()
        assert all(len(a) == len(self.tok) for a in self.extra.values())
        self.sym = np.array([data.PANEL.index(s) for s, _ in self.pairs])
        self.n_messages = int(self.rows.sum() - len(self.rows))

    def sample(self, batch, n_ctx, rng):
        """Random training windows, drawn exactly as lobzip.nn.prep.TokData.sample draws them."""
        day = rng.choice(len(self.rows), size=batch, p=self.rows / self.rows.sum())
        r0 = (rng.random(batch) * (self.rows[day] - n_ctx)).astype(np.int64)
        idx = self.start[day][:, None] + r0[:, None] + np.arange(n_ctx + 1)[None, :]
        return idx, self.sym[day]


if __name__ == "__main__":
    for kind in KINDS:
        build(kind)
    if not (POOL / "train72_checked.json").exists():
        check_train72()
