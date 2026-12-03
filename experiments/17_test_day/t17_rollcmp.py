# Author: Claude Code, 2026-12-01
"""Validation-day proof only: are the rollouts this folder's path sampled the existing ones, array for array?

    python t17_rollcmp.py --mine T/out --theirs B/sim/out --out FILE LABEL [LABEL ...]

For every symbol of every label: each array of rollouts.npz compared with the existing file of
the same label (read only). Writes the counts: identical symbols, and for a symbol that differs
how many of its rollouts differ and from which message on.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mine", required=True)
    ap.add_argument("--theirs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("labels", nargs="+")
    a = ap.parse_args()
    res = {}
    for label in a.labels:
        mine, theirs = Path(a.mine) / label, Path(a.theirs) / label
        r = {"symbols": {}, "existing_rollouts_found": theirs.is_dir()}
        for d in sorted(p for p in mine.iterdir() if p.is_dir()) if mine.is_dir() else []:
            f = theirs / d.name / "rollouts.npz"
            if not f.exists():
                r["symbols"][d.name] = "no existing rollouts"
                continue
            with np.load(d / "rollouts.npz") as x, np.load(f) as y:
                same = set(x.files) == set(y.files) and all(x[k].shape == y[k].shape and np.array_equal(x[k], y[k]) for k in x.files)
                if same:
                    r["symbols"][d.name] = True
                else:
                    diff = np.zeros(x["ts"].shape, bool)
                    for k in x.files:
                        if k != "real_id" and k in y.files and x[k].shape == y[k].shape:
                            diff |= x[k] != y[k]
                    rows = np.flatnonzero(diff.any(1))
                    r["symbols"][d.name] = {"rollouts": int(len(diff)), "rollouts_differing": int(len(rows)),
                                            "first_differing_message": [int(np.argmax(diff[j])) for j in rows[:20]]}
        r["symbols_identical"] = sum(v is True for v in r["symbols"].values())
        r["symbols_compared"] = len(r["symbols"])
        r["all_identical"] = r["symbols_compared"] > 0 and r["symbols_identical"] == r["symbols_compared"]
        res[label] = r
        print(f"{label}: {r['symbols_identical']} of {r['symbols_compared']} symbols with identical rollouts"
              + ("" if r["all_identical"] else f"; differing: { {k: v for k, v in r['symbols'].items() if v is not True} }"), flush=True)
    res["when"] = time.strftime("%Y-%m-%d %H:%M:%S")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    sys.exit(main())
