# Author: Claude Code, 2026-12-01
"""The proof on the VALIDATION day that experiment 17's own path makes what the scorecard uses.

    python t17_compare.py --mine T --bundle B/sim/bundle --bundle-dbn B/sim/bundle_dbn \
                          --score-bundle B/sim/score_bundle --out T/compare.json [--work /work/cmp]

T is what t17_prep.py wrote for 2019-12-30. Compared with the existing files (read only):
    the pack                 its SHA-256, and every column of every symbol's stream
    the vendor-view pack     the same
    the windows              every field of every window of every symbol (starts_all.json)
    the score bundle's data  every stream (the seven columns) and every csv file of the real rows
                             (context and scored), byte for byte; for a file that differs: whether
                             only the order-id column differs and the ids map one to one
                             (expected for INTC alone: its existing real rows are another
                             repository's files with the exchange's ids, this path renumbers them)
Exit code 0 only if everything is equal apart from that one expected difference.
"""
from __future__ import annotations

import argparse
import json
import sys
import tarfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
DATE = "2019-12-30"


def packs_equal(mine, theirs):
    from lobzip.scale import wide
    a, b = wide.Pack(DATE, mine), wide.Pack(DATE, theirs)
    res = {"sha256_equal": a.index["pack_sha256"] == b.index["pack_sha256"], "mine_sha256": a.index["pack_sha256"],
           "theirs_sha256": b.index["pack_sha256"], "same_symbols_in_order": list(a.symbols) == list(b.symbols), "symbols": {}}
    for s in b.symbols:
        if s not in a:
            res["symbols"][s] = "missing"
            continue
        x, y = a.read(s), b.read(s)
        res["symbols"][s] = bool(set(x) == set(y) and all(np.array_equal(x[k], y[k]) and x[k].dtype == y[k].dtype for k in y))
    res["all_streams_equal"] = all(v is True for v in res["symbols"].values()) and res["same_symbols_in_order"]
    return res


def csv_ids_only(p, q):
    """Two message csv files: (same but for column 3, ids one to one)."""
    A = [line.rstrip("\n").split(",") for line in open(p)]
    Bq = [line.rstrip("\n").split(",") for line in open(q)]
    if len(A) != len(Bq):
        return False, False
    rest = all(x[:2] + x[3:] == y[:2] + y[3:] for x, y in zip(A, Bq))
    pairs = set((x[2], y[2]) for x, y in zip(A, Bq))
    return rest, len({x for x, _ in pairs}) == len(pairs) == len({y for _, y in pairs})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mine", required=True)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--bundle-dbn", required=True)
    ap.add_argument("--score-bundle", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work", default="/work/cmp")
    a = ap.parse_args()
    mine, work = Path(a.mine), Path(a.work)
    t0 = time.time()
    res = {"date": DATE, "pack": packs_equal(mine / "bundle", a.bundle),
           "vendor_pack": packs_equal(mine / "bundle_dbn", a.bundle_dbn)}
    print("pack:", {k: v for k, v in res["pack"].items() if k != "symbols"}, flush=True)
    print("vendor pack:", {k: v for k, v in res["vendor_pack"].items() if k != "symbols"}, flush=True)

    # windows
    m = json.loads((mine / "bundle" / "starts_all.json").read_text())
    st = {"date_equal": m["date"] == DATE, "symbols": {}}
    for name, folder in (("bundle", a.bundle), ("bundle_dbn", a.bundle_dbn)):
        t = json.loads((Path(folder) / "starts_all.json").read_text())
        st[f"same_symbols_in_order_{name}"] = list(m["symbols"]) == list(t["symbols"])
        for s, v in t["symbols"].items():
            w = m["symbols"].get(s, {})
            keys = ("n_windows", "context_rows", "generate_rows", "book_levels", "stream_messages", "day_rows_0945_1545")
            st["symbols"][f"{name} {s}"] = bool(w.get("windows") == v["windows"] and all(w.get(k) == v[k] for k in keys))
    st["windows"] = sum(v["n_windows"] for v in m["symbols"].values())
    st["all_equal"] = all(st["symbols"].values()) and st["same_symbols_in_order_bundle"] and st["same_symbols_in_order_bundle_dbn"]
    res["starts"] = st
    print("starts:", {k: v for k, v in st.items() if k != "symbols"}, flush=True)

    # the score bundle's data
    for tag, src in (("old", Path(a.score_bundle)), ("new", mine / "score_bundle")):
        (work / tag).mkdir(parents=True, exist_ok=True)
        with tarfile.open(src / "data.tar.gz") as tf:
            tf.extractall(work / tag, filter="data")
    old, new = work / "old" / "data", work / "new" / "data"
    sb = {"streams": {}, "ref": {}}
    for p in sorted((old / "streams").iterdir()):
        if not (new / "streams" / p.name).exists():
            sb["streams"][p.stem] = False
            continue
        with np.load(p) as x, np.load(new / "streams" / p.name) as y:
            sb["streams"][p.stem] = bool(set(x.files) == set(y.files) and all(np.array_equal(x[k], y[k]) for k in x.files))
    for d in sorted((old / "ref").iterdir()):
        c = {"files": 0, "identical": 0, "missing": 0, "message_files_differing_in_ids_only_one_to_one": 0, "differing_otherwise": 0}
        for p in sorted(d.rglob("*.csv")):
            q = new / "ref" / p.relative_to(old / "ref")
            c["files"] += 1
            if not q.exists():
                c["missing"] += 1
            elif p.read_bytes() == q.read_bytes():
                c["identical"] += 1
            elif "_message_" in p.name and all(csv_ids_only(p, q)):
                c["message_files_differing_in_ids_only_one_to_one"] += 1
            else:
                c["differing_otherwise"] += 1
        extra = len(list((new / "ref" / d.name).rglob("*.csv"))) - c["files"]
        c["files_only_in_mine"] = extra
        sb["ref"][d.name] = c
    sb["all_streams_equal"] = all(sb["streams"].values()) and len(sb["streams"]) == len(list((new / "streams").iterdir()))
    sb["ref_ok"] = all(c["missing"] == 0 and c["differing_otherwise"] == 0 and c["files_only_in_mine"] == 0 and
                       (c["identical"] == c["files"] or s == "INTC") for s, c in sb["ref"].items())
    sb["symbols_with_all_ref_files_identical"] = sorted(s for s, c in sb["ref"].items() if c["identical"] == c["files"])
    res["score_bundle_data"] = sb
    print("score bundle data:", {k: v for k, v in sb.items() if k not in ("streams",)}, flush=True)
    res["passed"] = bool(res["pack"]["all_streams_equal"] and res["vendor_pack"]["all_streams_equal"] and st["all_equal"]
                         and sb["all_streams_equal"] and sb["ref_ok"])
    res["seconds"] = round(time.time() - t0, 1)
    res["when"] = time.strftime("%Y-%m-%d %H:%M:%S")
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"=== compare: {'PASSED' if res['passed'] else 'FAILED'} in {res['seconds']:.0f} s", flush=True)
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
