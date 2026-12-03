# Author: Claude Code, 2026-10-27; reviewed-by: unreviewed; see ATTRIBUTION.md
"""The between-day floor (directive §9.6 (i)) and the G0 smoke (§9.7). Both run the same wrapper through lobfid.bench:
real day i as data_real, day j's scored windows relabelled INTC_<date_i>_message_real_id_<N>_gen_id_0.csv (content day j,
date token day i so the loader pairs them), data_cond = day i's prefixes, equal n by evenly spaced deterministic
indices, for all C(n, 2) pairs. The smoke is the disjoint-halves split of one day under MODEL = realsplit."""
from __future__ import annotations

import argparse
import itertools
import json
import os
import pathlib
import sys
import time

import numpy as np

from lobfid import bench
from lobfid.segment import window_name

ROOT = bench.ROOT


def _even_indices(n_available, n_take):
    if n_take >= n_available:
        return list(range(n_available))
    return sorted(set(int(round(k * (n_available - 1) / max(n_take - 1, 1))) for k in range(n_take)))


def _link(src, dst):
    dst = pathlib.Path(dst)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    os.symlink(pathlib.Path(src).resolve(), dst)


def _manifest(path, payload):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n")


def realsplit_smoke(date, symbol="INTC", n_cap=None, out_dir=None, runner=None):
    """Odd windows 1, 3, 5, ... are data_real with their own real ids; even window 2k is written as the generated twin of
    window 2k-1 (gen_id 0); odd prefixes are data_cond; n = floor(N_seq / 2) pairs. A wrapper test, not a floor."""
    seg = ROOT / "data" / "segments" / date
    real_dir, cond_dir = seg / "real", seg / "cond"
    ids = sorted(int(p.name.split("real_id_")[1][:5]) for p in real_dir.glob(f"{symbol}_{date}_message_real_id_*.csv"))
    pairs = [(ids[k], ids[k + 1]) for k in range(0, len(ids) - 1, 2)]
    if n_cap:
        pairs = pairs[:n_cap]
    base = ROOT / "data" / "bench" / "realsplit" / symbol / date
    dirs = {"real_dir": base / "data_real", "gen_dir": base / "data_gen", "cond_dir": base / "data_cond"}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
        for p in d.iterdir():
            p.unlink()
    for odd, even in pairs:
        for kind in ("message", "orderbook"):
            _link(real_dir / window_name(symbol, date, kind, odd), dirs["real_dir"] / window_name(symbol, date, kind, odd))
            _link(real_dir / window_name(symbol, date, kind, even), dirs["gen_dir"] / window_name(symbol, date, kind, odd, gen_id=0))
            _link(cond_dir / window_name(symbol, date, kind, odd), dirs["cond_dir"] / window_name(symbol, date, kind, odd))
    out_dir = pathlib.Path(out_dir) if out_dir is not None else ROOT / "results" / "bench-smoke" / date   # one directory per date
    t0 = time.time()
    entry = bench.run_scores(dirs, variant="realsplit", period=date, out_path=out_dir / "scores.json", runner=runner)
    wall = time.time() - t0
    meta = {"variant": "realsplit", "date": date, "n_pairs": len(pairs), "pairs": pairs, "dirs": {k: str(v) for k, v in dirs.items()},
            "wall_s": round(wall, 2), "purpose": "wrapper test, not a floor; numbers prove the venv, the naming and the schema and are not reported",
            "lobbench_hash": bench.LOBBENCH_HASH}
    _manifest(out_dir / "meta.json", meta)
    _manifest(out_dir / "manifest.json", {"files": {"scores.json": _sha(out_dir / "scores.json"), "meta.json": _sha(out_dir / "meta.json")}, **meta})
    return entry, meta


def _sha(p):
    import hashlib
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def pair_floor(date_i, date_j, symbol="INTC", out_root=ROOT / "results" / "floor" / "pairs", runner=None, n_cap=None):
    seg_i, seg_j = ROOT / "data" / "segments" / date_i, ROOT / "data" / "segments" / date_j
    ids_i = sorted(int(p.name.split("real_id_")[1][:5]) for p in (seg_i / "real").glob(f"{symbol}_{date_i}_message_real_id_*.csv"))
    ids_j = sorted(int(p.name.split("real_id_")[1][:5]) for p in (seg_j / "real").glob(f"{symbol}_{date_j}_message_real_id_*.csv"))
    n = min(len(ids_i), len(ids_j))
    if n_cap:
        n = min(n, n_cap)
    sel_i = [ids_i[k] for k in _even_indices(len(ids_i), n)]
    sel_j = [ids_j[k] for k in _even_indices(len(ids_j), n)]
    model = f"floor-{date_i}-{date_j}"
    base = ROOT / "data" / "bench" / model / symbol / date_i
    dirs = {"real_dir": base / "data_real", "gen_dir": base / "data_gen", "cond_dir": base / "data_cond"}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
        for p in d.iterdir():
            p.unlink()
    relabel = []
    for a, b in zip(sel_i, sel_j):
        for kind in ("message", "orderbook"):
            _link(seg_i / "real" / window_name(symbol, date_i, kind, a), dirs["real_dir"] / window_name(symbol, date_i, kind, a))
            _link(seg_j / "real" / window_name(symbol, date_j, kind, b), dirs["gen_dir"] / window_name(symbol, date_i, kind, a, gen_id=0))
            _link(seg_i / "cond" / window_name(symbol, date_i, kind, a), dirs["cond_dir"] / window_name(symbol, date_i, kind, a))
        relabel.append({"real_id_i": a, "content_day_j_id": b})
    out_dir = pathlib.Path(out_root) / f"{date_i}-{date_j}"
    entry = bench.run_scores(dirs, variant=model, period=date_i, out_path=out_dir / "scores.json", runner=runner)
    _manifest(out_dir / "manifest.json", {"files": {"scores.json": _sha(out_dir / "scores.json")}, "pair": [date_i, date_j], "n": n,
                                          "relabel": relabel, "date_token": date_i, "content": date_j, "wall_s": entry.get("wall_s")})
    return entry


def between_day(dates, out_path=ROOT / "results" / "floor" / "between-day.json", **kw):
    pairs = list(itertools.combinations(sorted(dates), 2))
    per_pair = {}
    for di, dj in pairs:
        p = ROOT / "results" / "floor" / "pairs" / f"{di}-{dj}" / "scores.json"
        per_pair[f"{di}-{dj}"] = json.loads(p.read_text()) if p.exists() else pair_floor(di, dj, **kw)
    scores = {}
    for name in bench.SCORE_NAMES:
        l1 = [e["scores"][name]["l1"] for e in per_pair.values() if e["scores"][name]["l1"] is not None]
        w1 = [e["scores"][name]["w1"] for e in per_pair.values() if e["scores"][name]["w1"] is not None]
        scores[name] = {"l1_median": float(np.median(l1)) if l1 else None, "l1_min": min(l1) if l1 else None, "l1_max": max(l1) if l1 else None,
                        "w1_median": float(np.median(w1)) if w1 else None, "w1_min": min(w1) if w1 else None, "w1_max": max(w1) if w1 else None, "n_pairs": len(l1)}
    payload = {"label": "between-day floor: the same distances between two real days, all C(n, 2) pairs", "days": sorted(dates), "n_pairs": len(pairs),
               "pairs": [f"{a}-{b}" for a, b in pairs], "scores": scores, "lobbench_hash": bench.LOBBENCH_HASH}
    _manifest(out_path, payload)
    _manifest(pathlib.Path(out_path).parent / "manifest.json", {"files": {"between-day.json": _sha(out_path)}, "n_pairs": len(pairs), "days": sorted(dates)})
    return payload


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("smoke"); s.add_argument("--date", required=True); s.add_argument("--n-cap", type=int, default=None)
    p = sub.add_parser("pair"); p.add_argument("--i", required=True); p.add_argument("--j", required=True); p.add_argument("--n-cap", type=int, default=None)
    b = sub.add_parser("between-day"); b.add_argument("--dates", nargs="+", required=True); b.add_argument("--n-cap", type=int, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "smoke":
        entry, meta = realsplit_smoke(a.date, n_cap=a.n_cap)
        print(json.dumps({k: (v["l1"], v["w1"]) for k, v in entry["scores"].items()}, indent=1)); print("wall_s", meta["wall_s"])
    elif a.cmd == "pair":
        e = pair_floor(a.i, a.j, n_cap=a.n_cap); print("wall_s", e.get("wall_s"))
    else:
        between_day(a.dates, n_cap=a.n_cap)
    return 0


if __name__ == "__main__":
    sys.exit(main())
