# Author: Claude Code, 2026-12-01; reviewed-by: unreviewed; see ATTRIBUTION.md
"""The `returns` repair, step 2 of 2 (open decision 11; Charlie, 2026-12-01: "Fix returns now"). Writes the score files.

1. Checks that rescore.py's point estimates (returns_rescored.json, made with the repaired config) equal the dry run of
   2026-11-24 (rulers/returns_dryrun/returns_discrete.json) for all 52 score sets (L1 and W1; intervals see NOTE).
2. For every score set whose `returns` L1 changed: keeps the original file byte for byte as
   scores.before-returns-fix.json, writes the new `returns` L1 and its interval and the L1 aggregates (mean, median, IQM) into
   scores.json, adds a `returns_repair` block with the old values, and lists both files in the folder's manifest.
3. Rebuilds the `scores` block of results/floor/between-day.json from the pair files, as lobfid.floor.between_day
   does (the original is kept as between-day.before-returns-fix.json; the rest of the file and of the folder's manifest is kept).
4. Applies the new floor medians to every simulator's floor-unit fields (lobfid.bench.apply_floor_units).
Every other statistic stays as scored. Run with the project interpreter: ~/venvs/lobfid/bin/python rulers/returns_fix/apply.py
"""
import hashlib
import json
import pathlib
import shutil
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from lobfid import bench  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
TAG = ".before-returns-fix"
NOTE = {"date": "2026-12-01", "decision": "Charlie: \"Fix returns now\" (open decision 11, docs/STATUS.md)",
        "change": "returns marked discrete in lobbench_runner/custom_scores.py; this one statistic recomputed through LOB-Bench's "
                  "run_benchmark (rulers/returns_fix/rescore.py); every other statistic as scored. The new l1_ci comes from that re-score's "
                  "bootstrap: LOB-Bench creates its bootstrap generator once per process (metrics._bootstrap default argument), so an "
                  "interval depends on the order of the calls and is not reproduced bit for bit; the point estimates equal the dry run of "
                  "2026-11-24 in all 52 score sets"}


def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def dump(p, d):
    pathlib.Path(p).write_text(json.dumps(d, indent=2) + "\n")


def keep_original(p):
    q = p.with_name(p.stem + TAG + p.suffix)
    if not q.exists():
        shutil.copy2(p, q)
    assert sha(q) == sha(p) or json.loads(p.read_text()).get("returns_repair"), q
    return q


def list_in_manifest(folder, names):
    man = folder / "manifest.json"
    m = json.loads(man.read_text()) if man.exists() else {}
    m.setdefault("files", {})
    for n in names:
        m["files"][n] = sha(folder / n)
    dump(man, m)


def iqm(x):
    q25, q75 = np.percentile(x, [25, 75])
    m = x[(x >= q25) & (x <= q75)]
    return float(m.mean()) if len(m) else None


def score_path(key):
    return ROOT / "results" / ("floor/pairs/" + key[len("floor/"):] if key.startswith("floor/") else key) / "scores.json"


def main():
    new = json.loads((HERE / "returns_rescored.json").read_text())
    dry = json.loads((ROOT / "rulers" / "returns_dryrun" / "returns_discrete.json").read_text())
    assert len(new) == 52 and set(new) == set(dry), (len(new), set(new) ^ set(dry))
    for k in new:
        for f in ("l1", "w1"):                                              # point estimates; the intervals are not reproducible (NOTE)
            assert new[k][f] == dry[k][f], (k, f, new[k][f], dry[k][f])

    changed = []
    for k, v in sorted(new.items()):
        p = score_path(k)
        sc = json.loads(p.read_text())
        old = sc["scores"]["returns"]
        if sc.get("returns_repair"):
            changed.append(k); continue                                     # applied by an earlier run of this script
        assert old["l1"] == v["stored_l1"] and old["w1"] == v["stored_w1"], k
        if old["l1"] == v["l1"]:
            continue
        assert old["w1"] == v["w1"], (k, "W1 was unchanged in the dry run")
        q = keep_original(p)
        before = {"l1": old["l1"], "l1_ci": old["l1_ci"], **{a: sc["aggregate"][a] for a in ("l1_mean", "l1_median", "l1_iqm")}}
        old.update(l1=v["l1"], l1_ci=v["l1_ci"])                              # W1 and its interval stay as scored
        l1s = np.array([s["l1"] for s in sc["scores"].values() if s["l1"] is not None], dtype=float)
        sc["aggregate"].update(l1_mean=float(l1s.mean()), l1_median=float(np.median(l1s)), l1_iqm=iqm(l1s))
        sc["returns_repair"] = {**NOTE, "before": before, "original_file": q.name}
        dump(p, sc)
        list_in_manifest(p.parent, ["scores.json", q.name])
        changed.append(k)
    print(f"returns L1 changed in {len(changed)} of {len(new)} score sets: {changed}")

    # 3. the between-day floor, from the pair files, as lobfid.floor.between_day computes it
    bd_path = ROOT / "results" / "floor" / "between-day.json"
    bd = json.loads(bd_path.read_text())
    if not bd.get("returns_repair"):
        q = keep_original(bd_path)
        pairs = {p: json.loads((ROOT / "results" / "floor" / "pairs" / p / "scores.json").read_text()) for p in bd["pairs"]}
        before = bd["scores"]["returns"]
        for name in bench.SCORE_NAMES:
            l1 = [e["scores"][name]["l1"] for e in pairs.values() if e["scores"][name]["l1"] is not None]
            w1 = [e["scores"][name]["w1"] for e in pairs.values() if e["scores"][name]["w1"] is not None]
            new_entry = {"l1_median": float(np.median(l1)) if l1 else None, "l1_min": min(l1) if l1 else None, "l1_max": max(l1) if l1 else None,
                         "w1_median": float(np.median(w1)) if w1 else None, "w1_min": min(w1) if w1 else None, "w1_max": max(w1) if w1 else None, "n_pairs": len(l1)}
            if name != "returns":
                assert new_entry == bd["scores"][name], (name, "a statistic other than returns would change")
            bd["scores"][name] = new_entry
        bd["returns_repair"] = {**NOTE, "before": before, "original_file": q.name}
        dump(bd_path, bd)
        list_in_manifest(bd_path.parent, ["between-day.json", q.name])
    floor = json.loads(bd_path.read_text())
    print("floor median L1 of returns:", floor["returns_repair"]["before"]["l1_median"], "->", floor["scores"]["returns"]["l1_median"])

    # 4. floor units of every simulator
    n_fu = 0
    for p in sorted((ROOT / "results").glob("*/scores.json")):
        sc = json.loads(p.read_text())
        if sc.get("degenerate") or "returns" not in sc.get("scores", {}) or not sc.get("gen_dir") or p.parent.name == "bench-smoke":
            continue
        out = bench.apply_floor_units(sc, floor)
        if out != sc:
            dump(p, out)
            man = p.parent / "manifest.json"
            if man.exists() and "scores.json" in json.loads(man.read_text()).get("files", {}):
                list_in_manifest(p.parent, ["scores.json"])
            n_fu += 1
    print(f"floor units rewritten in {n_fu} simulator score files")


if __name__ == "__main__":
    main()
