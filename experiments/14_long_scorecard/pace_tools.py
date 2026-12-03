# Author: Claude Code, 2026-12-01
"""Helpers for the settings of the pace controller (no sampling, no scoring; small json files only).

    pace_tools.py spec                      the tune specification of the start-value candidates
    pace_tools.py choose RUN TUNE.json [--context N]
                                            the pace controller's start value b0 for a run, from a train-day tune file:
                                            the candidate whose FIRST block of 400 messages is closest to the real
                                            clock (smallest |log of simulated / real time|, geometric mean over the
                                            train-day stocks). Writes data/sim14/pace/<run>.json and prints
                                            "<b0> <max rollouts per batch>".
    pace_tools.py show RUN                  prints the same two numbers from data/sim14/pace/<run>.json
    pace_tools.py groups N                  N lines of stocks: the main set's stocks in N groups of about equal starts
    pace_tools.py merge LABEL DIR TAG...    DIR holds sample.<TAG>.json of the parts of a label: writes DIR/sample.json

K = 250, gain = 0.05 and the bound 0.1 were chosen on the train day with the 7.6M model (README of this folder). The start
value is the one number chosen per run. The candidates are a fixed grid; a choice at the edge of the grid is flagged.
The largest batch: the smaller of what a 40 GB attention cache holds and what keeps the GPU memory measured in the
tune job (per rollout, with that run's start context) under 105 GB.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PACE = ROOT / "data" / "sim14" / "pace"
K, GAIN, BOUND = 250, 0.05, 0.1
GRID = [0.024, 0.030, 0.036, 0.042, 0.048, 0.054, 0.060, 0.066]
CACHE_GB, PEAK_MB = 40.0, 105_000.0


def name_of(b0):
    return f"b{round(b0 * 1000):03d}"


def spec():
    return ";".join(f"{name_of(b)}:K={K},gain={GAIN},b0={b}" for b in GRID)


def choose(run, tune_file, context=None):
    t = json.loads(Path(tune_file).read_text())
    if t["date"] != "2019-10-30":
        raise SystemExit("the start value is chosen on the train day only")
    cands = []
    for name, row in t["tune"].items():
        s = row["setting"]
        if s.get("K") != K or abs(s.get("gain", 0) - GAIN) > 1e-12 or s.get("kp") or s.get("exp") or "b0" not in s:
            continue
        first = row["block_ratio_of_medians_over_stocks"][0]
        cands.append({"b0": s["b0"], "first_block_ratio": first, "abs_log": abs(math.log(first)), "name": name,
                      "per_stock": {k: v["block_ratio_of_medians"][0] for k, v in row["symbols"].items()}})
    if not cands:
        raise SystemExit("no candidate of the pace controller in the tune file")
    cands.sort(key=lambda c: c["b0"])
    best = min(cands, key=lambda c: c["abs_log"])
    per = t["peak_gpu_mb"] / max(t["largest_batch"], 1) if t.get("peak_gpu_mb") and t.get("largest_batch") else None   # older tune files have no batch size
    by_cache = int(CACHE_GB * 2**30 // t["cache_bytes_per_rollout"]) if t.get("cache_bytes_per_rollout") else 10**6
    max_batch = max(1, min(by_cache, int(PEAK_MB // per) if per else 10**6, 4000))
    out = {"run": run, "b0": best["b0"], "clock_setting": f"K={K},gain={GAIN},b0={best['b0']}", "context": context,
           "candidates_tried": len(cands), "candidates": [{k: c[k] for k in ("b0", "first_block_ratio", "per_stock")} for c in cands],
           "first_block_ratio_of_the_choice": best["first_block_ratio"], "choice_at_the_edge_of_the_grid": best["b0"] in (cands[0]["b0"], cands[-1]["b0"]),
           "rule": "the candidate whose first block of 400 messages is closest to the real clock on train-day rollouts (2019-10-30; geometric mean over INTC, AAPL, AMZN, SPY of "
                   "median simulated / median real time); K, gain and bound fixed",
           "train_day_starts": sum(t["starts_per_stock"].values()), "tune_messages": t["tune_messages"], "tune_file": str(Path(tune_file).relative_to(ROOT)) if str(tune_file).startswith(str(ROOT)) else str(tune_file),
           "parameters": t.get("parameters"), "n_ctx": t.get("config", {}).get("n_ctx"), "context_messages": t.get("context_messages"),
           "peak_gpu_mb_per_rollout_in_the_tune": per, "cache_bytes_per_rollout": t.get("cache_bytes_per_rollout"), "max_rollouts_per_batch": max_batch,
           "chosen": time.strftime("%Y-%m-%d %H:%M:%S"), "script": "pace_tools.py choose"}
    PACE.mkdir(parents=True, exist_ok=True)
    (PACE / f"{run}.json").write_text(json.dumps(out, indent=1))
    return out


def groups(n):
    starts = json.loads((HERE / "starts_long.json").read_text())["sets"]["main"]["symbols"]
    g = [[] for _ in range(n)]
    load = [0] * n
    for s, w in sorted(starts.items(), key=lambda kv: -kv[1]):
        i = load.index(min(load))
        g[i].append(s)
        load[i] += w
    return [x for x in g if x]


def merge(label, folder, tags):
    parts = [json.loads((Path(folder) / f"sample.{t}.json").read_text()) for t in tags]
    out = dict(parts[0])
    for key in ("messages", "passes", "draws", "rejected_draws", "rejected_no_such_order", "rejected_by_the_book", "messages_with_a_rejection",
                "repaired_messages_forced_add", "sample_seconds"):
        out[key] = sum(p.get(key, 0) for p in parts)
    out["most_tries_for_one_message"] = max(p.get("most_tries_for_one_message", 0) for p in parts)
    out["stopped_rollouts"] = [e for p in parts for e in p.get("stopped_rollouts", [])]
    out["symbols"] = {k: v for p in parts for k, v in p["symbols"].items()}
    out["peak_gpu_mb"] = max(p.get("peak_gpu_mb") or 0 for p in parts)
    out["wall_seconds"] = max(p.get("wall_seconds", 0) for p in parts)
    out["messages_per_second"] = round(out["messages"] / max(out["sample_seconds"], 1e-9), 1)
    out["deep_sampled"] = all(p.get("deep_sampled") for p in parts)
    out.update({"label": label, "shard": None, "smoke": False, "parts": [{"tag": t, "symbols": list(p["symbols"]), "groups": p.get("groups"), "wall_seconds": p.get("wall_seconds")} for t, p in zip(tags, parts)],
                "sampled_in_parts": len(parts), "sample_seconds_note": "summed over the parts (GPU seconds); wall_seconds is the longest part"})
    (Path(folder) / "sample.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "spec":
        print(spec())
    elif cmd == "choose":
        ctx = int(sys.argv[sys.argv.index("--context") + 1]) if "--context" in sys.argv else None
        o = choose(sys.argv[2], sys.argv[3], ctx)
        print(o["b0"], o["max_rollouts_per_batch"])
    elif cmd == "show":
        o = json.loads((PACE / f"{sys.argv[2]}.json").read_text())
        print(o["b0"], o.get("max_rollouts_per_batch") or "")
    elif cmd == "groups":
        for g in groups(int(sys.argv[2])):
            print(" ".join(g))
    elif cmd == "merge":
        o = merge(sys.argv[2], sys.argv[3], sys.argv[4:])
        print(f"{o['label']}: {o['sampled_in_parts']} parts, {len(o['symbols'])} stocks, {o['messages']} messages")
    else:
        raise SystemExit(__doc__)
