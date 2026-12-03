"""CPU: the table of the 24-stock comparison (schema v1, schema v2, v2 with count positions) from the score files on disk.

    scale_table.py      reads data/08_bucket/scores/score_q_*_2019-12-30_every4_bf16.json and the
                        run folders (written by scale_question.sh through job.py), and experiment
                        09's score files of its arms V0 and V2 (read only)
                        -> runs/scale_question.json, runs/scale_question.md, runs/scale/<run>.json

Every number is bits per message of the validation panel sample (4,787,911 messages of
2019-12-30: blocks 0, 4, 8, ... of 16,384 messages of each of the 24 symbols), frozen final
weights, bf16, ideal codelength. No new measurement here.

A comparison is the mean of seed-paired differences (same seed = same training windows). It is
called "beyond the seed spread" by experiment 09's rule: every paired difference has the same
sign AND the mean difference is larger than the seed spread (largest minus smallest value over
seeds) of the same quantity in either arm. With one run per arm there is no spread of its own;
the spread of the same two arms at the 1x budget is given next to it, and the line says so.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from lobzip.nn import tokens as T
from lobzip.nn import tokens2 as T2

BUCKET = ROOT / "data" / "08_bucket"
EXP09 = ROOT / "experiments" / "09_tokenization" / "runs"
GROUPS = [g for g in T.GROUPS if g != "id"]                 # the id group is zero in Track B
FIELDS = ["total"] + GROUPS
ARM_TEXT = {"v1": "v1", "v2": "v2 pcl", "v2c": "v2 pcl + count positions"}


def exp09_run(name):
    """A run of experiment 09 from its score file: sample bits per group, summed over the symbols."""
    r = json.loads((EXP09 / f"score_{name}.json").read_text())
    n, bits = 0, np.zeros(8)
    for rec in r["per_symbol"].values():
        slot = np.array(rec["slot_bits_sample"])
        group = np.array(T.SLOT_GROUP if len(slot) == T.N_SLOTS else T2.SLOT_GROUP)
        bits += np.array(rec["raw_bits_sample"])
        for g in range(8):
            bits[g] += slot[group == g].sum()
        n += rec["n_sample"]
    out = {"n": n, "total": float(bits.sum() / n), "source": f"experiments/09_tokenization/runs/score_{name}.json",
           "intc_whole_day": r["per_symbol"]["INTC"]["day_bpm"]}
    out.update({g: float(bits[i] / n) for i, g in enumerate(T.GROUPS)})
    return out


def my_run(name):
    """A run of scale_question.sh: its score file and its result.json, or None if it is not there yet."""
    score = BUCKET / "scores" / f"score_{name}_2019-12-30_every4_bf16.json"
    result = BUCKET / "runs" / name / "result.json"
    if not (score.exists() and result.exists()):
        return None
    s, r = json.loads(score.read_text()), json.loads(result.read_text())
    if "panel" not in s:
        return None
    out = {"n": s["panel"]["n"], "total": s["panel"]["total"], **s["panel"]["groups"],
           "raw": s["panel"]["raw_groups"], "intc_whole_day": s["intc_whole_day_bf16"]["total"],
           "params": r["params"], "steps": r["steps"], "lr": r["lr"], "seed": r["seed"], "train_sec": r["train_sec"],
           "calls": r["calls"], "peak_vram_gb": r["peak_vram_gb"], "kept": r["kept"],
           "schema": r["schema"], "variant": r["variant"], "pos": r["pos"],
           "last_check_val_minus_trainday_panel_spans": round(r["curve"][-1]["val_bpm"] - r["curve"][-1]["trainday_panel_bpm"], 4),
           "source": f"data/08_bucket/scores/{score.name}"}
    (HERE / "runs" / "scale").mkdir(parents=True, exist_ok=True)
    (HERE / "runs" / "scale" / f"{name}.json").write_text(json.dumps({"result": r, "score": s}, indent=1))
    return out


def cell(runs):
    """Runs of one (size, arm, budget), keyed by seed -> the record of the table."""
    return {"seeds": sorted(runs), "runs": runs,
            "mean": {f: float(np.mean([r[f] for r in runs.values()])) for f in FIELDS},
            "spread": {f: float(np.ptp([r[f] for r in runs.values()])) for f in FIELDS}}


def compare(later, earlier, spread_from=None):
    """later minus earlier, paired by seed, for every field."""
    seeds = [s for s in later["seeds"] if s in earlier["seeds"]]
    if not seeds:
        return None
    out = {"seeds": seeds, "runs": f"{len(seeds)} seed-paired difference(s)", "fields": {}}
    for f in FIELDS:
        d = [later["runs"][s][f] - earlier["runs"][s][f] for s in seeds]
        mean = float(np.mean(d))
        rec = {"mean": mean, "per_seed": [round(x, 4) for x in d]}
        if len(seeds) >= 2:
            spread = max(later["spread"][f], earlier["spread"][f])
            rec.update(seed_spread=spread, beyond_seed_spread=bool(abs(mean) > spread and len({x > 0 for x in d}) == 1))
        elif spread_from is not None:
            rec.update(seed_spread_of_the_same_arms_at_1x=max(spread_from[0]["spread"][f], spread_from[1]["spread"][f]))
        out["fields"][f] = rec
    return out


if __name__ == "__main__":
    cells = {}
    cells["S 1x v1"] = cell({s: exp09_run(f"V0_s{s}") for s in (0, 1, 2)})
    cells["S 1x v2"] = cell({s: exp09_run(f"V2_s{s}") for s in (0, 1, 2)})
    wanted = {"S 1x v2c": ("q_S_v2c_1x", (0, 1, 2)), "M 1x v1": ("q_M_v1_1x", (0, 1)), "M 1x v2": ("q_M_v2_1x", (0, 1)),
              "M 1x v2c": ("q_M_v2c_1x", (0, 1)), "M 4x v1": ("q_M_v1_4x", (0,)), "M 4x v2": ("q_M_v2_4x", (0,)),
              "M 4x v2c": ("q_M_v2c_4x", (0,))}
    missing = []
    for key, (stem, seeds) in wanted.items():
        runs = {s: my_run(f"{stem}_s{s}") for s in seeds}
        missing += [f"{stem}_s{s}" for s, r in runs.items() if r is None]
        runs = {s: r for s, r in runs.items() if r is not None}
        if runs:
            cells[key] = cell(runs)
    path_check = my_run("q_S_v2_1x_s0")                     # task 2c: job.py's own S v2 run, against V2 seed 0
    comparisons = {}
    for size, budget in (("S", "1x"), ("M", "1x"), ("M", "4x")):
        at_1x = lambda arm: cells.get(f"{size} 1x {arm}")
        for name, later, earlier in (("v2 against v1", "v2", "v1"), ("count positions against the learned table, on v2", "v2c", "v2"),
                                     ("v2 + count positions against v1", "v2c", "v1")):
            a, b = cells.get(f"{size} {budget} {later}"), cells.get(f"{size} {budget} {earlier}")
            if a and b:
                spread_from = (at_1x(later), at_1x(earlier)) if budget != "1x" and at_1x(later) and at_1x(earlier) else None
                comparisons[f"{size} {budget}: {name}"] = compare(a, b, spread_from)
    for arm in ("v1", "v2", "v2c"):                           # what four times the budget buys each arm (seed 0 against seed 0)
        a, b = cells.get(f"M 4x {arm}"), cells.get(f"M 1x {arm}")
        if a and b:
            comparisons[f"M {ARM_TEXT[arm]}: 4x against 1x"] = compare(a, b)
    out = {"what": "validation panel sample, bits per message; frozen final weights, bf16, ideal codelength",
           "sample_messages": 4_787_911, "cells": cells, "comparisons": comparisons, "missing_runs": missing,
           "path_check_q_S_v2_1x_s0": path_check}
    (HERE / "runs" / "scale_question.json").write_text(json.dumps(out, indent=1))

    # ---- the tables as markdown
    lines = ["| model | budget (steps) | tokens and positions | parameters | runs | " + " | ".join(FIELDS)
             + " | seed spread of the total | INTC whole day |", "|---|---|---|---:|---:|" + "---:|" * (len(FIELDS) + 2)]
    for key, c in cells.items():
        size, budget, arm = key.split()
        first = next(iter(c["runs"].values()))
        params = f"{first['params']:,}" if "params" in first else {"v1": "1,955,309", "v2": "2,058,870"}[arm]
        steps = first.get("steps", 1988)
        src = " (experiment 09)" if "params" not in first else ""
        spread = f"{c['spread']['total']:.3f}" if len(c["seeds"]) > 1 else "one run"
        intc = np.mean([r["intc_whole_day"] for r in c["runs"].values()])
        lines.append(f"| {size} | {budget} ({steps:,}) | {ARM_TEXT[arm]}{src} | {params} | {len(c['seeds'])} | "
                     + " | ".join(f"{c['mean'][f]:.3f}" for f in FIELDS) + f" | {spread} | {intc:.3f} |")
    lines += ["", "| comparison | rests on | " + " | ".join(FIELDS) + " | total: each seed | seed spread of the total | beyond the seed spread |",
              "|---|---|" + "---:|" * len(FIELDS) + "---|---:|---|"]
    for name, c in comparisons.items():
        t = c["fields"]["total"]
        if "beyond_seed_spread" in t:
            spread, verdict = f"{t['seed_spread']:.3f}", "yes" if t["beyond_seed_spread"] else "NO"
        elif "seed_spread_of_the_same_arms_at_1x" in t:
            spread = f"{t['seed_spread_of_the_same_arms_at_1x']:.3f} (of the same arms at 1x)"
            verdict = "one run against one run; " + ("larger than that spread" if abs(t["mean"]) > t["seed_spread_of_the_same_arms_at_1x"]
                                                     else "NOT larger than that spread")
        else:
            spread, verdict = "none measured", "one run against one run"
        lines.append(f"| {name} | {c['runs']} | " + " | ".join(f"{c['fields'][f]['mean']:+.3f}" for f in FIELDS)
                     + f" | {', '.join(f'{x:+.3f}' for x in t['per_seed'])} | {spread} | {verdict} |")
    lines += ["", "| run | panel sample | INTC whole day | steps | training seconds (calls) | last check: validation minus train-day panel spans |",
              "|---|---:|---:|---:|---:|---:|"]
    for key, c in cells.items():
        for seed, r in c["runs"].items():
            if "params" in r:
                lines.append(f"| {key} seed {seed} | {r['total']:.4f} | {r['intc_whole_day']:.4f} | {r['steps']:,} | "
                             f"{r['train_sec']:.0f} ({r['calls']}) | {r['last_check_val_minus_trainday_panel_spans']:.3f} |")
            else:
                lines.append(f"| {key} seed {seed} (experiment 09) | {r['total']:.4f} | {r['intc_whole_day']:.4f} | 1,988 | | |")
    (HERE / "runs" / "scale_question.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    if missing:
        print("\nNOT THERE YET:", ", ".join(missing))
