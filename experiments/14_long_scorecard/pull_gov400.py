# Author: Claude Code, 2026-12-01
"""The 400-message scorecard sampled with the pace controller: scores from the bucket's sim/scores_gov/ -> floors.

    (first copy <bucket>/sim/scores_gov to data/sim14/gov400/cloud_scores and the *.json files of <bucket>/sim/scores to data/sim14/gov400/official)
    ./.venv/bin/python experiments/14_long_scorecard/pull_gov400.py

The labels of sim/scores_gov were sampled by cloud_sample_clock.py --legacy400 on the 400-message scorecard's own windows
(17 stocks) and scored by that scorecard's own remote_score.sh (IN_DIR=sim/out_gov, SCORES_DIR=sim/scores_gov).
Nothing of the 400-message scorecard is written. READ only: its floor (label real_next400, data/sim12) and the same
runs as trained and with the constant tilt: from its score files on this laptop (data/sim12) where they are, else from
its per-label summaries in the bucket (sim/scores/<label>.json, copied to data/sim14/gov400/official/).
Unit: per stock mean L1 / mean L1 of real_next400, then the mean over the 17 stocks (plot_size.py's rule).
Writes data/sim14/gov400/scores/<label>/<SYM>/scores.json and data/sim14/gov400/floors.json:
    rows     one per label: run, kind (as trained / constant tilt / pace controller), seed, floors, source
    by_run   per run and kind: the seeds' floors and their mean
"""
from __future__ import annotations

import json
import math
import re
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SIM12, OUT = ROOT / "data" / "sim12", ROOT / "data" / "sim14" / "gov400"
SYMS = ["INTC", "CSCO", "MSFT", "AAPL", "AMZN", "BKNG", "SPY", "QQQ", "SIRI", "NIO", "TLT", "C", "ROKU", "ADBE", "COG", "PTON", "VIAC"]
KINDS = [("_pace", "pace controller"), ("_tiltfit", "constant tilt"), ("", "as trained")]


def old_l1(sym, label):
    p = (SIM12 / "scores" / label / "scores.json") if sym == "INTC" else (SIM12 / "sym" / sym / "scores" / label / "scores.json")
    try:
        return json.loads(p.read_text())["aggregate"]["l1_mean"]
    except Exception:
        return None


def official(label, floor):
    """(floors, stocks, source) of a label of the 400-message scorecard itself, or None."""
    v = [(old_l1(s, label), floor[s]) for s in SYMS]
    if all(a is not None and b for a, b in v):
        return sum(a / b for a, b in v) / len(v), len(v), "the 400-message scorecard (data/sim12)"
    f = OUT / "official" / f"{label}.json"
    if f.exists():
        sy = json.loads(f.read_text()).get("symbols", {})
        if all(s in sy for s in SYMS):
            return sum(sy[s]["l1_mean"] / floor[s] for s in SYMS) / len(SYMS), len(SYMS), "the 400-message scorecard (bucket sim/scores)"
    return None


def split(label):
    m = re.match(r"(.+)_seed(\d+)$", label)
    stem, seed = m.group(1), int(m.group(2))
    for suf, kind in KINDS:
        if suf and stem.endswith(suf):
            return stem[: -len(suf)], kind, seed
    return stem, "as trained", seed


if __name__ == "__main__":
    src = OUT / "cloud_scores"
    floor = {s: old_l1(s, "real_next400") for s in SYMS}
    rows, runs = [], set()
    for js in sorted(src.glob("*.json")):
        tar = src / f"{js.stem}.tar"
        if not tar.exists():
            continue
        label = js.stem
        with tarfile.open(tar) as tf:
            tf.extractall(OUT / "scores", filter="data")
        per, spans = {}, []
        for s in SYMS:
            f = OUT / "scores" / label / s / "scores.json"
            if f.exists() and floor[s]:
                per[s] = json.loads(f.read_text())["aggregate"]["l1_mean"] / floor[s]
                sm = json.loads((OUT / "scores" / label / s / "sample.json").read_text())
                if sm.get("span_ratio_of_medians_400_messages"):
                    spans.append(sm["span_ratio_of_medians_400_messages"])
        if per:
            run, kind, seed = split(label)
            runs.add(run)
            rows.append({"label": label, "run": run, "kind": kind, "seed": seed, "source": "this task (sim/scores_gov)", "n_stocks": len(per),
                         "floors": sum(per.values()) / len(per), "per_stock": per,
                         "span_ratio": math.exp(sum(math.log(x) for x in spans) / len(spans)) if spans else None})
    mine = {r["label"] for r in rows}
    for run in sorted(runs):                              # the same runs on the 400-message scorecard as it stands
        for suf, kind in KINDS[1:]:
            for k in (0, 1):
                label = f"{run}{suf}_seed{k}"
                o = official(label, floor)
                if o:
                    rows.append({"label": label, "run": run, "kind": kind, "seed": k, "source": o[2], "n_stocks": o[1], "floors": o[0], "span_ratio": None,
                                 "also_sampled_here": label in mine})
    rows.sort(key=lambda r: (r["run"], r["kind"], r["seed"], r["source"]))
    by_run = {}
    for run in sorted(runs):
        for _, kind in KINDS:
            # the 400-message scorecard's own label where it exists; this task's otherwise
            pick = {}
            for r in rows:
                if r["run"] == run and r["kind"] == kind and r["n_stocks"] == len(SYMS):
                    if r["seed"] not in pick or not r["source"].startswith("this task"):
                        pick[r["seed"]] = r
            if pick:
                v = [pick[k]["floors"] for k in sorted(pick)]
                by_run.setdefault(run, {})[kind] = {"seeds": {str(k): pick[k]["floors"] for k in sorted(pick)}, "mean": sum(v) / len(v), "n_seeds": len(v),
                                                    "source": sorted({pick[k]["source"] for k in pick})}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "floors.json").write_text(json.dumps({"made": time.strftime("%Y-%m-%d %H:%M:%S"), "unit": "mean over 17 stocks of L1 / L1 of real_next400",
                                                  "span_ratio": "geometric mean over stocks of median simulated / median real seconds of the 400 messages (only for labels sampled here)",
                                                  "rows": rows, "by_run": by_run, "script": "pull_gov400.py"}, indent=1))
    for r in rows:
        print(f"{r['label']:42s} {r['n_stocks']:3d} stocks  floors {r['floors']:.3f}  " + (f"span ratio {r['span_ratio']:.2f}" if r["span_ratio"] else "") + f"  [{r['source']}]")
