# Author: Claude Code, 2026-12-01
"""Scores made on a remote machine (experiments/08_scale_up/remote_score.sh) -> where local scoring
puts them, and into results.json.

    ./.venv/bin/python experiments/12_sim_scorecard/pull_scores.py [--from data/sim12/cloud_scores] [LABEL ...]

--from holds <label>.tar and <label>.json as the job wrote them to the bucket's sim/scores/
(bring them with a copy of <bucket>/sim/scores to data/sim12/cloud_scores).
Without labels every complete label of that folder is taken (complete = its .json is there: the
job writes it last). For each symbol of a label:
    scores.json  -> data/sim12/scores/<label>/scores.json (INTC), data/sim12/sym/<SYM>/scores/<label>/scores.json (others)
    sample.json  -> the same place under gen/<label>/ (what ingest.py leaves there; no csv files, none are needed;
                    rollouts.npz too if data/sim12/cloud_out/<label>/<SYM>/rollouts.npz is on the laptop)
    results.json -> samples.<label> and scores.<label> (INTC), by_symbol.<SYM>.samples/scores.<label> (others),
                    with the fields score.py and ingest.py record; then the summary over symbols (summarize.py)
A label whose symbols all have a local score file already is left alone unless --redo. If the
label's rollouts were synced to data/sim12/cloud_out/<label>/, the file SCORED is written there,
so that the label is not scored a second time locally.
--root and --results (for the test of this script) redirect everything to another folder and file.
--fits DIR also registers the clock repair's fits made on a remote machine (cloud_fit_tilt.py).
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import tarfile
import time
from pathlib import Path

import summarize
from common import HERE, OUT, SYMBOL, log, write_json


def root_of(root, sym):
    return root if sym == SYMBOL else root / "sym" / sym


def register(results, keys, value):
    with open(HERE / ".results.lock", "w") as lock:              # the lock of common.update_results
        fcntl.flock(lock, fcntl.LOCK_EX)
        res = json.loads(results.read_text()) if results.exists() else {}
        d = res
        for k in keys[:-1]:
            d = d.setdefault(k, {})
        d[keys[-1]] = value
        write_json(results, res)


def pull(tar, root, results, redo):
    with tarfile.open(tar) as tf:
        names = tf.getnames()
        label = names[0].split("/")[0]
        syms = sorted({n.split("/")[1] for n in names if n.endswith("/scores.json")})
        failed = sorted({n.split("/")[1] for n in names if n.endswith("/FAILED.txt")})
        if not redo and syms and all((root_of(root, s) / "scores" / label / "scores.json").exists() for s in syms):
            log(f"{label}: all {len(syms)} symbols have a local score file already; left alone")
            return label, 0
        for sym in syms:
            entry = json.load(tf.extractfile(f"{label}/{sym}/scores.json"))
            info = json.load(tf.extractfile(f"{label}/{sym}/sample.json"))
            base = root_of(root, sym)
            out = base / "scores" / label
            out.mkdir(parents=True, exist_ok=True)
            write_json(out / "scores.json", entry)
            (out / "runner.log").write_bytes(tf.extractfile(f"{label}/{sym}/runner.log").read())
            gen = base / "gen" / label
            gen.mkdir(parents=True, exist_ok=True)
            info["ingested_from"] = str(tar)
            write_json(gen / "sample.json", info)
            roll = root / "cloud_out" / label / sym / "rollouts.npz"      # as ingest.py: the rollouts next to it, if they were synced
            if roll.exists() and not (gen / "rollouts.npz").exists():
                shutil.copyfile(roll, gen / "rollouts.npz")
            agg = entry["aggregate"]
            short = {"l1_mean": agg["l1_mean"], "w1_mean": agg["w1_mean"], "l1_median": agg["l1_median"], "w1_median": agg["w1_median"],
                     "worst3_l1": entry["worst3_l1"], "worst3_w1": entry["worst3_w1"], "n_windows": entry["n_windows"], "smoke": entry["smoke"],
                     "l1": {n: v["l1"] for n, v in entry["scores"].items()}, "w1": {n: v["w1"] for n, v in entry["scores"].items()},
                     "checks": entry["checks"], "scores_file": os.path.relpath(out / "scores.json", OUT.parents[1]),
                     "script": "remote_score.py (remote machine), registered by pull_scores.py", "total_wall_s": entry["total_wall_s"],
                     "custom_scores_sha256": entry["custom_scores_sha256"], "when": time.strftime("%Y-%m-%d %H:%M:%S"),
                     "scored_on": entry.get("scored_on")}
            if sym == SYMBOL:
                register(results, ["samples", label], info)
                register(results, ["scores", label], short)
            else:
                register(results, ["by_symbol", sym, "samples", label], info)
                register(results, ["by_symbol", sym, "scores", label], short)
    marker = root / "cloud_out" / label
    if marker.is_dir() and not failed:
        (marker / "SCORED").write_text(time.strftime("%c") + " (scored on a remote machine, pull_scores.py)\n")
    log(f"{label}: {len(syms)} symbols registered" + (f"; FAILED remotely, not registered: {failed}" if failed else ""))
    return label, len(syms)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--from", dest="src", default=str(OUT / "cloud_scores"))
    ap.add_argument("labels", nargs="*")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--root", default=str(OUT)); ap.add_argument("--results", default=str(HERE / "results.json"))
    ap.add_argument("--fits", default=None,
                    help="a folder of <run>.json files written by cloud_fit_tilt.py: each is registered in results.json under "
                         "clock.tilt_fit.'<run> <date>', the key fit_tilt.py uses")
    a = ap.parse_args()
    src, root, results = Path(a.src), Path(a.root), Path(a.results)
    if a.fits:
        for f in sorted(Path(a.fits).glob("*.json")):
            fit = json.loads(f.read_text())
            if "tilt" in fit and "trace" in fit and "date" in fit:
                key = f"{f.stem} {fit['date']}" + ("" if fit.get("kind_of_number", "tilt") == "tilt" else " long_bias")
                fit["fitted_on"] = "a remote machine (cloud_fit_tilt.py), registered by pull_scores.py"
                register(results, ["clock", "tilt_fit", key], fit)
                log(f"{key}: {fit.get('kind_of_number', 'tilt')} {fit['tilt']} registered")
    labels = a.labels or sorted(p.stem for p in src.glob("*.json") if (src / f"{p.stem}.tar").exists())
    done = []
    for label in labels:
        if not (src / f"{label}.json").exists() or not (src / f"{label}.tar").exists():
            log(f"{label}: no complete result in {src} (the job writes <label>.json last)")
            continue
        done.append(pull(src / f"{label}.tar", root, results, a.redo))
    if results == HERE / "results.json" and any(n for _, n in done):
        out = summarize.main()
        for label, n in done:
            if n and label in out:
                s = out[label]
                log(f"{label}: {s['n_symbols']} symbols in results.json; mean over them: L1 {s['l1_mean_over_symbols']:.4f}, W1 {s['w1_mean_over_symbols']:.4f}")
