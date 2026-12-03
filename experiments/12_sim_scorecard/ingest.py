# Author: Claude Code, 2026-12-01
"""Rollouts sampled elsewhere (cloud_sample.py) -> csv files, scores and the summary.

    ./.venv/bin/python experiments/12_sim_scorecard/ingest.py --from <OUT>/<label> [--score-workers 4]

<OUT>/<label>/<SYM>/{rollouts.npz, sample.json} for any number of symbols; <label> ends in
_seed<k>. Each is copied to where sample.py would have put it (INTC: data/sim12/gen/<label>/,
other symbols: data/sim12/sym/<SYM>/gen/<label>/), converted (convert.py), recorded in
results.json like a local sample, scored (score.py) and summarised over symbols. CPU only.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

import convert
import run_ckpt
import summarize
from common import SYMBOL, load_starts_of, log, real_stream_of, sym_root, update_results, update_results_at, write_json

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--from", dest="src", required=True)
    ap.add_argument("--score-workers", type=int, default=4)
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    src = Path(a.src).resolve()
    label = src.name
    symbols = sorted(p.name for p in src.iterdir() if (p / "rollouts.npz").exists() and (p / "sample.json").exists())
    if not symbols:
        raise SystemExit(f"no <SYM>/rollouts.npz with sample.json under {src}")
    for sym in symbols:
        folder = sym_root(sym) / "gen" / label
        if (folder / "sample.json").exists() and not a.redo:
            log(f"{label} {sym}: already ingested")
            continue
        info = json.loads((src / sym / "sample.json").read_text())
        with np.load(src / sym / "rollouts.npz") as z:
            roll = {k: z[k] for k in z.files}
        if info.get("smoke") or len(roll["real_id"]) != load_starts_of(sym)["n_windows"]:
            raise SystemExit(f"{sym}: {len(roll['real_id'])} rollouts, the scorecard has {load_starts_of(sym)['n_windows']} windows (a smoke run is not scored)")
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy(src / sym / "rollouts.npz", folder / "rollouts.npz")
        info["convert"] = convert.convert(roll, folder, real_stream_of(sym), symbol=sym)
        info["ingested_from"] = str(src / sym)
        write_json(folder / "sample.json", info)
        if sym == SYMBOL:
            update_results("samples", info, label)
        else:
            update_results_at(["by_symbol", sym, "samples", label], info)
        log(f"{label} {sym}: {info['convert']}")
    failed = run_ckpt.score_all(label, symbols, max(1, a.score_workers), a.redo)
    s = summarize.main().get(label)
    if s:
        log(f"{label}: {s['n_symbols']} symbol(s); mean over them: L1 {s['l1_mean_over_symbols']:.4f}, W1 {s['w1_mean_over_symbols']:.4f}")
    if failed:
        raise SystemExit(f"scoring failed for {failed}")
