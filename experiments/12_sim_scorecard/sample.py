# Author: Claude Code, 2026-12-01
"""Sample the 200 rollouts of the scorecard from one schema v2 checkpoint (lobzip/nn/api2.py)
and write them in both forms of CONTRACT.md.

    ../../.venv/bin/python sample.py --ckpt <file> --label <label> [--seed 0] [--device cuda]

This is the GPU step: start it through run_ckpt.py, which waits for the battery and holds the
GPU lock around it. Output, all under data/sim12/gen/<label>/:
    rollouts.npz      the sampled stream messages, (200, 400) per column
    *.csv             the 400 files the scorer reads
    sample.json       checkpoint, settings, speed, rejection and repair counts
The same counts go to results.json under samples.<label>.

Other symbols (added 2026-12-01 08:00): `--symbols INTC AAPL ...` samples them one after the
other with the model loaded once. A symbol other than INTC writes under
data/sim12/sym/<SYMBOL>/gen/<label>/ and to results.json under by_symbol.<SYMBOL>.samples.<label>.
"""
from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import torch

from lobzip.nn import api2
from lobzip.nn.model import load_model

import convert
from common import (DATE, N_ROWS, SYMBOL, load_starts_of, log, real_stream_of, sym_root, update_results,
                    update_results_at, write_json)



def one_symbol(model, a, sym, n_par):
    """Sample, write and record the rollouts of one symbol. Returns its info."""
    t0 = time.time()
    cfg = model.cfg
    stream = real_stream_of(sym)
    day = api2.Day2(model, stream)
    starts = load_starts_of(sym)["windows"][: a.windows]
    if a.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    out, info = api2.generate2(model, day, [w["g0"] for w in starts], n_messages=a.messages, seed=a.seed,
                               batch=a.batch, context=a.context, sym=a.sym_id, progress=100, cache_gb=a.cache_gb,
                               time_tilt=a.time_tilt, time_long_bias=a.time_long_bias, clock_governor=a.clock_governor)
    peak = torch.cuda.max_memory_allocated() / 2**20 if a.device.startswith("cuda") else None
    folder = sym_root(sym) / "gen" / a.label
    folder.mkdir(parents=True, exist_ok=True)
    roll = {"real_id": np.array([w["real_id"] for w in starts]), **out}
    np.savez(folder / "rollouts.npz", **roll)
    conv = convert.convert(roll, folder, stream, symbol=sym)
    end_s = out["ts"][:, -1] / 1e9
    info.update({"label": a.label, "checkpoint": str(a.ckpt), "checkpoint_sha256": a.ckpt_sha,
                 "parameters": n_par, "config": {k: getattr(cfg, k) for k in ("n_ctx", "d_model", "n_layer", "n_head", "schema", "variant", "pos", "n_symbols")},
                 "symbol": sym, "date": DATE, "messages_per_rollout": a.messages, "temperature": 1.0,
                 "peak_gpu_mb": None if peak is None else round(peak, 1), "convert": conv,
                 "total_seconds_load_to_files": round(time.time() - (a.t_start if sym == a.symbols[0] else t0), 1),
                 "rollouts_whose_clock_passed_16h": int((end_s > 57600).sum()),
                 "seconds_of_market_time_per_rollout_median": float(np.median(end_s - np.array([w["t0_ns"] for w in starts]) / 1e9)),
                 "script": "sample.py", "when": time.strftime("%Y-%m-%d %H:%M:%S")})
    write_json(folder / "sample.json", info)
    if a.windows is None:
        if sym == SYMBOL:
            update_results("samples", info, a.label)
        else:
            update_results_at(["by_symbol", sym, "samples", a.label], info)
    log(f"{a.label} {sym}: {info['messages']} messages in {info['sample_seconds']:.1f} s = {info['messages_per_second']:.0f} per second; "
        f"rejected draws {info['rejected_draws']} of {info['draws']}, messages with a rejection {info['messages_with_a_rejection']}, "
        f"forced adds {info['repaired_messages_forced_add']}; files in {folder}")
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch", type=int, default=None, help="rollouts advanced together (default: as many as keep the attention cache under --cache-gb)")
    ap.add_argument("--cache-gb", type=float, default=1.0,
                    help="memory the attention cache of one batch may take; the measured peak of the whole job is about 2.5 to 3 times this plus the weights")
    ap.add_argument("--windows", type=int, default=None, help="only the first N windows (a speed or smoke run)")
    ap.add_argument("--messages", type=int, default=N_ROWS, help="stream messages per rollout; 400 always give at least 400 rows")
    ap.add_argument("--context", type=int, default=None, help="real messages in the attention window at the start (default n_ctx / 2)")
    ap.add_argument("--sym-id", type=int, default=None, help="the symbol's number, for a model with a symbol embedding")
    ap.add_argument("--time-tilt", type=float, default=0.0,
                    help="clock repair, default 0 = off: the odds of every time octave against the one below are "
                         "multiplied by exp(tilt) (lobzip/nn/api2.py, sample). Use a label that says so")
    ap.add_argument("--clock-governor", action="store_true",
                    help="the clock repair with no fitted number, default off: the slow drift of the model's own mean time "
                         "octave away from the level of the last 400 real messages is taken out (lobzip/nn/api2.py, sample)")
    ap.add_argument("--time-long-bias", type=float, default=0.0,
                    help="the other form of the clock repair, default 0 = off: the odds of a gap of 8.4 ms or more against "
                         "a shorter one are multiplied by exp(bias) (lobzip/nn/api2.py, sample)")
    ap.add_argument("--symbols", nargs="+", default=[SYMBOL],
                    help="symbols to sample, one after the other with the model loaded once (default INTC); each needs "
                         "its windows (make_starts.py --symbols)")
    a = ap.parse_args()
    torch.set_num_threads(4)                               # the shared-machine rule: at most 4 CPU workers
    a.t_start = time.time()
    model = load_model(a.ckpt, a.device)
    a.ckpt_sha = hashlib.sha256(Path(a.ckpt).read_bytes()).hexdigest()
    n_par = sum(p.numel() for p in model.parameters())
    cfg = model.cfg
    log(f"{a.label}: {a.ckpt} ({n_par:,} parameters, {cfg.d_model} wide, {cfg.n_layer} layers, pos {cfg.pos}) on {a.device}; "
        f"symbols {' '.join(a.symbols)}")
    for sym in a.symbols:
        one_symbol(model, a, sym, n_par)


if __name__ == "__main__":
    main()
