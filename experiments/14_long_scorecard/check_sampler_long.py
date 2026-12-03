# Author: Claude Code, 2026-12-01
"""The long sampler's batch of several stocks against api2.generate2 one stock at a time (CPU, small).

    ./.venv/bin/python experiments/14_long_scorecard/check_sampler_long.py [--ckpt data/hf_ckpt/ladder_M_5d_2p.pt] [--messages 200]

Takes the first two starts of two stocks of starts_long.json, samples them (a) with
api2.generate2, stock by stock, as the 400-message scorecard's sampler does, and (b) in one
batch of four through cloud_sample_long.start_many and cloud_sample_long.sample_long. Prints whether the ten
stream columns are equal, rollout by rollout. Result goes to data/sim14/checks/sampler_long.json.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

if __name__ == "__main__":
    import cloud_sample_long as C
    from lobzip import book
    from lobzip.nn import api2
    from lobzip.nn.model import load_model
    from lobzip.scale import wide
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "data" / "hf_ckpt" / "ladder_M_5d_2p.pt"))
    ap.add_argument("--messages", type=int, default=200)
    ap.add_argument("--symbols", nargs="+", default=["COG", "VIAC"])
    ap.add_argument("--time-tilt", type=float, default=0.0)
    a = ap.parse_args()
    torch.set_num_threads(4)
    starts = json.loads((HERE / "starts_long.json").read_text())
    pack = wide.Pack(C.DATE, ROOT / "data" / "sim12" / "cloud")
    model = load_model(a.ckpt, "cpu")
    c = model.cfg.n_ctx // 2
    t0 = time.time()
    ref, prep, pos = {}, {}, {}
    for s in a.symbols:
        stream = book.relabel_ids(pack.read(s))
        pos[s] = [w["g0"] for w in starts["symbols"][s]["windows"][:2]]
        ref[s], _ = api2.generate2(model, api2.Day2(model, stream), pos[s], n_messages=a.messages, seed=0, time_tilt=a.time_tilt)
        prep[s] = C.prepare_symbol(api2, model, stream, pos[s], c)
    jobs = [(s, j) for j in range(2) for s in a.symbols]                  # interleaved on purpose
    stp = C.start_many(model, prep, jobs)
    rngs = [np.random.default_rng([0, int(prep[s]["idx"][j])]) for s, j in jobs]
    out, info, n_valid, stopped = C.sample_long(api2, stp, a.messages, rngs, time_tilt=a.time_tilt)
    same = {}
    for (s, j), rows in zip(jobs, out):
        eq = all(np.array_equal(rows[:, k].astype(t), ref[s][name][j]) for k, (name, t) in enumerate(zip(api2.T.STREAM_COLS, api2.T.STREAM_TYPES)))
        first = None
        if not eq:
            diff = np.zeros(a.messages, bool)
            for k, name in enumerate(api2.T.STREAM_COLS):
                diff |= rows[:, k] != ref[s][name][j].astype(np.int64)
            first = int(np.flatnonzero(diff)[0])
        same[f"{s} start {j + 1}"] = {"equal": bool(eq), "first_differing_message": first}
        print(f"{s} start {j + 1} (message {pos[s][j]}): {'equal' if eq else f'DIFFERENT from message {first}'}")
    res = {"checkpoint": str(a.ckpt), "messages": a.messages, "time_tilt": a.time_tilt, "rollouts": same, "stopped_rollouts": len(stopped),
           "all_equal": all(v["equal"] for v in same.values()), "seconds": round(time.time() - t0, 1),
           "script": "check_sampler_long.py", "when": time.strftime("%Y-%m-%d %H:%M:%S")}
    out_dir = ROOT / "data" / "sim14" / "checks"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sampler_long.json").write_text(json.dumps(res, indent=1))
    print(f"all equal: {res['all_equal']} ({res['seconds']} s)")
