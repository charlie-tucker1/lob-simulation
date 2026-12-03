# Author: Claude Code, 2026-12-01
"""cloud_sample_clock.sample_ctrl against api2.generate2 (CPU, a few short rollouts): the settings `none`,
`tilt=T` and `gov=1` must give the rollouts of generate2 with no option, with time_tilt=T and with
clock_governor=True, alone and when streams of all settings (and of the pace controller) share one batch.

    ./.venv/bin/python experiments/14_long_scorecard/check_sampler_clock.py [--messages 200]

Result: data/sim14/checks/sampler_clock.json. It also runs the pace controller on the same starts (no
reference exists for it) and records its tilt at the end, to show that it runs and stays inside its bound.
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
    import cloud_sample_clock as K
    import cloud_sample_long as C
    from lobzip import book
    from lobzip.nn import api2
    from lobzip.nn.model import load_model
    from lobzip.scale import wide
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "data" / "hf_ckpt" / "ladder_M_5d_2p.pt"))
    ap.add_argument("--messages", type=int, default=200)
    ap.add_argument("--symbols", nargs="+", default=["COG", "VIAC"])
    ap.add_argument("--pace", default="K=250,gain=0.05,kp=0.01,b0=0.056,exp=1")
    a = ap.parse_args()
    torch.set_num_threads(4)
    starts = json.loads((HERE / "starts_long.json").read_text())
    pack = wide.Pack(K.VAL_DAY, ROOT / "data" / "sim12" / "cloud")
    model = load_model(a.ckpt, "cpu")
    c = model.cfg.n_ctx // 2
    t0 = time.time()
    names = ["none", "tilt=0.056", "gov=1", a.pace]
    opts = [{}, {"time_tilt": 0.056}, {"clock_governor": True}]
    ref, prep, pos = {}, {}, {}
    for s in a.symbols:
        stream = book.relabel_ids(pack.read(s))
        pos[s] = [w["g0"] for w in starts["symbols"][s]["windows"][:2]]
        ref[s] = [api2.generate2(model, api2.Day2(model, stream), pos[s], n_messages=a.messages, seed=0, **o)[0] for o in opts]
        prep[s] = K.prepare_symbol(api2, model, stream, pos[s], c)

    def run(jobs, cfgs):
        stp = K.start_many(model, prep, jobs)
        rngs = [np.random.default_rng([0, int(prep[s]["idx"][j])]) for s, j in jobs]
        return K.sample_ctrl(api2, stp, a.messages, rngs, K.make_ctrl(prep, jobs, cfgs))

    def same(rows, r, j):
        return bool(all(np.array_equal(rows[:, k].astype(t), r[name][j]) for k, (name, t) in enumerate(zip(api2.T.STREAM_COLS, api2.T.STREAM_TYPES))))

    res = {"checkpoint": str(a.ckpt), "messages": a.messages, "alone": {}, "mixed_batch": {}, "pace": {}}
    sj = [(s, j) for j in range(2) for s in a.symbols]
    for k in range(3):                                    # each setting alone in its batch
        out = run(sj, [K.parse_setting(names[k])] * len(sj))[0]
        res["alone"][names[k]] = {f"{s} start {j + 1}": same(rows, ref[s][k], j) for (s, j), rows in zip(sj, out)}
    jobs = [(s, j) for k in range(4) for s, j in sj]      # all four settings in one batch
    cfgs = [K.parse_setting(names[k]) for k in range(4) for _ in sj]
    out, info, n_valid, stopped, trace = run(jobs, cfgs)
    for k in range(3):
        res["mixed_batch"][names[k]] = {f"{s} start {j + 1}": same(out[k * len(sj) + i], ref[s][k], j) for i, (s, j) in enumerate(sj)}
    pr = out[3 * len(sj):]
    res["pace"] = {"setting": names[3], "rollouts": len(pr), "stopped": len(stopped),
                   "clock_never_runs_backwards": bool((np.diff(pr[:, :, 0], axis=1) >= 0).all()),
                   "differs_from_as_trained": bool(any(not same(pr[i], ref[s][0], j) for i, (s, j) in enumerate(sj))),
                   "tilt_at_end": [round(float(x), 5) for x in trace[3 * len(sj):, -1]] if trace.shape[1] else None,
                   "simulated_seconds": [round(float(r[-1, 0] - r[0, 0]) / 1e9, 3) for r in pr]}
    res["all_equal"] = all(v for part in ("alone", "mixed_batch") for d in res[part].values() for v in d.values())
    res.update({"seconds": round(time.time() - t0, 1), "script": "check_sampler_clock.py", "when": time.strftime("%Y-%m-%d %H:%M:%S")})
    out_dir = ROOT / "data" / "sim14" / "checks"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sampler_clock.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
