# Author: Claude Code, 2026-12-01
"""Sample the scorecard's rollouts on another machine: needs the code bundle (the lobzip package),
a checkpoint, the day's pack and its window file. Nothing else.

Experiment 17's copy of experiments/12_sim_scorecard/cloud_sample.py. Two changes, nothing else:
  1. the day is an argument (--date, required) instead of the constant 2019-12-30, and it must be
     the day of the window file;
  2. a window with fewer real messages before it than the start context asks for (n_ctx / 2, or
     --context) plus one is started with all the real messages it has (g0 - 1), by itself, before
     the others; sample.json counts such windows (`windows_with_a_shortened_start`). Where no
     window is short (every window of the validation day) the calls are the original's, so the
     rollouts are the original's.

    python t17_sample.py --date D --ckpt run.pt --pack-dir DIR --starts starts_all.json --out OUT \
                         --label <name>_seed0 --seed 0 [--symbols INTC AAPL ...] [--cache-gb 4]

    DIR                 holds streams_2019-12-30.pack and .json (made by make_cloud_bundle.py: the
                        17 symbols of the scorecard, cut from the raw validation-day file)
    starts_all.json     the windows of every symbol (the same file)
    OUT/<label>/<SYM>/rollouts.npz   real_id (W,) and the stream columns (W, 400): what the
                        scorecard's convert.py reads (rollouts.npz of CONTRACT.md)
    OUT/<label>/<SYM>/sample.json    speed, rejection and repair counts, the checkpoint's hash

The sampling is lobzip/nn/api2.py's, the same calls as the scorecard's sample.py, so a rollout
depends only on (checkpoint, seed, its starting point) up to the floating point of the machine.
The attention window is the checkpoint's (its n_ctx; 128 for every run before 2026-12-01). A
rollout starts with the last n_ctx / 2 real messages in it, or with --context of them; a window
of the scorecard needs that many real messages before it (the 17 symbols have at least 4,053).
If the bundle's lobzip has no nn/api2.py yet, put api2.py next to this script: it is loaded
from there. Symbols already written are skipped, so the command can be started again.
Bring OUT/<label> back and run the scorecard's ingest.py on it (convert, score, summary).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch



def load_api2(path=None):
    """lobzip.nn.api2 of the bundle; if the bundle has none (or `path` is given), the api2.py file."""
    if path is None:
        try:
            from lobzip.nn import api2
            return api2
        except ImportError:
            path = Path(__file__).resolve().parent / "api2.py"
    import lobzip.nn                                     # the file's relative imports need the package
    spec = importlib.util.spec_from_file_location("lobzip.nn.api2", str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["lobzip.nn.api2"] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True, help="the day of the pack and of the window file")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--starts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--label", required=True, help="the scorecard label, seed included: <name>_seed<k>")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--symbols", nargs="+", default=None, help="default: every symbol of the window file")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--cache-gb", type=float, default=4.0, help="attention cache per batch; the job's peak is about 2.5 to 3 times this plus the weights")
    ap.add_argument("--windows", type=int, default=None, help="only the first N windows of each symbol (a smoke run)")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--context", type=int, default=None,
                    help="real messages in the attention window at the start (default: half the checkpoint's window, n_ctx / 2)")
    ap.add_argument("--api2-file", default=None, help="use this api2.py instead of the bundle's lobzip.nn.api2")
    ap.add_argument("--clock-governor", action="store_true",
                    help="the clock repair with no fitted number, default off (api2.sample). Needs the api2.py of 2026-12-01 "
                         "11:20 or later: if the bundle's is older, the api2.py next to this script is used")
    ap.add_argument("--time-long-bias", type=float, default=0.0,
                    help="the other form of the clock repair, default 0 = off: the odds of a gap of 8.4 ms or more against a "
                         "shorter one are multiplied by exp(bias) (api2.sample). Needs the api2.py of 2026-12-01 10:45 or later")
    ap.add_argument("--time-tilt", type=float, default=0.0,
                    help="clock repair, default 0 = off: the odds of every time octave against the one below are multiplied "
                         "by exp(tilt) (api2.sample). Needs the api2.py of 2026-12-01 10:30 or later: if the bundle's is "
                         "older, the api2.py next to this script is used. Use a label that says so")
    a = ap.parse_args()
    if not a.label.endswith(f"_seed{a.seed}"):
        raise SystemExit(f"the label must end in _seed{a.seed}: the scorecard reads the seed from it")
    torch.set_num_threads(a.threads)
    from lobzip import book
    from lobzip.nn.model import load_model
    from lobzip.scale import wide
    api2 = load_api2(a.api2_file)
    extra = {k: v for k, v in (("time_tilt", a.time_tilt), ("time_long_bias", a.time_long_bias), ("clock_governor", a.clock_governor)) if v}
    if extra:                                             # only then is anything new asked of api2
        import inspect
        if any(k not in inspect.signature(api2.generate2).parameters for k in extra):
            api2 = load_api2(Path(__file__).resolve().parent / "api2.py")
        if any(k not in inspect.signature(api2.generate2).parameters for k in extra):
            raise SystemExit("the clock repair needs the api2.py that came with this script")
    DATE = a.date
    starts_all = json.loads(Path(a.starts).read_text())
    if starts_all["date"] != DATE:
        raise SystemExit(f"the window file is of {starts_all['date']}, --date says {DATE}")
    pack = wide.Pack(DATE, a.pack_dir)
    model = load_model(a.ckpt, a.device)
    sha = hashlib.sha256(Path(a.ckpt).read_bytes()).hexdigest()
    n_par = sum(p.numel() for p in model.parameters())
    cfg = model.cfg
    print(f"{a.label}: {n_par:,} parameters, {cfg.d_model} wide, {cfg.n_layer} layers, pos {cfg.pos}, window {cfg.n_ctx}, on {a.device}", flush=True)
    start = {} if a.context is None else {"context": a.context}      # left away, api2 starts with n_ctx / 2 real messages
    for sym in a.symbols or list(starts_all["symbols"]):
        folder = Path(a.out) / a.label / sym
        if (folder / "sample.json").exists():
            print(f"{sym}: already there", flush=True)
            continue
        t0 = time.time()
        windows = starts_all["symbols"][sym]["windows"][: a.windows]
        stream = book.relabel_ids(pack.read(sym))
        day = api2.Day2(model, stream)
        if a.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        need = cfg.n_ctx // 2 if a.context is None else a.context     # real messages in the attention window at the start
        short = [w for w in windows if w["g0"] < need + 1]
        if not short:
            out, info = api2.generate2(model, day, [w["g0"] for w in windows], n_messages=400, seed=a.seed, cache_gb=a.cache_gb, **start, **extra)
        else:                                             # the earliest windows: each alone, with all the real messages it has
            if short != windows[:len(short)]:
                raise SystemExit(f"{sym}: the windows are not in the order of the day")
            parts = [api2.generate2(model, day, [w["g0"]], n_messages=400, seed=a.seed, cache_gb=a.cache_gb, context=w["g0"] - 1, **extra)
                     for w in short]
            if len(short) < len(windows):
                parts.append(api2.generate2(model, day, [w["g0"] for w in windows[len(short):]], n_messages=400, seed=a.seed,
                                            cache_gb=a.cache_gb, **start, **extra))
            out = {k: np.concatenate([p[0][k] for p in parts]) for k in parts[0][0]}
            info = dict(parts[-1][1])                     # the settings of the main call; the counts of all calls
            for k in ("messages", "passes", "draws", "rejected_draws", "rejected_no_such_order", "rejected_by_the_book",
                      "messages_with_a_rejection", "repaired_messages_forced_add", "sample_seconds", "wall_seconds", "rollouts"):
                info[k] = sum(p[1][k] for p in parts)
            info["most_tries_for_one_message"] = max(p[1]["most_tries_for_one_message"] for p in parts)
            info["rejected_draws_by_type"] = [sum(x) for x in zip(*(p[1]["rejected_draws_by_type"] for p in parts))]
            info["messages_per_second"] = info["messages"] / max(info["sample_seconds"], 1e-9)
            info["fraction_of_messages_with_a_rejection"] = info["messages_with_a_rejection"] / max(info["messages"], 1)
            info["context_messages"] = need
            print(f"{sym}: {len(short)} window(s) with fewer than {need + 1} real messages before them started with "
                  f"{[w['g0'] - 1 for w in short]} messages", flush=True)
        info["windows_with_a_shortened_start"] = len(short)
        info["shortened_start_messages"] = [int(w["g0"] - 1) for w in short]
        info.setdefault("time_tilt", float(a.time_tilt))
        info.setdefault("time_long_bias", float(a.time_long_bias))
        info.setdefault("clock_governor", bool(a.clock_governor))
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(folder / "rollouts.npz", real_id=np.array([w["real_id"] for w in windows]), **out)
        info.update({"label": a.label, "symbol": sym, "date": DATE, "checkpoint": str(a.ckpt), "checkpoint_sha256": sha,
                     "parameters": n_par, "config": {k: getattr(cfg, k) for k in ("n_ctx", "d_model", "n_layer", "n_head", "schema", "variant", "pos", "n_symbols")},
                     "messages_per_rollout": 400, "temperature": 1.0, "windows": len(windows), "smoke": a.windows is not None,
                     "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if a.device.startswith("cuda") else None,
                     "seconds_tokens_to_file": round(time.time() - t0, 1), "script": "t17_sample.py",
                     "when": time.strftime("%Y-%m-%d %H:%M:%S")})
        (folder / "sample.json").write_text(json.dumps(info, indent=1))
        print(f"{sym}: {info['messages']} messages in {info['sample_seconds']:.1f} s ({info['messages_per_second']:.0f} per second), "
              f"rejected draws {info['rejected_draws']}, forced adds {info['repaired_messages_forced_add']}", flush=True)


if __name__ == "__main__":
    main()
