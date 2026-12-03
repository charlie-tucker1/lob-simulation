# Author: Claude Code, 2026-12-01
"""Fit the ANCHOR OFFSET of a model with the pace anchor on a train day: the one number (in anchor codes, 8 = one
octave) to add to every anchor so that the simulated clock of the first 400 messages is the real one.

    python cloud_fit_anchor.py --ckpt run.pt --bundle DIR --out fit.json [--device cuda] [--cache-gb 16]

    DIR       the sampling bundle of the 400-message scorecard: streams_2019-10-30.{pack,json} (the TRAIN day's
              streams of INTC, AAPL, AMZN, SPY) and fit_windows.json (their windows)
    fit.json  {"anchor_shift": s, "slope": d log(span ratio) / d code, "trace": [...], "date": "2019-10-30", ...}

The method is cloud_fit_tilt.py's (experiments/12_sim_scorecard), with the anchor offset in place of the tilt: for
an offset s the model is rolled out from 100 windows of each symbol (400 messages, sampler seed 0, the anchor of
every row moved by s) and r(s) = the geometric mean over the symbols of (median generated span / median real span)
is measured; after s = 0 and s = -8 every next s is the root of the least-squares line through all (s, log r) so
far, rounded to a whole code, until that root has been measured already. The slope of that line says what one
code of the dial is worth (the anchor governor of cloud_sample_long.py uses it).

The fit day is a TRAIN day; the validation day and the test day are refused.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

REFUSED = {"2020-01-30": "the test day is never read", "2019-12-30": "a fit on the validation day is an oracle: not made here"}
N_MESSAGES = 400


def span_ratio(api2, model, stream, windows, shift, seed, n_windows, cache_gb):
    """Median time spanned by the rollouts over the median time spanned by the real continuations."""
    ws = [windows[int(i)] for i in np.linspace(0, len(windows) - 1, n_windows)] if n_windows else windows
    day = api2.Day2(model, stream)
    g0 = np.array([w["g0"] for w in ws])
    out, info = api2.generate2(model, day, [int(g) for g in g0], n_messages=N_MESSAGES, seed=seed, cache_gb=cache_gb, anchor_shift=int(shift))
    gen = (np.asarray(out["ts"], np.int64)[:, -1] - np.array([w["t0_ns"] for w in ws], np.int64)) / 1e9
    real = (stream["ts"][g0 + N_MESSAGES - 1] - stream["ts"][g0 - 1]) / 1e9
    return float(np.median(gen)) / float(np.median(real))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--date", default="2019-10-30")
    ap.add_argument("--windows", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--cache-gb", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--symbols", nargs="+", default=None)
    a = ap.parse_args()
    if a.date in REFUSED:
        raise SystemExit(f"{a.date}: {REFUSED[a.date]}")
    torch.set_num_threads(a.threads)
    from lobzip import book
    from lobzip.nn import api2
    from lobzip.nn.model import load_model
    from lobzip.scale import wide
    bundle = Path(a.bundle)
    plan = json.loads((bundle / "fit_windows.json").read_text())
    if plan["date"] != a.date:
        raise SystemExit(f"the bundle's fit windows are of {plan['date']}, not {a.date}")
    symbols = a.symbols or list(plan["symbols"])
    pack = wide.Pack(a.date, bundle)
    t_start = time.time()
    model = load_model(a.ckpt, a.device)
    if not model.cfg.n_clock:
        raise SystemExit("this checkpoint has no pace anchor: nothing to fit")
    sha = hashlib.sha256(Path(a.ckpt).read_bytes()).hexdigest()
    streams = {s: book.relabel_ids(pack.read(s)) for s in symbols}
    trace = []

    def line():
        slope, icpt = np.polyfit(np.array([t["shift"] for t in trace], float), np.log([t["ratio"] for t in trace]), 1)
        return float(slope), float(icpt)

    for step in range(a.max_steps):
        if step < 2:
            s = (0, -8)[step]
        else:
            slope, icpt = line()
            s = int(np.clip(np.rint(-icpt / slope), -48, 24)) if slope < 0 else int(trace[-1]["shift"] - 8)
            if any(t["shift"] == s for t in trace):
                break
        per = {sym: span_ratio(api2, model, streams[sym], plan["symbols"][sym]["windows"], s, a.seed, a.windows, a.cache_gb) for sym in symbols}
        gm = float(np.exp(np.mean([np.log(v) for v in per.values()])))
        trace.append({"shift": int(s), "ratio": gm, "per_symbol": per})
        print(f"anchor shift {s:+d} -> span ratio {gm:.3f} " + " ".join(f"{k} {v:.2f}" for k, v in per.items()), flush=True)
    slope, icpt = line()
    fit = int(np.clip(np.rint(-icpt / slope), -48, 24)) if slope < 0 else None
    near = min(trace, key=lambda t: abs(t["shift"] - (fit if fit is not None else 0)))
    res = {"anchor_shift": fit, "slope": slope, "intercept": icpt, "trace": trace, "date": a.date, "symbols": symbols, "checkpoint_sha256": sha,
           "kind": "fitted on a train day; the validation day was not read", "nearest_measured_shift": near["shift"],
           "span_ratio_at_the_nearest_measured_shift": near["ratio"], "windows_per_symbol": a.windows, "seed": a.seed,
           "target": "geometric mean over the symbols of median generated span / median real span = 1 (400 messages)",
           "note": "slope = d log(span ratio) / d anchor code, the least-squares line through the trace; a dial that does not slow the "
                   "clock (slope >= 0) gives anchor_shift null",
           "checkpoint": str(a.ckpt), "device": a.device, "seconds": round(time.time() - t_start, 1), "script": "cloud_fit_anchor.py"}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(f"fitted anchor shift {fit} (span ratio {near['ratio']:.3f} at {near['shift']:+d}; slope {slope:.4f} per code); written to {out}", flush=True)


if __name__ == "__main__":
    main()
