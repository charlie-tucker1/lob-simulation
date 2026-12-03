# Author: Claude Code, 2026-12-01
"""Fit the one number of the sampler's clock repair on a remote machine, from the sampling bundle alone.

    python cloud_fit_tilt.py --ckpt run.pt --bundle DIR --out fit.json [--device cuda] [--cache-gb 16]

    DIR       the sampling bundle (data/sim12/cloud/, in the bucket sim/bundle/): besides what
              cloud_sample.py needs it holds streams_2019-10-30.{pack,json} (the TRAIN day's streams
              of INTC, AAPL, AMZN, SPY) and fit_windows.json (their windows, the scorecard's rule),
              put there by make_fit_bundle.py
    fit.json  {"tilt": b, "trace": [...], "date": "2019-10-30", "symbols": [...], "checkpoint_sha256": ...}

This is the laptop's fit_tilt.py (through diag_clock.rollout_symbol), with the streams read from
the bundle's pack: for a tilt b the model is rolled out from 100 windows of each symbol (spread
evenly over the day's windows, 400 messages, sampler seed 0) and r(b) = the geometric mean over
the symbols of (median generated span / median real span) is measured; after b = 0 and 0.06
every next b is the root of the least-squares line through all (b, log r) so far, until that
root is within 0.002 of a b already measured; the fitted tilt is the last root, three decimals.
Use it as `cloud_sample.py --time-tilt <tilt>` (labels `<run>_tiltfit_seed<k>`).

The fit day is a TRAIN day: nothing of the validation day is read (a fit on 2019-12-30 would be
an oracle and is refused here, as is the test day 2020-01-30). On the laptop's CPU this script
reproduces the stored fit of ladder_M_5d_2p (0.056) measurement for measurement; on a GPU the
measurements differ in late digits (floating point), the fitted value by at most its last digit.
The script needs the lobzip package (the code bundle) and reads no other file than those named.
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

REFUSED = {"2020-01-30": "the test day is never read", "2019-12-30": "a fit on the validation day is an oracle: not made here"}
N_MESSAGES = 400


def load_api2(path=None):
    """lobzip.nn.api2 of the code bundle if it has the repair options; else the api2.py next to this script."""
    if path is None:
        try:
            from lobzip.nn import api2
            import inspect
            if "time_long_bias" in inspect.signature(api2.generate2).parameters:
                return api2
        except ImportError:
            pass
        path = Path(__file__).resolve().parent / "api2.py"
    import lobzip.nn                                     # the file's relative imports need the package
    spec = importlib.util.spec_from_file_location("lobzip.nn.api2", str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["lobzip.nn.api2"] = mod
    spec.loader.exec_module(mod)
    return mod


def span_ratio(api2, model, stream, windows, value, kind, seed, n_windows, cache_gb):
    """Median time spanned by the rollouts over the median time spanned by the real continuations."""
    ws = [windows[int(i)] for i in np.linspace(0, len(windows) - 1, n_windows)] if n_windows else windows
    day = api2.Day2(model, stream)
    g0 = np.array([w["g0"] for w in ws])
    out, info = api2.generate2(model, day, [int(g) for g in g0], n_messages=N_MESSAGES, seed=seed, cache_gb=cache_gb,
                               **{"time_tilt" if kind == "tilt" else "time_long_bias": value})
    gen = (np.asarray(out["ts"], np.int64)[:, -1] - np.array([w["t0_ns"] for w in ws], np.int64)) / 1e9
    real = (stream["ts"][g0 + N_MESSAGES - 1] - stream["ts"][g0 - 1]) / 1e9
    return float(np.median(gen)) / float(np.median(real)), info


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bundle", required=True, help="the folder with the train-day pack and fit_windows.json")
    ap.add_argument("--out", required=True, help="the json file to write")
    ap.add_argument("--date", default="2019-10-30"); ap.add_argument("--symbols", nargs="+", default=None)
    ap.add_argument("--kind", choices=("tilt", "long_bias"), default="tilt")
    ap.add_argument("--windows", type=int, default=100); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", type=float, nargs=2, default=None); ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--cache-gb", type=float, default=1.0, help="attention cache per batch (1 on the laptop; a large GPU takes 16)")
    ap.add_argument("--threads", type=int, default=4); ap.add_argument("--api2-file", default=None)
    a = ap.parse_args()
    if a.date in REFUSED:
        raise SystemExit(f"{a.date}: {REFUSED[a.date]}")
    torch.set_num_threads(a.threads)
    from lobzip import book
    from lobzip.nn.model import load_model
    from lobzip.scale import wide
    api2 = load_api2(a.api2_file)
    bundle = Path(a.bundle)
    plan = json.loads((bundle / "fit_windows.json").read_text())
    if plan["date"] != a.date:
        raise SystemExit(f"the bundle's fit windows are of {plan['date']}, not {a.date}")
    symbols = a.symbols or list(plan["symbols"])
    pack = wide.Pack(a.date, bundle)
    t_start = time.time()
    model = load_model(a.ckpt, a.device)
    sha = hashlib.sha256(Path(a.ckpt).read_bytes()).hexdigest()
    streams = {s: book.relabel_ids(pack.read(s)) for s in symbols}
    trace = []
    starts = list(a.start) if a.start else ([0.0, 0.06] if a.kind == "tilt" else [0.0, 0.5])
    hi, tol, digits = (0.5, 0.002, 3) if a.kind == "tilt" else (3.0, 0.02, 2)

    def root():
        slope, icpt = np.polyfit(np.array([t["tilt"] for t in trace]), np.log([t["ratio"] for t in trace]), 1)
        return float(np.clip(-icpt / slope, 0.0, hi)), float(slope)

    for step in range(a.max_steps):
        if step < len(starts):
            b = starts[step]
        else:
            b, _ = root()
            if min(abs(b - t["tilt"]) for t in trace) < tol:
                break
        per = {s: span_ratio(api2, model, streams[s], plan["symbols"][s]["windows"], b, a.kind, a.seed, a.windows, a.cache_gb)[0] for s in symbols}
        gm = float(np.exp(np.mean([np.log(v) for v in per.values()])))
        trace.append({"tilt": float(b), "ratio": gm, "per_symbol": per})
        print(f"{a.kind} {b:.4f} -> span ratio {gm:.3f} " + " ".join(f"{s} {v:.2f}" for s, v in per.items()), flush=True)
    fit, slope = root()
    fit = round(fit, digits)
    near = min(trace, key=lambda t: abs(t["tilt"] - fit))
    res = {"tilt": fit, "trace": trace, "date": a.date, "symbols": symbols, "checkpoint_sha256": sha,
           "kind_of_number": a.kind, "kind": "fitted on a train day; the validation day was not read",
           "nearest_measured_tilt": near["tilt"], "span_ratio_at_the_nearest_measured_tilt": near["ratio"],
           "slope_of_log_span_ratio_per_unit_tilt": slope, "windows_per_symbol": a.windows, "seed": a.seed,
           "target": "geometric mean over the symbols of median generated span / median real span = 1",
           "checkpoint": str(a.ckpt), "device": a.device, "seconds": round(time.time() - t_start, 1), "script": "cloud_fit_tilt.py"}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(f"fitted {a.kind} {fit} (span ratio {near['ratio']:.3f} at {near['tilt']:.4f}); written to {out}", flush=True)


if __name__ == "__main__":
    main()
