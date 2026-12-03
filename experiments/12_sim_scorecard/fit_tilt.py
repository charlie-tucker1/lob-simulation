# Author: Claude Code, 2026-12-01
"""Fit the one number of the sampler's clock repair (the time tilt of lobzip/nn/api2.py).

    ../../.venv/bin/python fit_tilt.py --ckpt F --tag T --date 2019-10-30 --symbols INTC AAPL AMZN SPY

For a tilt b the model is rolled out from the windows of each symbol on `date` (the scorecard's
window rule, 100 windows spread evenly, 400 messages, sampler seed 0) and the time its rollouts
span is compared with the time the real continuations span: r(b) = geometric mean over the
symbols of (median generated span / median real span). log r rises with b, almost linearly, and
100 windows leave it noisy (about 0.05), so the search is a regression: after the two starting
values every next b is the root of the least-squares line through all (b, log r) measured so
far; it stops when that root is within 0.002 of a b already measured. The fitted tilt is the
last root, rounded to three decimals.

A fit on a TRAIN day (2019-10-30) uses nothing of the validation day and is what a repaired
label may use. A fit on the validation day itself (--date 2019-12-30) is an ORACLE: it shows
how far one number can go when it is allowed to see the day it is scored on; never report it
as a result. The test day is refused. Result: results.json, clock.tilt_fit.<tag> <date>.
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from lobzip.nn.model import load_model

import diag_clock as D
from common import DATE, log, update_results_at


def ratio(model, symbols, date, b, n_windows, seed, kind="tilt"):
    per = {}
    for sym in symbols:
        r = D.rollout_symbol(model, sym, date, seed=seed, n_windows=n_windows, **({"tilt": b} if kind == "tilt" else {"long_bias": b}))
        per[sym] = {"span_ratio_of_medians": r["span_ratio_of_medians"], "mean_gap_ratio": r["mean_gap_ratio"],
                    "share_above_10ms": [r["generated"]["share_above_10ms"], r["real"]["share_above_10ms"]],
                    "share_above_100ms": [r["generated"]["share_above_100ms"], r["real"]["share_above_100ms"]],
                    "first_quarter_span_s": [r["generated"]["span_first_quarter_s_median"], r["real"]["span_first_quarter_s_median"]],
                    "last_quarter_span_s": [r["generated"]["span_last_quarter_s_median"], r["real"]["span_last_quarter_s_median"]]}
    gm = float(np.exp(np.mean([np.log(v["span_ratio_of_medians"]) for v in per.values()])))
    return gm, per


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--date", default="2019-10-30"); ap.add_argument("--symbols", nargs="+", default=["INTC", "AAPL", "AMZN", "SPY"])
    ap.add_argument("--windows", type=int, default=100); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", type=float, nargs=2, default=None); ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--kind", choices=("tilt", "long_bias"), default="tilt",
                    help="which one number: the tilt per octave, or the bias on the octaves of 8.4 ms and more (api2.sample)")
    ap.add_argument("--device", default="cpu", help="cuda for a large checkpoint: then run it as `flock data/gpu.lock ...` after the battery check")
    a = ap.parse_args()
    torch.set_num_threads(4)
    model = load_model(a.ckpt, a.device)
    trace = []
    bs = list(a.start) if a.start else ([0.0, 0.06] if a.kind == "tilt" else [0.0, 0.5])
    hi = 0.5 if a.kind == "tilt" else 3.0
    tol = 0.002 if a.kind == "tilt" else 0.02

    def root():
        x = np.array([t["tilt"] for t in trace])
        y = np.log([t["ratio"] for t in trace])
        slope, icpt = np.polyfit(x, y, 1)
        return float(np.clip(-icpt / slope, 0.0, hi)), float(slope)

    for step in range(a.max_steps):
        if step < len(bs):
            b = bs[step]
        else:
            b, _ = root()
            if min(abs(b - t["tilt"]) for t in trace) < tol:
                break
        gm, per = ratio(model, a.symbols, a.date, b, a.windows, a.seed, a.kind)
        trace.append({"tilt": float(b), "ratio": gm, "per_symbol": per})
        log(f"{a.tag} {a.date}: {a.kind} {b:.4f} -> span ratio {gm:.3f} " + " ".join(f"{s} {v['span_ratio_of_medians']:.2f}" for s, v in per.items()))
    fit, slope = root()
    fit = round(fit, 3 if a.kind == "tilt" else 2)
    near = min(trace, key=lambda t: abs(t["tilt"] - fit))
    best = {"tilt": fit, "ratio": near["ratio"]}
    res = {"kind_of_number": a.kind, "tilt": fit, "span_ratio_at_the_nearest_measured_tilt": near["ratio"], "nearest_measured_tilt": near["tilt"],
           "slope_of_log_span_ratio_per_unit_tilt": slope, "date": a.date, "symbols": a.symbols,
           "kind": "ORACLE: fitted on the validation day itself" if a.date == DATE else "fitted on a train day; the validation day was not read",
           "windows_per_symbol": a.windows, "seed": a.seed, "target": "geometric mean over the symbols of median generated span / median real span = 1",
           "trace": trace, "checkpoint": str(a.ckpt), "script": "fit_tilt.py"}
    update_results_at(["clock", "tilt_fit", f"{a.tag} {a.date}" + ("" if a.kind == "tilt" else " long_bias")], res)
    log(f"{a.tag} {a.date}: fitted {a.kind} {best['tilt']:.4f} (span ratio {best['ratio']:.3f}); {res['kind']}")
