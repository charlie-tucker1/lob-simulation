# Author: Claude Code, 2026-10-27; reviewed-by: unreviewed; see ATTRIBUTION.md
"""LOB-Bench's own bound (directive §9.6 (ii)): run once, from the clone root under the lobbench interpreter,
  python run_bench.py --data_dir <abs>/data/bench --stock INTC --time_period <date_i> --model_name floor-<i>-<j> --save_dir <abs>/results/floor/own-bound --div_only --div_error_bounds --divergence_horizon 100
then read the scores_div_INTC_REAL_<horizon>_<time>.pkl it writes and record per score the per-horizon bound values
and their median into results/floor/own-bound.json, labelled "sampling floor on one real sample". The pickle's
structure is read at the run and written into the JSON (the directive's (inference) that each entry is the upper
value from metrics._bootstrap is checked here, not assumed)."""
import argparse
import glob
import gzip
import json
import os
import pathlib
import pickle
import subprocess
import sys
import time

import numpy as np


def run(clone, data_dir, stock, period, model_name, save_dir, horizon, python):
    cmd = [python, "run_bench.py", "--data_dir", data_dir, "--stock", stock, "--time_period", period, "--model_name", model_name,
           "--save_dir", save_dir, "--div_only", "--div_error_bounds", "--divergence_horizon", str(horizon)]
    t0 = time.time()
    r = subprocess.run(cmd, cwd=clone, capture_output=True, text=True)
    return r, time.time() - t0, " ".join(cmd)


def read_bounds(save_dir, stock, horizon):
    pk = sorted(glob.glob(os.path.join(save_dir, "scores", f"scores_div_{stock}_REAL_{horizon}_*.pkl")))
    if not pk:
        raise FileNotFoundError("no REAL divergence pickle written")
    with gzip.open(pk[-1], "rb") as f:
        bounds, _ = pickle.load(f)
    out = {}
    structure = {}
    for score, per_h in bounds.items():
        vals = []
        for i, item in enumerate(per_h):
            structure.setdefault(score, repr(type(item)) + (f" len={len(item)}" if hasattr(item, "__len__") else ""))
            # calc_baseline_errors_by_score stores metric_fn(df, ci_alpha=0.98) -> (l1, ci, losses); the upper CI value is the one-sided 0.99 bound
            if isinstance(item, (tuple, list)) and len(item) >= 2 and np.ndim(item[1]) == 1 and len(item[1]) == 2:
                vals.append(float(item[1][1]))
            else:
                vals.append(float(np.asarray(item).ravel()[-1]))
        out[score] = {"per_horizon": vals, "median": float(np.median(vals)) if vals else None}
    return out, structure, pk[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clone", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--period", required=True)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--save-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stock", default="INTC")
    ap.add_argument("--horizon", type=int, default=100)
    a = ap.parse_args()
    r, wall, cmd = run(a.clone, a.data_dir, a.stock, a.period, a.model_name, a.save_dir, a.horizon, sys.executable)
    payload = {"label": "sampling floor on one real sample", "command": cmd, "returncode": r.returncode, "wall_s": round(wall, 2),
               "stderr_tail": r.stderr[-2000:], "horizon": a.horizon, "pair": a.model_name}
    if r.returncode == 0:
        bounds, structure, pk = read_bounds(a.save_dir, a.stock, a.horizon)
        payload.update({"scores": bounds, "pickle": pk, "pickle_structure": structure,
                        "meaning": "per score, the 99th percentile of 100 i.i.d. bootstrap L1 losses with real data duplicated as generated (metrics._bootstrap, seed 12345; scoring.calc_baseline_errors_by_score, ci_alpha=0.98), one value per horizon window"})
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({k: v for k, v in payload.items() if k not in ("scores", "stderr_tail")}, indent=1))
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
