# Author: Claude Code, 2026-10-27; reviewed-by: unreviewed; see ATTRIBUTION.md
"""The one wrapper around the LOB-Bench clone (directive §9.4), run under the lobbench interpreter:
  python lobbench_runner/run_scores.py --clone external/lob_bench --real DIR --gen DIR --cond DIR --out scores.json --variant V --period P
Inserts the clone root on sys.path, builds Simple_Loader(real, gen, cond), runs scoring.run_benchmark with the 21
defaults plus the two custom scores and DEFAULT_METRICS, and writes the §9.12 scores.json (floor-unit fields null)."""
import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent


def _float(x):
    try:
        import numpy as np
        if x is None:
            return None
        if isinstance(x, (np.floating, np.integer)):
            x = x.item()
        return None if (isinstance(x, float) and x != x) else x
    except Exception:
        return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clone", required=True)
    ap.add_argument("--real", required=True)
    ap.add_argument("--gen", required=True)
    ap.add_argument("--cond", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", default="")
    ap.add_argument("--period", default="")
    ap.add_argument("--n-seq", type=int, default=None, help="cap: score only the first n real ids per side (deterministic)")
    a = ap.parse_args()
    sys.argv = sys.argv[:1]  # harmless guard; run_bench guards its parser under __main__ at the hash
    sys.path.insert(0, str(a.clone))
    sys.path.insert(0, str(HERE))
    import numpy as np
    import data_loading, metrics, run_bench, scoring  # noqa: E401
    import custom_scores

    t0 = time.time()
    loader = data_loading.Simple_Loader(a.real, a.gen, a.cond)
    if a.n_seq is not None and a.n_seq < len(loader.paths):
        loader.paths = loader.paths[: a.n_seq]
    for s in loader:
        s.materialize()
    cfg = dict(run_bench.DEFAULT_SCORING_CONFIG, **custom_scores.CONFIG)
    scores, score_dfs, _ = scoring.run_benchmark(loader, cfg, run_bench.DEFAULT_METRICS)
    out_scores = {}
    for name, md in scores.items():
        l1 = md.get("l1"); w1 = md.get("wasserstein")
        out_scores[name] = {
            "l1": _float(l1[0]) if l1 is not None else None, "l1_ci": [_float(v) for v in l1[1]] if l1 is not None else None,
            "w1": _float(w1[0]) if w1 is not None else None, "w1_ci": [_float(v) for v in w1[1]] if w1 is not None else None,
            "l1_floor_units": None, "w1_floor_units": None,
        }
    l1s = np.array([v["l1"] for v in out_scores.values() if v["l1"] is not None], dtype=float)
    w1s = np.array([v["w1"] for v in out_scores.values() if v["w1"] is not None], dtype=float)

    def iqm(x):
        if len(x) == 0:
            return None
        q25, q75 = np.percentile(x, [25, 75])
        m = x[(x >= q25) & (x <= q75)]
        return float(m.mean()) if len(m) else None

    hash_ = subprocess.run(["git", "-C", a.clone, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    n_real = len([p for p in os.listdir(a.real) if "message" in p])
    n_gen = len([p for p in os.listdir(a.gen) if "message" in p])
    entry = {"variant": a.variant, "model": a.variant, "period": a.period, "real_dir": a.real, "gen_dir": a.gen, "cond_dir": a.cond,
             "n_real": n_real, "n_gen": n_gen, "L_seq": 500, "lobbench_hash": hash_, "wall_s": round(time.time() - t0, 2),
             "scores": out_scores,
             "aggregate": {"l1_mean": float(l1s.mean()) if len(l1s) else None, "l1_median": float(np.median(l1s)) if len(l1s) else None, "l1_iqm": iqm(l1s),
                           "w1_mean": float(w1s.mean()) if len(w1s) else None, "w1_median": float(np.median(w1s)) if len(w1s) else None, "w1_iqm": iqm(w1s),
                           "l1_mean_floor_units": None},
             "impact": None, "degenerate": False,
             "conventions": "pooled Freedman-Diaconis bins (get_kwargs default bin_method='fd'), equal n per side, W1 on pooled-standardised scores; bootstrap n=100, ci_alpha=0.01, seed 12345 (metrics._bootstrap)"}
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(entry, indent=2) + "\n")
    print(json.dumps({k: (round(v["l1"], 4) if v["l1"] is not None else None, round(v["w1"], 4) if v["w1"] is not None else None) for k, v in out_scores.items()}, indent=1))
    print(f"wall_s={entry['wall_s']}")


if __name__ == "__main__":
    main()
