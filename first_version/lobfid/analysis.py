# Author: Claude Code, 2026-10-27; revised 2026-11-30; reviewed-by: unreviewed; see ATTRIBUTION.md
"""J10: the scatter and the per-statistic ranking (directive §13.5–13.6): x = LOB-Bench aggregate distance per variant,
y = mean |error| in bps; Spearman rho with a 95 % percentile bootstrap CI over variants (1,000 resamples), with and
without the three baselines, and once more with checkpoint as the resampling cluster; then rho per score."""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys

import numpy as np
from scipy.stats import spearmanr

from lobfid.bench import SCORE_NAMES
from lobfid.pipeline import ROOT
from lobfid.variants import BASELINES, parse_name

BASE = set(BASELINES) | {"zi-opp"}     # the directive's three and the labelled extra zero-intelligence table (SPEC S-10, 2026-11-09)


def load_points(results=ROOT / "results"):
    pts = []
    for s in sorted((results).glob("*/scores.json")):
        v = s.parent.name
        if v == "realsplit" or v.startswith("floor-") or v == "bench-smoke":
            continue
        c = results / "cost" / f"{v}.json"
        if not c.exists():
            continue
        sc, co = json.loads(s.read_text()), json.loads(c.read_text())
        if sc.get("degenerate"):           # a bracket generates no messages: its stored distances are placeholders, not measurements
            sc["aggregate"] = {k: None for k in sc["aggregate"]}
            sc["scores"] = {n: {"l1": None} for n in SCORE_NAMES}
        errs = []
        for m in co["moments"]:
            for tau, cr in m["cost_real"].items():
                for cg in m["cost_gen"][tau]:
                    if cg == cg and cr == cr:
                        errs.append(cg - cr)
        e = np.asarray(errs)
        ppl = None
        info = parse_name(v)
        info["is_baseline"] = v in BASE
        if not info["is_baseline"]:
            pj = results / "train" / info["run"] / "perplexity.json"
            if pj.exists():
                ppl = json.loads(pj.read_text()).get(str(info.get("step")), {}).get("token_level")
        pts.append({"variant": v, "is_baseline": info["is_baseline"], "step": info.get("step"), "run": info.get("run"),
                    "l1_mean": sc["aggregate"]["l1_mean"], "l1_median": sc["aggregate"]["l1_median"], "l1_iqm": sc["aggregate"]["l1_iqm"],
                    "w1_mean": sc["aggregate"]["w1_mean"], "l1_mean_floor_units": sc["aggregate"]["l1_mean_floor_units"],
                    "mean_abs_bps": float(np.abs(e).mean()) if len(e) else None, "bias_bps": float(e.mean()) if len(e) else None,
                    "perplexity": ppl if ppl is not None else "n/a (not a token model)" if info["is_baseline"] else None,
                    "per_score_l1": {n: sc["scores"][n]["l1"] for n in SCORE_NAMES}})
    return pts


def spearman_boot(x, y, n_boot=1000, seed=20261113, clusters=None):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    if len(x) < 3:
        return {"rho": None, "ci95": None, "n": int(len(x))}
    rho = float(spearmanr(x, y).statistic)
    rng = np.random.default_rng(seed)
    rhos = []
    if clusters is None:
        for _ in range(n_boot):
            i = rng.integers(0, len(x), len(x))
            if len(np.unique(x[i])) > 1 and len(np.unique(y[i])) > 1:
                rhos.append(spearmanr(x[i], y[i]).statistic)
    else:
        cl = np.asarray(clusters)[ok]
        uniq = np.unique(cl)
        for _ in range(n_boot):
            pick = rng.choice(uniq, len(uniq))
            i = np.concatenate([np.nonzero(cl == u)[0] for u in pick])
            if len(np.unique(x[i])) > 1 and len(np.unique(y[i])) > 1:
                rhos.append(spearmanr(x[i], y[i]).statistic)
    rhos = np.asarray(rhos, float)
    return {"rho": rho, "ci95": [float(np.percentile(rhos, 2.5)), float(np.percentile(rhos, 97.5))] if len(rhos) else None, "n": int(len(x)), "n_boot_valid": int(len(rhos))}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "scatter"))
    a = ap.parse_args(argv)
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    pts = load_points()
    with open(out / "points.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "l1_mean", "l1_median", "l1_iqm", "w1_mean", "l1_mean_floor_units", "mean_abs_bps", "bias_bps", "perplexity", "is_baseline"])
        for p in pts:
            w.writerow([p["variant"], p["l1_mean"], p["l1_median"], p["l1_iqm"], p["w1_mean"], p["l1_mean_floor_units"], p["mean_abs_bps"], p["bias_bps"], p["perplexity"], p["is_baseline"]])
    tf = [p for p in pts if not p["is_baseline"]]
    res = {"n_points": len(pts), "with_baselines": {}, "without_baselines": {}, "checkpoint_clustered": {}}
    for xk in ("l1_mean", "l1_median", "l1_iqm", "w1_mean", "l1_mean_floor_units"):
        res["with_baselines"][xk] = spearman_boot([p[xk] if p[xk] is not None else np.nan for p in pts], [p["mean_abs_bps"] if p["mean_abs_bps"] is not None else np.nan for p in pts])
        res["without_baselines"][xk] = spearman_boot([p[xk] if p[xk] is not None else np.nan for p in tf], [p["mean_abs_bps"] if p["mean_abs_bps"] is not None else np.nan for p in tf])
        res["checkpoint_clustered"][xk] = spearman_boot([p[xk] if p[xk] is not None else np.nan for p in tf], [p["mean_abs_bps"] if p["mean_abs_bps"] is not None else np.nan for p in tf], clusters=[f"{p['run']}:{p['step']}" for p in tf])
    (out / "spearman.json").write_text(json.dumps(res, indent=2))
    with open(out / "ranking.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["score", "rho_with_baselines", "rho_without_baselines", "n"])
        for n in SCORE_NAMES:
            r1 = spearman_boot([p["per_score_l1"][n] if p["per_score_l1"][n] is not None else np.nan for p in pts], [p["mean_abs_bps"] if p["mean_abs_bps"] is not None else np.nan for p in pts], n_boot=0)
            r2 = spearman_boot([p["per_score_l1"][n] if p["per_score_l1"][n] is not None else np.nan for p in tf], [p["mean_abs_bps"] if p["mean_abs_bps"] is not None else np.nan for p in tf], n_boot=0)
            w.writerow([n, r1["rho"], r2["rho"], r1["n"]])
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 4.5))
        for p in pts:
            if p["l1_mean"] is None or p["mean_abs_bps"] is None:
                continue
            ax.scatter(p["l1_mean"], p["mean_abs_bps"], marker="s" if p["is_baseline"] else "o", c="k" if p["is_baseline"] else "C0")
            ax.annotate(p["variant"], (p["l1_mean"], p["mean_abs_bps"]), fontsize=6)
        ax.set_xlabel("LOB-Bench aggregate L1 (mean over 23 scores)"); ax.set_ylabel("mean |cost error| (bps)")
        fig.tight_layout(); fig.savefig(out / "scatter.png", dpi=150)
    except Exception as e:  # the figure is optional; the CSV and JSON are the record
        (out / "figure-error.txt").write_text(str(e))
    import hashlib
    (out / "manifest.json").write_text(json.dumps({"files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir() if p.name != "manifest.json"}}, indent=2))
    print(json.dumps(res["with_baselines"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
