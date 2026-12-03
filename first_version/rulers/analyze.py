# Author: Claude Code, 2026-11-21; revised 2026-11-30; reviewed-by: unreviewed; see ATTRIBUTION.md
"""Join the three rulers over the project's simulators and apply the rules of PREREG.md.

Reads this repository's result files (never writes them):
    results/<variant>/manifest.json      which run, step, temperature and context a variant is
    results/<variant>/scores.json        ruler 2, the LOB-Bench distances
    results/<variant>/codelength.json    ruler 1b, bits per message of the code the variant samples from
    results/train/<run>/perplexity.json  ruler 1a, the perplexity training wrote per checkpoint
    results/cost/<variant>.json          ruler 3, the cost errors (exists only once lobfid/cost.py does)
    data/bench/<variant>/.../data_real, data_gen   the exported order books, only for the sensitivity analysis of the
                                         `returns` statistic that PREREG.md's addendum of 2026-11-24 describes

Writes runs/points.csv (one row per simulator), runs/results.json (every statistic PREREG.md names, and the sensitivity block
of its addendum), runs/summary.md (the same as tables) and runs/returns_exact.json (the cache of the exact returns distances, keyed by
the sha256 of each scores.json so that it holds on a clone without the exported books). Run:  ~/venvs/lobfid/bin/python rulers/analyze.py
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import pathlib

import numpy as np
from scipy.stats import spearmanr

HERE = pathlib.Path(__file__).resolve().parent
COURSE = HERE.parent                   # the repository root: results/ and data/bench/ are read from here
BASELINES = ("zi", "zi-opp", "never-refills", "fully-refills")
SPEC_RUN = "run1"                      # the course spec's grid is this run at two temperatures and two contexts
R2_KEYS = ("l1_mean", "l1_mean_floor_units", "l1_median", "l1_iqm", "w1_mean")
RETURNS_LAG, TICK = 100, 100           # as lobbench_runner/custom_scores.py: 100 messages, one tick = 100 price units
SENS_KEYS = ("returns_l1", "returns_tv", "returns_fd_bins", "l1_mean_fixed", "l1_mean_no_returns", "l1_mean_floor_units_fixed")


def _json(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def cost_error(path):
    """Mean absolute cost error and bias in basis points, as lobfid.analysis computes them from results/cost/<variant>.json."""
    m = cost_meta(path)
    return (m["mean_abs_cost_bps"], m["cost_bias_bps"]) if m else (None, None)


def cost_meta(path):
    """Everything the summary needs from one cost file: the pooled figures (every priced moment, tau and rollout), how
    many draws were priced out of how many, the rollouts that fell short of the last tau, the settings the file was
    made with, and its per (bucket, tau) block. None if the file does not exist."""
    if not path.exists():
        return None
    co = _json(path)
    if co is None:
        raise SystemExit(f"{path} exists but cannot be read: is the cost queue still writing it?")
    errs = [cg - cr for m in co["moments"] for tau, cr in m["cost_real"].items() for cg in m["cost_gen"][tau] if cg == cg and cr == cr]
    draws = sum(len(m["cost_gen"][tau]) for m in co["moments"] for tau in m["cost_real"])
    e = np.asarray(errs, float)
    return {"mean_abs_cost_bps": float(np.abs(e).mean()) if len(e) else None, "cost_bias_bps": float(e.mean()) if len(e) else None,
            "cost_n_priced": int(len(e)), "cost_n_draws": int(draws), "cost_rollouts_short": co.get("rollouts_that_did_not_reach_max_tau"),
            "settings": {k: co.get(k) for k in ("test_date", "n_moments", "tau_grid", "R", "seed")}, "by_bucket_tau": co.get("summary", {})}


def _returns(dirpath):
    """Mid-price change in ticks over 100 messages within each exported sequence: the values the `returns` score hands to LOB-Bench."""
    import pandas as pd
    out = []
    for f in sorted(pathlib.Path(dirpath).glob("*orderbook*.csv")):
        b = pd.read_csv(f, header=None, usecols=[0, 2]).to_numpy(float)
        mid = (b[:, 0] + b[:, 1]) / 2.0
        if len(mid) > RETURNS_LAG:
            out.append((mid[RETURNS_LAG:] - mid[:-RETURNS_LAG]) / TICK)
    return np.concatenate(out) if out else np.zeros(0)


def returns_exact(real_dir, gen_dir):
    """The L1 distance of the `returns` statistic with every value that occurs as its own group (half the summed absolute difference
    of the shares), and the number of bins numpy's Freedman-Diaconis rule gives the pooled sample. One bin means the stored score
    collapsed: LOB-Bench then puts both samples in a single group and their distance is zero whatever they look like."""
    r, g = _returns(real_dir), _returns(gen_dir)
    if not len(r) or not len(g):
        return None
    both = np.concatenate([r, g])
    keys, inv = np.unique(both, return_inverse=True)
    pr = np.bincount(inv[:len(r)], minlength=len(keys)) / len(r)
    pg = np.bincount(inv[len(r):], minlength=len(keys)) / len(g)
    return {"tv": float(0.5 * np.abs(pr - pg).sum()), "fd_bins": int(len(np.histogram_bin_edges(both, bins="fd")) - 1),
            "n_real": int(len(r)), "n_gen": int(len(g)), "share_zero_real": float(np.mean(r == 0)), "share_zero_gen": float(np.mean(g == 0))}


def spread_summary(dirpath):
    """Share of exported book rows whose spread is one tick, and the mean spread in ticks. Exploratory (added 2026-11-24)."""
    import pandas as pd
    sp = [(b[:, 0] - b[:, 1]) / TICK for b in (pd.read_csv(f, header=None, usecols=[0, 2]).to_numpy(float)
                                               for f in sorted(pathlib.Path(dirpath).glob("*orderbook*.csv")))]
    if not sp:
        return None
    sp = np.concatenate(sp)
    return {"spread_one_tick_share": float(np.mean(sp == 1)), "spread_mean_ticks": float(sp.mean()), "spread_rows": int(len(sp))}


def returns_table(course, cache_path, refresh=False):
    """returns_exact for every scored simulator and for the ten real-against-real day pairs of the noise floor. Cached by the
    sha256 of each scores.json: reading 400 files per simulator takes a few seconds, and the exported books under data/bench/
    are not committed, so on a clone the cache is the only source."""
    res = course / "results"
    cache = {} if refresh else (_json(cache_path) or {})
    out = {"simulators": {}, "floor_pairs": {}, "real_spread": cache.get("real_spread")}
    for kind, paths in (("simulators", sorted(res.glob("*/scores.json"))), ("floor_pairs", sorted(res.glob("floor/pairs/*/scores.json")))):
        for sp in paths:
            sc = _json(sp)
            if not sc or sc.get("degenerate") or "returns" not in sc.get("scores", {}) or not sc.get("gen_dir"):
                continue
            name, stamp = sp.parent.name, hashlib.sha256(sp.read_bytes()).hexdigest()
            old = cache.get(kind, {}).get(name)
            if old and old.get("scores_sha256") == stamp and (kind == "floor_pairs" or "spread_one_tick_share" in old):
                out[kind][name] = old
                continue
            ex = returns_exact(sc["real_dir"], sc["gen_dir"])
            if ex is not None:
                out[kind][name] = {**ex, "stored_l1": sc["scores"]["returns"]["l1"], "scores_sha256": stamp}
                if kind == "simulators":
                    out[kind][name].update(spread_summary(sc["gen_dir"]) or {})
                    if out["real_spread"] is None:
                        out["real_spread"] = spread_summary(sc["real_dir"])
    tv = [v["tv"] for v in out["floor_pairs"].values()]
    out["floor_exact"] = {"n_pairs": len(tv), "median": float(np.median(tv)) if tv else None, "min": min(tv) if tv else None, "max": max(tv) if tv else None,
                          "n_pairs_collapsed": sum(v["fd_bins"] == 1 for v in out["floor_pairs"].values())}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(out, indent=1) + "\n")
    return out


def floor_reference(course, rt=None):
    """Mean L1 of each real-against-real day pair of the noise floor: the distance two real days have from each other. A reference
    for reading ruler 2, not a ruler. With rt, also with each pair's `returns` score replaced by its exact distance."""
    stored, fixed = [], []
    for sp in sorted((course / "results" / "floor" / "pairs").glob("*/scores.json")):
        sc = _json(sp)
        if not sc or sc.get("degenerate"):
            continue
        m, n = sc["aggregate"]["l1_mean"], len(sc["scores"])
        stored.append(m)
        ex = (rt or {}).get("floor_pairs", {}).get(sp.parent.name)
        if ex is not None:
            fixed.append(m + (ex["tv"] - sc["scores"]["returns"]["l1"]) / n)
    d = lambda v: {"n_pairs": len(v), "median": float(np.median(v)) if v else None, "min": min(v) if v else None, "max": max(v) if v else None}
    bd = (_json(course / "results" / "floor" / "between-day.json") or {}).get("scores", {})
    return {"l1_mean": d(stored), "l1_mean_fixed": d(fixed), "per_statistic_l1_median": {k: v.get("l1_median") for k, v in bd.items()}}


def add_sensitivity(p, sc, rt):
    """The same aggregate with the collapsed `returns` score repaired (its exact distance put in its place) and with it left out."""
    p.update({k: None for k in SENS_KEYS})
    ex = rt["simulators"].get(p["variant"])
    if ex is None or p["l1_mean"] is None:
        return
    n, stored = len(sc["scores"]), sc["scores"]["returns"]["l1"]
    p["returns_l1"], p["returns_tv"], p["returns_fd_bins"] = stored, ex["tv"], ex["fd_bins"]
    p["l1_mean_fixed"] = p["l1_mean"] + (ex["tv"] - stored) / n
    p["l1_mean_no_returns"] = (p["l1_mean"] * n - stored) / (n - 1)
    fu, fmed = sc["scores"]["returns"].get("l1_floor_units"), rt["floor_exact"]["median"]
    if p.get("l1_mean_floor_units") is not None and fu is not None and fmed:
        p["l1_mean_floor_units_fixed"] = p["l1_mean_floor_units"] + (ex["tv"] / fmed - fu) / n


def load_points(course=COURSE, rt=None):
    res = course / "results"
    pts = []
    for mp in sorted(res.glob("*/manifest.json")):
        name = mp.parent.name
        man = _json(mp) or {}
        var = man.get("variant")
        is_tf = isinstance(var, dict) and bool(var.get("checkpoint")) and "run" in var
        if not is_tf and name not in BASELINES:
            continue
        if is_tf and man.get("n_rollouts", 0) < 200:
            continue                    # a loop check on a few windows is not a variant
        sc = _json(mp.parent / "scores.json")
        if sc is None or "aggregate" not in sc:
            continue
        # a bracket generates no messages: LOB-Bench has nothing to score and the stored 1.0 is a placeholder, never a distance
        placeholder = bool(sc.get("degenerate"))
        p = {"variant": name, "is_baseline": not is_tf, "lobbench_placeholder": placeholder,
             **{k: None if placeholder else sc["aggregate"].get(k) for k in R2_KEYS}}
        p["stats_l1"] = {} if placeholder else {k: v.get("l1") for k, v in sc.get("scores", {}).items()}
        ex = (rt or {}).get("simulators", {}).get(name) or {}
        p["spread_one_tick_share"], p["spread_mean_ticks"] = ex.get("spread_one_tick_share"), ex.get("spread_mean_ticks")
        cm = cost_meta(res / "cost" / f"{name}.json") or {}
        p["mean_abs_cost_bps"], p["cost_bias_bps"] = cm.get("mean_abs_cost_bps"), cm.get("cost_bias_bps")
        p["cost_n_priced"], p["cost_n_draws"], p["cost_rollouts_short"] = cm.get("cost_n_priced"), cm.get("cost_n_draws"), cm.get("cost_rollouts_short")
        p["cost_settings"], p["cost_by_bucket_tau"] = cm.get("settings"), cm.get("by_bucket_tau")
        if rt is not None:
            add_sensitivity(p, sc, rt)
        if is_tf:
            p.update(run=var["run"], step=int(var["step"]), temperature=float(var["temperature"]), context=int(var["context_messages"]),
                     no_prefix=bool(var.get("no_prefix")), invalid_rate=None)
            fl = _json(mp.parent / "failures.json")
            if fl:
                p["invalid_rate"] = fl.get("invalid_rate")
            pj = _json(res / "train" / var["run"] / "perplexity.json") or {}
            ppl = pj.get(str(var["step"]), {}).get("per_message")
            p["bits_1a"] = math.log2(ppl) if ppl else None
            cl = _json(mp.parent / "codelength.json")
            for role in ("val", "test"):
                d = next((d for d in (cl or {}).get("days", {}).values() if d.get("role") == role), None)
                p[f"bits_1b_{role}"] = d["last_message"]["bits_per_message"] if d else None
                p[f"bits_1b_{role}_se"] = d["last_message"]["se_bits_per_message"] if d else None
            p["check_vs_training"] = (cl or {}).get("check_against_training", None) and cl["check_against_training"]["relative_difference"]
        pts.append(p)
    return pts


def spearman_boot(x, y, clusters=None, n_boot=1000, seed=20261121):
    """Spearman rho and a 95 % percentile bootstrap interval; with clusters, whole clusters are resampled."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    if len(x) < 4 or len(np.unique(x)) < 2 or len(np.unique(y)) < 2:
        return {"rho": None, "ci95": None, "n": int(len(x))}
    rho = float(spearmanr(x, y).statistic)
    rng = np.random.default_rng(seed)
    groups = None
    if clusters is not None:
        cl = np.asarray(clusters)[ok]
        groups = [np.nonzero(cl == u)[0] for u in np.unique(cl)]
    rhos = []
    for _ in range(n_boot):
        if groups is None:
            i = rng.integers(0, len(x), len(x))
        else:
            i = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        if len(np.unique(x[i])) > 1 and len(np.unique(y[i])) > 1:
            rhos.append(spearmanr(x[i], y[i]).statistic)
    ci = [float(np.percentile(rhos, 2.5)), float(np.percentile(rhos, 97.5))] if rhos else None
    return {"rho": rho, "ci95": ci, "n": int(len(x)), "n_clusters": None if groups is None else len(groups), "n_boot_valid": len(rhos)}


def _col(pts, key):
    return [np.nan if p.get(key) is None else p[key] for p in pts]


def _four_ways(tf, spec, xk, yk):
    """The four populations of PREREG.md for one pair of columns."""
    cl_all = [f"{p['run']}:{p['step']}" for p in tf]
    cl_spec = [f"{p['run']}:{p['step']}" for p in spec]
    return {"x": xk, "y": yk,
            "all_transformer_variants": spearman_boot(_col(tf, xk), _col(tf, yk)),
            "all_transformer_variants_checkpoint_clustered": spearman_boot(_col(tf, xk), _col(tf, yk), clusters=cl_all),
            "spec_grid_only": spearman_boot(_col(spec, xk), _col(spec, yk)),
            "spec_grid_only_checkpoint_clustered": spearman_boot(_col(spec, xk), _col(spec, yk), clusters=cl_spec)}


def _temperature_pairs(spec, l1_key):
    """Pairs in the spec grid that differ only in temperature: the sign of the change in bits and in the LOB-Bench column."""
    by = {}
    for p in spec:
        by.setdefault((p["step"], p["context"]), {})[p["temperature"]] = p
    temp = []
    for (step, ctx), d in sorted(by.items()):
        if 0.8 in d and 1.0 in d and None not in (d[0.8]["bits_1b_val"], d[1.0]["bits_1b_val"], d[0.8].get(l1_key), d[1.0].get(l1_key)):
            db = d[0.8]["bits_1b_val"] - d[1.0]["bits_1b_val"]
            dl = d[0.8][l1_key] - d[1.0][l1_key]
            temp.append({"step": step, "context": ctx, "bits_T0.8_minus_T1.0": db, "l1_T0.8_minus_T1.0": dl, "same_direction": bool((db > 0) == (dl > 0))})
    return {"l1_column": l1_key, "pairs": temp, "n": len(temp), "n_same_direction": sum(t["same_direction"] for t in temp),
            "n_bits_higher_at_0.8": sum(t["bits_T0.8_minus_T1.0"] > 0 for t in temp),
            "n_l1_higher_at_0.8": sum(t["l1_T0.8_minus_T1.0"] > 0 for t in temp)}


def _seed_noise(tf, keys):
    """seed2 against run1 at the same step, temperature 1.0, context 100: the difference of each column, and the largest."""
    pick = lambda run: {p["step"]: p for p in tf if p["run"] == run and p["temperature"] == 1.0 and p["context"] == 100 and not p["no_prefix"]}
    a, b = pick(SPEC_RUN), pick("seed2")
    noise = {"pairs": []}
    for step in sorted(set(a) & set(b)):
        row = {"step": step}
        for k in keys:
            row[k] = None if a[step].get(k) is None or b[step].get(k) is None else b[step][k] - a[step][k]
        noise["pairs"].append(row)
    for k in keys:
        v = [abs(r[k]) for r in noise["pairs"] if r[k] is not None]
        noise[f"max_abs_{k}"] = max(v) if v else None
    return noise


def _rho(sel, xk, yk):
    x, y = np.asarray(_col(sel, xk), float), np.asarray(_col(sel, yk), float)
    ok = ~(np.isnan(x) | np.isnan(y))
    if ok.sum() < 4 or len(np.unique(x[ok])) < 2 or len(np.unique(y[ok])) < 2:
        return None
    return float(spearmanr(x[ok], y[ok]).statistic)


def _exploratory(pts, tf, floor, with_repaired, real_spread=None):
    """Looked at after the scores were seen and not in PREREG.md's list: is the correlation one run's doing, what happens
    inside a run, and where the baselines sit among the transformer variants. No intervals: these are descriptions."""
    cols = ["l1_mean"] + (["l1_mean_fixed"] if with_repaired else [])
    runs = sorted({p["run"] for p in tf})
    out = {"label": "exploratory, looked at after the scores were seen", "leave_one_run_out": {}, "within_run": {}, "baselines": {}}
    for yk in cols:
        out["leave_one_run_out"][yk] = {run: {"n": sum(p["run"] != run for p in tf), "rho": _rho([p for p in tf if p["run"] != run], "bits_1b_val", yk)} for run in runs}
        out["within_run"][yk] = {}
        for run in runs:
            sel = sorted([p for p in tf if p["run"] == run and p["temperature"] == 1.0 and p["context"] == 100], key=lambda p: p["step"])
            out["within_run"][yk][run] = {"steps": [p["step"] for p in sel], "bits_1b_val": [p.get("bits_1b_val") for p in sel], "l1": [p.get(yk) for p in sel],
                                          "rho": _rho(sel, "bits_1b_val", yk)}
        vals = [p[yk] for p in tf if p.get(yk) is not None]
        fr = (floor or {}).get(yk) or {}
        best = min((p for p in tf if p.get(yk) is not None), key=lambda p: p[yk], default=None)
        b = {"n_variants": len(vals), "variant_min": min(vals) if vals else None, "variant_max": max(vals) if vals else None,
             "best_variant": None if best is None else best["variant"],
             "n_variants_within_real_against_real_range": sum(v <= fr["max"] for v in vals) if fr.get("n_pairs") else None}
        for name in ("zi", "zi-opp"):
            z = next((p for p in pts if p["variant"] == name and p.get(yk) is not None), None)
            if z is not None:
                b[name] = {"l1": z[yk], "n_variants_closer_to_real": sum(v < z[yk] for v in vals)}
        out["baselines"][yk] = b
    names = sorted({k for p in tf for k in p.get("stats_l1", {})})
    fmed = (floor or {}).get("per_statistic_l1_median", {})
    per = {}
    for k in names:
        for p in tf:
            p["_s"] = p["stats_l1"].get(k)
        v = [p["_s"] for p in tf if p["_s"] is not None]
        per[k] = {"rho_with_mean_l1": _rho(tf, "_s", "l1_mean"), "rho_with_bits_1b": _rho(tf, "bits_1b_val", "_s"), "min": min(v) if v else None,
                  "max": max(v) if v else None, "real_against_real_median": fmed.get(k),
                  **{name: next((q["stats_l1"].get(k) for q in pts if q["variant"] == name), None) for name in ("zi", "zi-opp")}}
    for p in tf:
        p.pop("_s", None)
    out["per_statistic"] = per
    one = [p["spread_one_tick_share"] for p in tf if p.get("spread_one_tick_share") is not None]
    out["spread"] = {"real": real_spread, "n_variants": len(one), "one_tick_share_min": min(one) if one else None, "one_tick_share_max": max(one) if one else None,
                     "rho_one_tick_share_with_mean_l1": _rho(tf, "spread_one_tick_share", "l1_mean"),
                     "rho_one_tick_share_with_bits_1b": _rho(tf, "bits_1b_val", "spread_one_tick_share"),
                     **{name: next((q.get("spread_one_tick_share") for q in pts if q["variant"] == name), None) for name in ("zi", "zi-opp")}}
    return out


def cost_settings(pts):
    """The one set of settings every cost file was made with. Files made with different moments, R, seed, day or tau
    grid are never pooled: the analysis stops and names them."""
    seen = {}
    for p in pts:
        st = p.get("cost_settings")
        if not st:
            continue
        key = tuple(sorted((k, json.dumps(v)) for k, v in st.items() if not (p["variant"] in ("never-refills", "fully-refills") and k in ("R", "seed"))))
        seen.setdefault(key, []).append(p["variant"])
    common = {}
    for key in seen:
        for k, v in key:
            common.setdefault(k, set()).add(v)
    clash = {k: sorted(v) for k, v in common.items() if len(v) > 1}
    if clash:
        raise SystemExit(f"cost files made with different settings, not pooled: {clash}; groups: {list(seen.values())}")
    return {k: json.loads(next(iter(v))) for k, v in common.items()}


def analyse(pts, rt=None, floor=None):
    tf = [p for p in pts if not p["is_baseline"]]
    spec = [p for p in tf if p["run"] == SPEC_RUN]
    out = {"n_simulators": len(pts), "n_with_lobbench_distance": sum(p["l1_mean"] is not None for p in pts), "n_transformer_variants": len(tf),
           "n_spec_grid": len(spec), "runs": sorted({p["run"] for p in tf}), "has_cost": sum(p["mean_abs_cost_bps"] is not None for p in pts),
           "cost_settings": cost_settings(pts),
           "cost_rollouts_short_of_max_tau": sum(p.get("cost_rollouts_short") or 0 for p in pts)}
    pairs = {"bits_1b_vs_lobbench": ("bits_1b_val", "l1_mean"), "bits_1b_vs_cost": ("bits_1b_val", "mean_abs_cost_bps"),
             "lobbench_vs_cost": ("l1_mean", "mean_abs_cost_bps"), "bits_1a_vs_lobbench": ("bits_1a", "l1_mean"),
             "bits_1b_test_vs_lobbench": ("bits_1b_test", "l1_mean")}
    out["correlations"] = {label: _four_ways(tf, spec, xk, yk) for label, (xk, yk) in pairs.items()}
    out["correlations"]["lobbench_vs_cost"]["with_baselines"] = spearman_boot(_col(pts, "l1_mean"), _col(pts, "mean_abs_cost_bps"))
    out["temperature_pairs"] = _temperature_pairs(spec, "l1_mean")
    out["seed_noise"] = _seed_noise(tf, ("bits_1b_val", "l1_mean", "mean_abs_cost_bps"))
    out["real_against_real"] = floor
    chk = [p["check_vs_training"] for p in tf if p.get("check_vs_training") is not None]
    out["codelength_check_against_training"] = {"n": len(chk), "max_relative_difference": max(chk) if chk else None}
    if rt is not None:
        # Added 2026-11-24, after scores had been read (PREREG.md, addendum). Nothing above this line uses it.
        sens = {"label": "added after the scores were seen", "floor_exact": rt["floor_exact"],
                "collapsed": sorted(p["variant"] for p in pts if p.get("returns_fd_bins") == 1), "correlations": {}}
        for tag, col in (("returns_repaired", "l1_mean_fixed"), ("returns_left_out", "l1_mean_no_returns")):
            c = {"bits_1b_vs_lobbench": _four_ways(tf, spec, "bits_1b_val", col), "bits_1a_vs_lobbench": _four_ways(tf, spec, "bits_1a", col),
                 "lobbench_vs_cost": _four_ways(tf, spec, col, "mean_abs_cost_bps")}
            c["lobbench_vs_cost"]["with_baselines"] = spearman_boot(_col(pts, col), _col(pts, "mean_abs_cost_bps"))
            sens["correlations"][tag] = c
        sens["temperature_pairs_returns_repaired"] = _temperature_pairs(spec, "l1_mean_fixed")
        sens["seed_noise_returns_repaired"] = _seed_noise(tf, ("l1_mean_fixed",))
        out["sensitivity_returns"] = sens
    out["exploratory"] = _exploratory(pts, tf, floor, rt is not None, (rt or {}).get("real_spread"))
    return out


def _f(v, nd=3):
    return "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{nd}f}"


BUCKET_NAMES = {"0": "≤ 50 %", "1": "50–100 %", "2": "> 100 %"}


def cost_table(pts):
    """SPEC §13.2: the error per size bucket and tau, each number beside the brackets and the zero-intelligence tables."""
    with_cost = [p for p in pts if p.get("cost_by_bucket_tau")]
    if not with_cost:
        return []
    taus = sorted({k.split("_tau")[1] for p in with_cost for k in p["cost_by_bucket_tau"]}, key=float)
    n_mom = {b: max((v["n_moments"] for p in with_cost for k, v in p["cost_by_bucket_tau"].items() if k.startswith(f"bucket{b}_")), default=0) for b in "012"}
    buckets = [b for b in "012" if n_mom[b] > 0]
    L = ["", "## Cost error by size bucket and tau (mean absolute error, bps; bias in brackets)", "",
         "Size bucket = the real order's size over the resting level-1 queue just before it. Moments per bucket: "
         + "; ".join(f"{BUCKET_NAMES[b]}: {n_mom[b]}" for b in "012") + ". A bucket with no moment is reported as empty, never merged.", "",
         "| Simulator | " + " | ".join(f"{BUCKET_NAMES[b]}, tau {t} s" for b in buckets for t in taus) + " |",
         "|---|" + "---:|" * (len(buckets) * len(taus))]
    order = sorted(with_cost, key=lambda p: (not p["is_baseline"], p["variant"] not in ("never-refills", "fully-refills"), p.get("run", ""),
                                             p.get("step", 0), p.get("temperature", 0), p.get("context", 0)))
    for p in order:
        cells = []
        for b in buckets:
            for t in taus:
                c = p["cost_by_bucket_tau"].get(f"bucket{b}_tau{t}") or {}
                cells.append("n/a" if c.get("mean_abs_bps") is None else f"{c['mean_abs_bps']:.2f} ({c['bias_bps']:+.2f})")
        L.append(f"| `{p['variant']}` | " + " | ".join(cells) + " |")
    return L


def summary_md(pts, res):
    L = ["# The three rulers, as measured", "",
         "Made by `rulers/analyze.py` from the result files under `results/`. The rules are in `PREREG.md`.", "",
         f"Simulators: {res['n_simulators']} ({res['n_transformer_variants']} transformer variants from runs "
         f"{', '.join(res['runs']) or 'none'}; {res['n_spec_grid']} in the course spec's grid). With a LOB-Bench distance: {res['n_with_lobbench_distance']} "
         "(the two brackets generate no messages, so LOB-Bench has nothing to score; their stored 1.0 is a placeholder and is shown as n/a). "
         f"With a cost figure: {res['has_cost']}.", ""]
    if any(json.loads(q.read_text()).get("returns_repair") for q in (HERE.parent / "results").glob("*/scores.json")):
        L += ["**The `returns` repair (2026-12-01, Charlie's decision, made after the scores were seen).** The score files now carry `returns` "
              "scored as a discrete statistic (`rulers/returns_fix/`); each changed file keeps its original as `scores.before-returns-fix.json`. "
              "Every column below, including those labelled \"as registered\" or \"as stored\", is computed on the repaired files, so the "
              "\"repaired\" columns now repeat them. The registered test computed on the files as they stood at registration is in "
              "`runs/before-returns-fix/summary.md` and is quoted as the registered result.", ""]
    cs = res.get("cost_settings") or {}
    if res["has_cost"]:
        L += [f"Cost figures: test day {cs.get('test_date')}, {cs.get('n_moments')} moments, tau {cs.get('tau_grid')} s, R = {cs.get('R')} rollouts per moment, "
              f"seed {cs.get('seed')}; the figure is the mean absolute error, cost_sim − cost_real in bps of the arrival mid, over every priced moment, "
              f"tau and rollout (bias = the signed mean). The two brackets are deterministic and are priced once per moment. "
              f"Rollouts that fell short of the last tau: {res['cost_rollouts_short_of_max_tau']}.", ""]
        short = sorted(((p["cost_rollouts_short"], p["variant"], p["cost_n_priced"], p["cost_n_draws"]) for p in pts if p.get("cost_rollouts_short")),
                       reverse=True)
        if short:                                   # added 2026-12-01, after the cost figures were seen; it changes no number
            L += ["Not comparable as filed (independent check of 2026-12-01): " + "; ".join(
                      f"`{v}` {k} rollouts stopped before the last tau ({n} of {d} draws priced)" for k, v, n, d in short)
                  + ". A stopped rollout is priced on its last generated row and an unpriced draw is left out, so these simulators' figures "
                  "hold fewer 60 s draws than the others' (or none), and 60 s is the horizon with the largest errors. Their cost figure, and "
                  "any ranking or correlation that includes them, carries this caveat. `docs/SPEC.md` S-10 asked for this count to be 0.", ""]
    L += ["## Points", "",
          "| Simulator | Bits per message (1b, validation) | Bits (1a, checkpoint) | LOB-Bench mean L1 | In floor units | Mean abs. cost error (bps) | Cost bias (bps) | Draws priced | Invalid samples |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    order = sorted(pts, key=lambda p: (p["is_baseline"], p.get("run", ""), p.get("step", 0), p.get("temperature", 0), p.get("context", 0)))
    for p in order:
        drawn = "n/a" if not p.get("cost_n_draws") else f"{p['cost_n_priced']} of {p['cost_n_draws']}"
        L.append(f"| `{p['variant']}` | {_f(p.get('bits_1b_val'))} | {_f(p.get('bits_1a'))} | {_f(p['l1_mean'], 4)} | {_f(p['l1_mean_floor_units'], 2)} | "
                 f"{_f(p['mean_abs_cost_bps'], 2)} | {_f(p.get('cost_bias_bps'), 2)} | {drawn} | "
                 f"{_f(None if p.get('invalid_rate') is None else 100 * p['invalid_rate'], 2)}{'' if p.get('invalid_rate') is None else ' %'} |")
    fr = (res.get("real_against_real") or {}).get("l1_mean")
    if fr and fr["n_pairs"]:
        L += ["", f"For reading the LOB-Bench column: two real days differ from each other by a mean L1 of {_f(fr['median'], 4)} (median of the "
              f"{fr['n_pairs']} day pairs of the noise floor; from {_f(fr['min'], 4)} to {_f(fr['max'], 4)})."]
    L += ["", "## Rank correlations (Spearman, 95 % bootstrap interval)", "",
          "| Pair | Population | rho | Interval | Points | Clusters |", "|---|---|---:|---|---:|---:|"]
    names = {"bits_1b_vs_lobbench": "bits (1b) against LOB-Bench", "bits_1b_vs_cost": "bits (1b) against cost error",
             "lobbench_vs_cost": "LOB-Bench against cost error", "bits_1a_vs_lobbench": "bits (1a) against LOB-Bench",
             "bits_1b_test_vs_lobbench": "bits (1b, test day; secondary) against LOB-Bench"}
    pops = {"all_transformer_variants": "all transformer variants", "all_transformer_variants_checkpoint_clustered": "all, checkpoints resampled whole",
            "spec_grid_only": "spec grid", "spec_grid_only_checkpoint_clustered": "spec grid, checkpoints resampled whole", "with_baselines": "with baselines"}
    def rows(corr, suffix="", skip_empty=False):
        r = []
        for label, d in corr.items():
            for pop, title in pops.items():
                c = d.get(pop)
                if c is None or (skip_empty and c["n"] == 0):
                    continue
                ci = "n/a" if not c.get("ci95") else f"{c['ci95'][0]:+.2f} to {c['ci95'][1]:+.2f}"
                r.append(f"| {names[label]}{suffix} | {title} | {'n/a' if c['rho'] is None else format(c['rho'], '+.2f')} | {ci} | {c['n']} | {c.get('n_clusters') or ''} |")
        return r
    L += rows(res["correlations"])
    L += ["", "\"With baselines\" adds the two zero-intelligence tables to the transformer variants; the brackets have no LOB-Bench distance and enter no correlation."]
    if res["has_cost"]:
        L += cost_table(pts)
    t = res["temperature_pairs"]
    L += ["", "## Temperature 0.8 against 1.0 (pairs of the spec grid that differ in nothing else)", "",
          f"Pairs: {t['n']}. Bits per message higher at 0.8 in {t['n_bits_higher_at_0.8']}; LOB-Bench distance higher at 0.8 in {t['n_l1_higher_at_0.8']}; "
          f"the two rulers move in the same direction in {t['n_same_direction']}.", "",
          "| Step | Context | Bits, 0.8 minus 1.0 | LOB-Bench L1, 0.8 minus 1.0 |", "|---:|---:|---:|---:|"]
    L += [f"| {r['step']} | {r['context']} | {r['bits_T0.8_minus_T1.0']:+.3f} | {r['l1_T0.8_minus_T1.0']:+.4f} |" for r in t["pairs"]]
    n = res["seed_noise"]
    L += ["", "## Seed noise (`seed2` minus `run1`, temperature 1.0, context 100)", "",
          "| Step | Bits (1b) | LOB-Bench L1 | Cost error (bps) |", "|---:|---:|---:|---:|"]
    L += [f"| {r['step']} | {_f(r['bits_1b_val'])} | {_f(r['l1_mean'], 4)} | {_f(r['mean_abs_cost_bps'], 2)} |" for r in n["pairs"]]
    L += ["", f"Largest absolute difference: bits {_f(n['max_abs_bits_1b_val'])}, LOB-Bench L1 {_f(n['max_abs_l1_mean'], 4)}, cost {_f(n['max_abs_mean_abs_cost_bps'], 2)}.", ""]
    c = res["codelength_check_against_training"]
    L += [f"Check of the codelength code against the training code: {c['n']} variants at the trained context, largest relative difference "
          f"{'n/a' if c['max_relative_difference'] is None else format(c['max_relative_difference'], '.1e')}.", ""]
    sens = res.get("sensitivity_returns")
    if sens:
        fe = sens["floor_exact"]
        L += ["## Sensitivity: the `returns` statistic (added 2026-11-24, after the scores were seen)", "",
              "Not part of the registered analysis above; see the addendum in `PREREG.md`. LOB-Bench bins a continuous statistic with numpy's "
              "Freedman-Diaconis rule on the pooled real and generated values. When the interquartile range of the pooled values is zero the "
              "rule gives one bin, both samples fall in one group and the stored L1 is about zero whatever the samples look like. For the "
              "project's `returns` statistic (mid-price change in ticks over 100 messages, mostly exactly zero) that happens for the simulators "
              "below, and for " + f"{fe['n_pairs_collapsed']} of the {fe['n_pairs']} real-against-real day pairs that define its noise floor. "
              "\"Exact\" is the same L1 with every value that occurs as its own group; where the rule did give bins, exact and stored agree.", "",
              f"Real against real, exact: median {_f(fe['median'], 4)}, from {_f(fe['min'], 4)} to {_f(fe['max'], 4)} over {fe['n_pairs']} day pairs "
              "(the stored floor median is 0.00005).", "",
              "| Simulator | Bins the rule gave | `returns` L1 as stored | Exact | Mean L1 as registered | Mean L1, `returns` repaired | Mean L1 without `returns` | Floor units as stored | Floor units, repaired |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for p in order:
            if p.get("returns_tv") is None:
                continue
            L.append(f"| `{p['variant']}` | {p['returns_fd_bins']} | {_f(p['returns_l1'], 5)} | {_f(p['returns_tv'], 4)} | {_f(p['l1_mean'], 4)} | {_f(p['l1_mean_fixed'], 4)} | "
                     f"{_f(p['l1_mean_no_returns'], 4)} | {_f(p['l1_mean_floor_units'], 2)} | {_f(p['l1_mean_floor_units_fixed'], 2)} |")
        agree = [abs(p["returns_tv"] - p["returns_l1"]) for p in pts if p.get("returns_tv") is not None and p["returns_fd_bins"] > 1]
        L += ["", f"Simulators whose stored score collapsed: {len(sens['collapsed'])} ({', '.join('`' + v + '`' for v in sens['collapsed']) or 'none'}). "
              f"Among the other {len(agree)}, the largest difference between exact and stored is {max(agree) if agree else float('nan'):.1e}.", "",
              "| Pair | Population | rho | Interval | Points | Clusters |", "|---|---|---:|---|---:|---:|"]
        L += rows(sens["correlations"]["returns_repaired"], ", `returns` repaired", skip_empty=True)
        L += rows(sens["correlations"]["returns_left_out"], ", `returns` left out", skip_empty=True)
        t2 = sens["temperature_pairs_returns_repaired"]
        L += ["", f"Temperature pairs with `returns` repaired: {t2['n']}; LOB-Bench distance higher at 0.8 in {t2['n_l1_higher_at_0.8']}; the two rulers move in the "
              f"same direction in {t2['n_same_direction']}. Seed noise of the repaired mean L1: {_f(sens['seed_noise_returns_repaired'].get('max_abs_l1_mean_fixed'), 4)}.", ""]
    ex = res.get("exploratory")
    if ex:
        title = {"l1_mean": "as registered", "l1_mean_fixed": "`returns` repaired"}
        L += ["## Exploratory (not in the list of `PREREG.md`; looked at 2026-11-24, after the scores were seen)", "",
              "Descriptions without intervals. Every run except the seed pair is one training run.", "",
              "Rank correlation of bits (1b) with the LOB-Bench mean L1 when one training run is left out:", "",
              "| Run left out | Variants left | rho, score as registered |" + (" rho, `returns` repaired |" if "l1_mean_fixed" in ex["leave_one_run_out"] else ""),
              "|---|---:|---:|" + ("---:|" if "l1_mean_fixed" in ex["leave_one_run_out"] else "")]
        for run, d in ex["leave_one_run_out"]["l1_mean"].items():
            extra = ""
            if "l1_mean_fixed" in ex["leave_one_run_out"]:
                r2 = ex["leave_one_run_out"]["l1_mean_fixed"][run]["rho"]
                extra = f" {'n/a' if r2 is None else format(r2, '+.2f')} |"
            L.append(f"| `{run}` | {d['n']} | {'n/a' if d['rho'] is None else format(d['rho'], '+.2f')} |{extra}")
        L += ["", "Inside one training run (temperature 1.0, context 100, checkpoints in order of training step):", "",
              "| Run | Bits (1b) per checkpoint | LOB-Bench mean L1 per checkpoint, as registered | rho over the checkpoints |", "|---|---|---|---:|"]
        for run, d in ex["within_run"]["l1_mean"].items():
            L.append(f"| `{run}` | {', '.join(_f(v) for v in d['bits_1b_val'])} | {', '.join(_f(v, 4) for v in d['l1'])} | {'n/a' if d['rho'] is None else format(d['rho'], '+.2f')} |")
        L += ["", "Where the zero-intelligence baselines sit among the transformer variants:", ""]
        for yk, b in ex["baselines"].items():
            parts = [f"Score {title[yk]}: the {b['n_variants']} variants span {_f(b['variant_min'], 4)} to {_f(b['variant_max'], 4)} (best: `{b['best_variant']}`)"]
            for name in ("zi", "zi-opp"):
                if name in b:
                    parts.append(f"`{name}` is at {_f(b[name]['l1'], 4)} and {b[name]['n_variants_closer_to_real']} variants are closer to real than it")
            if b["n_variants_within_real_against_real_range"] is not None:
                parts.append(f"{b['n_variants_within_real_against_real_range']} variants are no further from the test day than the two most different real days are from each other")
            L.append("- " + "; ".join(parts) + ".")
        sp = ex.get("spread") or {}
        if sp.get("n_variants") and sp.get("real"):
            pc = lambda v: "n/a" if v is None else f"{100 * v:.1f} %"
            L += ["", "The spread in the exported books (share of book rows with a spread of one tick): real test-day windows "
                  f"{pc(sp['real']['spread_one_tick_share'])}; the {sp['n_variants']} transformer variants {pc(sp['one_tick_share_min'])} to {pc(sp['one_tick_share_max'])}; "
                  f"`zi` {pc(sp.get('zi'))}; `zi-opp` {pc(sp.get('zi-opp'))}. Rank correlation of that share with the mean L1: "
                  f"{_f(sp['rho_one_tick_share_with_mean_l1'], 2)}; with bits (1b): {_f(sp['rho_one_tick_share_with_bits_1b'], 2)}."]
        per = ex.get("per_statistic") or {}
        if per:
            L += ["", "Which of the 23 statistics move with the mean (L1 of each statistic over the transformer variants, as stored):", "",
                  "| Statistic | rho with the mean L1 | rho with bits (1b) | Lowest variant | Highest variant | `zi` | `zi-opp` | Real against real, median |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
            for k, d in sorted(per.items(), key=lambda kv: -(kv[1]["rho_with_mean_l1"] if kv[1]["rho_with_mean_l1"] is not None else -9)):
                sg = lambda v: "n/a" if v is None else format(v, "+.2f")
                L.append(f"| `{k}` | {sg(d['rho_with_mean_l1'])} | {sg(d['rho_with_bits_1b'])} | {_f(d['min'])} | {_f(d['max'])} | {_f(d.get('zi'))} | {_f(d.get('zi-opp'))} | {_f(d['real_against_real_median'])} |")
        L.append("")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--course", default=str(COURSE), help="the repository root (default: the parent of this folder)")
    ap.add_argument("--out", default=str(HERE / "runs"))
    ap.add_argument("--refresh-returns", action="store_true", help="recompute the exact returns distances instead of using runs/returns_exact.json")
    a = ap.parse_args(argv)
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rt = returns_table(pathlib.Path(a.course), out / "returns_exact.json", refresh=a.refresh_returns)
    pts = load_points(pathlib.Path(a.course), rt)
    res = analyse(pts, rt, floor_reference(pathlib.Path(a.course), rt))
    cols = ["variant", "is_baseline", "run", "step", "temperature", "context", "no_prefix", "bits_1b_val", "bits_1b_val_se", "bits_1b_test", "bits_1a",
            *R2_KEYS, "mean_abs_cost_bps", "cost_bias_bps", "cost_n_priced", "cost_n_draws", "invalid_rate", *SENS_KEYS, "spread_one_tick_share", "spread_mean_ticks"]
    with open(out / "points.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        for p in pts:
            w.writerow([p.get(c, "") if p.get(c) is not None else "" for c in cols])
    (out / "results.json").write_text(json.dumps(res, indent=2) + "\n")
    (out / "summary.md").write_text(summary_md(pts, res))
    with open(out / "cost_by_bucket_tau.csv", "w", newline="") as f:          # SPEC §13.2: one row per (simulator, bucket, tau)
        w = csv.writer(f)
        w.writerow(["variant", "is_baseline", "bucket", "tau_s", "n_moments", "n_priced", "mean_abs_bps", "bias_bps", "partial_fill_fraction",
                    "q05_bps", "q25_bps", "q50_bps", "q75_bps", "q95_bps"])
        for p in pts:
            for k, c in sorted((p.get("cost_by_bucket_tau") or {}).items()):
                b, t = k.split("_tau")
                q = c.get("quantiles_bps") or {}
                w.writerow([p["variant"], p["is_baseline"], b.replace("bucket", ""), t, c["n_moments"], c["n_priced"], c["mean_abs_bps"], c["bias_bps"],
                            c["partial_fill_fraction"], *[q.get(x, q.get(str(x))) for x in (5, 25, 50, 75, 95)]])
    print(f"{res['n_simulators']} simulators, {res['n_transformer_variants']} transformer variants, cost for {res['has_cost']}; wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
