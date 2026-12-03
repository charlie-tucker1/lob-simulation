# Author: Claude Code, 2026-12-01; reviewed-by: unreviewed; see ATTRIBUTION.md
"""EXPLORATORY, added 2026-12-01 after the registered analysis; enters no registered correlation.

A small real-versus-generated classifier on window statistics. For one rollout directory of the flow-matching test
(results/fm-*/), each of its 200 real windows and 200 generated windows (400 messages each, both continuing the same real prefix) becomes a
vector of plain statistics; a ridge-regularised logistic regression is fitted on four fifths of the windows and read
on the held-out fifth. The folds are by window id (id mod 5, never an RNG choice), and the real and the generated
window of one id are always in the same fold, since they continue the same prefix. Reported: held-out accuracy and
area under the ROC curve, mean and spread over the five folds. 0.5 = the classifier cannot tell; 1.0 = it always can.

  python -m lobfid.fm_classifier --names fm-val-ref-seed1 fm-val-fm0-e16-seed1 --out-name 2019-12-30
writes results/fm-classifier/<out-name>.json and manifest.json. CPU only; reads only the exported LOBSTER files."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

from lobfid.pipeline import ROOT, now_pair, sha256_file, write_manifest

LABEL = "EXPLORATORY: added 2026-12-01 after the registered analysis; enters no registered correlation"
COLS = ["time", "event_type", "order_id", "size", "price", "direction"]
FEATURES = ["share_add", "share_cancel", "share_delete", "share_execution", "share_bid_side", "share_dt_zero", "mean_log10_dt", "std_log10_dt", "log10_duration",
            "share_size_100", "share_round_lot", "mean_log_size", "std_log_size", "mean_spread_ticks", "share_spread_one_tick", "abs_mid_change_ticks",
            "std_mid_change_per_10", "mean_touch_imbalance", "std_touch_imbalance", "mean_log_touch_volume", "mean_log_book_volume", "share_add_at_touch",
            "mean_add_depth_ticks", "side_autocorr_lag1", "n_distinct_sizes", "n_distinct_dt"]


def window_features(msg_path, book_path):
    m = pd.read_csv(msg_path, header=None, names=COLS)
    b = pd.read_csv(book_path, header=None).to_numpy(dtype=np.float64)
    n = min(len(m), len(b))
    if n < 20:
        return None
    m, b = m.iloc[:n], b[:n]
    et, size, price, side = (m[c].to_numpy() for c in ("event_type", "size", "price", "direction"))
    dt = np.rint(np.diff(m["time"].to_numpy()) * 1e9)
    pos = dt[dt > 0]
    ask, ask_sz, bid, bid_sz = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    spread = (ask - bid) / 100.0
    mid = (ask + bid) / 200.0
    imb = bid_sz / np.maximum(bid_sz + ask_sz, 1.0)
    adds = np.flatnonzero(et[1:] == 1) + 1                         # depth of an add against the book before it
    ref = np.where(side[adds] == 1, bid[adds - 1], ask[adds - 1])
    depth = np.where(side[adds] == 1, ref - price[adds], price[adds] - ref) / 100.0
    s = (side == 1).astype(float)
    sc = s - s.mean()
    f = [np.mean(et == 1), np.mean(et == 2), np.mean(et == 3), np.mean(et == 4), s.mean(), np.mean(dt == 0),
         np.mean(np.log10(pos)) if len(pos) else 0.0, np.std(np.log10(pos)) if len(pos) else 0.0, np.log10(max(m["time"].iloc[-1] - m["time"].iloc[0], 1e-9)),
         np.mean(size == 100), np.mean(size % 100 == 0), np.mean(np.log(size)), np.std(np.log(size)), spread.mean(), np.mean(spread == 1), abs(mid[-1] - mid[0]),
         np.std(mid[10:] - mid[:-10]), imb.mean(), imb.std(), np.mean(np.log(bid_sz + ask_sz + 1.0)), np.mean(np.log(b[:, 1::2].sum(axis=1) + 1.0)),
         np.mean(depth == 0) if len(depth) else 0.0, np.mean(np.clip(depth, -15, 15)) if len(depth) else 0.0,
         float(np.sum(sc[1:] * sc[:-1]) / max(np.sum(sc * sc), 1e-12)), np.log(len(np.unique(size))), np.log(len(np.unique(dt)))]
    return np.asarray(f, dtype=np.float64)


def fit_logistic(X, y, ridge=1.0, iters=50):
    """Newton steps for ridge-regularised logistic regression; X already standardized, intercept not penalised."""
    A = np.hstack([X, np.ones((len(X), 1))])
    w = np.zeros(A.shape[1])
    R = np.eye(A.shape[1]) * ridge
    R[-1, -1] = 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-np.clip(A @ w, -30, 30)))
        g = A.T @ (p - y) + R @ w
        H = (A * (p * (1 - p))[:, None]).T @ A + R + 1e-9 * np.eye(A.shape[1])
        step = np.linalg.solve(H, g)
        w -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return w


def auc(score, y):
    order = np.argsort(score, kind="stable")
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    for v in np.unique(score):                                     # mid-ranks for ties
        tie = score == v
        if tie.sum() > 1:
            ranks[tie] = ranks[tie].mean()
    n1, n0 = y.sum(), len(y) - y.sum()
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))


def classify(real, gen, ids, folds=5, ridge=1.0):
    """real[n, F], gen[n, F] for the same window ids. Held-out accuracy and AUC per fold; label 1 = generated."""
    accs, aucs, coefs = [], [], []
    for k in range(folds):
        test = (ids % folds) == k
        Xtr = np.vstack([real[~test], gen[~test]]); ytr = np.r_[np.zeros((~test).sum()), np.ones((~test).sum())]
        Xte = np.vstack([real[test], gen[test]]); yte = np.r_[np.zeros(test.sum()), np.ones(test.sum())]
        mu, sd = Xtr.mean(axis=0), Xtr.std(axis=0)
        sd = np.where(sd > 1e-12, sd, 1.0)
        w = fit_logistic((Xtr - mu) / sd, ytr, ridge)
        score = np.hstack([(Xte - mu) / sd, np.ones((len(Xte), 1))]) @ w
        accs.append(float(np.mean((score > 0) == (yte == 1))))
        aucs.append(auc(score, yte))
        coefs.append(w[:-1])
    coef = np.mean(coefs, axis=0)
    top = sorted(zip(FEATURES, coef.tolist()), key=lambda kv: -abs(kv[1]))[:6]
    return {"accuracy_mean": float(np.mean(accs)), "accuracy_by_fold": accs, "auc_mean": float(np.mean(aucs)), "auc_by_fold": aucs,
            "largest_standardized_coefficients": [{"feature": f, "coefficient": c, "sign": "higher in generated" if c > 0 else "higher in real"} for f, c in top]}


def features_for(name, root=ROOT):
    man = json.loads((root / "results" / name / "manifest.json").read_text())
    base = root / "data" / "bench" / name / "INTC" / man["date"]
    real, gen, ids = [], [], []
    for rid in man["windows"]:
        stem = f"INTC_{man['date']}_{{}}_real_id_{rid:05d}"
        r = window_features(base / "data_real" / (stem.format("message") + ".csv"), base / "data_real" / (stem.format("orderbook") + ".csv"))
        g_m = base / "data_gen" / (stem.format("message") + "_gen_id_0.csv")
        g = window_features(g_m, base / "data_gen" / (stem.format("orderbook") + "_gen_id_0.csv")) if g_m.exists() and g_m.stat().st_size else None
        if r is None or g is None:
            continue
        real.append(r); gen.append(g); ids.append(rid)
    return np.asarray(real), np.asarray(gen), np.asarray(ids), man


def main(argv=None):
    ap = argparse.ArgumentParser(description="exploratory: real-versus-generated classifier on window statistics")
    ap.add_argument("--names", nargs="+", required=True, help="results/fm-* directories whose exported windows are read")
    ap.add_argument("--out-name", required=True)
    ap.add_argument("--ridge", type=float, default=1.0)
    a = ap.parse_args(argv)
    out = {"exploratory": LABEL, "features": FEATURES, "ridge": a.ridge, "folds": "window id mod 5; the real and the generated window of one id share a fold",
           "label": "1 = generated; chance = 0.5", "runs": {}}
    for name in a.names:
        real, gen, ids, man = features_for(name)
        res = classify(real, gen, ids, ridge=a.ridge)
        res.update({"n_windows_per_class": int(len(ids)), "date": man["date"], "sim": man["simulator"]["sim"], "seed": man["seeds"]["sampler"],
                    "feature_means": {f: {"real": float(real[:, j].mean()), "generated": float(gen[:, j].mean())} for j, f in enumerate(FEATURES)}})
        out["runs"][name] = res
        print(name, "accuracy", round(res["accuracy_mean"], 4), "auc", round(res["auc_mean"], 4), flush=True)
    d = ROOT / "results" / "fm-classifier"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{a.out_name}.json").write_text(json.dumps(out, indent=1) + "\n")
    man_path = d / "manifest.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {"exploratory": LABEL, "files": {}}
    man["files"][f"{a.out_name}.json"] = sha256_file(d / f"{a.out_name}.json")
    man.update(now_pair())
    write_manifest(man_path, man)
    return 0


if __name__ == "__main__":
    sys.exit(main())
