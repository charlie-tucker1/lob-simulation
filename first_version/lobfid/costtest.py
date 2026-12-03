# Author: Claude Code, 2026-10-27; revised 2026-11-09; revised 2026-11-30; reviewed-by: unreviewed; see ATTRIBUTION.md
"""The execution-cost test driver (directive §13.1–13.2, §13.6; SPEC S-4): moments on the test day, rollouts of the
named simulator from the context up to and including the real order, the second child priced by lobfid.cost.price_child
against the generated book at tau and against the real book at tau (last real row with time <= t0 + tau), error =
cost_sim - cost_real in bps. Imports lobfid.cost (T4) and lobfid.brackets. Every number here is a measurement.

Revised 2026-11-30: the transformer rollouts of all moments advance in one batch (lobfid.rollouts.rollout_batch with a
stop time per moment), a variant's run, step, temperature, context and no-prefix flag are read from its own
results/<variant>/manifest.json, several variants can be priced in one process, and --pilot adds the between- and
within-moment spreads that SPEC §13.2 asks for before M and R are chosen.

  python -m lobfid.costtest --variant zi tf-s4000-T1.0-C100 --max-moments 24 --R 4 --pilot      (J8)
  python -m lobfid.costtest --variant <names...> --max-moments M --R R                          (J9)"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import sys
import time
import traceback

import numpy as np

from lobfid.brackets import market_order_moments, reference_books
from lobfid.cost import price_child
from lobfid.pipeline import ROOT, T_HI, T_LO

TAU_GRID = (1.0, 10.0, 60.0)
MIN_HISTORY = 100          # messages before a moment: the longest context any variant uses
MAX_STEPS = 20000          # per rollout, as the one-window driver had it


def real_row_at(books, times, t):
    """The last real book row with time <= t (the G4 default reference rule)."""
    i = int(np.searchsorted(times, t, side="right")) - 1
    return books[max(i, 0)]


def gen_row_at(book_rows, gen_times, t, fallback):
    i = int(np.searchsorted(np.asarray(gen_times), t, side="right")) - 1
    return book_rows[i] if i >= 0 else fallback


def price_moment(moment, books, times, rollouts, tau_grid=TAU_GRID):
    """rollouts: list of (times, book_rows) from the same t0 (R per moment). Returns the per-moment record of §13.6."""
    side, size, mid = moment["side_child"], moment["size"], moment["mid_ref"]
    rec = {"t0": moment["t0"], "side": side, "size": size, "bucket": moment["bucket"], "mid_ref": mid, "real_row_time": {},
           "cost_real": {}, "cost_gen": {}, "filled": {}}
    for tau in tau_grid:
        rrow = real_row_at(books, times, moment["t0"] + tau)
        rec["real_row_time"][str(tau)] = float(times[max(int(np.searchsorted(times, moment["t0"] + tau, side="right")) - 1, 0)])
        _, c_real, _ = price_child(rrow, side, size, mid)
        rec["cost_real"][str(tau)] = c_real
        cg, fg = [], []
        for gt, gb in rollouts:
            grow = gen_row_at(gb, gt, moment["t0"] + tau, fallback=books[moment["i_plus"]])
            _, c, f = price_child(grow, side, size, mid)
            cg.append(c); fg.append(f)
        rec["cost_gen"][str(tau)] = cg
        rec["filled"][str(tau)] = fg
    return rec


def bracket_rollouts(moment, books, which):
    """never refills: the t0+ row frozen for tau; fully refills: the t0- row at tau. Zero messages by construction."""
    bm, bp = reference_books(books, None, moment)
    row = bp if which == "never-refills" else bm
    return [([moment["t0"]], np.stack([row]))]


def summarise(records, tau_grid=TAU_GRID):
    """Per (bucket, tau): n_moments, bias (mean signed error), mean |error|, quantiles, partial-fill fraction (§13.2)."""
    out = {}
    for b in (0, 1, 2):
        for tau in tau_grid:
            errs, fills = [], []
            for r in records:
                if r["bucket"] != b:
                    continue
                cr = r["cost_real"][str(tau)]
                for c, f in zip(r["cost_gen"][str(tau)], r["filled"][str(tau)]):
                    fills.append(f)
                    if not (math.isnan(c) or math.isnan(cr)):
                        errs.append(c - cr)
            e = np.asarray(errs, dtype=float)
            n_m = sum(1 for r in records if r["bucket"] == b)
            out[f"bucket{b}_tau{tau:g}"] = {"n_moments": n_m, "n_priced": int(len(e)), "bias_bps": float(e.mean()) if len(e) else None,
                                             "mean_abs_bps": float(np.abs(e).mean()) if len(e) else None,
                                             "quantiles_bps": {q: float(np.quantile(e, q / 100)) for q in (5, 25, 50, 75, 95)} if len(e) else None,
                                             "partial_fill_fraction": float(np.mean([f < 1.0 for f in fills])) if fills else None,
                                             "note": "fewer than 10 moments: reported as such, never merged" if n_m < 10 else ""}
    return out


def pilot_spread(records, tau_grid=TAU_GRID):
    """Per tau: the standard deviation of the per-moment mean error across moments (between) and the pooled standard
    deviation of the R rollouts of one moment around their own mean (within), in bps. SPEC §13.2: M before R."""
    out = {}
    for tau in tau_grid:
        means, within = [], []
        for r in records:
            cr = r["cost_real"][str(tau)]
            e = [c - cr for c in r["cost_gen"][str(tau)] if not (math.isnan(c) or math.isnan(cr))]
            if e:
                means.append(float(np.mean(e)))
            if len(e) > 1:
                within.append(float(np.var(e, ddof=1)))
        out[f"{tau:g}"] = {"n_moments_priced": len(means), "between_moment_sd_bps": float(np.std(means, ddof=1)) if len(means) > 1 else None,
                           "within_moment_sd_bps": float(np.sqrt(np.mean(within))) if within else None}
    return out


def select_moments(moments, max_moments=None, min_history=MIN_HISTORY):
    """Moments with at least min_history messages before them (every variant's context can be filled), then, if
    max_moments is given, that many evenly spaced over the day. Deterministic; never an RNG choice."""
    kept = [m for m in moments if m["i_last"] + 1 >= min_history]
    dropped = len(moments) - len(kept)
    if max_moments and len(kept) > max_moments:
        idx = np.unique(np.linspace(0, len(kept) - 1, max_moments).round().astype(int))
        kept = [kept[i] for i in idx]
    return kept, dropped


def write_result(variant, records, extra, out_dir=ROOT / "results" / "cost"):
    out_dir = pathlib.Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"variant": variant, "sign": "error = cost_sim - cost_real, bps of the arrival mid; positive = the simulator over-states cost",
               "tau_grid": list(TAU_GRID), "moments": records, "summary": summarise(records), **extra}
    p = out_dir / f"{variant}.json"
    tmp = out_dir / f".{variant}.json.tmp"                      # written whole, then renamed: a file cut short is never taken as done
    tmp.write_text(json.dumps(payload, indent=1))
    os.replace(tmp, p)
    import fcntl
    man = out_dir / "manifest.json"
    with open(out_dir / ".manifest.lock", "w") as lock:        # several queue parts may finish a variant at the same moment
        fcntl.flock(lock, fcntl.LOCK_EX)
        files = json.loads(man.read_text())["files"] if man.exists() else {}
        files[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
        man.write_text(json.dumps({"files": dict(sorted(files.items()))}, indent=2))
    return payload


def model_rollouts(variant, moments, msgs, books, pre_rows, K, R, seed):
    """R rollouts per moment for one transformer variant, all advanced in one batch. Returns ([[(times, rows)] * R per
    moment], extra): the same context, seed row, clock and stop time as the one-window driver used per moment."""
    import pickle
    import torch
    from lobfid.model import LOBTransformer
    from lobfid.rollouts import rollout_batch
    from lobfid.sample import ModelBatchSampler
    from lobfid.simulate import aggregate_failures
    v = json.loads((ROOT / "results" / variant / "manifest.json").read_text())["variant"]
    ckpt = ROOT / "results" / "train" / v["run"] / f"ckpt-{v['step']}.pt"
    st = torch.load(ckpt, map_location="cpu")
    with open(st["bins_path"], "rb") as f:
        bins = pickle.load(f)
    model = LOBTransformer(**st["config"]); model.load_state_dict(st["model"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    context = int(v["context_messages"])
    et, dr, px, sz, dt = (msgs[c].to_numpy() for c in ("event_type", "direction", "price", "size", "dt_ns"))
    windows = []
    for m in moments:
        i0 = m["i_last"] + 1
        lo = i0 - context
        prefix = [(int(et[j]), int(dr[j]), int(px[j]), int(sz[j]), int(dt[j])) for j in range(lo, i0)]
        for _ in range(R):
            windows.append({"prefix_msgs": prefix, "prefix_pre_rows": list(pre_rows[lo:i0]), "seed_row": books[m["i_plus"]], "clock0": m["t_last"],
                            "stop_time": m["t0"] + max(TAU_GRID)})
    sampler = ModelBatchSampler(model, bins, temperature=float(v["temperature"]), device=device, seed=seed, zero_prefix=bool(st.get("no_prefix")))
    t0 = time.time()
    results = rollout_batch(windows, bins, sampler, 10**9, K, context_messages=context, max_steps=MAX_STEPS)
    wall = time.time() - t0
    fail = aggregate_failures(results)
    n_msgs = sum(len(r.msgs) for r in results)
    not_reached = sum(1 for r, w in zip(results, windows) if not (len(r.times) and r.times[-1] > w["stop_time"]))
    extra = {"R": R, "seed": seed, "run": v["run"], "step": v["step"], "temperature": v["temperature"], "context_messages": context,
             "no_prefix": bool(st.get("no_prefix")), "checkpoint_sha": hashlib.sha256(ckpt.read_bytes()).hexdigest(), "device": device,
             "rollout_wall_s": round(wall, 2), "rollout_messages": n_msgs, "rollouts": len(results), "rollouts_that_did_not_reach_max_tau": not_reached,
             "invalid_rate": fail["invalid_rate"], "skipped_steps": fail["skipped_steps"], "max_steps_per_rollout": MAX_STEPS,
             "seed_rule": "one generator, seeded once, for every window of the variant (a file is reproducible as a whole, with the same M, R and moments)"}
    per = [[(results[k * R + r].times, results[k * R + r].book_rows) for r in range(R)] for k in range(len(moments))]
    return per, extra


ZI_SEED_RULE = "seed + 1000 * (index of the moment among the day's moments) + r: its own stream for every moment and rollout"


def zi_rollouts(variant, moments, books, K, R, seed):
    """The zero-intelligence flow does not look at the book, so a stream seeded by r alone would replay the same events
    at every moment. Each (moment, rollout) gets its own stream, tied to the moment's place in the day, not to M."""
    from lobfid.zi import fit_rates
    from lobfid.zi_sim import load_train_days, rollout as zi_rollout
    add_reference = "same" if variant == "zi" else "opposite"
    train, _ = load_train_days(["2019-07-30", "2019-08-30", "2019-10-30"], K, add_reference)
    rates = fit_rates(train, K, add_reference)
    t0 = time.time()
    per, n_msgs = [], 0
    for m in moments:
        rs = []
        for r in range(R):
            res = zi_rollout(rates, books[m["i_plus"]], K, n_messages=10**7, seed=seed + 1000 * m["k_day"] + r, clock0=m["t_last"], stop_time=m["t0"] + max(TAU_GRID),
                             add_reference=add_reference)
            rs.append((res.times, res.book_rows)); n_msgs += len(res.times)
        per.append(rs)
    return per, {"R": R, "seed": seed, "seed_rule": ZI_SEED_RULE, "add_reference": add_reference, "rollout_wall_s": round(time.time() - t0, 2),
                 "rollout_messages": n_msgs}


def main(argv=None):
    ap = argparse.ArgumentParser(description="J8 pilot / J9 full cost test")
    ap.add_argument("--variant", required=True, nargs="+", help="zi | zi-opp | never-refills | fully-refills | a transformer variant with results/<variant>/manifest.json")
    ap.add_argument("--test-date", default="2020-01-30")
    ap.add_argument("--max-moments", type=int, default=None, help="evenly spaced over the day; pilot: 20-30")
    ap.add_argument("--R", type=int, default=1)
    ap.add_argument("--K", type=int, default=15)
    ap.add_argument("--seed", type=int, default=20261110)
    ap.add_argument("--pilot", action="store_true", help="write to results/cost-pilot/ and add the between- and within-moment spreads")
    ap.add_argument("--out", default=None)
    ap.add_argument("--force", action="store_true", help="price a variant again even if its file exists")
    ap.add_argument("--status", action="store_true", help="append one line per variant to docs/STATUS.md")
    a = ap.parse_args(argv)
    from lobfid.pipeline import add_dt_ns, filter_types, load_lobster_day, trim
    from lobfid.simulate import pre_state_rows
    out_dir = pathlib.Path(a.out) if a.out else ROOT / "results" / ("cost-pilot" if a.pilot else "cost")
    msgs, books = load_lobster_day(ROOT / "data" / "lobster" / a.test_date)
    msgs, books, _ = trim(msgs, books); msgs, books, _ = filter_types(msgs, books); msgs = add_dt_ns(msgs)
    times = msgs["time"].to_numpy(dtype=np.float64)
    all_moments = market_order_moments(msgs, books, T_LO, T_HI, tau_max=max(TAU_GRID), min_gap=max(TAU_GRID))
    for k, m in enumerate(all_moments):
        m["k_day"] = k
    moments, dropped = select_moments(all_moments, a.max_moments)
    common = {"test_date": a.test_date, "n_moments": len(moments), "n_moments_on_the_day": len(all_moments), "n_dropped_short_history": dropped,
              "moment_rule": f"every merged market order at least {max(TAU_GRID):g} s after the previous kept one, with at least {MIN_HISTORY} messages before it; "
                             + (f"{len(moments)} evenly spaced over the day" if a.max_moments else "all of them"),
              "seed_row": "books[i_plus], the first real book row after the order's last row (SPEC §13, open decisions 6 and 10: the default as coded)"}
    cache = {"rows": None}                                       # pre-state rows, built once for the transformer variants
    failed = []
    for variant in a.variant:
        try:
            if done_already(out_dir / f"{variant}.json", variant, len(moments), a.R, a.seed, a.test_date) and not a.force:
                print(variant, "exists, skipped", flush=True); continue
        except ValueError as e:
            print(f"{variant}: {e}", flush=True); failed.append(variant); continue
        try:
            price_variant(a, variant, moments, msgs, books, times, common, out_dir, cache)
        except Exception:
            tb = traceback.format_exc()
            print(f"FAILED {variant}\n{tb}", flush=True)
            failed.append(variant)
            if a.status:
                with open(ROOT / "docs" / "STATUS.md", "a") as f:
                    f.write(f"- {time.strftime('%Y-%m-%d %H:%M %Z')} · J9 cost {variant}: FAILED, {tb.strip().splitlines()[-1]}; the queue went on with the next simulator\n")
    if failed:
        print("failed:", " ".join(failed), flush=True)
    return 1 if failed else 0


def done_already(path, variant, n_moments, R, seed, test_date):
    """True if a finished file for this variant exists and was made with the same moments, R, seed and day. A file that
    cannot be read is not done. A file made with other settings stops this variant with an error: never mixed in."""
    if not path.exists():
        return False
    try:
        d = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        print(f"{path.name} exists but cannot be read: priced again", flush=True)
        return False
    want = {"n_moments": n_moments, "test_date": test_date}
    if variant not in ("never-refills", "fully-refills"):
        want.update(R=R, seed=seed)
    if variant in ("zi", "zi-opp"):
        want["seed_rule"] = ZI_SEED_RULE
    got = {k: d.get(k) for k in want}
    if got != want:
        raise ValueError(f"{path} was made with {got}, this run asks for {want}; move it away or pass --force")
    return True


def price_variant(a, variant, moments, msgs, books, times, common, out_dir, cache):
    """Roll out, price and write one simulator; one line to the log and, with --status, to docs/STATUS.md."""
    from lobfid.simulate import pre_state_rows
    t0 = time.time()
    if variant in ("never-refills", "fully-refills"):
        per = [bracket_rollouts(m, books, variant) for m in moments]
        extra = {"rollouts": "none: the bracket is a frozen reference row", "R": 1}
    elif variant in ("zi", "zi-opp"):
        per, extra = zi_rollouts(variant, moments, books, a.K, a.R, a.seed)
    else:
        if cache["rows"] is None:
            cache["rows"], _ = pre_state_rows(msgs, books, a.K)
        per, extra = model_rollouts(variant, moments, msgs, books, cache["rows"], a.K, a.R, a.seed)
    records = [price_moment(m, books, times, rs) for m, rs in zip(moments, per)]
    if a.pilot:
        extra["pilot_spread"] = pilot_spread(records)
    extra["wall_s"] = round(time.time() - t0, 2)
    payload = write_result(variant, records, {**common, **extra}, out_dir)
    errs = [c - r["cost_real"][k] for r in records for k in r["cost_real"] for c in r["cost_gen"][k] if not (math.isnan(c) or math.isnan(r["cost_real"][k]))]
    line = (f"{'J8 pilot' if a.pilot else 'J9'} cost {variant}: moments {len(records)} R {extra.get('R', 1)} priced {len(errs)} wall_s {extra['wall_s']}"
            + (f" rollout messages {extra['rollout_messages']}" if "rollout_messages" in extra else "")
            + (f" rollouts short of 60 s {extra['rollouts_that_did_not_reach_max_tau']}" if "rollouts_that_did_not_reach_max_tau" in extra else "")
            + f" · {os.path.relpath(out_dir, ROOT)}/{variant}.json")
    print(line, flush=True)
    if a.status:
        with open(ROOT / "docs" / "STATUS.md", "a") as f:
            f.write(f"- {time.strftime('%Y-%m-%d %H:%M %Z')} · {line}\n")
    del payload


if __name__ == "__main__":
    sys.exit(main())
