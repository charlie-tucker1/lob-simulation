# Author: Claude Code, 2026-10-27; revised 2026-11-09; reviewed-by: unreviewed; see ATTRIBUTION.md
"""The ZI emitter around lobfid.zi.fit_rates (directive §10.3): competing exponential clocks — the next event
arrives after Exp(sum of lambda), and it is stream i with probability lambda_i / sum — sizes from the empirical
per-event bins, emitted through the same engine and exported as LOBSTER files like any simulator.

J5 (`python -m lobfid.zi_sim`): fit on the train days, one rollout per real window of the test day seeded from
the window's last prefix book row, export, score through the LOB-Bench wrapper, write results/zi/."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

from lobfid.book import Book
from lobfid.zi import fit_rates, offsets
from lobfid.simulate import RolloutResult, aggregate_failures, engine_message, export_rollout

TICK = 100
EVENT_TYPE = {0: 1, 1: 3, 2: 4}  # add; cancel-or-delete, written as the deletion of one order of that size (SPEC S-11); market order


def addressable_day(msgs, books, K, add_reference="same"):
    """Drop the rows the rate table cannot hold (offset >= K from the reference best) and count them by type."""
    off = offsets(msgs, books, add_reference)
    keep = off < K
    et = msgs["event_type"].to_numpy()
    dropped = {int(k): int(((et == k) & ~keep).sum()) for k in (1, 2, 3, 4)}
    return msgs.loc[keep].reset_index(drop=True), books[keep], {"rows": int(len(msgs)), "kept": int(keep.sum()), "dropped_offset_ge_K_by_type": dropped,
                                                               "adds_inside_spread_counted_at_offset_0": int(((et == 1) & (off < 0)).sum())}


def step(rates, book, rng, add_reference="same"):
    """One ZI event against the live book: returns (dt_s, Msg) or (dt_s, None) when no price can be formed.
    add_reference must be the one the rates were fitted with (lobfid.zi.fit_rates)."""
    lam = np.asarray(rates[0], dtype=np.float64)   # (3, 2, K)
    total = lam.sum()
    if total <= 0:
        return np.inf, None
    dt = rng.exponential(1.0 / total)
    flat = lam.ravel() / total
    e, si, off = np.unravel_index(rng.choice(flat.size, p=flat), lam.shape)
    side = 1 if si == 0 else -1
    ref, opposite = book.best(side), book.best(-side)
    if ref is None or (e == 0 and add_reference == "opposite" and opposite is not None):
        if opposite is None:
            return dt, None
        ref = opposite - side * TICK                 # one tick away from the other side
    price = ref if e == 2 else (ref - int(off) * TICK if side == 1 else ref + int(off) * TICK)   # a market order hits the touch
    probs, values = rates.size_probs[int(e)], rates.size_values[int(e)]
    size = int(values[rng.choice(len(probs), p=probs)]) if len(probs) else 100
    return dt, (EVENT_TYPE[int(e)], side, int(price), max(1, size), int(round(dt * 1e9)))


def rollout(rates, prefix_book, K, n_messages, seed, clock0=0.0, stop_time=None, max_events=None, add_reference="same"):
    """Events until n_messages rows are written (or the clock passes stop_time). A refused event (a cancel at an empty
    level, a crossing add) is dropped and counted; its waiting time still passes."""
    rng = np.random.default_rng(seed)
    book = Book.from_snapshot(np.asarray(prefix_book, dtype=np.int64), K)
    res = RolloutResult()
    res.seed_row = np.asarray(prefix_book, dtype=np.int64).copy()
    rows = []
    clock = float(clock0)
    c = res.counters
    t0 = time.time()
    max_events = max_events if max_events is not None else 50 * max(1, n_messages)
    while len(res.msgs) < n_messages and c["steps"] < max_events:
        c["steps"] += 1
        c["samples"] += 1
        dt, msg = step(rates, book, rng, add_reference)
        if msg is None:
            c["skipped_steps"] += 1
            if not np.isfinite(dt):
                break
            clock += dt
            continue
        clock += dt
        applied_rows, row, inc = book.apply(engine_message(msg))
        c["cancel_clipped"] += inc.get("cancel_clipped", 0)
        c["market_exhausted"] += inc.get("market_exhausted", 0)
        for k_inc, k_c in (("cancel_at_empty", "invalid_cancel_at_empty"), ("market_at_empty", "invalid_market_at_empty"),
                           ("offset_beyond_k", "invalid_offset_beyond_k"), ("crossing_attempts", "invalid_crossing")):
            if inc.get(k_inc, 0):
                c[k_c] += inc[k_inc]
                c["invalid"] += inc[k_inc]
        c["crossing_attempts"] += inc.get("crossing_attempts", 0)
        if inc.get("empty_touch", 0):
            c["empty_touch_steps"] += 1
        if not applied_rows:
            c["skipped_steps"] += 1
            continue
        for r in applied_rows:
            label = 3 if (msg[0] == 3 and r[0] == 2) else r[0]
            res.msgs.append((label,) + tuple(r[1:]))
            res.times.append(clock)
            rows.append(row)
        if stop_time is not None and clock > stop_time:
            break
    if stop_time is None and len(res.msgs) > n_messages:
        res.msgs, res.times, rows = res.msgs[:n_messages], res.times[:n_messages], rows[:n_messages]
    res.book_rows = np.stack(rows) if rows else np.zeros((0, 40), dtype=np.int64)
    c["messages_written"] = len(res.msgs)
    res.wall_s = time.time() - t0
    return res


def load_train_days(dates, K, add_reference="same"):
    from lobfid.pipeline import ROOT, T_HI, T_LO, add_dt_ns, filter_types, load_lobster_day, trim
    days, info = [], {}
    for d in dates:
        m, b = load_lobster_day(ROOT / "data" / "lobster" / d)
        m, b, _ = trim(m, b)
        m, b, _ = filter_types(m, b)
        m = add_dt_ns(m)
        m, b, info[d] = addressable_day(m, b, K, add_reference)
        days.append((m, b, T_LO, T_HI))
    return days, info


def rates_summary(rates):
    lam = np.asarray(rates[0])
    return {"T_seconds": float(rates[2]), "total_rate_per_s": float(lam.sum()),
            "rate_per_s_by_event_side": {name: {"bid": float(lam[e, 0].sum()), "ask": float(lam[e, 1].sum())} for e, name in enumerate(("add", "cancel_or_delete", "market_order"))},
            "counts": np.asarray(rates[1]).tolist(), "lam": lam.tolist(),
            "size_edges": {str(e): np.asarray(v).tolist() for e, v in rates.size_edges.items()},
            "size_probs": {str(e): np.asarray(v).tolist() for e, v in rates.size_probs.items()},
            "size_values": {str(e): np.asarray(v).tolist() for e, v in rates.size_values.items()}}


def main(argv=None):
    ap = argparse.ArgumentParser(description="J5: ZI rollouts from every real window prefix of the test day, exported and scored")
    ap.add_argument("--train-dates", nargs="+", default=["2019-07-30", "2019-08-30", "2019-10-30"])
    ap.add_argument("--test-date", default="2020-01-30")
    ap.add_argument("--K", type=int, default=15)
    ap.add_argument("--n-messages", type=int, default=400)
    ap.add_argument("--seed", type=int, default=20261027)
    ap.add_argument("--variant", default=None, help="default: zi for --add-reference same, zi-opp for opposite")
    ap.add_argument("--add-reference", choices=["same", "opposite"], default="same",
                    help="same = the directive's table; opposite = adds measured from the opposite best (the zi-opp variant, SPEC S-10)")
    ap.add_argument("--no-score", action="store_true")
    a = ap.parse_args(argv)
    import pandas as pd
    from lobfid import bench
    from lobfid.pipeline import ROOT, digest_dir, now_pair, sha256_file, write_manifest
    from lobfid.segment import window_name
    t_start = time.time()
    a.variant = a.variant or ("zi" if a.add_reference == "same" else "zi-opp")
    days, day_info = load_train_days(a.train_dates, a.K, a.add_reference)
    rates = fit_rates(days, a.K, a.add_reference)
    out = ROOT / "results" / a.variant
    out.mkdir(parents=True, exist_ok=True)
    (out / "rates.json").write_text(json.dumps({"train_dates": a.train_dates, "K": a.K, "add_reference": a.add_reference, "days": day_info, **rates_summary(rates)}, indent=1) + "\n")
    seg = ROOT / "data" / "segments" / a.test_date
    real_files, cond_files = bench.segment_files(a.test_date)
    dirs = bench.assemble_layout(ROOT / "data" / "bench", a.variant, "INTC", a.test_date, real_files, [], cond_files)
    for p in dirs["gen_dir"].iterdir():
        p.unlink()
    ids = sorted(int(p.name.split("real_id_")[1][:5]) for p in (seg / "cond").glob(f"INTC_{a.test_date}_message_real_id_*.csv"))
    results = []
    for rid in ids:
        cb = pd.read_csv(seg / "cond" / window_name("INTC", a.test_date, "orderbook", rid), header=None, dtype=np.int64).to_numpy()
        cm = pd.read_csv(seg / "cond" / window_name("INTC", a.test_date, "message", rid), header=None, dtype=str)
        res = rollout(rates, cb[-1], a.K, a.n_messages, seed=a.seed + rid, clock0=float(cm.iloc[-1, 0]), add_reference=a.add_reference)
        export_rollout(res, dirs["gen_dir"], "INTC", a.test_date, rid, 0)
        results.append(res)
    failures = aggregate_failures(results)
    (out / "failures.json").write_text(json.dumps(failures, indent=2) + "\n")
    files = {"rates.json": sha256_file(out / "rates.json"), "failures.json": sha256_file(out / "failures.json")}
    scored = None
    if not a.no_score:
        scored = bench.run_scores(dirs, variant=a.variant, period=a.test_date, out_path=out / "scores.json")
        files["scores.json"] = sha256_file(out / "scores.json")
    n_msgs = sum(len(r.msgs) for r in results)
    wall = sum(r.wall_s for r in results)
    write_manifest(out / "manifest.json", {
        "variant": a.variant, "job": "J5 ZI rollouts + export + scoring", "train_dates": a.train_dates, "test_date": a.test_date, "K": a.K, "add_reference": a.add_reference,
        "seeds": {"base": a.seed, "rule": "base + real_id"}, "windows": ids, "n_rollouts": len(results), "L_seq": 500, "n_messages_per_rollout": a.n_messages,
        "messages": n_msgs, "wall_s_rollouts": round(wall, 2), "messages_per_s": round(n_msgs / max(wall, 1e-9), 1), "wall_s_total": round(time.time() - t_start, 2),
        "counters": failures["counters"], "gen_dir": str(dirs["gen_dir"]), "gen_files": digest_dir(dirs["gen_dir"]), "files": files,
        "scoring_wall_s": scored.get("wall_s") if scored else None, **now_pair()})
    print(a.variant, "rollouts", len(results), "messages", n_msgs, "rollout wall_s", round(wall, 2), "scored" if scored else "not scored")
    return 0


if __name__ == "__main__":
    sys.exit(main())
