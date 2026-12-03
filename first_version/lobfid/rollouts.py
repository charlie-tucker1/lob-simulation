# Author: Claude Code, 2026-11-09; revised 2026-11-30; reviewed-by: unreviewed; see ATTRIBUTION.md
"""J6 / J7: transformer rollouts for one variant (directive §12), batched across the real windows of the test
day. `rollout_batch` advances every window in lockstep with the same per-step rule as lobfid.simulate.rollout
(sample five tokens -> decode against the running book -> refuse and resample up to k times -> Book.apply through
engine_message -> slide the context and its prefix), so one model call serves all windows.

  python -m lobfid.rollouts --run run1 --step 4000 --temperature 1.0 --context 100
writes data/bench/<variant>/INTC/<test day>/data_gen/, results/<variant>/{failures,scores,manifest}.json."""
from __future__ import annotations

import argparse
import json
import pathlib
import pickle
import sys
import time

import numpy as np
import pandas as pd

from lobfid.book import Book
from lobfid.simulate import (ENGINE_REJECTS, RolloutResult, _classify_invalid, aggregate_failures, engine_message, export_rollout,
                             pre_state_rows, prefix_tokens_many)
from lobfid.tokenizer import decode, encode

COLS = ["time", "event_type", "order_id", "size", "price", "direction"]
DRIFT_HORIZONS = (50, 100, 200, 400)


def rollout_batch(windows, bins, batch_sampler, n_messages, K, k_resample=3, context_messages=100, max_steps=None):
    """windows: list of {"prefix_msgs": [Msg], "prefix_pre_rows": [40-int row each message arrived on],
    "seed_row": the book the rollout starts from, "clock0": seconds}. Every window needs at least
    context_messages - 1 prefix messages. batch_sampler(contexts[B, L], rows[B, 40]) -> tokens[B, 5].
    Returns one RolloutResult per window, each with exactly n_messages rows unless it ran out of steps.
    A window may carry "stop_time" (seconds): it then stops after the first applied message whose clock is past
    that time, as lobfid.simulate.rollout does with its stop_time (the cost test's rule: generate the next tau seconds)."""
    n_ctx = max(1, context_messages - 1)
    B = len(windows)
    books = [Book.from_snapshot(np.asarray(w["seed_row"], dtype=np.int64), K) for w in windows]
    rows = np.stack([b.row() for b in books])
    ctx_tok = np.zeros((B, n_ctx, 5), dtype=np.int64)
    ctx_pre = np.zeros((B, n_ctx, 40), dtype=np.int64)
    for i, w in enumerate(windows):
        msgs, pres = w["prefix_msgs"][-n_ctx:], w["prefix_pre_rows"][-n_ctx:]
        if len(msgs) < n_ctx:
            raise ValueError(f"window {i} has {len(msgs)} prefix messages, needs {n_ctx}")
        for j, (m, p) in enumerate(zip(msgs, pres)):
            ctx_pre[i, j] = p
            ctx_tok[i, j] = encode(m, ctx_pre[i, j], bins)
    results = [RolloutResult() for _ in windows]
    rows_out = [[] for _ in windows]
    clocks = [float(w["clock0"]) for w in windows]
    stops = [w.get("stop_time") for w in windows]
    done = [False] * B
    for i, w in enumerate(windows):
        results[i].seed_row = np.asarray(w["seed_row"], dtype=np.int64).copy()
    max_steps = max_steps if max_steps is not None else 3 * n_messages
    t0 = time.time()
    while True:
        active = [i for i in range(B) if not done[i] and len(results[i].msgs) < n_messages and results[i].counters["steps"] < max_steps]
        if not active:
            break
        for i in active:
            results[i].counters["steps"] += 1
        pending, applied = list(active), {}
        for attempt in range(k_resample + 1):
            if not pending:
                break
            idx = np.asarray(pending)
            contexts = np.concatenate([prefix_tokens_many(ctx_pre[idx, 0], bins).astype(np.int64), ctx_tok[idx].reshape(len(idx), -1)], axis=1)
            sampled = np.asarray(batch_sampler(contexts, rows[idx]), dtype=np.int64)
            refused = []
            for i, toks in zip(pending, sampled):
                c = results[i].counters
                c["samples"] += 1
                toks = tuple(int(x) for x in toks)
                try:
                    msg = decode(toks, rows[i], bins)
                    reason = _classify_invalid(msg, rows[i], K)
                except ValueError:                      # both sides of the book are empty: nothing can be addressed
                    msg, reason = None, "invalid_market_at_empty"
                out = None
                if reason is None:
                    out = books[i].apply(engine_message(msg))
                    if not out[0]:                      # the engine refused what the 10-level row allowed
                        reason = next((v for k, v in ENGINE_REJECTS.items() if out[2].get(k)), "invalid_cancel_at_empty")
                if reason is not None:
                    c["invalid"] += 1
                    c[reason] += 1
                    if reason == "invalid_crossing":
                        c["crossing_attempts"] += 1
                    refused.append(i)
                    continue
                applied[i] = (toks, msg, out)
            pending = refused
        for i in pending:
            results[i].counters["skipped_steps"] += 1
        for i, (toks, msg, out) in applied.items():
            c = results[i].counters
            c["cancel_clipped"] += out[2].get("cancel_clipped", 0)
            c["market_exhausted"] += out[2].get("market_exhausted", 0)
            if out[2].get("empty_touch", 0):
                c["empty_touch_steps"] += 1
            clocks[i] += msg[4] / 1e9
            for r in out[0]:
                label = 3 if (msg[0] == 3 and r[0] == 2) else r[0]   # a sampled delete stays a delete in the export
                results[i].msgs.append((label,) + tuple(r[1:]))
                results[i].times.append(clocks[i])
                rows_out[i].append(np.asarray(out[1], dtype=np.int64))
            ctx_tok[i, :-1] = ctx_tok[i, 1:]
            ctx_tok[i, -1] = toks
            ctx_pre[i, :-1] = ctx_pre[i, 1:]
            ctx_pre[i, -1] = rows[i]
            rows[i] = out[1]
            if stops[i] is not None and clocks[i] > stops[i]:
                done[i] = True
    wall = time.time() - t0
    for i, res in enumerate(results):
        res.msgs, res.times, rows_out[i] = res.msgs[:n_messages], res.times[:n_messages], rows_out[i][:n_messages]
        res.book_rows = np.stack(rows_out[i]) if rows_out[i] else np.zeros((0, 40), dtype=np.int64)
        res.counters["messages_written"] = len(res.msgs)
        res.wall_s = wall / max(1, B)
    return results


def load_windows(test_date, K, context_messages, root, symbol="INTC", max_windows=None):
    """The real windows of the test day as rollout inputs: the prefix messages with the rows they arrived on, the
    seed row (the book after the last prefix message) and the clock at that message."""
    from lobfid.pipeline import add_dt_ns
    from lobfid.segment import window_name
    seg = pathlib.Path(root) / "data" / "segments" / test_date
    ids = sorted(int(p.name.split("real_id_")[1][:5]) for p in (seg / "cond").glob(f"{symbol}_{test_date}_message_real_id_*.csv"))
    if max_windows:
        ids = [ids[k] for k in np.linspace(0, len(ids) - 1, max_windows).astype(int)]   # evenly spaced, never an RNG choice
    windows = []
    for rid in ids:
        cm = pd.read_csv(seg / "cond" / window_name(symbol, test_date, "message", rid), header=None, names=COLS,
                         dtype={"time": np.float64, "event_type": np.int64, "order_id": np.int64, "size": np.int64, "price": np.int64, "direction": np.int64})
        cb = pd.read_csv(seg / "cond" / window_name(symbol, test_date, "orderbook", rid), header=None, dtype=np.int64).to_numpy()
        cm = add_dt_ns(cm)
        pre, _ = pre_state_rows(cm, cb, K)
        msgs = [(int(r.event_type), int(r.direction), int(r.price), int(r.size), int(r.dt_ns)) for r in cm.itertuples()]
        windows.append({"real_id": rid, "prefix_msgs": msgs[1:], "prefix_pre_rows": list(pre[1:]), "seed_row": cb[-1], "clock0": float(cm["time"].iloc[-1])})
    return windows


def drift_by_horizon(results, real_dir, test_date, ids, symbol="INTC", horizons=DRIFT_HORIZONS):
    """|mid_gen - mid_real| in ticks after h messages, mean over windows (directive §12.2 `drift`, message horizons)."""
    from lobfid.segment import window_name
    out = {}
    per = {h: [] for h in horizons}
    for res, rid in zip(results, ids):
        rb = pd.read_csv(pathlib.Path(real_dir) / window_name(symbol, test_date, "orderbook", rid), header=None, dtype=np.int64).to_numpy()
        gb = res.book_rows
        for h in horizons:
            if len(gb) >= h and len(rb) >= h:
                per[h].append(abs((gb[h - 1, 0] + gb[h - 1, 2]) - (rb[h - 1, 0] + rb[h - 1, 2])) / 2 / 100)
    for h in horizons:
        out[str(h)] = {"mean_abs_ticks": float(np.mean(per[h])) if per[h] else None, "n_windows": len(per[h])}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="transformer rollouts for one variant, exported and scored")
    ap.add_argument("--run", default="run1")
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--context", type=int, default=100, help="context length in messages; never longer than trained")
    ap.add_argument("--test-date", default="2020-01-30")
    ap.add_argument("--K", type=int, default=15)
    ap.add_argument("--n-messages", type=int, default=400)
    ap.add_argument("--k-resample", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261106)
    ap.add_argument("--max-windows", type=int, default=None, help="a loop check on fewer windows; the full set is the default")
    ap.add_argument("--name", default=None, help="override the variant name (use for loop checks so they are not read as a variant)")
    ap.add_argument("--no-score", action="store_true")
    a = ap.parse_args(argv)
    import torch
    from lobfid import bench
    from lobfid.model import LOBTransformer
    from lobfid.pipeline import ROOT, digest_dir, now_pair, sha256_file, write_manifest
    from lobfid.sample import ModelBatchSampler
    from lobfid.variants import tf_name
    run_dir = ROOT / "results" / "train" / a.run
    ckpt = run_dir / f"ckpt-{a.step}.pt"
    st = torch.load(ckpt, map_location="cpu")
    with open(st["bins_path"], "rb") as f:
        bins = pickle.load(f)
    if 40 + 5 * a.context > st["config"]["max_len"]:
        raise SystemExit(f"context {a.context} messages needs {40 + 5 * a.context} positions; the model has {st['config']['max_len']}")
    model = LOBTransformer(**st["config"])
    model.load_state_dict(st["model"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    variant = a.name or tf_name(a.step, a.temperature, a.context, prefix="noprefix" if st.get("no_prefix") else "tf", run=a.run)
    windows = load_windows(a.test_date, a.K, a.context, ROOT, max_windows=a.max_windows)
    ids = [w["real_id"] for w in windows]
    sampler = ModelBatchSampler(model, bins, temperature=a.temperature, device=device, seed=a.seed, zero_prefix=bool(st.get("no_prefix")))
    t0 = time.time()
    results = rollout_batch(windows, bins, sampler, a.n_messages, a.K, k_resample=a.k_resample, context_messages=a.context)
    wall = time.time() - t0
    real_files, cond_files = bench.segment_files(a.test_date)
    keep = {f"{rid:05d}" for rid in ids}
    real_files = [p for p in real_files if p.name.split("real_id_")[1][:5] in keep]
    cond_files = [p for p in cond_files if p.name.split("real_id_")[1][:5] in keep]
    dirs = bench.assemble_layout(ROOT / "data" / "bench", variant, "INTC", a.test_date, real_files, [], cond_files)
    for d in dirs.values():
        for p in d.iterdir():
            if d == dirs["gen_dir"] or p.name.split("real_id_")[1][:5] not in keep:
                p.unlink()
    for res, rid in zip(results, ids):
        export_rollout(res, dirs["gen_dir"], "INTC", a.test_date, rid, 0)
    out = ROOT / "results" / variant
    out.mkdir(parents=True, exist_ok=True)
    failures = aggregate_failures(results)
    failures["drift_ticks_by_message_horizon"] = drift_by_horizon(results, ROOT / "data" / "segments" / a.test_date / "real", a.test_date, ids)
    failures["latency"] = {"wall_s_total": round(wall, 2), "messages": failures["counters"]["messages_written"], "batch_windows": len(windows),
                           "note": "measured wall-clock for all windows advanced in one batch; per generated message = wall_s_total / messages"}
    (out / "failures.json").write_text(json.dumps(failures, indent=2) + "\n")
    files = {"failures.json": sha256_file(out / "failures.json")}
    scored = None
    if not a.no_score:
        scored = bench.run_scores(dirs, variant=variant, period=a.test_date, out_path=out / "scores.json")
        files["scores.json"] = sha256_file(out / "scores.json")
    n_msgs = sum(len(r.msgs) for r in results)
    write_manifest(out / "manifest.json", {
        "variant": {"name": variant, "run": a.run, "checkpoint": str(ckpt), "checkpoint_sha": sha256_file(ckpt), "step": a.step, "temperature": a.temperature,
                    "context_messages": a.context, "context_tokens": 40 + 5 * a.context, "no_prefix": bool(st.get("no_prefix"))},
        "seeds": {"sampler": a.seed}, "windows": ids, "n_rollouts": len(results), "L_seq": 500, "n_messages_per_rollout": a.n_messages, "k_resample": a.k_resample,
        "test_date": a.test_date, "K": a.K, "wall_s": round(wall, 2), "messages": n_msgs, "messages_per_s": round(n_msgs / max(wall, 1e-9), 1),
        "device": device, "counters": failures["counters"], "gen_dir": str(dirs["gen_dir"]), "gen_files": digest_dir(dirs["gen_dir"]), "files": files,
        "scoring_wall_s": scored.get("wall_s") if scored else None, **now_pair()})
    print(variant, "rollouts", len(results), "messages", n_msgs, "wall_s", round(wall, 2), "invalid_rate", round(failures["invalid_rate"], 4),
          "skipped", failures["skipped_steps"], "scored" if scored else "not scored")
    return 0


if __name__ == "__main__":
    sys.exit(main())
