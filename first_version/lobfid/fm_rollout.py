# Author: Claude Code, 2026-12-01; reviewed-by: unreviewed; see ATTRIBUTION.md
"""EXPLORATORY, added 2026-12-01 after the registered analysis; enters no registered correlation.

Rollouts and LOB-Bench scores for the flow-matching test, and for the two simulators it is compared with on the
same day and the same windows:

  --sim fm    lobfid.fm: `rollout_batch_exact` below. lobfid.rollouts.rollout_batch takes a sampler that returns five
              tokens and decodes size and time gap to bin medians, which would throw the exact values away; this loop
              is the same per-step rule (sample -> classify against the running book -> refuse and resample up to k
              times, then skip the step -> Book.apply through engine_message -> slide the context) with the exact
              message handed to the engine and re-encoded into the five tokens only for the context.
  --sim ref   the autoregressive transformer through the existing ModelBatchSampler and rollout_batch, unchanged.
  --sim zi    the zero-intelligence emitter through the existing lobfid.zi_sim.rollout, unchanged.
  --sim refx  a control, not a registered variant: the same autoregressive checkpoint and the same five masked token
              draws as `ref`, but the size and the time gap are then drawn from the train-day values that fall in the
              sampled bins (instead of the bin medians) and the exact message goes through rollout_batch_exact. It
              separates "exact values" from "flow matching": what a token model gets from a non-degenerate decode.

Two stages, so that the GPU lock is not held while LOB-Bench runs on the CPU:
  python -m lobfid.fm_rollout --sim fm --run fm0 --date 2019-12-30 --seed 20261106 --name fm-val-fm0-e16-seed1 --stage rollout
  python -m lobfid.fm_rollout --name fm-val-fm0-e16-seed1 --stage score
Writes data/bench/<name>/INTC/<date>/data_gen/ and results/<name>/{failures,scores,manifest}.json. The manifest's
"variant" is a string and the score file's "gen_dir" is null (the path is under "exploratory_gen_dir"), so that no
script that walks results/ for the registered analysis takes these directories as simulators."""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time

import numpy as np

from lobfid.book import Book
from lobfid.simulate import (ENGINE_REJECTS, RolloutResult, _classify_invalid, _levels, aggregate_failures, engine_message, export_rollout,
                             prefix_tokens_many)
from lobfid.tokenizer import TICK, encode, reference_price

LABEL = "EXPLORATORY: added 2026-12-01 after the registered analysis; enters no registered correlation"
INVALID_POLICIES = ("resample", "snap")


def _snap_cancel(msg, row):
    """The nearest occupied level of the message's side (ties: the one nearer the touch). None if the side is empty."""
    p, _ = _levels(row, msg[1])
    if not len(p):
        return None
    j = int(np.argmin(np.abs(p - msg[2])))
    return (msg[0], msg[1], int(p[j]), msg[3], msg[4])


def rollout_batch_exact(windows, bins, sampler, n_messages, K, k_resample=3, context_messages=100, max_steps=None, invalid="resample"):
    """windows: as lobfid.rollouts.rollout_batch takes them. sampler.states(contexts[B, L], rows[B, 40]) -> one state
    per window (one backbone call for the step); sampler.draw(states, which) -> (type[n], side[n], offset[n], size[n], dt_ns[n])
    exact integers for the windows `which` (indices into the step's states). A refused message is resampled from the
    same state up to k_resample times; a step that stays refused is skipped. invalid="snap" first moves a cancel or
    delete that addresses an empty level to the nearest occupied level of its side and counts it (snapped_cancels).
    Returns one RolloutResult per window with the counters of lobfid.simulate plus "snapped_cancels"."""
    if invalid not in INVALID_POLICIES:
        raise ValueError(f"invalid must be one of {INVALID_POLICIES}")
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
    for i, w in enumerate(windows):
        results[i].seed_row = np.asarray(w["seed_row"], dtype=np.int64).copy()
        results[i].counters["snapped_cancels"] = 0
    max_steps = max_steps if max_steps is not None else 3 * n_messages
    t0 = time.time()
    while True:
        active = [i for i in range(B) if len(results[i].msgs) < n_messages and results[i].counters["steps"] < max_steps]
        if not active:
            break
        for i in active:
            results[i].counters["steps"] += 1
        idx = np.asarray(active)
        contexts = np.concatenate([prefix_tokens_many(ctx_pre[idx, 0], bins).astype(np.int64), ctx_tok[idx].reshape(len(idx), -1)], axis=1)
        states = sampler.states(contexts, rows[idx])
        pending, applied = list(range(len(active))), {}
        for attempt in range(k_resample + 1):
            if not pending:
                break
            et, side, off, size, dt = (np.asarray(a, dtype=np.int64) for a in sampler.draw(states, pending))
            refused = []
            for n, a in enumerate(pending):
                i = active[a]
                c = results[i].counters
                c["samples"] += 1
                try:
                    ref = reference_price(rows[i], int(side[n]))
                    price = ref - int(off[n]) * TICK if side[n] == 1 else ref + int(off[n]) * TICK
                    msg = (int(et[n]), int(side[n]), int(price), int(size[n]), int(dt[n]))
                    reason = _classify_invalid(msg, rows[i], K)
                    if reason == "invalid_cancel_at_empty" and invalid == "snap":
                        moved = _snap_cancel(msg, rows[i])
                        if moved is not None and _classify_invalid(moved, rows[i], K) is None:
                            msg, reason = moved, None
                            c["snapped_cancels"] += 1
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
                    refused.append(a)
                    continue
                applied[i] = (msg, out)
            pending = refused
        for a in pending:
            results[active[a]].counters["skipped_steps"] += 1
        for i, (msg, out) in applied.items():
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
            toks = encode(msg, rows[i], bins)                         # the exact message, binned only for the context
            ctx_tok[i, :-1] = ctx_tok[i, 1:]
            ctx_tok[i, -1] = toks
            ctx_pre[i, :-1] = ctx_pre[i, 1:]
            ctx_pre[i, -1] = rows[i]
            rows[i] = out[1]
    wall = time.time() - t0
    for i, res in enumerate(results):
        res.msgs, res.times, rows_out[i] = res.msgs[:n_messages], res.times[:n_messages], rows_out[i][:n_messages]
        res.book_rows = np.stack(rows_out[i]) if rows_out[i] else np.zeros((0, 40), dtype=np.int64)
        res.counters["messages_written"] = len(res.msgs)
        res.wall_s = wall / max(1, B)
    return results


class FMBatchSampler:
    """The flow-matching model as the sampler of rollout_batch_exact. One backbone call per step and window; every
    draw (first or resampled) reuses that state and costs one class-head call and `n_steps` flow-head calls."""

    def __init__(self, model, codec, n_steps=16, temperature=1.0, solver="euler", device="cpu", seed=0):
        import torch
        self.torch = torch
        self.model = model.eval().to(device)
        self.codec, self.n_steps, self.temperature, self.solver, self.device = codec, int(n_steps), float(temperature), solver, device
        self.gen = torch.Generator(device=device).manual_seed(int(seed))
        self.calls = {"backbone_batches": 0, "backbone_window_passes": 0, "flow_head_batches": 0, "flow_head_row_evals": 0, "draws": 0}
        self.clips = {}

    def states(self, contexts, rows=None):
        """rows (the running books) are not an input of the model: it sees the book only through the 40 prefix tokens."""
        torch = self.torch
        x = torch.as_tensor(contexts, dtype=torch.long, device=self.device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
            h = self.model.backbone(x)[:, -1]
        self.calls["backbone_batches"] += 1
        self.calls["backbone_window_passes"] += len(x)
        return h.float()

    def draw(self, states, which):
        from lobfid.fm import sample_messages
        h = states[self.torch.as_tensor(which, dtype=self.torch.long, device=self.device)]
        et, side, values, clips, evals = sample_messages(self.model, self.codec, h, self.gen, self.n_steps, self.temperature, self.solver)
        self.calls["flow_head_batches"] += evals
        self.calls["flow_head_row_evals"] += evals * len(which)
        self.calls["draws"] += len(which)
        for k, v in clips.items():
            self.clips[k] = self.clips.get(k, 0) + v
        values = values.cpu().numpy()
        return et.cpu().numpy(), side.cpu().numpy(), values[:, 0], values[:, 1], values[:, 2]


class CountingSampler:
    """Wraps the existing token sampler of the reference and counts its network calls (five backbone passes per draw)."""

    def __init__(self, inner):
        self.inner = inner
        self.calls = {"backbone_batches": 0, "backbone_window_passes": 0, "draws": 0}

    def __call__(self, contexts, rows):
        self.calls["backbone_batches"] += len(self.inner.ranges)
        self.calls["backbone_window_passes"] += len(self.inner.ranges) * len(contexts)
        self.calls["draws"] += len(contexts)
        return self.inner(contexts, rows)


class ARExactSampler:
    """The reference's token sampler as a sampler of rollout_batch_exact (the `refx` control). Type, side and offset
    are the sampled tokens; size and gap are drawn uniformly from the train-day values inside the sampled bins."""

    def __init__(self, inner, bins, size_values, dt_values, seed=0):
        from lobfid.tokenizer import field_ranges
        self.inner, self.bins, self.fr = CountingSampler(inner), bins, field_ranges(bins)
        self.rng = np.random.default_rng(seed)
        edges_s, edges_d = np.asarray(bins[0]), np.asarray(bins[1])
        sb = np.searchsorted(edges_s, size_values, side="right")
        db = np.where(dt_values == 0, 0, np.searchsorted(edges_d, dt_values, side="right"))
        self.size_table = [np.sort(size_values[sb == b]) for b in range(len(edges_s) + 1)]
        self.dt_table = [np.sort(dt_values[db == b]) for b in range(len(edges_d) + 1)]
        self.calls = self.inner.calls
        self.empty_bin_draws = 0

    def states(self, contexts, rows=None):
        return np.asarray(contexts)

    def _draw_from(self, table, b, fallback):
        if len(table[b]) == 0:                      # a bin no train message fell in: the bin's decode value, counted
            self.empty_bin_draws += 1
            return int(fallback[b])
        return int(table[b][self.rng.integers(len(table[b]))])

    def draw(self, states, which):
        toks = np.asarray(self.inner(states[np.asarray(which)], None), dtype=np.int64)
        fr, K = self.fr, self.bins[2]
        et = toks[:, 0] - fr["type"][0] + 1
        side = np.where(toks[:, 1] == fr["side"][0], 1, -1)
        off = toks[:, 2] - fr["offset"][0] - K
        size = np.array([self._draw_from(self.size_table, b, self.bins.size_values) for b in toks[:, 3] - fr["size"][0]], dtype=np.int64)
        dt = np.array([self._draw_from(self.dt_table, b, self.bins.dt_values) for b in toks[:, 4] - fr["dt"][0]], dtype=np.int64)
        return et, side, off, size, dt


def load_fm(run, step, root):
    import torch
    from lobfid.fm import Codec, FlowLOB
    ckpt = root / "results" / "train" / run / f"ckpt-{step}.pt"
    st = torch.load(ckpt, map_location="cpu")
    with open(st["bins_path"], "rb") as f:
        bins = pickle.load(f)
    model = FlowLOB(**st["config"])
    model.load_state_dict(st["model"])
    return model, Codec.from_state(st["codec"]), bins, ckpt


def stage_rollout(a):
    from lobfid import bench
    from lobfid.pipeline import ROOT, digest_dir, now_pair, sha256_file, write_manifest
    from lobfid.rollouts import drift_by_horizon, load_windows, rollout_batch
    out = ROOT / "results" / a.name
    if not a.name.startswith("fm-"):
        raise SystemExit("the name must start with fm- : these runs are kept apart from the registered variants")
    out.mkdir(parents=True, exist_ok=True)
    windows = load_windows(a.date, a.K, a.context, ROOT, max_windows=a.max_windows)
    ids = [w["real_id"] for w in windows]
    info, extra, device = {"sim": a.sim}, {}, "cpu"
    t0 = time.time()
    if a.sim == "zi":
        from lobfid.zi import fit_rates
        from lobfid.zi_sim import load_train_days, rollout as zi_rollout
        train_dates = ["2019-07-30", "2019-08-30", "2019-10-30"]
        days, _ = load_train_days(train_dates, a.K, "same")
        rates = fit_rates(days, a.K, "same")
        t0 = time.time()
        results = [zi_rollout(rates, w["seed_row"], a.K, a.n_messages, seed=a.seed + w["real_id"], clock0=w["clock0"]) for w in windows]
        info.update({"train_dates": train_dates, "add_reference": "same", "seed_rule": "base + real_id, as lobfid.zi_sim"})
    else:
        import torch
        torch.set_num_threads(4)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        if a.sim in ("ref", "refx"):
            from lobfid.model import LOBTransformer
            from lobfid.sample import ModelBatchSampler
            ckpt = ROOT / "results" / "train" / a.run / f"ckpt-{a.step}.pt"
            st = torch.load(ckpt, map_location="cpu")
            with open(st["bins_path"], "rb") as f:
                bins = pickle.load(f)
            model = LOBTransformer(**st["config"])
            model.load_state_dict(st["model"])
            inner = ModelBatchSampler(model, bins, temperature=a.temperature, device=device, seed=a.seed, zero_prefix=bool(st.get("no_prefix")))
            if a.sim == "ref":
                sampler = CountingSampler(inner)
                t0 = time.time()
                results = rollout_batch(windows, bins, sampler, a.n_messages, a.K, k_resample=a.k_resample, context_messages=a.context)
                info.update({"loop": "lobfid.rollouts.rollout_batch (tokens; size and gap decoded to bin medians)", "temperature": a.temperature})
            else:
                train_dates = ["2019-07-30", "2019-08-30", "2019-10-30"]
                exact = np.concatenate([np.load(ROOT / "results" / "train" / "fm-dataset" / f"exact-{d}.npy") for d in train_dates])
                sampler = ARExactSampler(inner, bins, exact[:, 0], exact[:, 1], seed=a.seed)
                t0 = time.time()
                results = rollout_batch_exact(windows, bins, sampler, a.n_messages, a.K, k_resample=a.k_resample, context_messages=a.context, invalid=a.invalid)
                info.update({"loop": "lobfid.fm_rollout.rollout_batch_exact (exact values to the engine; tokens only for the context)", "temperature": a.temperature,
                             "decode": "size and gap drawn uniformly from the train-day values inside the sampled bins", "within_bin_train_dates": train_dates,
                             "invalid_policy": a.invalid})
                extra["empty_bin_draws"] = sampler.empty_bin_draws
        else:
            model, codec, bins, ckpt = load_fm(a.run, a.step, ROOT)
            sampler = FMBatchSampler(model, codec, n_steps=a.euler_steps, temperature=a.temperature, solver=a.solver, device=device, seed=a.seed)
            t0 = time.time()
            results = rollout_batch_exact(windows, bins, sampler, a.n_messages, a.K, k_resample=a.k_resample, context_messages=a.context, invalid=a.invalid)
            info.update({"loop": "lobfid.fm_rollout.rollout_batch_exact (exact values to the engine; tokens only for the context)", "temperature": a.temperature,
                         "euler_steps": a.euler_steps, "solver": a.solver, "invalid_policy": a.invalid, "codec": codec.state()})
            extra["value_snaps"] = sampler.clips
        info.update({"run": a.run, "step": a.step, "checkpoint_path": str(ckpt), "checkpoint_sha256": sha256_file(ckpt), "context_messages": a.context})
        extra["network_calls"] = sampler.calls
    wall = time.time() - t0
    real_files, cond_files = bench.segment_files(a.date)
    keep = {f"{rid:05d}" for rid in ids}
    real_files = [p for p in real_files if p.name.split("real_id_")[1][:5] in keep]
    cond_files = [p for p in cond_files if p.name.split("real_id_")[1][:5] in keep]
    dirs = bench.assemble_layout(ROOT / "data" / "bench", a.name, "INTC", a.date, real_files, [], cond_files)
    for d in dirs.values():
        for p in d.iterdir():
            if d == dirs["gen_dir"] or p.name.split("real_id_")[1][:5] not in keep:
                p.unlink()
    for res, rid in zip(results, ids):
        export_rollout(res, dirs["gen_dir"], "INTC", a.date, rid, 0)
    failures = aggregate_failures(results)
    n_msgs = failures["counters"]["messages_written"]
    failures["exploratory"] = LABEL
    failures["short_rollouts"] = int(sum(len(r.msgs) < a.n_messages for r in results))
    failures["drift_ticks_by_message_horizon"] = drift_by_horizon(results, ROOT / "data" / "segments" / a.date / "real", a.date, ids)
    failures["latency"] = {"wall_s_total": round(wall, 2), "messages": n_msgs, "batch_windows": len(windows), "ms_per_message": round(1000.0 * wall / max(1, n_msgs), 4),
                           "device": device, "note": "measured wall-clock of the rollout loop for all windows advanced together (the zero-intelligence emitter runs one window at a time on the CPU)"}
    failures.update(extra)
    if "network_calls" in extra:
        nc = extra["network_calls"]
        failures["network_calls_per_message"] = {k: round(v / max(1, n_msgs), 4) for k, v in nc.items()}
    (out / "failures.json").write_text(json.dumps(failures, indent=2) + "\n")
    write_manifest(out / "manifest.json", {
        "variant": a.name, "exploratory": LABEL, "simulator": info, "seeds": {"sampler": a.seed}, "date": a.date, "windows": ids, "n_rollouts": len(results),
        "L_seq": 500, "n_messages_per_rollout": a.n_messages, "k_resample": a.k_resample, "K": a.K, "wall_s": round(wall, 2), "messages": n_msgs,
        "messages_per_s": round(n_msgs / max(wall, 1e-9), 1), "device": device, "counters": failures["counters"], "gen_dir": str(dirs["gen_dir"]),
        "gen_files": digest_dir(dirs["gen_dir"]), "files": {"failures.json": sha256_file(out / "failures.json")}, "scored": False, "scoring_wall_s": None,
        "command": " ".join(sys.argv), **now_pair()})
    print(a.name, a.sim, "rollouts", len(results), "messages", n_msgs, "wall_s", round(wall, 2), "invalid_rate", round(failures["invalid_rate"], 4),
          "skipped", failures["skipped_steps"], "short", failures["short_rollouts"], flush=True)
    return 0


def stage_score(a):
    from lobfid import bench
    from lobfid.pipeline import ROOT, now_pair, sha256_file, write_manifest
    out = ROOT / "results" / a.name
    man = json.loads((out / "manifest.json").read_text())
    base = ROOT / "data" / "bench" / a.name / "INTC" / man["date"]
    dirs = {"real_dir": base / "data_real", "gen_dir": base / "data_gen", "cond_dir": base / "data_cond"}
    entry = bench.run_scores(dirs, variant=a.name, period=man["date"], out_path=out / "scores.json")
    entry["exploratory"] = LABEL
    entry["exploratory_gen_dir"], entry["gen_dir"] = entry["gen_dir"], None   # null: no walk over results/*/scores.json takes this file as a simulator
    bench.validate_scores(entry)
    (out / "scores.json").write_text(json.dumps(entry, indent=2) + "\n")
    man["files"]["scores.json"] = sha256_file(out / "scores.json")
    man.update({"scored": True, "scoring_wall_s": entry.get("wall_s"), "aggregate": {k: entry["aggregate"][k] for k in ("l1_mean", "l1_median", "w1_mean", "w1_median")},
                **now_pair()})
    write_manifest(out / "manifest.json", man)
    print(a.name, "scored", "l1_mean", round(entry["aggregate"]["l1_mean"], 4), "w1_mean", round(entry["aggregate"]["w1_mean"], 4), "wall_s", entry.get("wall_s"), flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="exploratory: rollouts and LOB-Bench scores for the flow-matching test and its two comparisons")
    ap.add_argument("--name", required=True, help="results/<name>/ and data/bench/<name>/; must start with fm-")
    ap.add_argument("--stage", choices=["rollout", "score", "all"], default="all")
    ap.add_argument("--sim", choices=["fm", "ref", "refx", "zi"], default="fm")
    ap.add_argument("--run", default="fm0", help="results/train/<run>/ (fm: a flow-matching run; ref: run1)")
    ap.add_argument("--step", type=int, default=4000)
    ap.add_argument("--date", default="2019-12-30", help="the day whose windows are rolled out; the validation day unless the design is frozen")
    ap.add_argument("--seed", type=int, default=20261106)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--context", type=int, default=100)
    ap.add_argument("--K", type=int, default=15)
    ap.add_argument("--n-messages", type=int, default=400)
    ap.add_argument("--k-resample", type=int, default=3)
    ap.add_argument("--euler-steps", type=int, default=16)
    ap.add_argument("--solver", choices=["euler", "heun"], default="euler")
    ap.add_argument("--invalid", choices=INVALID_POLICIES, default="resample")
    ap.add_argument("--max-windows", type=int, default=None, help="a loop check on fewer windows; the full set is the default")
    a = ap.parse_args(argv)
    rc = 0
    if a.stage in ("rollout", "all"):
        rc = stage_rollout(a)
    if rc == 0 and a.stage in ("score", "all"):
        rc = stage_score(a)
    return rc


if __name__ == "__main__":
    sys.exit(main())
