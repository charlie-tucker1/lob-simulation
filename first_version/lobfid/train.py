# Author: Claude Code, 2026-10-27; revised 2026-11-09; reviewed-by: unreviewed; see ATTRIBUTION.md
"""J4: dataset build + training run (directive §11.3, SPEC S-6, S-11). The tokenized train days and their
book-snapshot prefixes are flat integer arrays resident on the GPU; windows are sampled by index under a recorded
seed and never cross a day boundary; AdamW lr 3e-4, 500 warmup steps, bf16 autocast; checkpoints every N steps
with >= 5 kept; --resume from the last checkpoint; held-out perplexity on the val day, token-level and per field,
on evenly spaced windows (no RNG). --probe-batch measures the batch size against peak VRAM.

  python -m lobfid.train --build-only          # tokenize; writes results/train/dataset/ and prints the counts
  python -m lobfid.train --probe-batch         # peak VRAM per batch size
  python -m lobfid.train --run run1            # the run
Imports lobfid.tokenizer (T1)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import pickle
import subprocess
import sys
import time

import numpy as np
import torch

from lobfid.model import LOBTransformer, loss_on_message_tokens, per_field_perplexity
from lobfid.pipeline import ROOT, add_dt_ns, filter_types, load_lobster_day, trim
from lobfid.simulate import _classify_invalid, pre_state_rows, prefix_tokens_many
from lobfid.tokenizer import encode, field_ranges, fit_bins, vocab_size

N_PREFIX_TOKENS = 40
DATASET_DIR = ROOT / "results" / "train" / "dataset"
DROP_REASON = {"invalid_offset_beyond_k": "clipped_beyond_k", "invalid_crossing": "crossing_in_real_data",
               "invalid_cancel_at_empty": "empty_level_in_real_data", "invalid_market_at_empty": "empty_level_in_real_data"}


def _sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def load_day(date):
    m, b = load_lobster_day(ROOT / "data" / "lobster" / date)
    m, b, _ = trim(m, b)
    m, b, _ = filter_types(m, b)
    return add_dt_ns(m), b


def tokenize_day(msgs, books, bins, K):
    """Tokens and prefix tokens for every addressable row (SPEC S-6). Each row is encoded against the book it
    arrived on (pre_state_rows: the previous book row, rebuilt for the add of a replace pair). Rows outside the
    addressable range are dropped and counted; the first trimmed row has no pre-state and is dropped too."""
    pre, pair_info = pre_state_rows(msgs, books, K)
    n = len(msgs)
    toks = np.zeros((n, 5), dtype=np.uint16)
    keep = np.ones(n, dtype=bool)
    counts = {"clipped_beyond_k": 0, "crossing_in_real_data": 0, "empty_level_in_real_data": 0, "no_pre_state": 1, **pair_info}
    keep[0] = False
    et = msgs["event_type"].to_numpy(); d = msgs["direction"].to_numpy(); p = msgs["price"].to_numpy(); s = msgs["size"].to_numpy(); dt = msgs["dt_ns"].to_numpy()
    for i in range(1, n):
        msg = (int(et[i]), int(d[i]), int(p[i]), int(s[i]), int(dt[i]))
        reason = _classify_invalid(msg, pre[i], K)
        if reason is not None:
            keep[i] = False
            counts[DROP_REASON[reason]] += 1
            continue
        toks[i] = encode(msg, pre[i], bins)
    return toks[keep], prefix_tokens_many(pre[keep], bins), keep, counts


def build_dataset(train_dates, val_date, K, out_dir=DATASET_DIR, extra_dates=()):
    out_dir = pathlib.Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    import pandas as pd
    dates = list(train_dates) + [val_date] + [d for d in extra_dates if d not in train_dates and d != val_date]
    days = {d: load_day(d) for d in dates}
    train_msgs = pd.concat([days[d][0] for d in train_dates], ignore_index=True)
    bins = fit_bins(train_msgs, K)
    with open(out_dir / "bins.pkl", "wb") as f:
        pickle.dump(bins, f)
    manifest = {"train_dates": list(train_dates), "val_date": val_date, "extra_dates": list(extra_dates), "K": K, "vocab": vocab_size(bins),
                "field_ranges": field_ranges(bins), "size_edges": np.asarray(bins[0]).tolist(), "dt_edges": np.asarray(bins[1]).tolist(),
                "size_values": np.asarray(bins.size_values).tolist(), "dt_values": np.asarray(bins.dt_values).tolist(), "days": {}, "files": {}}
    for d, (m, b) in days.items():
        t0 = time.time()
        toks, prefix, keep, counts = tokenize_day(m, b, bins, K)
        for name, arr in ((f"tokens-{d}.npy", toks), (f"prefix-{d}.npy", prefix), (f"keep-{d}.npy", keep)):
            np.save(out_dir / name, arr)
            manifest["files"][name] = _sha(out_dir / name)
        manifest["days"][d] = {"rows": int(len(m)), "kept": int(keep.sum()), **counts, "tokenize_wall_s": round(time.time() - t0, 1)}
        print(f"tokenized {d}: {manifest['days'][d]}", flush=True)
    manifest["files"]["bins.pkl"] = _sha(out_dir / "bins.pkl")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return bins, manifest


def load_dataset(dates, device, ds_dir=DATASET_DIR):
    """(tokens[N, 5], prefix[N, 40], day_bounds) as int16 tensors on `device`, days concatenated in the given order."""
    toks = [np.load(ds_dir / f"tokens-{d}.npy") for d in dates]
    pref = [np.load(ds_dir / f"prefix-{d}.npy") for d in dates]
    bounds, lo = [], 0
    for t in toks:
        bounds.append((lo, lo + len(t)))
        lo += len(t)
    tokens = torch.from_numpy(np.concatenate(toks).astype(np.int16)).to(device)
    prefix = torch.from_numpy(np.concatenate(pref).astype(np.int16)).to(device)
    return tokens, prefix, bounds


def valid_starts(bounds, ctx_msgs):
    """Every start index whose ctx_msgs-message window stays inside one day."""
    return np.concatenate([np.arange(lo, hi - ctx_msgs + 1, dtype=np.int64) for lo, hi in bounds if hi - lo >= ctx_msgs])


def make_batch(tokens, prefix, starts, ctx_msgs):
    """Each window: the 40 prefix tokens of the book its first message arrived on + ctx_msgs x 5 message tokens."""
    starts = torch.as_tensor(starts, dtype=torch.long, device=tokens.device)
    idx = starts[:, None] + torch.arange(ctx_msgs, device=tokens.device)[None]
    body = tokens[idx].reshape(len(starts), ctx_msgs * 5)
    return torch.cat([prefix[starts], body], dim=1).long()


def evaluate(model, tokens, prefix, bounds, bins, ctx_msgs, device, n_windows=400, batch=50, no_prefix=False):
    """Held-out perplexity on evenly spaced windows of the val day (deterministic; directive §18.9)."""
    valid = valid_starts(bounds, ctx_msgs)
    starts = valid[np.linspace(0, len(valid) - 1, n_windows).astype(np.int64)]
    fr = field_ranges(bins)
    model.eval()
    nll_sum = {k: 0.0 for k in ["token_level", *fr]}
    count = {k: 0 for k in nll_sum}
    with torch.no_grad():
        for k in range(0, n_windows, batch):
            x = make_batch(tokens, prefix, starts[k:k + batch], ctx_msgs)
            if no_prefix:
                x[:, :N_PREFIX_TOKENS] = 0
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                logits = model(x)
            lg = logits[:, N_PREFIX_TOKENS - 1:-1].float()
            tg = x[:, N_PREFIX_TOKENS:]
            nll = torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), tg.reshape(-1), reduction="none").view(tg.shape)
            pos = torch.arange(tg.shape[1], device=tg.device) % 5
            nll_sum["token_level"] += float(nll.sum()); count["token_level"] += nll.numel()
            for i, name in enumerate(fr):
                sel = nll[:, pos == i]
                nll_sum[name] += float(sel.sum()); count[name] += sel.numel()
    model.train()
    out = {k: math.exp(nll_sum[k] / max(1, count[k])) for k in nll_sum}
    out["per_message"] = math.exp(nll_sum["token_level"] / max(1, count["token_level"]) * 5)
    out["n_windows"] = int(n_windows)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-dates", nargs="+", default=["2019-07-30", "2019-08-30", "2019-10-30"])
    ap.add_argument("--val-date", default="2019-12-30")
    ap.add_argument("--test-date", default="2020-01-30", help="tokenized with the train bins for the rollouts; never trained or validated on")
    ap.add_argument("--K", type=int, default=15)
    ap.add_argument("--ctx-msgs", type=int, default=100)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--ckpt-every", type=int, default=800, help="fixed at G2 from measured steps/s; >= 5 kept")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20261030)
    ap.add_argument("--run", default="run1")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--probe-batch", action="store_true")
    ap.add_argument("--no-prefix", action="store_true", help="the C1 ablation: zero the 40 prefix tokens")
    ap.add_argument("--layers", type=int, default=6, help="model depth; the proposal's model is 6 (other sizes are extra runs, labelled)")
    ap.add_argument("--d-model", type=int, default=256, help="model width; the proposal's model is 256")
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ffn", type=int, default=1024)
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--rebuild", action="store_true", help="tokenize again even if results/train/dataset/ matches the arguments")
    a = ap.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ds_dir = DATASET_DIR
    ds_manifest = json.loads((ds_dir / "manifest.json").read_text()) if (ds_dir / "manifest.json").exists() else None
    same = ds_manifest is not None and ds_manifest["train_dates"] == a.train_dates and ds_manifest["val_date"] == a.val_date and ds_manifest["K"] == a.K
    if a.rebuild or not same:
        bins, ds_manifest = build_dataset(a.train_dates, a.val_date, a.K, out_dir=ds_dir, extra_dates=[a.test_date])
    else:
        with open(ds_dir / "bins.pkl", "rb") as f:
            bins = pickle.load(f)
    if a.build_only:
        print(json.dumps(ds_manifest["days"], indent=1)); return 0
    run_dir = ROOT / "results" / "train" / a.run
    run_dir.mkdir(parents=True, exist_ok=True)
    tokens, prefix, bounds = load_dataset(a.train_dates, device, ds_dir)
    val_tokens, val_prefix, val_bounds = load_dataset([a.val_date], device, ds_dir)
    starts_pool = valid_starts(bounds, a.ctx_msgs)
    model = LOBTransformer(vocab_size(bins), d=a.d_model, layers=a.layers, heads=a.heads, ffn=a.ffn, max_len=N_PREFIX_TOKENS + 5 * a.ctx_msgs).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup))
    rng = np.random.default_rng(a.seed)
    step0 = 0
    ckpts = sorted(run_dir.glob("ckpt-*.pt"), key=lambda p: int(p.stem.split("-")[1]))
    if a.resume and ckpts:
        st = torch.load(ckpts[-1], map_location=device)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"]); step0 = st["step"]
        rng = np.random.default_rng(a.seed + step0)
    if a.probe_batch:
        for b in (8, 16, 32, 64, 128, 256):
            try:
                if device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                x = make_batch(tokens, prefix, starts_pool[rng.integers(0, len(starts_pool), size=b)], a.ctx_msgs)
                t0 = time.time()
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                    loss = loss_on_message_tokens(model(x), x, N_PREFIX_TOKENS)
                loss.backward(); opt.zero_grad()
                if device == "cuda":
                    torch.cuda.synchronize()
                print(f"batch {b}: peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, one fwd+bwd {time.time() - t0:.3f} s (first call includes warm-up)" if device == "cuda" else f"batch {b}: ok (cpu)")
            except RuntimeError as e:
                print(f"batch {b}: {str(e)[:80]}"); break
        return 0
    git = lambda *args: subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    manifest = {"run": a.run, "config": vars(a), "git_sha": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain")),
                "torch": torch.__version__, "cuda": torch.version.cuda, "device": device,
                "vram_total_gib": (torch.cuda.get_device_properties(0).total_memory / 2**30) if device == "cuda" else None,
                "n_params_non_embedding": model.n_params(), "vocab": vocab_size(bins), "dataset": ds_manifest["days"], "dataset_files": ds_manifest["files"],
                "bin_edges": {"size": ds_manifest["size_edges"], "dt": ds_manifest["dt_edges"]}, "train_windows_available": int(len(starts_pool)),
                "started_step": step0, "checkpoints": {}, "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "started_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())}
    if a.resume and (run_dir / "manifest.json").exists():
        manifest["checkpoints"] = json.loads((run_dir / "manifest.json").read_text()).get("checkpoints", {})
    t0 = time.time()
    model.train()
    for step in range(step0, a.steps):
        x = make_batch(tokens, prefix, starts_pool[rng.integers(0, len(starts_pool), size=a.batch)], a.ctx_msgs)
        if a.no_prefix:
            x[:, :N_PREFIX_TOKENS] = 0
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
            loss = loss_on_message_tokens(model(x), x, N_PREFIX_TOKENS)
        if not math.isfinite(loss.item()):
            manifest["nan_at_step"] = step
            (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
            print(f"loss not finite at step {step}: stop (relaunch once at lr 1e-4 is the G2 rule)"); return 2
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if (step + 1) % 50 == 0:
            print(f"step {step + 1} loss {loss.item():.4f} {(step + 1 - step0) / (time.time() - t0):.2f} steps/s", flush=True)
        if (step + 1) % a.ckpt_every == 0 or step + 1 == a.steps:
            p = run_dir / f"ckpt-{step + 1}.pt"
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step + 1, "config": model.config,
                        "bins_path": str(ds_dir / "bins.pkl"), "no_prefix": a.no_prefix}, p)
            ppl = evaluate(model, val_tokens, val_prefix, val_bounds, bins, a.ctx_msgs, device, no_prefix=a.no_prefix)
            manifest["checkpoints"][str(step + 1)] = {"path": str(p), "sha256": _sha(p), "val_perplexity": ppl, "loss": loss.item()}
            manifest.update({"steps_done": step + 1, "wall_s": round(time.time() - t0, 1), "steps_per_s": round((step + 1 - step0) / (time.time() - t0), 3),
                             "peak_vram_gib": (torch.cuda.max_memory_allocated() / 2**30) if device == "cuda" else None})
            (run_dir / "perplexity.json").write_text(json.dumps({k: v["val_perplexity"] for k, v in manifest["checkpoints"].items()}, indent=2))
            manifest["files"] = {"perplexity.json": _sha(run_dir / "perplexity.json")}   # SPEC S-8: a cited results file is listed with its sha256
            (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
            print(f"checkpoint {step + 1}: val perplexity {ppl}", flush=True)
    manifest["ended"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
