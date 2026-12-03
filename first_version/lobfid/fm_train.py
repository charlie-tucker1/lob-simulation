# Author: Claude Code, 2026-12-01; reviewed-by: unreviewed; see ATTRIBUTION.md
"""EXPLORATORY, added 2026-12-01 after the registered analysis; enters no registered correlation.

Training of the flow-matching model (lobfid.fm) on the same three train days, the same windows (the window seed and
draw rule of lobfid.train), the same optimiser settings and the same number of steps as the autoregressive run1, so
that the comparison isolates the output side. The inputs are the token arrays lobfid.train already wrote; the exact
sizes and time gaps the tokens discard are read again from the LOBSTER days and stored row-aligned with them.

  python -m lobfid.fm_train --build-only                       # results/train/fm-dataset/exact-<day>.npy
  python -m lobfid.fm_train --run fm0                          # plain: type x side classes, three dequantized flow targets
  python -m lobfid.fm_train --run fm1 --dt-atoms 0 --size-atoms 100,200,300,400,500,600,700,800,900,1000
Writes results/train/<run>/{ckpt-<step>.pt, manifest.json, train.log}. Validation numbers in the manifest are from the
validation day 2019-12-30 only; nothing here reads the test day. There are no bits per message: the class head has a
cross-entropy, the flow head a regression loss, and their sum is not a likelihood of the message."""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import pickle
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from lobfid.fm import FIELDS, N_PREFIX_TOKENS, Codec, FlowLOB, fit_codec, flow_matching_loss, message_states, sample_messages
from lobfid.pipeline import ROOT, sha256_file
from lobfid.tokenizer import field_ranges, vocab_size
from lobfid.train import DATASET_DIR, load_dataset, load_day, make_batch, valid_starts

FM_DATASET_DIR = ROOT / "results" / "train" / "fm-dataset"
LABEL = "EXPLORATORY: added 2026-12-01 after the registered analysis; enters no registered correlation"


def build_exact(dates, bins, ds_dir=DATASET_DIR, out_dir=FM_DATASET_DIR):
    """exact-<day>.npy: int64 [rows kept by lobfid.train, 2] = (size, dt_ns), aligned with tokens-<day>.npy. The
    alignment is checked on every row: the size bin and the gap bin of the exact values equal the stored tokens."""
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fr = field_ranges(bins)
    manifest = {"exploratory": LABEL, "source_dataset": str(ds_dir), "source_manifest_sha256": sha256_file(ds_dir / "manifest.json"), "days": {}, "files": {}}
    for d in dates:
        m, _ = load_day(d)
        keep = np.load(ds_dir / f"keep-{d}.npy")
        toks = np.load(ds_dir / f"tokens-{d}.npy").astype(np.int64)
        if len(keep) != len(m) or int(keep.sum()) != len(toks):
            raise ValueError(f"{d}: the LOBSTER day has {len(m)} rows, the keep mask {len(keep)} with {int(keep.sum())} kept, the tokens {len(toks)}")
        exact = np.stack([m["size"].to_numpy()[keep], m["dt_ns"].to_numpy()[keep]], axis=1).astype(np.int64)
        size_bin = np.searchsorted(bins[0], exact[:, 0], side="right") + fr["size"][0]
        dt_bin = np.where(exact[:, 1] == 0, 0, np.searchsorted(bins[1], exact[:, 1], side="right")) + fr["dt"][0]
        ok = bool(np.all(size_bin == toks[:, 3]) and np.all(dt_bin == toks[:, 4]))
        if not ok:
            raise ValueError(f"{d}: exact sizes or gaps do not fall in the bins of the stored tokens: not aligned")
        np.save(out_dir / f"exact-{d}.npy", exact)
        manifest["files"][f"exact-{d}.npy"] = sha256_file(out_dir / f"exact-{d}.npy")
        manifest["days"][d] = {"rows": int(len(exact)), "aligned_with_tokens": ok, "dt_zero_share": float(np.mean(exact[:, 1] == 0)),
                               "size_100_share": float(np.mean(exact[:, 0] == 100)), "size_round_lot_share": float(np.mean(exact[:, 0] % 100 == 0))}
        print(f"exact {d}: {manifest['days'][d]}", flush=True)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def load_exact(dates, device, out_dir=FM_DATASET_DIR):
    return torch.from_numpy(np.concatenate([np.load(pathlib.Path(out_dir) / f"exact-{d}.npy") for d in dates])).to(device)


def targets_from(tokens, exact, bins):
    """(type index, side index, values[N, 3] = (offset ticks, size, dt_ns)) for every row, on the device of `tokens`."""
    fr = field_ranges(bins)
    t = tokens.long()
    offset = t[:, 2] - fr["offset"][0] - bins[2]
    return t[:, 0] - fr["type"][0], t[:, 1] - fr["side"][0], torch.stack([offset, exact[:, 0], exact[:, 1]], dim=1)


def window_inputs(tokens, prefix, starts, ctx_msgs):
    """x[B, 40 + 5 (ctx_msgs - 1)] and the row index of each of the ctx_msgs target messages, idx[B, ctx_msgs]. The
    last message of a window is a target only, so its tokens are not an input: that is the sequence a rollout feeds."""
    starts = torch.as_tensor(starts, dtype=torch.long, device=tokens.device)
    x = make_batch(tokens, prefix, starts, ctx_msgs)[:, :N_PREFIX_TOKENS + 5 * (ctx_msgs - 1)]
    return x, starts[:, None] + torch.arange(ctx_msgs, device=tokens.device)[None]


def states(model, x, device):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
        h = model.backbone(x)
    return message_states(h).float()


def _tv(a, b, n):
    pa = torch.bincount(a, minlength=n).double() / max(1, len(a))
    pb = torch.bincount(b, minlength=n).double() / max(1, len(b))
    return float(0.5 * (pa - pb).abs().sum())


@torch.no_grad()
def evaluate(model, codec, bins, data, ctx_msgs, device, n_windows=400, batch=50, repeats=4, euler=(), seed=7):
    """Validation day, evenly spaced windows (no RNG in the choice). Class cross-entropy (nats per message; also of
    type x side alone, summed over the atom classes), the flow loss under a fixed noise seed, and, for each Euler step
    count in `euler`, one sampled next message per real context compared with the real next message field by field."""
    tokens, prefix, bounds, type_idx, side_idx, values, cls = data
    valid = valid_starts(bounds, ctx_msgs)
    starts = valid[np.linspace(0, len(valid) - 1, n_windows).astype(np.int64)]
    gen = torch.Generator(device=device).manual_seed(seed)
    model.eval()
    n_tail = codec.n_classes // 8
    ce_sum = ts_sum = fm_sum = 0.0
    n = 0
    real_v, real_ts, gen_v = [], [], {k: [] for k in euler}
    gen_ts = {k: [] for k in euler}
    for k in range(0, n_windows, batch):
        x, idx = window_inputs(tokens, prefix, starts[k:k + batch], ctx_msgs)
        hs = states(model, x, device)
        flat = hs.reshape(-1, hs.shape[-1])
        c, v = cls[idx].reshape(-1), values[idx].reshape(-1, 3)
        logp = torch.log_softmax(model.cls(flat), dim=-1)
        ce_sum += float(-logp.gather(1, c[:, None]).sum())
        ts = type_idx[idx].reshape(-1) * 2 + side_idx[idx].reshape(-1)
        ts_sum += float(-torch.logsumexp(logp.view(-1, 8, n_tail), dim=-1).gather(1, ts[:, None]).sum())
        fm_sum += float(flow_matching_loss(model, codec, flat, c, v, gen, repeats)) * len(c)
        n += len(c)
        real_v.append(v); real_ts.append(ts)
        for steps in euler:
            et, side, sv, _, _ = sample_messages(model, codec, flat, gen, n_steps=steps)
            gen_v[steps].append(sv); gen_ts[steps].append((et - 1) * 2 + (1 - side) // 2)
    model.train()
    out = {"n_windows": int(n_windows), "n_messages": int(n), "class_nll_nats": ce_sum / n, "type_side_nll_nats": ts_sum / n, "flow_loss": fm_sum / n}
    if euler:
        rv, rts = torch.cat(real_v), torch.cat(real_ts)
        K = codec.K
        size_edges = torch.as_tensor(np.asarray(bins[0]), device=rv.device)
        dt_edges = torch.as_tensor(np.asarray(bins[1]), device=rv.device)
        binned = lambda v: (torch.bucketize(v[:, 1].double(), size_edges, right=True), torch.bucketize(v[:, 2].double(), dt_edges, right=True))
        shares = lambda v: {"size_100": float((v[:, 1] == 100).double().mean()), "size_round_lot": float((v[:, 1] % 100 == 0).double().mean()),
                            "dt_zero": float((v[:, 2] == 0).double().mean()), "offset_zero": float((v[:, 0] == 0).double().mean()),
                            "offset_negative": float((v[:, 0] < 0).double().mean()), "offset_beyond_k": float((v[:, 0].abs() >= K).double().mean())}
        rs, rd = binned(rv)
        out["one_step"] = {"note": "one sampled next message per real validation context against the real next message; tv = total variation distance",
                           "real_shares": shares(rv)}
        for steps in euler:
            gv, gts = torch.cat(gen_v[steps]), torch.cat(gen_ts[steps])
            gs, gd = binned(gv)
            off = lambda v: v[:, 0].clamp(-K, K) + K
            out["one_step"][str(steps)] = {"tv_type_side": _tv(rts, gts, 8), "tv_offset": _tv(off(rv), off(gv), 2 * K + 1), "tv_size_16_bins": _tv(rs, gs, 16),
                                           "tv_dt_16_bins": _tv(rd, gd, 16), "shares": shares(gv)}
    return out


def parse_atoms(text):
    return tuple(int(v) for v in text.split(",") if v.strip() != "")


def main(argv=None):
    ap = argparse.ArgumentParser(description="exploratory: train the flow-matching model of lobfid.fm")
    ap.add_argument("--train-dates", nargs="+", default=["2019-07-30", "2019-08-30", "2019-10-30"])
    ap.add_argument("--val-date", default="2019-12-30")
    ap.add_argument("--ctx-msgs", type=int, default=100)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--ckpt-every", type=int, default=800)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20261030, help="the window seed of run1")
    ap.add_argument("--run", default="fm0", help="results/train/<run>/; must start with fm")
    ap.add_argument("--repeats", type=int, default=4, help="(t, noise) draws per target and step in the flow loss")
    ap.add_argument("--flow-weight", type=float, default=1.0)
    ap.add_argument("--offset-atoms", default="", help="comma-separated tick offsets that become classes")
    ap.add_argument("--size-atoms", default="", help="comma-separated sizes that become classes")
    ap.add_argument("--dt-atoms", default="", help="comma-separated gaps in ns that become classes (0 = same timestamp)")
    ap.add_argument("--offset-dequant", type=float, default=1.0, help="width of the uniform noise on the tick offset (1 = the whole tick)")
    ap.add_argument("--head-width", type=int, default=256)
    ap.add_argument("--head-blocks", type=int, default=4)
    ap.add_argument("--fourier", type=int, default=0)
    ap.add_argument("--eval-euler", type=int, nargs="*", default=[8, 16, 32])
    ap.add_argument("--build-only", action="store_true")
    a = ap.parse_args(argv)
    if not a.run.startswith("fm"):
        raise SystemExit("the run name must start with fm: these runs are kept apart from the registered ones")
    torch.set_num_threads(4)
    with open(DATASET_DIR / "bins.pkl", "rb") as f:
        bins = pickle.load(f)
    ds_manifest = json.loads((DATASET_DIR / "manifest.json").read_text())
    if ds_manifest["train_dates"] != a.train_dates or ds_manifest["val_date"] != a.val_date:
        raise SystemExit("results/train/dataset/ was built for other days; this script never rebuilds it")
    fm_man_path = FM_DATASET_DIR / "manifest.json"
    dates = a.train_dates + [a.val_date]
    if not fm_man_path.exists() or any(d not in json.loads(fm_man_path.read_text())["days"] for d in dates):
        build_exact(dates, bins)
    fm_manifest = json.loads(fm_man_path.read_text())
    if a.build_only:
        print(json.dumps(fm_manifest["days"], indent=1)); return 0
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = ROOT / "results" / "train" / a.run
    run_dir.mkdir(parents=True, exist_ok=True)
    K = bins[2]
    tokens, prefix, bounds = load_dataset(a.train_dates, device, DATASET_DIR)
    type_idx, side_idx, values = targets_from(tokens, load_exact(a.train_dates, device), bins)
    atoms = (parse_atoms(a.offset_atoms), parse_atoms(a.size_atoms), parse_atoms(a.dt_atoms))
    codec = fit_codec(values, K, atoms, offset_dequant=a.offset_dequant)
    cls = codec.class_id(type_idx, side_idx, codec.atom_index(values))
    vt, vp, vb = load_dataset([a.val_date], device, DATASET_DIR)
    v_type, v_side, v_values = targets_from(vt, load_exact([a.val_date], device), bins)
    val = (vt, vp, vb, v_type, v_side, v_values, codec.class_id(v_type, v_side, codec.atom_index(v_values)))
    atom_share = {FIELDS[f]: float((codec.atom_index(values)[:, f] > 0).double().mean()) for f in range(3)}
    starts_pool = valid_starts(bounds, a.ctx_msgs)
    torch.manual_seed(a.seed)      # added 07:45 on 2026-12-01: runs whose manifest lacks "torch_init_seeded" drew their initial weights unseeded
    model = FlowLOB(vocab_size(bins), codec.factor_sizes, max_len=N_PREFIX_TOKENS + 5 * a.ctx_msgs, head_width=a.head_width, head_blocks=a.head_blocks,
                    fourier=a.fourier).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / a.warmup))
    rng = np.random.default_rng(a.seed)
    gen = torch.Generator(device=device).manual_seed(a.seed)
    git = lambda *args: subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    manifest = {"run": a.run, "exploratory": LABEL, "config": vars(a), "git_sha": git("rev-parse", "HEAD"), "torch": torch.__version__, "device": device,
                "n_params": model.n_params(), "model_config": model.config, "codec": codec.state(), "n_classes": codec.n_classes,
                "atom_share_train": atom_share, "vocab": vocab_size(bins), "dataset_files": ds_manifest["files"], "exact_files": fm_manifest["files"],
                "train_windows_available": int(len(starts_pool)), "checkpoints": {}, "likelihood": "none: flow matching gives no exact bits per message", "torch_init_seeded": True,
                "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "command": " ".join(sys.argv)}
    print(json.dumps({k: manifest[k] for k in ("n_params", "codec", "n_classes", "atom_share_train")}), flush=True)
    t0 = time.time()
    model.train()
    for step in range(a.steps):
        x, idx = window_inputs(tokens, prefix, starts_pool[rng.integers(0, len(starts_pool), size=a.batch)], a.ctx_msgs)
        hs = states(model, x, device)
        flat = hs.reshape(-1, hs.shape[-1])
        c = cls[idx].reshape(-1)
        ce = F.cross_entropy(model.cls(flat), c)
        fm = flow_matching_loss(model, codec, flat, c, values[idx].reshape(-1, 3), gen, a.repeats)
        loss = ce + a.flow_weight * fm
        if not math.isfinite(loss.item()):
            manifest["nan_at_step"] = step
            (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
            print(f"loss not finite at step {step}: stop", flush=True); return 2
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if (step + 1) % 50 == 0:
            print(f"step {step + 1} loss {loss.item():.4f} class {ce.item():.4f} flow {fm.item():.4f} {(step + 1) / (time.time() - t0):.2f} steps/s", flush=True)
        if (step + 1) % a.ckpt_every == 0 or step + 1 == a.steps:
            p = run_dir / f"ckpt-{step + 1}.pt"
            torch.save({"model": model.state_dict(), "step": step + 1, "config": model.config, "codec": codec.state(), "bins_path": str(DATASET_DIR / "bins.pkl")}, p)
            last = step + 1 == a.steps
            ev = evaluate(model, codec, bins, val, a.ctx_msgs, device, euler=tuple(a.eval_euler) if last else ())
            manifest["checkpoints"][str(step + 1)] = {"path": str(p), "sha256": sha256_file(p), "val": ev, "train_loss": loss.item(), "train_class": ce.item(), "train_flow": fm.item()}
            manifest.update({"steps_done": step + 1, "wall_s": round(time.time() - t0, 1), "steps_per_s": round((step + 1) / (time.time() - t0), 3),
                             "peak_vram_gib": (torch.cuda.max_memory_allocated() / 2**30) if device == "cuda" else None})
            (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
            print(f"checkpoint {step + 1}: val {json.dumps(ev)}", flush=True)
    manifest["ended"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
