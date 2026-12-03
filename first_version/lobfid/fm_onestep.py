# Author: Claude Code, 2026-12-01; reviewed-by: unreviewed; see ATTRIBUTION.md
"""EXPLORATORY, added 2026-12-01 after the registered analysis; enters no registered correlation.

One-step check on the validation day, no rollout and no engine: for 400 evenly spaced real windows (the windows of
lobfid.train.evaluate) and each of their 100 messages, one next message is sampled from the model given the REAL
context, and the sampled fields are compared with the real next messages as marginal distributions (total variation
distance; 0 = same histogram). It shows what the output head does before any error can build up in a rollout.

  flow-matching runs   class, then the flow at the given Euler steps (lobfid.fm.sample_messages): a joint sample.
  the reference        each of the five tokens sampled from its masked logits given the real context AND the real
                       earlier fields of the same message (one forward pass): per-field marginals, slightly kinder
                       to the reference than a joint sample would be. Size and gap are compared in the 16 bins.

  python -m lobfid.fm_onestep --fm-runs fm0 fm1 --euler 16 --ref-run run1
writes results/fm-summary/onestep-2019-12-30.json (and lists it in the manifest there). CPU only (about 15 s per model)."""
from __future__ import annotations

import argparse
import json
import pickle
import sys

import numpy as np
import torch

from lobfid.pipeline import ROOT, now_pair, sha256_file, write_manifest
from lobfid.tokenizer import field_ranges
from lobfid.train import DATASET_DIR, load_dataset, make_batch, valid_starts

LABEL = "EXPLORATORY: added 2026-12-01 after the registered analysis; enters no registered correlation"
N_WINDOWS, BATCH, CTX = 400, 50, 100
OFFSETS = list(range(-2, 11))


def _hist(x, n):
    return torch.bincount(x, minlength=n).double() / max(1, len(x))


def _tv(a, b, n):
    return float(0.5 * (_hist(a, n) - _hist(b, n)).abs().sum())


def summarize(real, gen, bins):
    """real, gen: dicts of int64 tensors type (1..4), side_idx, offset (ticks), size_bin, dt_bin (the 16 tokenizer bins)."""
    K = bins[2]
    off = lambda d, m=None: (d["offset"] if m is None else d["offset"][m]).clamp(-K, K) + K
    out = {"n_messages": int(len(real["type"])),
           "tv": {"type_side": _tv((real["type"] - 1) * 2 + real["side_idx"], (gen["type"] - 1) * 2 + gen["side_idx"], 8), "offset": _tv(off(real), off(gen), 2 * K + 1),
                  "size_16_bins": _tv(real["size_bin"], gen["size_bin"], 16), "dt_16_bins": _tv(real["dt_bin"], gen["dt_bin"], 16)},
           "offset_by_type": {}}
    for t, name in ((1, "add"), (3, "delete"), (4, "execution")):
        r, g = off(real, real["type"] == t), off(gen, gen["type"] == t)
        pr, pg = _hist(r, 2 * K + 1), _hist(g, 2 * K + 1)
        out["offset_by_type"][name] = {"tv": _tv(r, g, 2 * K + 1), "n_real": int(len(r)), "n_sampled": int(len(g)),
                                       "share_by_offset": {str(o): {"real": float(pr[o + K]), "sampled": float(pg[o + K])} for o in OFFSETS}}
    out["dt_bin_shares"] = {"real": _hist(real["dt_bin"], 16).tolist(), "sampled": _hist(gen["dt_bin"], 16).tolist()}
    out["size_bin_shares"] = {"real": _hist(real["size_bin"], 16).tolist(), "sampled": _hist(gen["size_bin"], 16).tolist()}
    return out


def _split_tokens(tok, bins):
    fr = field_ranges(bins)
    return {"type": tok[:, 0] - fr["type"][0] + 1, "side_idx": tok[:, 1] - fr["side"][0], "offset": tok[:, 2] - fr["offset"][0] - bins[2],
            "size_bin": tok[:, 3] - fr["size"][0], "dt_bin": tok[:, 4] - fr["dt"][0]}


@torch.no_grad()
def reference_one_step(run, step, date, seed=7):
    from lobfid.model import LOBTransformer
    ckpt = ROOT / "results" / "train" / run / f"ckpt-{step}.pt"
    st = torch.load(ckpt, map_location="cpu")
    with open(st["bins_path"], "rb") as f:
        bins = pickle.load(f)
    model = LOBTransformer(**st["config"])
    model.load_state_dict(st["model"])
    model.eval()
    tokens, prefix, bounds = load_dataset([date], "cpu", DATASET_DIR)
    valid = valid_starts(bounds, CTX)
    starts = valid[np.linspace(0, len(valid) - 1, N_WINDOWS).astype(np.int64)]
    gen = torch.Generator().manual_seed(seed)
    ranges = list(field_ranges(bins).values())
    real, samp = [], []
    for k in range(0, N_WINDOWS, BATCH):
        x = make_batch(tokens, prefix, starts[k:k + BATCH], CTX)
        logits = model(x)[:, 39:-1].float()                      # position p predicts token p + 1; tokens 40.. are the messages
        tg = x[:, 40:]
        pos = torch.arange(tg.shape[1]) % 5
        s = torch.zeros_like(tg)
        for i, (lo, hi) in enumerate(ranges):
            lg = logits[:, pos == i, lo:hi]
            s[:, pos == i] = torch.multinomial(torch.softmax(lg.reshape(-1, hi - lo), -1), 1, generator=gen).view(len(x), -1) + lo
        real.append(tg.reshape(-1, 5)); samp.append(s.reshape(-1, 5))
    out = summarize(_split_tokens(torch.cat(real), bins), _split_tokens(torch.cat(samp), bins), bins)
    out.update({"model": "autoregressive reference, per-field samples given the real earlier fields", "checkpoint": str(ckpt), "checkpoint_sha256": sha256_file(ckpt)})
    return out


@torch.no_grad()
def flow_one_step(run, step, date, euler, solver="euler", seed=7):
    from lobfid.fm import Codec, FlowLOB, message_states, sample_messages
    from lobfid.fm_train import load_exact, targets_from, window_inputs
    ckpt = ROOT / "results" / "train" / run / f"ckpt-{step}.pt"
    st = torch.load(ckpt, map_location="cpu")
    with open(st["bins_path"], "rb") as f:
        bins = pickle.load(f)
    model = FlowLOB(**st["config"])
    model.load_state_dict(st["model"])
    model.eval()
    codec = Codec.from_state(st["codec"])
    tokens, prefix, bounds = load_dataset([date], "cpu", DATASET_DIR)
    type_idx, side_idx, values = targets_from(tokens, load_exact([date], "cpu"), bins)
    valid = valid_starts(bounds, CTX)
    starts = valid[np.linspace(0, len(valid) - 1, N_WINDOWS).astype(np.int64)]
    gen = torch.Generator().manual_seed(seed)
    R = {"type": [], "side_idx": [], "v": []}
    G = {"type": [], "side_idx": [], "v": []}
    for k in range(0, N_WINDOWS, BATCH):
        x, idx = window_inputs(tokens, prefix, starts[k:k + BATCH], CTX)
        hs = message_states(model.backbone(x)).float()
        et, side, v, _, _ = sample_messages(model, codec, hs.reshape(-1, hs.shape[-1]), gen, n_steps=euler, solver=solver)
        R["type"].append(type_idx[idx].reshape(-1) + 1); R["side_idx"].append(side_idx[idx].reshape(-1)); R["v"].append(values[idx].reshape(-1, 3))
        G["type"].append(et); G["side_idx"].append((1 - side) // 2); G["v"].append(v)
    size_edges, dt_edges = torch.as_tensor(np.asarray(bins[0])), torch.as_tensor(np.asarray(bins[1]))

    def pack(d):
        v = torch.cat(d["v"])
        return {"type": torch.cat(d["type"]), "side_idx": torch.cat(d["side_idx"]), "offset": v[:, 0], "size_bin": torch.bucketize(v[:, 1].double(), size_edges, right=True),
                "dt_bin": torch.bucketize(v[:, 2].double(), dt_edges, right=True)}
    out = summarize(pack(R), pack(G), bins)
    out.update({"model": "flow matching, joint sample (class, then flow)", "euler_steps": euler, "solver": solver, "checkpoint": str(ckpt), "checkpoint_sha256": sha256_file(ckpt),
                "atoms": codec.state()["atoms"]})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="exploratory: one-step marginals on the validation day, reference and flow-matching runs")
    ap.add_argument("--fm-runs", nargs="*", default=[])
    ap.add_argument("--euler", type=int, nargs="+", default=[16])
    ap.add_argument("--solver", choices=["euler", "heun"], default="euler")
    ap.add_argument("--ref-run", default="run1")
    ap.add_argument("--step", type=int, default=4000)
    ap.add_argument("--date", default="2019-12-30", help="the validation day; this script is not for the test day")
    a = ap.parse_args(argv)
    if a.date != "2019-12-30":
        raise SystemExit("the one-step check is a tuning tool: validation day only")
    torch.set_num_threads(4)
    out_dir = ROOT / "results" / "fm-summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"onestep-{a.date}.json"
    out = json.loads(path.read_text()) if path.exists() else {"exploratory": LABEL, "date": a.date, "n_windows": N_WINDOWS, "models": {}}
    if a.ref_run:
        key = f"ref-{a.ref_run}-s{a.step}"
        if key not in out["models"]:
            out["models"][key] = reference_one_step(a.ref_run, a.step, a.date)
        print(key, out["models"][key]["tv"], flush=True)
    for run in a.fm_runs:
        for e in a.euler:
            key = f"{run}-s{a.step}-{a.solver}{e}"
            out["models"][key] = flow_one_step(run, a.step, a.date, e, a.solver)
            print(key, out["models"][key]["tv"], flush=True)
    path.write_text(json.dumps(out, indent=1) + "\n")
    man_path = out_dir / "manifest.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {"exploratory": LABEL, "files": {}}
    man["files"][path.name] = sha256_file(path)
    man.update(now_pair())
    write_manifest(man_path, man)
    return 0


if __name__ == "__main__":
    sys.exit(main())
