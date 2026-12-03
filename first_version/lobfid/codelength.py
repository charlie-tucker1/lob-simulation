# Author: Claude Code, 2026-11-21; reviewed-by: unreviewed; see ATTRIBUTION.md
"""Codelength of a transformer variant in bits per message: the third ruler beside the LOB-Bench distance and the
cost error (added 2026-11-21; the definitions were fixed before any transformer score was read).

A model that gives probability p to the token that really came next could store that token in -log2 p bits. Summed
over the five tokens of a message this is the message's codelength; averaged over held-out messages it is "bits per
message", and 2 ** (bits per token) is the perplexity that lobfid.train already writes.

Two measurements per variant and day:

  last_message   the code the variant samples from during a rollout. lobfid.rollouts draws every message from the
                 book snapshot before the oldest context message plus the context - 1 messages before it, with each
                 position restricted to its own field's tokens and the logits divided by the temperature
                 (lobfid.sample.ModelBatchSampler). So: over n evenly spaced windows of `context` messages, the bits
                 of each window's LAST message under exactly that distribution.
  all_positions  every message of 400 evenly spaced windows, the windows of lobfid.train.evaluate. Reported with the
                 variant's own restriction and temperature, and once with no restriction at temperature 1, which for
                 context = the trained context must reproduce results/train/<run>/perplexity.json (a check of this
                 file against the training code).

  python -m lobfid.codelength --variant tf-s4000-T1.0-C100      # reads results/<variant>/manifest.json
  python -m lobfid.codelength --all                             # every rolled-out transformer variant
writes results/<variant>/codelength.json. Every number here is a measurement."""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import pickle
import sys
import time

import numpy as np

N_PREFIX_TOKENS = 40
LN2 = math.log(2.0)


def field_mask(ranges, vocab, device):
    """[5, vocab] additive mask: 0 inside the field's half-open token range, -inf outside."""
    import torch
    m = torch.full((len(ranges), vocab), float("-inf"), device=device)
    for i, (lo, hi) in enumerate(ranges):
        m[i, lo:hi] = 0.0
    return m


def window_bits(model, x, ranges, temperature=1.0, restrict=True, autocast=False):
    """x: [B, 40 + 5 * C] tokens (prefix then C messages). Returns bits[B, C, 5]: -log2 of the probability the model
    gives each message token, from softmax(logits / temperature) over the token's own field (restrict=True, what the
    sampler draws from) or over the whole vocabulary (restrict=False, what training's perplexity measures)."""
    import torch
    with torch.no_grad():
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bool(autocast)):
            logits = model(x)
        lg = logits[:, N_PREFIX_TOKENS - 1:-1].float() / float(temperature)
        tg = x[:, N_PREFIX_TOKENS:]
        if restrict:
            pos = torch.arange(tg.shape[1], device=tg.device) % len(ranges)
            lg = lg + field_mask(ranges, lg.shape[-1], lg.device)[pos][None]
        nll = torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), tg.reshape(-1), reduction="none").view(tg.shape)
    return (nll.double() / LN2).view(x.shape[0], -1, len(ranges))


def _summary(bits, names):
    """bits: [n_messages, 5] float64 (cpu). Per-field and per-message means, with the standard error of the message mean."""
    per_msg = bits.sum(dim=1)
    n = int(per_msg.numel())
    out = {"n_messages": n, "bits_per_message": float(per_msg.mean()),
           "se_bits_per_message": float(per_msg.std(unbiased=True) / math.sqrt(n)) if n > 1 else None,
           "per_field_bits": {name: float(bits[:, i].mean()) for i, name in enumerate(names)}}
    out["per_message_perplexity"] = float(2.0 ** out["bits_per_message"])
    return out


def measure(model, tokens, prefix, bounds, bins, context, temperature, device, zero_prefix=False, n_last=20000, n_all=400, batch_last=250, batch_all=50):
    """Both measurements on one day's arrays (as lobfid.train.load_dataset returns them)."""
    import torch
    from lobfid.tokenizer import field_ranges
    from lobfid.train import make_batch, valid_starts
    fr = field_ranges(bins)
    names, ranges = list(fr), list(fr.values())
    valid = valid_starts(bounds, context)
    auto = device == "cuda"
    model.eval()

    def run(starts, batch, temperature, restrict, last_only):
        chunks = []
        for k in range(0, len(starts), batch):
            x = make_batch(tokens, prefix, starts[k:k + batch], context)
            if zero_prefix:
                x[:, :N_PREFIX_TOKENS] = 0
            b = window_bits(model, x, ranges, temperature=temperature, restrict=restrict, autocast=auto)
            chunks.append((b[:, -1] if last_only else b.reshape(-1, len(ranges))).cpu())
        return torch.cat(chunks)

    n_last = min(int(n_last), len(valid))
    starts_last = valid[np.linspace(0, len(valid) - 1, n_last).astype(np.int64)]
    starts_all = valid[np.linspace(0, len(valid) - 1, n_all).astype(np.int64)]
    out = {"last_message": {"n_windows": int(n_last), **_summary(run(starts_last, batch_last, temperature, True, True), names)},
           "all_positions": {"n_windows": int(n_all),
                             "as_sampled": _summary(run(starts_all, batch_all, temperature, True, False), names),
                             "unrestricted_T1": _summary(run(starts_all, batch_all, 1.0, False, False), names)}}
    return out


def variant_spec(variant, root):
    """(run, step, temperature, context, no_prefix) from results/<variant>/manifest.json."""
    m = json.loads((root / "results" / variant / "manifest.json").read_text())["variant"]
    return m["run"], int(m["step"]), float(m["temperature"]), int(m["context_messages"]), bool(m.get("no_prefix"))


def codelength_for(run, step, temperature, context, root, device=None, n_last=20000):
    import torch
    from lobfid.model import LOBTransformer
    from lobfid.train import DATASET_DIR, load_dataset
    run_dir = root / "results" / "train" / run
    cfg = json.loads((run_dir / "manifest.json").read_text())["config"]
    st = torch.load(run_dir / f"ckpt-{step}.pt", map_location="cpu")
    with open(st["bins_path"], "rb") as f:
        bins = pickle.load(f)
    if N_PREFIX_TOKENS + 5 * context > st["config"]["max_len"]:
        raise SystemExit(f"context {context} messages needs {N_PREFIX_TOKENS + 5 * context} positions; the model has {st['config']['max_len']}")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = LOBTransformer(**st["config"])
    model.load_state_dict(st["model"])
    model.to(device)
    zero_prefix = bool(st.get("no_prefix"))
    t0 = time.time()
    days = {}
    for role, date in (("val", cfg["val_date"]), ("test", cfg["test_date"])):
        tokens, prefix, bounds = load_dataset([date], device, DATASET_DIR)
        days[date] = {"role": role, **measure(model, tokens, prefix, bounds, bins, context, temperature, device, zero_prefix=zero_prefix, n_last=n_last)}
        del tokens, prefix
    check = None
    pj = run_dir / "perplexity.json"
    if pj.exists() and context == cfg["ctx_msgs"]:
        written = json.loads(pj.read_text()).get(str(step), {}).get("per_message")
        mine = days[cfg["val_date"]]["all_positions"]["unrestricted_T1"]["per_message_perplexity"]
        if written:
            check = {"perplexity_json_per_message": written, "recomputed_per_message": mine, "relative_difference": abs(mine - written) / written}
    return {"run": run, "step": step, "temperature": temperature, "context_messages": context, "no_prefix": zero_prefix,
            "checkpoint": str(run_dir / f"ckpt-{step}.pt"), "days": days, "check_against_training": check,
            "device": device, "torch": torch.__version__, "wall_s": round(time.time() - t0, 2),
            "definition": "last_message: bits of the last message of each window of `context` messages under softmax(logits / temperature) "
                          "restricted to each position's field, the distribution lobfid.sample.ModelBatchSampler draws from; "
                          "all_positions: every message of the 400 windows of lobfid.train.evaluate"}


def main(argv=None):
    ap = argparse.ArgumentParser(description="bits per message of transformer variants (validation and test day)")
    ap.add_argument("--variant", nargs="*", default=[], help="variant names with a rollout manifest under results/")
    ap.add_argument("--all", action="store_true", help="every results/<variant>/manifest.json that names a checkpoint")
    ap.add_argument("--n-last", type=int, default=20000)
    ap.add_argument("--force", action="store_true", help="recompute even if codelength.json exists")
    a = ap.parse_args(argv)
    from lobfid.pipeline import ROOT, now_pair, sha256_file
    names = list(a.variant)
    if a.all:
        for mp in sorted((ROOT / "results").glob("*/manifest.json")):
            try:
                v = json.loads(mp.read_text()).get("variant")
            except json.JSONDecodeError:
                continue
            if isinstance(v, dict) and v.get("checkpoint") and "run" in v and mp.parent.name not in names:
                names.append(mp.parent.name)
    if not names:
        print("no variants named; use --variant <name> or --all"); return 2
    for v in names:
        out = ROOT / "results" / v / "codelength.json"
        if out.exists() and not a.force:
            print(v, "codelength.json exists, skipped"); continue
        run, step, temperature, context, _ = variant_spec(v, ROOT)
        res = {"variant": v, **codelength_for(run, step, temperature, context, ROOT, n_last=a.n_last), **now_pair()}
        res["checkpoint_sha"] = sha256_file(pathlib.Path(res["checkpoint"]))
        out.write_text(json.dumps(res, indent=2) + "\n")
        val = next(d for d in res["days"].values() if d["role"] == "val")
        chk = res["check_against_training"]
        print(v, "val last-message bits/msg", round(val["last_message"]["bits_per_message"], 4), "+-", round(val["last_message"]["se_bits_per_message"], 4),
              "| check vs training:", "n/a" if chk is None else f"{chk['relative_difference']:.2e}", "| wall_s", res["wall_s"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
