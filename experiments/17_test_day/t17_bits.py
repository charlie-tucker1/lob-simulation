# Author: Claude Code, 2026-12-01
"""Bits per message of a finished run on one symbol's whole day (secondary number of experiment 17).

    python t17_bits.py --date D --ckpt RUN.pt --pack-dir DIR --out FILE [--symbol INTC]

The arithmetic with which experiments/08_scale_up/job.py scores a finished run on INTC's
validation day (`val.all.total` of its result.json, also stored in the checkpoint as
`val_bpm`): ideal codelength, Track B, frozen weights, bf16 autocast with TF32 matrix products,
the whole day, the model's own window policy (lobzip.nn.evaluate.day_nll with
lobzip.scale.score.windows_per_batch), the raw bits of the tokenizer added by reporting group.
The day's tokens come from the pack in DIR (a pool of one symbol-day built by
lobzip.scale.widepool, in the checkpoint's schema). No guard against the test day: this
folder is the one place that may read it. Nothing is fitted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--date", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pack-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--symbol", default="INTC")
    ap.add_argument("--pool-tag", default="", help="a word for the pool's name (packs of one day in two views need two pools)")
    a = ap.parse_args()
    import numpy as np
    import torch
    from lobzip.nn.evaluate import day_nll, group_bits, tables
    from lobzip.nn.model import load_model
    from lobzip.scale import widepool
    from lobzip.scale.pool import PoolData
    from lobzip.scale.score import windows_per_batch
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device")
    torch.backends.cuda.matmul.allow_tf32 = True          # job.py setup_torch
    torch.backends.cudnn.allow_tf32 = True
    t0 = time.time()
    model = load_model(a.ckpt, "cuda")
    cfg = model.cfg
    vocab = np.asarray(model.mpid_vocab, np.int64)
    name = f"t17{a.pool_tag}_{a.date}_{a.symbol}_{cfg.schema}{cfg.variant}"
    meta = widepool.build_pool(name, [(a.symbol, a.date)], a.pack_dir, vocab, workers=1, extras=True, symbols=[a.symbol],
                               schema=cfg.schema, variant=cfg.variant)
    if meta["failed"]:
        raise SystemExit(f"the day cannot be tokenized: {meta['failed']}")
    vd = PoolData(name, pos=cfg.pos)
    nll = day_nll(model, vd, 0, windows_per_batch=windows_per_batch(model))
    ex = vd.extras(0)
    tab = tables(group_bits(nll, ex["rawbits"]), ex["typ"], ex["chg"], np.asarray(ex["ts"]))
    extra = getattr(model, "extra", {}) or {}
    res = {"symbol": a.symbol, "date": a.date, "bpm": tab["all"]["total"], "n": tab["all"]["n"], "rth_bpm": tab["rth"]["total"],
           "groups": tab["all"]["groups"], "run": extra.get("run"),
           "val_bpm_stored_in_the_checkpoint": extra.get("val_bpm"),
           "checkpoint": str(a.ckpt), "checkpoint_sha256": hashlib.sha256(Path(a.ckpt).read_bytes()).hexdigest(),
           "config": {k: getattr(cfg, k) for k in ("n_ctx", "d_model", "n_layer", "n_head", "schema", "variant", "pos", "n_symbols")},
           "pack_sha256": json.loads((Path(a.pack_dir) / f"streams_{a.date}.json").read_text())["pack_sha256"],
           "accounting": f"ideal codelength, Track B, frozen weights, bf16, {a.symbol} {a.date} whole day (as job.py scores a finished run)",
           "gpu": torch.cuda.get_device_name(0), "seconds": round(time.time() - t0, 1), "when": time.strftime("%Y-%m-%d %H:%M:%S"),
           "script": "t17_bits.py"}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(a.out) + ".tmp"
    Path(tmp).write_text(json.dumps(res, indent=1))
    os.replace(tmp, a.out)
    print(f"{extra.get('run')}: {a.symbol} {a.date} {res['bpm']:.4f} bpm over {res['n']:,} messages "
          f"(stored validation number {extra.get('val_bpm')}), {res['seconds']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
