"""GPU, under the lock: codelengths of one trained run on the VALIDATION day (2019-12-30).

    flock data/gpu.lock python gpu_score.py RUN [amp|f32] [SYMBOL ...]        RUN = ARM_sSEED

Per symbol: the whole day for AAPL, AMZN, QQQ and INTC; for the other twenty the panel sample of
experiments/06_universality_scaling/gpu_score.py (blocks 0, 4, 8, ... of 16,384 messages; a scored
message still sees its full context, because a window may look back into the block before). The
panel sample is those blocks of all 24 symbols: 4,787,911 messages.

Writes data/tok09/codelengths/RUN/SYMBOL.npy (float32 (n, 8): bits per reporting group per message,
NaN where not scored) and runs/score_RUN.json. A symbol whose array exists is skipped, so an
interrupted call can be repeated. Ideal codelengths, Track B, frozen weights.

Arithmetic: bf16 autocast with TF32 matrix products (as experiment 03 scored its grid), the same
for every arm. `f32` scores in float32 without autocast into data/tok09/codelengths/RUN_f32, to
measure what the cheaper arithmetic changes.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ARMS, BIG, BLOCK, MODELS, RUNS, SAMPLE_EVERY, VAL, WHOLE_DAY, gpu_job, model_extra_key,
                    sample_mask, write_json)
from lobzip import data
from lobzip.nn import prep
from lobzip.nn.evaluate import day_nll, group_bits
from lobzip.nn.model import load_model

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.cuda.set_per_process_memory_fraction(0.72)
WPB = 64                # windows per batch (8,192 messages)


def parts_for(arm, sym):
    """The cached arrays of one validation symbol-day in the arm's schema, with its extra inputs."""
    spec = ARMS[arm]
    z = dict(prep.load_tokens(sym, VAL, variant=spec["variant"]))
    for k in spec["extra"]:
        if k == "pos_count":                         # a message's number within its day, from 1
            z["pos"] = np.arange(1, len(z["tok"]) + 1, dtype=np.float64)
        elif k == "clock" or k.startswith("pos_"):
            from clocks import load_clock
            c = load_clock(sym, VAL)
            z[model_extra_key(k)] = c["clock"] if k == "clock" else c["pos"][:, 0 if k == "pos_time" else 1]
    return z, tuple(model_extra_key(k) for k in spec["extra"])


if __name__ == "__main__":
    run = sys.argv[1]
    mode = sys.argv[2] if len(sys.argv) > 2 else "amp"
    symbols = sys.argv[3:] or list(data.PANEL)
    stage = "A"
    arm = run.split("_s")[0]
    tag = run if mode == "amp" else f"{run}_f32"
    out_dir = BIG / "codelengths" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = RUNS / f"score_{tag}.json"
    res = json.loads(out_json.read_text()) if out_json.exists() else {"per_symbol": {}}
    res.update({"run": run, "arm": arm, "date": VAL, "arithmetic": "bf16 autocast, TF32" if mode == "amp" else "float32, TF32"})
    todo = [s for s in symbols if not (out_dir / f"{s}.npy").exists()]
    if not todo:
        print("nothing to do")
        sys.exit(0)
    with gpu_job(f"score {tag} {','.join(todo)}", stage=stage):
        model = load_model(MODELS / f"{run}.pt", "cuda")
        for sym in todo:
            z, keys = parts_for(arm, sym)
            td = prep.TokData([(sym, VAL)], parts=[z], extra=keys).to("cuda")
            n = len(z["tok"])
            t0 = time.time()
            nll = np.full((n, td.tok.shape[1]), np.nan, np.float32)
            if sym in WHOLE_DAY:
                nll[:] = day_nll(model, td, 0, amp=mode == "amp", windows_per_batch=WPB)
            else:
                for lo in range(0, n, SAMPLE_EVERY * BLOCK):
                    hi = min(lo + BLOCK, n)
                    nll[lo:hi] = day_nll(model, td, 0, lo, hi, amp=mode == "amp", windows_per_batch=WPB)
            sec = time.time() - t0
            scored = ~np.isnan(nll[:, 0])
            bits = group_bits(np.nan_to_num(nll, nan=0.0), np.asarray(z["rawbits"]))
            bits[~scored] = np.nan
            np.save(out_dir / f"{sym}.tmp.npy", bits.astype(np.float32))
            (out_dir / f"{sym}.tmp.npy").rename(out_dir / f"{sym}.npy")
            m = sample_mask(n)
            res["per_symbol"][sym] = {"n_day": n, "n_scored": int(scored.sum()), "n_sample": int(m.sum()),
                                      "sample_bpm": float(bits[m].sum(dtype=np.float64) / m.sum()),
                                      "slot_bits_sample": np.nan_to_num(nll[m]).sum(0, dtype=np.float64).tolist(),
                                      "raw_bits_sample": np.asarray(z["rawbits"])[m].sum(0, dtype=np.float64).tolist(),
                                      "sec": round(sec, 1)}
            if sym in WHOLE_DAY:
                res["per_symbol"][sym]["day_bpm"] = float(bits.sum(dtype=np.float64) / n)
            write_json(out_json, res)
            print(f"{tag} {sym}: sample {res['per_symbol'][sym]['sample_bpm']:.4f} bpm over {int(m.sum()):,} messages"
                  + (f", whole day {res['per_symbol'][sym]['day_bpm']:.4f}" if sym in WHOLE_DAY else "") + f", {sec:.1f} s", flush=True)
            del td
            torch.cuda.empty_cache()
    if len(res["per_symbol"]) == len(data.PANEL):
        ns = sum(v["n_sample"] for v in res["per_symbol"].values())
        res["panel_sample"] = {"messages": ns, "bpm": sum(v["sample_bpm"] * v["n_sample"] for v in res["per_symbol"].values()) / ns}
        write_json(out_json, res)
        print("panel sample", res["panel_sample"], flush=True)
