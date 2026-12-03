"""Stage B, test 6. GPU, under the lock: train one bar arm and score it on the validation day.

    flock data/gpu.lock python gpu_bars.py KIND SEED        KIND = time | volume | dollar | bits

The arm is BASE (the best schema of stage A, named in common.BAR_BASE) with 32 bar positions of the
given kind (barmodel.BarModel). Recipe, seed, training windows and scoring are those of stage A, so the
run can be put next to BASE with the same seed. Writes data/tok09/models/B<KIND>_sSEED.pt, the arrays
under data/tok09/codelengths/B<KIND>_sSEED/ and runs/{train,score}_B<KIND>_sSEED.json.
"""
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from barmodel import BarModel
from bars import POOL, load_bars, padded
from common import (ARMS, BAR_BASE, BATCH, BIG, BLOCK, LR, MODELS, N_CTX, RUNS, SAMPLE_EVERY, SIZE_S, STEPS_1X, VAL,
                    WHOLE_DAY, gpu_job, sample_mask, write_json)
from gpu_score import WPB, parts_for
from lobzip import data
from lobzip.nn import prep
from lobzip.nn.evaluate import day_nll, group_bits
from lobzip.nn.model import Config
from lobzip.nn.train import train
from pool9 import Pool9

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.cuda.set_per_process_memory_fraction(0.72)

if __name__ == "__main__":
    kind, seed = sys.argv[1], int(sys.argv[2])
    name = f"B{kind}_s{seed}"
    spec = ARMS[BAR_BASE]
    cfg = Config(n_ctx=N_CTX, use_l2=True, use_l3=True, **SIZE_S, **spec["cfg"])
    ckpt = MODELS / f"{name}.pt"
    torch.manual_seed(seed)
    model = BarModel(cfg).cuda()
    if not ckpt.exists():
        td = Pool9(spec["variant"], spec["extra"] + (f"bar_{kind}",))
        model.bar_table = torch.from_numpy(np.load(POOL / f"bartable_{kind}.npy")).cuda()
        with gpu_job(f"train {name}", stage="B"):
            t0 = time.time()
            info = train(model, td, STEPS_1X, BATCH, LR, warmup=100, seed=seed)
            sec = time.time() - t0
        torch.save({"cfg": asdict(cfg), "state": model.state_dict(), "kind": kind, "base": BAR_BASE}, ckpt)
        write_json(RUNS / f"train_{name}.json", {"name": name, "arm": f"B{kind}", "base_arm": BAR_BASE, "seed": seed,
                                                "params": model.n_params(), "steps": info["steps_done"], "train_sec": round(sec, 1),
                                                "bar_positions": 32, "bar_kind": kind})
        print(f"    {name}: trained in {sec:.0f} s", flush=True)
        del td
    else:
        model.load_state_dict(torch.load(ckpt, map_location="cuda", weights_only=False)["state"])
    model.eval()
    out_dir = BIG / "codelengths" / name
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {"run": name, "arm": f"B{kind}", "date": VAL, "arithmetic": "bf16 autocast, TF32", "per_symbol": {}}
    with gpu_job(f"score {name}", stage="B"):
        for sym in data.PANEL:
            z, keys = parts_for(BAR_BASE, sym)
            idx, table = padded(*load_bars(sym, VAL, kind))
            z["bar"] = idx[1:]                                   # one entry per message; TokData adds the start row
            model.bar_table = torch.from_numpy(table).cuda()
            td = prep.TokData([(sym, VAL)], parts=[z], extra=keys + ("bar",)).to("cuda")
            n = len(z["tok"])
            nll = np.full((n, td.tok.shape[1]), np.nan, np.float32)
            if sym in WHOLE_DAY:
                nll[:] = day_nll(model, td, 0, amp=True, windows_per_batch=WPB)
            else:
                for lo in range(0, n, SAMPLE_EVERY * BLOCK):
                    hi = min(lo + BLOCK, n)
                    nll[lo:hi] = day_nll(model, td, 0, lo, hi, amp=True, windows_per_batch=WPB)
            scored = ~np.isnan(nll[:, 0])
            bits = group_bits(np.nan_to_num(nll, nan=0.0), np.asarray(z["rawbits"]))
            bits[~scored] = np.nan
            np.save(out_dir / f"{sym}.npy", bits.astype(np.float32))
            m = sample_mask(n)
            res["per_symbol"][sym] = {"n_day": n, "n_scored": int(scored.sum()), "n_sample": int(m.sum()),
                                      "sample_bpm": float(bits[m].sum(dtype=np.float64) / m.sum()),
                                      "slot_bits_sample": np.nan_to_num(nll[m]).sum(0, dtype=np.float64).tolist(),
                                      "raw_bits_sample": np.asarray(z["rawbits"])[m].sum(0, dtype=np.float64).tolist()}
            del td
            torch.cuda.empty_cache()
    ns = sum(v["n_sample"] for v in res["per_symbol"].values())
    res["panel_sample"] = {"messages": ns, "bpm": sum(v["sample_bpm"] * v["n_sample"] for v in res["per_symbol"].values()) / ns}
    write_json(RUNS / f"score_{name}.json", res)
    print(name, "panel sample", res["panel_sample"], flush=True)
