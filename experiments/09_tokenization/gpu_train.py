"""GPU, under the lock: one training run of stage A.

    flock data/gpu.lock python gpu_train.py ARM SEED        e.g. V2 0

The recipe, fixed before the first run and the same for every arm: the S model of experiment 03
(128 wide, 4 layers, window 128, inputs (c)), 1,988 steps of 32 windows x 128 messages drawn from
the three train days of all 24 symbols, AdamW, peak learning rate 1e-3 after 100 warm-up steps,
cosine decay to a tenth, gradient clipping at 1, bf16 autocast (lobzip.nn.train.train, as
experiments/03_neural/run_grid.py called it for `c128_all`). SEED seeds the weights and the window
sampler, so two arms with the same seed see the same windows.

One difference from experiment 03, on purpose: no validation checks during training and no
"keep the best check": the weights after the last step are kept, so the validation day cannot
choose between arms. (In experiment 03's pooled run the last check was the best one anyway.)

Writes data/tok09/models/ARM_sSEED.pt and runs/train_ARM_sSEED.json; skipped if they exist.
"""
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ARMS, BATCH, LR, MODELS, N_CTX, RUNS, SIZE_S, STEPS_1X, gpu_job, run_name, write_json
from lobzip.nn.model import Config, LobModel, save_model
from lobzip.nn.train import train
from pool9 import Pool9

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.cuda.set_per_process_memory_fraction(0.72)        # 5.9 of 8.15 GB: the memory cap is 6 GB

if __name__ == "__main__":
    arm, seed = sys.argv[1], int(sys.argv[2])
    stage = sys.argv[3] if len(sys.argv) > 3 else "A"
    name = run_name(arm, seed)
    out = RUNS / f"train_{name}.json"
    if out.exists() and (MODELS / f"{name}.pt").exists():
        print("already trained:", name)
        sys.exit(0)
    spec = ARMS[arm]
    td = Pool9(spec["variant"], spec["extra"])
    torch.manual_seed(seed)
    cfg = Config(n_ctx=N_CTX, use_l2=True, use_l3=True, **SIZE_S, **spec["cfg"])
    model = LobModel(cfg).cuda()
    print(f"=== {name}: {model.n_params():,} parameters, {td.n_messages:,} train messages, {STEPS_1X} steps", flush=True)
    with gpu_job(f"train {name}", stage=stage):
        t0 = time.time()
        info = train(model, td, STEPS_1X, BATCH, LR, warmup=100, seed=seed)
        sec = time.time() - t0
    save_model(model, MODELS / f"{name}.pt", {"run": name, "arm": arm, "seed": seed, "experiment": "09_tokenization"})
    write_json(out, {"name": name, "arm": arm, "seed": seed, "params": model.n_params(), "config": spec["cfg"],
                     "token_variant": spec["variant"] or "v1", "extra_inputs": list(spec["extra"]),
                     "steps": info["steps_done"], "batch": BATCH, "n_ctx": N_CTX, "lr": LR,
                     "train_messages": td.n_messages, "train_sec": round(sec, 1),
                     "weights_kept": "after the last step (no validation check)"})
    print(f"    {name}: trained in {sec:.0f} s", flush=True)
