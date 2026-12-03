# Author: Claude Code, 2026-12-01
"""Training speed of the FSQ model against the baseline, measured back to back.

    experiments/11_fsq_tokenizer/gpu_job.sh ./.venv/bin/python experiments/11_fsq_tokenizer/speed.py

The "train messages/s" stored with each run is its own wall time, and the laptop changed its
GPU clock during the morning (battery), so those are not comparable across runs. Here every
setting takes the same training steps (the recipe's: 32 windows x 128 messages, bf16, AdamW,
clipping) on the same batches, in turn, three rounds, inside one process and one minute. The
first steps of each setting are warm-up and not timed. Untrained weights: speed does not depend
on them. Writes extra_speed.json with the GPU clock read before and after.
"""
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as R                                   # noqa: E402

import numpy as np                                # noqa: E402
import torch                                      # noqa: E402

SETTINGS = {
    "baseline": dict(baseline=True, levels=[]),
    "fsq_5x5x5": dict(baseline=False, levels=[5, 5, 5]),
    "fsq_8x5x5x5": dict(baseline=False, levels=[8, 5, 5, 5]),
    "fsq_8x8x8x5x5": dict(baseline=False, levels=[8, 8, 8, 5, 5]),
    "no_code": dict(baseline=False, levels=[]),
}
BATCH, STEPS, WARM, ROUNDS = 32, 60, 10, 3


def gpu_clock():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=clocks.gr", "--format=csv,noheader"], capture_output=True,
                              text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def main():
    R.setup_torch()
    from lobzip.nn.evaluate import gather
    from lobzip.nn.train import make_opt
    from lobzip.scale.pool import PoolData
    from lobzip.scale.trainer import batch_loss
    td = PoolData(R.TRAIN_POOL)
    rng = np.random.default_rng(0)
    batches = [gather(td, td.sample(BATCH, R.N_CTX, rng)[0], "cuda") for _ in range(STEPS)]     # the same for every setting
    device = torch.device("cuda")
    models, opts = {}, {}
    for name, kw in SETTINGS.items():
        mc = dict(size="S", seed=0, prior="ar", dec_hidden=False, n_block=2, rate_weight=0.0, rate_temp=0.5,
                  enc_book=False, dec_embed="hard" if kw["levels"] else "", **kw)
        models[name] = R.new_model(mc)
        opts[name] = make_opt(models[name], 1e-3)
    clock0 = gpu_clock()
    secs = {name: [] for name in SETTINGS}
    for _ in range(ROUNDS):
        for name, model in models.items():
            model.train()
            for i, (tok, ctx, feat) in enumerate(batches):
                if i == WARM:
                    torch.cuda.synchronize()
                    t0 = time.time()
                loss = batch_loss(model, model.cfg, tok, ctx, feat, None, device, True)
                opts[name].zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opts[name].step()
            torch.cuda.synchronize()
            secs[name].append(time.time() - t0)
    n_msg = (STEPS - WARM) * BATCH * R.N_CTX
    out = {"script": "experiments/11_fsq_tokenizer/speed.py", "steps_timed_per_round": STEPS - WARM, "rounds": ROUNDS,
           "batch": BATCH, "n_ctx": R.N_CTX, "gpu_clock_before": clock0, "gpu_clock_after": gpu_clock(),
           "on_battery": R.on_battery(), "note": "steps only (batches already on the GPU, no data loading, no checks)",
           "settings": {}}
    base = min(secs["baseline"])
    for name, s in secs.items():
        out["settings"][name] = {"parameters": sum(p.numel() for p in models[name].parameters()),
                                 "messages_per_sec_best_round": round(n_msg / min(s)),
                                 "messages_per_sec_each_round": [round(n_msg / v) for v in s],
                                 "time_per_step_relative_to_baseline": round(min(s) / base, 3)}
    R.write_json(HERE / "extra_speed.json", out)
    import json
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
