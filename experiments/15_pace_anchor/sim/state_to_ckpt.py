# Author: Claude Code, 2026-12-01
"""A checkpoint file from the saved state of an UNFINISHED run of experiments/15_pace_anchor (for a smoke test of
the sampler while the run trains). The weights are the last saved ones, not the kept ones.

    python state_to_ckpt.py RUN_DIR OUT.pt        (RUN_DIR holds config.json and state.pt.a / state.pt.b)
"""
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

if __name__ == "__main__":
    run_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
    from lobzip.nn.model import Config, LobModel
    from lobzip.scale.trainer import load_state
    code = Path(__file__).resolve()
    config = json.loads((run_dir / "config.json").read_text())
    ck = load_state(run_dir / "state.pt", 2, "cpu", print)
    if ck is None:
        raise SystemExit(f"no readable state in {run_dir}")
    sizes = {"S": dict(d_model=128, n_layer=4, n_head=4, d_head=128, d_feat=4), "M": dict(d_model=256, n_layer=6, n_head=8, d_head=256, d_feat=8)}
    model = LobModel(Config(n_ctx=config["n_ctx"], use_l2=True, use_l3=True, n_symbols=0, schema=config["schema"], variant=config["variant"],
                            pos=config["pos"], n_clock=1 if config.get("anchor") else 0, censor=config.get("censor", 0),
                            **sizes[config["size"]]))
    model.load_state_dict(ck["model"])
    vocab = json.loads(Path(sys.argv[3]).read_text())["codes"]
    torch.save({"cfg": asdict(model.cfg), "state": model.state_dict(), "vocab": tuple(model.sch.vocab),
                "mpid_vocab": np.array(vocab, np.int64), "extra": {"run": config["name"], "config": config, "from_state_at_step": ck["st"]["step"]}}, out)
    print(f"{out}: weights of step {ck['st']['step']} of {config['steps']}")
