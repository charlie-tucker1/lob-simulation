# Author: Claude Code, 2026-12-01
"""Is this experiment's scoring path the reference path? Score the STORED checkpoint of the
reference run (experiments/08_scale_up, run q_S_v2_1x_s0) with run.py's scorer and compare with
the number job.py stored for it. Writes extra_reference_score.json.

    flock data/gpu.lock ./.venv/bin/python experiments/11_fsq_tokenizer/ref_check.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as R                                   # noqa: E402  (puts ROOT on the path)

REF_CKPT = R.ROOT / "data/08_bucket/runs/q_S_v2_1x_s0/q_S_v2_1x_s0.pt"
REF_SCORE = R.ROOT / "data/08_bucket/scores/score_q_S_v2_1x_s0_2019-12-30_every4_bf16.json"


def main():
    R.setup_torch()
    from lobzip.nn.model import load_model
    from lobzip.scale.pool import PoolData
    model = load_model(REF_CKPT, "cuda")
    vd = PoolData(R.VAL_POOL)
    per = R.score_model(model, vd, 4, False)
    mine = R.panel_summary(per, model.sch.slot_names)
    stored = json.loads(REF_SCORE.read_text())["panel"]
    out = {"what": "the stored checkpoint of q_S_v2_1x_s0 scored by run.py's scorer, against job.py's stored score",
           "script": "experiments/11_fsq_tokenizer/ref_check.py",
           "this_path": {"n": mine["n"], "total": mine["total"], "groups": mine["groups"], "raw": mine["raw"]},
           "job_py_stored": {"n": stored["n"], "total": stored["total"], "groups": stored["groups"],
                             "raw": stored["raw_total"]},
           "difference_total": round(mine["total"] - stored["total"], 6)}
    R.write_json(HERE / "extra_reference_score.json", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
