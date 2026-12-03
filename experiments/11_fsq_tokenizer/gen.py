# Author: Claude Code, 2026-12-01
"""Rollouts for the simulation scorecard (experiments/12_sim_scorecard/CONTRACT.md) from a run of this experiment.

    ./.venv/bin/python experiments/11_fsq_tokenizer/gen.py --name RUN --seed 0            sample (CPU, 4 threads)
    ./.venv/bin/python experiments/11_fsq_tokenizer/gen.py --name RUN --seed 0 --score    convert + score (CPU)

Sampling is lobzip/nn/api2.py's, unchanged (the scorecard's own sampler for the exact-token
baselines): `Day2` replays the real day to each window's start, `start_stepper` puts one stream
per window on the real book at its g0 with the last 64 real messages in the attention window,
and `sample` draws 400 messages per window: a draw that is no valid message for the stream's own
book is thrown away and the whole message drawn again, after 50 rejections the type is forced
to an add. Temperature 1, nothing masked. One random generator per window, seeded (seed, g0).

    the baseline run   that is all: api2's Stepper2 draws the 23 slots from the hidden state
    an FSQ run         the Stepper2 that api2 started is handed to lobzip.nn.fsq_stepper.FsqStepper
                       (same books, same attention cache): for every message it first draws the
                       code from the prior, then the 23 slots from the decoder given the code and
                       the book inputs. A rejected message gets a new code too.

So an FSQ rollout and a baseline rollout differ in the model only: same start, same loop, same
repair rule, same generators. Which slot is active, the order-level context and the book checks
are Stepper2's; nothing of that is written here or in fsq_stepper.py.

Writes data/fsq11/gen/<label>/rollouts.npz and info.json; with --score the csv files (the
scorecard's convert.py) and the scores (its score.py, which also adds them to its own
results.json under scores.<label>), and copies the short form to extra_gen_<label>.json here.
label = fsq11_<RUN>_seed<k>.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as R                                   # noqa: E402

import numpy as np                                # noqa: E402

CARD = R.ROOT / "experiments" / "12_sim_scorecard"
GEN = R.ROOT / "data" / "fsq11" / "gen"
N_GEN = 400                                       # messages per window: always at least 400 rows


def cmd_generate(a, label):
    import torch
    from lobzip import book, data
    from lobzip.nn import api2
    from lobzip.nn import tokens as T
    from lobzip.nn.fsq_stepper import FsqStepper
    torch.set_num_threads(4)                      # the shared-machine rule
    model, mc = R.load_checkpoint(a.name, a.device)
    is_fsq = not mc["baseline"]
    base = model.base if is_fsq else model        # the LobModel that api2 starts a Stepper2 on
    if not hasattr(base, "mpid_vocab"):           # an FSQ checkpoint does not store it; the pools use the default one
        base.mpid_vocab = T.default_mpid_vocab()
    starts = json.loads((CARD / "starts.json").read_text())["windows"]
    starts = sorted(starts[:a.windows] if a.windows else starts, key=lambda w: w["g0"])
    positions = [int(w["g0"]) for w in starts]
    stream = book.relabel_ids(data.load_stream("INTC", R.VAL_DATE))            # the scorecard's common.real_stream()
    assert all(int(stream["ts"][w["g0"] - 1]) == w["t0_ns"] for w in starts)
    R.say(f"=== {label}: {len(starts)} windows x {N_GEN} messages, {'FSQ' if is_fsq else 'baseline'} sampler on {a.device}")
    t0 = time.time()
    day = api2.Day2(base, stream)
    stp = api2.start_stepper(day, positions)
    rngs = [np.random.default_rng([int(a.seed), p]) for p in positions]        # as api2.generate2
    if is_fsq:
        stp = FsqStepper.adopt(model, stp, rngs)
    rows, info = api2.sample(stp, N_GEN, rngs, progress=100)
    out = GEN / label
    out.mkdir(parents=True, exist_ok=True)
    cols = {k: rows[:, :, j].astype(t) for j, (k, t) in enumerate(zip(T.STREAM_COLS, T.STREAM_TYPES))}
    np.savez_compressed(out / "rollouts.npz", real_id=np.array([w["real_id"] for w in starts], np.int64), **cols)
    info.update(run=a.name, seed=a.seed, label=label, device=a.device, sampler="FSQ" if is_fsq else "baseline",
                context_messages=base.cfg.n_ctx // 2, max_tries_before_forced_add=50, temperature=1.0,
                messages_per_second=round(info["messages"] / max(info["sample_seconds"], 1e-9)),
                fraction_of_messages_with_a_rejection=round(info["messages_with_a_rejection"] / info["messages"], 5),
                total_seconds=round(time.time() - t0, 1), script="experiments/11_fsq_tokenizer/gen.py")
    R.write_json(out / "info.json", info)
    R.say(f"{label}: {info['messages']:,} messages in {info['sample_seconds']:.0f} s ({info['messages_per_second']:,} per second), "
          f"{info['rejected_draws']:,} of {info['draws']:,} draws rejected, {info['repaired_messages_forced_add']} forced adds; "
          f"{out / 'rollouts.npz'}")


def cmd_score(a, label):
    """The scorecard's two commands, unchanged, then a copy of the short scores into this folder."""
    out = GEN / label
    py = str(R.ROOT / ".venv" / "bin" / "python")
    smoke = ["--windows", str(a.windows)] if a.windows else []
    subprocess.run([py, "convert.py", "--npz", str(out / "rollouts.npz"), "--out", str(out / "csv")], cwd=CARD, check=True)
    subprocess.run([py, str(CARD / "score.py"), "--gen", str(out / "csv"), "--name", label] + smoke, cwd=R.ROOT, check=True)
    scores = json.loads((R.ROOT / "data" / "sim12" / "scores" / label / "scores.json").read_text())
    R.write_json(HERE / f"extra_gen_{label}.json", {
        "label": label, "script": "experiments/11_fsq_tokenizer/gen.py --score (experiments/12_sim_scorecard/score.py)",
        "generation": R.read_json(out / "info.json"), "aggregate": scores.get("aggregate"),
        "l1": {k: v.get("l1") for k, v in scores.get("scores", {}).items()},
        "w1": {k: v.get("w1") for k, v in scores.get("scores", {}).items()},
        "smoke": bool(scores.get("smoke", False)), "scores_file": f"data/sim12/scores/{label}/scores.json"})
    R.say(f"{label}: {json.dumps(scores.get('aggregate'))}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--windows", type=int, default=0, help="only the first N windows (a smoke test, not a score)")
    p.add_argument("--score", action="store_true", help="convert and score the rollouts of this label (CPU)")
    a = p.parse_args()
    label = f"fsq11_{a.name}_seed{a.seed}" + (f"_first{a.windows}" if a.windows else "")
    (cmd_score if a.score else cmd_generate)(a, label)


if __name__ == "__main__":
    main()
