# Author: Claude Code, 2026-12-01
"""Does the FSQ sampler compute the probabilities that the bits table scored?

    ./.venv/bin/python experiments/11_fsq_tokenizer/sample_check.py --name NAME --device cpu
    (or, on the GPU: experiments/11_fsq_tokenizer/gpu_job.sh ./.venv/bin/python .../sample_check.py --name NAME)

The sampler (lobzip/nn/fsq_stepper.py) walks a stream one message at a time: trunk step on the
stream's own book, a code from the prior, the slots from the decoder, the message applied to the
book. The bits table (run.py score) scores whole windows at once. If both are the same model,
then REPLAYING real messages through the sampler (the encoder's code and the true slots given
instead of drawn) must give every message the same bits as the scoring pass. This test does
that for 512 INTC messages of the validation day, starting in the middle of the day, and
checks along the way that the book accepts every replayed message.

It is the test that ties the generation scores to the bits table: a sampler that passes draws
from exactly the distribution whose codelength is reported. Float32, no autocast.
Writes extra_sample_check_NAME.json.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as R                                   # noqa: E402

import numpy as np                                # noqa: E402
import torch                                      # noqa: E402

G0, N = 300_032, 512                              # first replayed message (a multiple of 64) and how many


def real_tokens():
    """The validation day's INTC stream in schema v2 pcl, with the raw remainders a book needs."""
    from lobzip import book, data
    from lobzip.nn import tokens as T
    from lobzip.nn import tokens2 as T2
    stream = book.relabel_ids(data.load_stream("INTC", R.VAL_DATE))
    vocab = T.default_mpid_vocab()
    return T2.from_v1(T.tokenize(stream, vocab), T2.variant_flags("pcl"), vocab), vocab


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    from lobzip.nn import tokens as T
    from lobzip.nn import tokens2 as T2
    from lobzip.nn.fsq import day_cols
    from lobzip.nn.fsq_stepper import FsqStepper
    from lobzip.scale.pool import PoolData
    model, mc = R.load_checkpoint(a.name, a.device)
    z, vocab = real_tokens()
    vd = PoolData(R.VAL_POOL)
    day = vd.pairs.index(("INTC", R.VAL_DATE))
    lo = int(vd.start[day]) + 1
    same = bool(np.array_equal(vd.tok.numpy()[lo + G0:lo + G0 + N], z["tok"][G0:G0 + N]))
    # the scoring pass, and the encoder's codes for the same messages
    got = day_cols(model, vd, day, G0, G0 + N, amp=False, with_codes=model.n_dim > 0)
    cols, codes = got if model.n_dim else (got, None)
    n_slots = model.n_slots
    digits = None
    if model.n_dim:
        place = model.place.cpu().numpy()
        lev = model.lev.cpu().numpy()
        digits = np.stack([(codes // place[k]) % lev[k] for k in range(model.n_dim)], 1)
    # the sampler, replaying
    state = T2.State2(T2.variant_flags("pcl"), vocab)
    scratch = (np.zeros((G0, len(T.CANON_COLS)), np.int64), np.zeros((G0, len(T.STREAM_COLS)), np.int64))
    assert state.apply(z["tok"], z["rawv"], scratch[0], scratch[1], 0, G0) < 0
    stp = FsqStepper(model, [state], np.random.default_rng(0), strict=True)
    stp.prime(z["tok"], z["ctx"], z["feat"], G0)
    slot_bits, code_bits, refused = np.zeros(N), np.zeros(N), 0
    for m in range(N):
        g = G0 + m

        def choose(s, rows, probs):
            slot_bits[m] -= np.log2(probs[0, z["tok"][g, s]])
            return np.array([z["tok"][g, s]])

        def choose_raw(col, rows, bits):
            return np.array([z["rawv"][g, col]])

        stp.begin()
        stp.forced_digits = None if digits is None else digits[m:m + 1]
        dead = stp.run(np.array([0]), choose, choose_raw)
        bad = stp.commit(np.array([0]))
        refused += int(dead[0] or bad[0])
        code_bits[m] = stp.code_bits[0]
        same_row = np.array_equal(stp.tok[0], z["tok"][g])
        assert same_row, f"message {g}: the stepper's slot pattern differs from the tokenizer's"
        stp.advance()
    d_slot = np.abs(slot_bits - cols[:, :n_slots].sum(1))
    d_code = np.abs(code_bits - cols[:, n_slots:].sum(1))
    out = {"run": a.name, "script": "experiments/11_fsq_tokenizer/sample_check.py", "messages": N, "first_message": G0,
           "pool_tokens_equal_fresh_tokens": same, "messages_refused_by_the_book": refused,
           "scoring_pass_bpm": {"code": float(cols[:, n_slots:].sum(1).mean()), "slots": float(cols[:, :n_slots].sum(1).mean())},
           "sampler_replay_bpm": {"code": float(code_bits.mean()), "slots": float(slot_bits.mean())},
           "largest_difference_per_message_bits": {"code": float(d_code.max()), "slots": float(d_slot.max())},
           "arithmetic": f"float32, no autocast, no TF32, on {a.device}"}
    out["pass"] = bool(same and refused == 0 and d_code.max() < 0.01 and d_slot.max() < 0.01)
    R.write_json(HERE / f"extra_sample_check_{a.name}.json", out)
    import json
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
