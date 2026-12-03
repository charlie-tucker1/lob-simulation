# Author: Claude Code, 2026-12-01
"""How many network calls does generating one message take? Counted, not timed.

    ./.venv/bin/python experiments/11_fsq_tokenizer/calls.py        (CPU only)

Counts the ACTIVE slots per message on the validation panel sample (a slot that the message
does not have costs no call), then states the calls per message of each design:

    baseline          1 transformer step + 1 slot-head call per active slot
    FSQ, AR prior     1 transformer step + 1 code-head call per digit + 1 decoder-input call
                      + 1 slot-head call per active slot
    FSQ, one softmax  the same with 1 code-head call in place of the digits

The slot head and the code head are the same small MLP (one hidden layer); the transformer step
is the expensive call. Writes extra_calls.json.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as R                                   # noqa: E402
import usage as U                                 # noqa: E402

import numpy as np                                # noqa: E402


def main():
    from lobzip.scale.pool import PoolData
    vd = PoolData(R.VAL_POOL)
    tok = vd.tok.numpy()
    n = active = 0
    by_type = np.zeros(7)
    n_type = np.zeros(7)
    for rows in U.sample_rows(vd, 4).values():
        t = tok[rows]
        a = (t >= 0).sum(1)
        n += len(t)
        active += int(a.sum())
        by_type += np.bincount(t[:, 0], weights=a, minlength=7)
        n_type += np.bincount(t[:, 0], minlength=7)
    mean = active / n
    out = {"script": "experiments/11_fsq_tokenizer/calls.py", "messages": int(n),
           "active_slots_per_message": round(mean, 4),
           "active_slots_by_type": dict(zip(U.TYPES, (by_type / np.maximum(n_type, 1)).round(3).tolist())),
           "calls_per_message": {
               "baseline": {"transformer_steps": 1, "small_head_calls": round(mean, 3)},
               "fsq_ar_prior": {D: {"transformer_steps": 1, "small_head_calls": round(mean + D + 1, 3)} for D in (3, 4, 5)},
               "fsq_one_softmax": {"transformer_steps": 1, "small_head_calls": round(mean + 2, 3)}},
           "note": "small_head_calls for FSQ = code head (once per digit, or once) + decoder input net (once) + slot "
                   "head (once per active slot). The decoder is autoregressive over the slots, as the baseline's head is."}
    R.write_json(HERE / "extra_calls.json", out)
    import json
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
