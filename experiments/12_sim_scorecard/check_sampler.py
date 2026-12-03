# Author: Claude Code, 2026-12-01
"""Check of the way lobzip/nn/api2.py starts its rollouts, by teacher forcing (no sampling).

    ../../.venv/bin/python check_sampler.py <checkpoint> [<checkpoint> ...]

api2.start_stepper builds, in one batch, a Stepper at many places of a real day. Here the REAL
continuation is pushed through it (every slot "chooses" the real class), and three things are
compared for a few windows of starts.json, 150 messages each (past one refill of the attention
window):
  a. the stepper's features, slots and order context against the tokenizer's arrays, and that
     the book accepts every real message (the test the arithmetic coder applies to itself);
  b. the probability it gives each real class against the decoder's own way of starting
     (accode._stepper: one stream, the whole prefix tokenized again), with the same number of
     messages in view;
  c. the same probabilities when the windows share one batch against one window at a time.
CPU, one thread. Numbers go to results.json under `sampler_check`.
"""
from __future__ import annotations

import sys

import numpy as np
import torch

from lobzip.nn import accode, api2
from lobzip.nn.model import load_model

from common import load_starts, log, real_stream, update_results

N_MSG = 150
PICK = (0, 1, 57, 120, 199)            # windows (index into starts.json)


def forced(stp, z, g0s, n):
    """Push real messages g0 .. g0+n-1 of each stream through the stepper. Returns the model's
    probability of every real class, float64 (B, n, slots) (nan = inactive slot), and the checks."""
    B = len(g0s)
    probs_out = np.full((B, n, stp.n_slots), np.nan)
    ok = {"feat": True, "tok": True, "ctx": True, "book": True}
    rows = np.arange(B)
    for m in range(n):
        g = np.asarray(g0s) + m

        def choose(s, r, probs):
            v = z["tok"][g[r], s].astype(np.int64)
            assert (v >= 0).all(), "the stepper asks for a slot the tokenizer left inactive"
            probs_out[r, m, s] = probs[np.arange(len(r)), v]
            return v

        def choose_raw(col, r, bits):
            return z["rawv"][g[r], col]

        stp.begin()
        ok["feat"] &= bool(np.array_equal(stp.feat, z["feat"][g]))
        dead = stp.run(rows, choose, choose_raw)
        ok["tok"] &= bool(not dead.any() and np.array_equal(stp.tok, z["tok"][g]))
        ok["ctx"] &= bool(np.array_equal(stp.ctx, z["ctx"][g]))
        ok["book"] &= bool(not stp.commit(rows).any())
        stp.advance()
    return probs_out, ok


def check(ckpt, s, starts):
    torch.set_num_threads(1)
    model = load_model(ckpt, "cpu")
    half = model.cfg.n_ctx // 2
    g0s = [starts[i]["g0"] for i in PICK]
    res = {"checkpoint": str(ckpt), "pos": model.cfg.pos, "windows": [starts[i]["real_id"] for i in PICK],
           "messages_per_window": N_MSG}
    # c. one batch, default context
    day = api2.Day2(model, s)
    p_batch, ok = forced(api2.start_stepper(day, g0s), day.z, g0s, N_MSG)
    res["a_arrays_equal_to_the_tokenizer"] = ok
    worst_b, worst_c, slots = 0.0, 0.0, 0
    for j, g0 in enumerate(g0s):
        day1 = api2.Day2(model, s)
        p_one, _ = forced(api2.start_stepper(day1, [g0]), day1.z, [g0], N_MSG)
        worst_c = max(worst_c, float(np.nanmax(np.abs(p_one[0] - p_batch[j]))))
        # b. the decoder's own start: it keeps half + g0 % half messages in view
        c = half + g0 % half
        day2 = api2.Day2(model, s)
        p_mine, _ = forced(api2.start_stepper(day2, [g0], context=c), day2.z, [g0], N_MSG)
        ref = accode._stepper(model, {k: v[:g0] for k, v in s.items()})
        p_ref, ok_ref = forced(ref, day2.z, [g0], N_MSG)
        assert all(ok_ref.values())
        assert np.array_equal(np.isnan(p_mine), np.isnan(p_ref))
        worst_b = max(worst_b, float(np.nanmax(np.abs(p_mine - p_ref))))
        slots += int((~np.isnan(p_ref)).sum())
    res["b_max_abs_probability_difference_to_the_decoder_start"] = worst_b
    res["b_probabilities_compared"] = slots
    res["c_max_abs_probability_difference_batch_against_single"] = worst_c
    res["bits_per_message_of_the_forced_real_messages_model_part"] = float(-np.nansum(np.log2(p_batch)) / p_batch[:, :, 0].size)
    return res


if __name__ == "__main__":
    s = real_stream()
    starts = load_starts()["windows"]
    for ckpt in sys.argv[1:]:
        r = check(ckpt, s, starts)
        r["script"] = "check_sampler.py"
        log(str(r))
        update_results("sampler_check", r, ckpt.split("/")[-1])
