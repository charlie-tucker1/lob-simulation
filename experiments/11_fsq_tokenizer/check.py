# Author: Claude Code, 2026-12-01
"""Is the FSQ total a proper codelength? Four tests on a trained run, on validation messages.

    ./.venv/bin/python experiments/11_fsq_tokenizer/check.py --name NAME --device cpu
    (or on the GPU: experiments/11_fsq_tokenizer/gpu_job.sh ./.venv/bin/python .../check.py --name NAME)

The total of a message is  -log2 prior(code | history) - log2 decoder(slots | code, book).
It is a codelength a receiver could really use if, and only if:

  1. PRIOR IS CAUSAL. The prior's distribution at position p must not move when message p (its
     slots and ctx) is replaced by another message. Tested on the hidden state h and on the
     logits of every digit with the digits held fixed. As a sanity check of the test itself,
     positions after p must move.
  2. PRIOR SUMS TO ONE. Over ALL codes, the probabilities at a position add up to 1.
  3. A RECEIVER CAN RECOMPUTE EVERY PROBABILITY. `receiver_bits` plays the receiver: it gets the
     transmitted digits (not the encoder's unrounded numbers), the book inputs of the message,
     and then one slot at a time; the ctx columns join at the slots where the baseline allows
     them (0..2 from `rank` on, 3..5 from `szeq` on). It never touches the transformer's hidden
     state for the slots (except in control b, where the decoder is allowed to). Its bits must
     equal the bits of the scoring pass, message by message.
  4. DECODER TIMING OF ctx. With the digits held fixed, changing ctx columns 3..5 must not move
     the bits of any slot before `szeq`, and changing columns 0..2 none before `rank`.

All in float32 without autocast. Writes extra_check_NAME.json. 32 windows x 128 = 4,096 messages
of two symbols' validation day.

What "equal" means in test 3. The scoring pass (the baseline's head_nll) gets "the slots before
this one in the same message" as a running sum over ALL slots of the batch minus the running
sum at the start of the message: fast, but in float32 the difference of two long sums carries
a rounding error that grows with the number of windows in the batch. The receiver adds up the
message's own slots directly. So the test compares the receiver with the scoring pass run ONE
WINDOW AT A TIME (short sums) and asks for 1e-3 bits per message there; the difference to the
scoring pass with all 32 windows in one batch is reported next to it as what it is, rounding
of the batched arithmetic (the same arithmetic every number of experiments 03 to 09 was scored
with). The first version of this test compared with the 32-window batch only and its 1e-3 was
exceeded once (0.0017 bits on one message of run fsq_S_555_so_eh_s0, 5e-6 bits in the mean),
which is what led to the split.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as R                                   # noqa: E402

import numpy as np                                # noqa: E402
import torch                                      # noqa: E402

LN2 = float(np.log(2.0))


def windows(vd, device, symbols=("INTC", "AAPL"), per_symbol=16):
    """Fixed windows from the middle of the validation day of two symbols: (tok, ctx, feat) on the device."""
    from lobzip.nn.evaluate import gather
    where = {tuple(p): i for i, p in enumerate(vd.pairs)}
    idx = []
    for s in symbols:
        day = where[(s, R.VAL_DATE)]
        n = int(vd.rows[day]) - 1
        r0 = (np.arange(per_symbol) * 997 + n // 3).astype(np.int64)
        idx.append(vd.windows(day, r0, R.N_CTX)[0])
    return gather(vd, np.concatenate(idx), device)


def hidden(model, tok, ctx, feat):
    b = model.base
    return b.trunk(b.embed(tok[:, :-1], ctx[:, :-1], feat[:, 1:]))


def test_prior_causal(model, tok, ctx, feat, places=(0, 1, 37, 64, 126, 127)):
    """Replace message p by the message of the next window at the same place; compare."""
    h0 = hidden(model, tok, ctx, feat)
    D = model.n_dim
    fixed = torch.zeros(*h0.shape[:2], D, dtype=torch.long, device=h0.device)      # any fixed digits will do
    fixed[..., :] = torch.arange(D, device=h0.device) % 2
    worst_before, least_after, worst_logit = 0.0, float("inf"), 0.0
    for p in places:
        tok2, ctx2 = tok.clone(), ctx.clone()
        tok2[:, p + 1] = tok[:, p + 1].roll(1, 0)          # row p+1 of a window is message p
        ctx2[:, p + 1] = ctx[:, p + 1].roll(1, 0)
        changed = (tok2[:, p + 1] != tok[:, p + 1]).any(-1)
        h1 = hidden(model, tok2, ctx2, feat)
        worst_before = max(worst_before, float((h1[:, :p + 1] - h0[:, :p + 1]).abs().max()))
        if p + 1 < h0.shape[1]:
            least_after = min(least_after, float((h1[changed, p + 1] - h0[changed, p + 1]).abs().max(-1).values.min()))
        for k in range(D if model.fcfg.prior == "ar" else 0):
            d = model.digit_logits(h1[:, :p + 1], fixed[:, :p + 1], k) - model.digit_logits(h0[:, :p + 1], fixed[:, :p + 1], k)
            worst_logit = max(worst_logit, float(d.abs().max()))
    return {"largest_change_of_h_at_or_before_p": worst_before,
            "largest_change_of_digit_logits_at_or_before_p": worst_logit,
            "smallest_change_of_h_just_after_p": least_after,
            "pass": worst_before == 0.0 and worst_logit == 0.0 and least_after > 1e-4}


def test_prior_sums_to_one(model, tok, ctx, feat, positions=64):
    """Sum of prior(c | h) over every code c, at `positions` places."""
    h = hidden(model, tok, ctx, feat)[:1, :positions]                 # (1, P, d)
    K, D = model.n_codes, model.n_dim
    codes = torch.arange(K, device=h.device)
    digits = torch.stack([(codes // int(model.place[k])) % int(model.lev[k]) for k in range(D)], -1)   # (K, D)
    sums = []
    for j in range(positions):
        hj = h[:, j].expand(K, -1)[:, None, :]                       # (K, 1, d): the same history, every code
        nll, _ = model.prior_nll(hj, digits[:, None, :])
        sums.append(float(torch.exp(-nll.double().sum(-1)).sum()))
    sums = np.array(sums)
    return {"codes": K, "positions": positions, "min_sum": float(sums.min()), "max_sum": float(sums.max()),
            "pass": bool(np.abs(sums - 1).max() < 1e-3)}


def receiver_bits(model, digits, h, tok1, ctx1, feat1):
    """Bits per message as a receiver computes them: (code bits (B, n), slot bits (B, n))."""
    from lobzip.nn.fsq import digits_to_q
    from lobzip.nn import tokens as T
    b = model.base
    B, n, _ = tok1.shape
    code_bits = torch.zeros(B, n, dtype=torch.float64, device=tok1.device)
    q = None
    if model.n_dim:
        if model.fcfg.prior == "ar":
            for k in range(model.n_dim):                              # one digit at a time, from h and the digits read so far
                lp = torch.log_softmax(model.digit_logits(h, digits[..., :k], k).double(), -1)
                code_bits -= lp.gather(-1, digits[..., k:k + 1]).squeeze(-1) / LN2
        else:
            lp = torch.log_softmax(model.c_out(model._c_mlp(model.c_proj(h).float())).double(), -1)
            code_bits -= lp.gather(-1, model.code_index(digits)[..., None]).squeeze(-1) / LN2
        q = digits_to_q(digits, model.lev)                            # from the digits alone
    g = model.dec_vec(q, digits, model.book(feat1), h)                # h is used only if the run is control b
    z = b.h_proj(g).float().view(B * n, -1)
    tok_f, ctx_f = tok1.reshape(B * n, -1), ctx1.reshape(B * n, -1)
    slot_bits = torch.zeros(B * n, dtype=torch.float64, device=tok1.device)
    for s in range(b.n_slots):
        if s == b.s_rank:
            z = z + b.head_ctx(ctx_f, 0, T.CTX_LEVEL)
        if s == b.s_szeq:
            z = z + b.head_ctx(ctx_f, T.CTX_LEVEL, T.N_CTX)
        act = tok_f[:, s] >= 0
        if not bool(act.any()):
            continue
        p = b.head_probs(z[act], s)                                   # (m, classes of slot s), float64
        slot_bits[act] -= torch.log2(p.gather(-1, tok_f[act, s].long()[:, None]).squeeze(-1))
        z = z.clone()
        z[act] = z[act] + b.head_emb(s, tok_f[act, s])
    return code_bits, slot_bits.view(B, n)


def scoring_pass(model, tok, ctx, feat, per_batch):
    """The model's own forward on the windows, `per_batch` windows at a time: (bits (B, n, columns), digits)."""
    cols, digits = [], []
    for a in range(0, len(tok), per_batch):
        part = (tok[a:a + per_batch], ctx[a:a + per_batch], feat[a:a + per_batch])
        if model.n_dim:
            c, d = model(*part, with_codes=True)
            digits.append(d)
        else:
            c = model(*part)
        cols.append(c)
    return torch.cat(cols).double() / LN2, (torch.cat(digits) if digits else None)


def test_receiver(model, tok, ctx, feat):
    n_slots = model.n_slots
    cols, digits = scoring_pass(model, tok, ctx, feat, 1)             # one window at a time: short running sums
    batched, digits_b = scoring_pass(model, tok, ctx, feat, len(tok))
    h = hidden(model, tok, ctx, feat)
    code_r, slot_r = receiver_bits(model, digits, h, tok[:, 1:], ctx[:, 1:], feat[:, 1:])
    d_slot = (slot_r - cols[..., :n_slots].sum(-1)).abs()
    d_code = (code_r - cols[..., n_slots:].sum(-1)).abs()
    d_batch = (batched.sum(-1) - cols.sum(-1)).abs()
    return {"messages": int(d_slot.numel()),
            "scoring_pass_bpm": {"code": float(cols[..., n_slots:].sum(-1).mean()), "slots": float(cols[..., :n_slots].sum(-1).mean())},
            "receiver_bpm": {"code": float(code_r.mean()), "slots": float(slot_r.mean())},
            "largest_difference_per_message_bits": {"code": float(d_code.max()), "slots": float(d_slot.max())},
            "same_codes_in_both_batch_arrangements": bool(digits is None or torch.equal(digits, digits_b)),
            "scoring_pass_one_window_at_a_time_against_all_in_one_batch": {
                "largest_difference_per_message_bits": float(d_batch.max()),
                "difference_of_the_means_bpm": float((batched.sum(-1).mean() - cols.sum(-1).mean()).abs())},
            "pass": bool(d_slot.max() < 1e-3 and d_code.max() < 1e-3)}


def test_ctx_timing(model, tok, ctx, feat):
    """Slot bits with the code held fixed, before and after changing one half of ctx."""
    from lobzip.nn.fsq import digits_to_q
    from lobzip.nn import tokens as T
    b = model.base
    tok1, ctx1, feat1 = tok[:, 1:], ctx[:, 1:], feat[:, 1:]
    h = hidden(model, tok, ctx, feat)
    q = digits = None
    if model.n_dim:
        _, digits = model(tok, ctx, feat, with_codes=True)
        q = digits_to_q(digits, model.lev)
    g = model.dec_vec(q, digits, model.book(feat1), h)
    base = b.head_nll(g, tok1, ctx1)
    out = {}
    for name, cols, first_allowed in (("ctx_0_2", slice(0, T.CTX_LEVEL), b.s_rank), ("ctx_3_5", slice(T.CTX_LEVEL, T.N_CTX), b.s_szeq)):
        ctx2 = ctx1.clone()
        ctx2[..., cols] = ctx1[..., cols].roll(1, 0)
        d = (b.head_nll(g, tok1, ctx2) - base).abs()
        out[name] = {"largest_change_before_the_allowed_slot": float(d[..., :first_allowed].max()),
                     "largest_change_from_the_allowed_slot_on": float(d[..., first_allowed:].max())}
    out["pass"] = all(v["largest_change_before_the_allowed_slot"] == 0.0 and v["largest_change_from_the_allowed_slot_on"] > 1e-4
                      for v in out.values())
    return out


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False          # plain float32: differences should be rounding only
    from lobzip.scale.pool import PoolData
    model, mc = R.load_checkpoint(a.name, a.device)
    if mc["baseline"]:
        raise SystemExit("check.py tests FSQ runs")
    vd = PoolData(R.VAL_POOL)
    tok, ctx, feat = windows(vd, a.device)
    out = {"run": a.name, "script": "experiments/11_fsq_tokenizer/check.py",
           "arithmetic": f"float32, no autocast, no TF32, on {a.device}",
           "receiver_recomputes_every_probability": test_receiver(model, tok, ctx, feat),
           "decoder_timing_of_ctx": test_ctx_timing(model, tok, ctx, feat)}
    if model.n_dim:
        out["prior_is_causal"] = test_prior_causal(model, tok, ctx, feat)
        out["prior_sums_to_one"] = test_prior_sums_to_one(model, tok, ctx, feat)
    out["all_pass"] = all(v["pass"] for v in out.values() if isinstance(v, dict))
    R.write_json(HERE / f"extra_check_{a.name}.json", out)
    import json
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
