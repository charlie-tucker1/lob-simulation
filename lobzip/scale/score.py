"""Frozen codelengths of a model on whole symbol-days, as experiment 06 computed them.

    bits = frozen_bits(model, td, day, rawbits, every=1)     float32 (n, 8), NaN where not scored
    summary(bits, ts, rawbits)                               the per-symbol record of gpu_score.py
    panel_total(per_symbol)                                  message-weighted over the symbols
    spans_check(td, picks)                                   a cheap number for training logs

`frozen_bits` is the arithmetic of experiments/06_universality_scaling/gpu_score.py in its
"frozen" mode, moved here so that a job on another machine can call it without that folder:
float32 (no autocast), 64 windows per batch, and with every = k one block of 16,384 messages
in k (blocks 0, k, 2k, ...). The caller switches TF32 matrix products on, as gpu_score.py does.
Ideal codelengths, Track B (the id group is zero), causal.

Token schema. The model and the data must be of one schema (v1: 19 slots, v2: 23); the eight
reporting groups are the same in both, and which slot counts into which group is the schema's
(lobzip.nn.schema, used by lobzip.nn.evaluate.group_bits). A group's bits are the model's
bits of its slots plus the raw bits the tokenizer sends unmodelled; `summary` reports the raw
part by itself as well, because moving bits from "raw" to "modelled" is what schema v2 does.
amp=True scores with bf16 autocast instead, as experiments/09_tokenization/gpu_score.py did
(a fourth-decimal difference on the same weights, measured there).
"""
from __future__ import annotations

import numpy as np

from lobzip.nn import tokens as T
from lobzip.nn.evaluate import day_nll, group_bits

BLOCK = 16384
WPB = 64                      # windows of 128 messages per scoring batch, as in gpu_score.py
RTH = (34_200 * 10**9, 57_600 * 10**9)


def check_same_schema(model, td):
    """Raise ValueError unless the data's token rows are of the model's schema."""
    slots = td.tok.shape[1]
    if slots != model.n_slots:
        raise ValueError(f"the model predicts the {model.n_slots} slots of schema {model.cfg.schema}, "
                         f"the data has {slots} slots per message")


def windows_per_batch(model, wpb=WPB):
    """Scoring batch of a model: `wpb` windows of 128 messages, or as many windows of the
    model's own length as hold the same number of messages (128: 64 windows; 2048: 4)."""
    return max(1, wpb * 128 // model.cfg.n_ctx)


def frozen_bits(model, td, day, rawbits, every=1, amp=False):
    """Bits per message and reporting group for one day of a TokData / PoolData."""
    check_same_schema(model, td)
    n = int(td.rows[day]) - 1
    nll = np.full((n, model.n_slots), np.nan, np.float32)
    wpb = windows_per_batch(model)
    if every == 1:
        nll[:] = day_nll(model, td, day, amp=amp, windows_per_batch=wpb)
    else:
        for lo in range(0, n, every * BLOCK):
            hi = min(lo + BLOCK, n)
            nll[lo:hi] = day_nll(model, td, day, lo, hi, amp=amp, windows_per_batch=wpb)
    bits = group_bits(np.nan_to_num(nll, nan=0.0), rawbits)
    bits[np.isnan(nll[:, 0])] = np.nan
    return bits


def summary(bits, ts, rawbits=None):
    """Group means over the scored rows (and over the scored rows of the regular session).
    rawbits (n, 8), when given: also "raw_groups", the part of each group that the tokenizer
    sent as plain bits (it is included in "groups")."""
    ok = ~np.isnan(bits[:, 0])
    rth = ok & (ts >= RTH[0]) & (ts < RTH[1])
    g = bits[ok].sum(0, dtype=np.float64)
    out = {"n_day": int(len(bits)), "n": int(ok.sum()),
           "groups": dict(zip(T.GROUPS, (g / max(ok.sum(), 1)).round(5).tolist())),
           "total": round(float(g.sum() / max(ok.sum(), 1)), 5),
           "rth_n": int(rth.sum()), "rth_total": round(float(bits[rth].sum(dtype=np.float64) / max(rth.sum(), 1)), 5)}
    if rawbits is not None:
        raw = np.asarray(rawbits)[ok].sum(0, dtype=np.float64)
        out["raw_groups"] = dict(zip(T.GROUPS, (raw / max(ok.sum(), 1)).round(5).tolist()))
        out["raw_total"] = round(float(raw.sum() / max(ok.sum(), 1)), 5)
    return out


def panel_total(per_symbol):
    """Bits per message over all scored messages of several symbols (weighted by messages)."""
    n = sum(r["n"] for r in per_symbol.values())

    def mean(pick):
        return round(sum(pick(r) * r["n"] for r in per_symbol.values()) / max(n, 1), 5)

    out = {"symbols": len(per_symbol), "n": int(n), "groups": {g: mean(lambda r: r["groups"][g]) for g in T.GROUPS},
           "total": mean(lambda r: r["total"])}
    if per_symbol and all("raw_groups" in r for r in per_symbol.values()):
        out["raw_groups"] = {g: mean(lambda r: r["raw_groups"][g]) for g in T.GROUPS}
        out["raw_total"] = mean(lambda r: r["raw_total"])
    return out


def fixed_spans(n, count=3, length=2048, grid=64):
    """`count` spans of `length` messages at fixed places of a day of n messages (the same for
    every model and every call): they start at 1/(count+1), 2/(count+1), ... of the day,
    rounded down to the scoring grid. A day too short for that gives one span, its start."""
    if n < (count + 1) * length:
        return [(0, min(n, length))] if n >= length else [(0, n)]
    return [((k * n // (count + 1)) // grid * grid, (k * n // (count + 1)) // grid * grid + length)
            for k in range(1, count + 1)]


def spans_check(td, picks, amp=True):
    """model -> mean bits per message (model part only, as lobzip.nn.train.subset_check) over
    `picks` = [(day, [(lo, hi), ...]), ...]. Every message counts once, so each day weighs in
    with the number of messages of its spans."""
    def check(model):
        tot, n = 0.0, 0
        for day, spans in picks:
            for lo, hi in spans:
                nll = day_nll(model, td, day, lo, hi, amp=amp)
                tot += float(nll.sum())
                n += len(nll)
        return tot / max(n, 1)
    return check
