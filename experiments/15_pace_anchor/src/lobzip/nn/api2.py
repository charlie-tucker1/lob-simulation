# Author: Claude Code, 2026-12-01
"""Sampling from a model of token schema v2: continue real prefixes with generated messages.

api.generate is the v1 entry point and refuses a v2 model. This file is the same idea for v2,
through `make_stepper` (Stepper2), and it starts many rollouts at DIFFERENT places of one real
day in one batch:

    model = load_model(path)                              # lobzip.nn.model.load_model
    day = Day2(model, book.relabel_ids(stream))           # the real day in the model's tokens
    out, info = generate2(model, day, positions, n_messages=400, seed=0)

    out      dict of the ten stream columns, each (W, n_messages): rollout j continues the real
             day after message positions[j] - 1 (ids continue the renumbered stream)
    info     counts of rejected draws and repairs, and the speed

How a message is drawn: slot by slot from the model's own distribution (temperature 1, nothing
truncated, nothing masked), then checked against that rollout's own book and applied to it, so
the next message sees the new state.

The one repair rule (the same as api.generate): a draw that is not a valid message for the
book it meets is thrown away and the WHOLE message is drawn again from the same distribution.
Not valid means: its reference names no live order (a pointer, level, rank or list entry that
does not exist), it takes more shares than the order has, or it is an add or replace that would
lock or cross the book (the book is run in strict mode; real feeds never show such an add).
That is sampling from the model conditioned on the message being possible. After `max_tries`
rejections of one message the type is forced to a plain add (A) for the further tries; `info`
counts both, and by which type the rejected draws were.

Each rollout has its own random generator, seeded by (seed, its position), so a rollout does
not depend on which other rollouts share its batch (up to the floating-point difference of the
network between batch sizes, which can flip a draw).

The attention window at the start holds the last `context` real messages (default n_ctx / 2,
the fewest the window policy of evaluate.day_nll ever gives a message); the state features
carry the rest of the past. From there the policy is the Stepper's: when the window is full
the older half is dropped.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from . import pace as _pace
from . import tokens as T
from . import tokens2 as T2
from .stepper import make_stepper


class Day2:
    """The v2 tokens of one real symbol-day and a decoder state that walks along it."""

    def __init__(self, model, relabelled):
        cfg = model.cfg
        if cfg.schema != "v2":
            raise ValueError("api2 samples from schema v2 models; a v1 model goes through api.generate")
        self.model = model
        self.flags = T2.variant_flags(cfg.variant)
        self.z = T2.from_v1(T.tokenize(relabelled, model.mpid_vocab), self.flags, model.mpid_vocab)
        self.n = len(self.z["tok"])
        self.base = T2.State2(self.flags, model.mpid_vocab)
        self.pos = 0
        self._canon = np.zeros((self.n, len(T.CANON_COLS)), np.int64)
        self._strm = np.zeros((self.n, len(T.STREAM_COLS)), np.int64)
        # experiments/15_pace_anchor: the pace anchor before every real message, and before the message
        # that would follow the last one (n + 1 codes), for a model that reads it
        # A model trained on the FORWARD pace (the goal; its checkpoint's config says anchor = "forward") cannot
        # be given the real future: every row, real or generated, then gets the stand-in of the start (the
        # rate of the 2,048 messages before it).
        self.pace = None
        self.pace_forward = getattr(model, "extra", {}).get("config", {}).get("anchor") == "forward"
        if cfg.n_clock:
            ts = np.asarray(relabelled["ts"], np.int64)
            ts1 = np.append(ts, ts[-1:])
            self.pace = _pace.goal_stand_in(ts1) if self.pace_forward else _pace.anchor_codes(ts1)

    def state_at(self, pos):
        """A copy of the decoder state (book, recency list, price lists, clock) after `pos`
        real messages. Call with increasing positions."""
        if pos < self.pos:
            raise ValueError("positions must not decrease")
        if pos > self.pos:
            bad = self.base.apply(self.z["tok"], self.z["rawv"], self._canon, self._strm, self.pos, pos)
            assert bad < 0, f"the real stream stopped applying at message {bad}"
            self.pos = pos
        return self.base.copy()


@torch.no_grad()
def start_stepper(day, positions, context=None, sym=None, anchor_shift=0, anchor_value=None):
    """A Stepper2 with one stream per position, each on the real state at its position and with
    the last `context` real messages in the attention window. Positions must increase.

    A model with the pace anchor (Config.n_clock = 1, experiments/15_pace_anchor): the real context rows
    carry their own anchors, and each stream then holds the anchor of its start message (computed from
    the real messages before the start) for everything it generates. anchor_shift (codes, 8 = one
    octave) or anchor_value (a code) set it by hand, for the context rows too: the dial."""
    model = day.model
    n_ctx = model.cfg.n_ctx
    c = n_ctx // 2 if context is None else int(context)
    if not 1 <= c < n_ctx:
        raise ValueError(f"context must be between 1 and n_ctx - 1 = {n_ctx - 1} messages")
    idx = np.asarray(positions, np.int64)
    if (idx < c + 1).any() or (idx > day.n).any():
        raise ValueError("every position needs `context` + 1 real messages before it")
    states = [day.state_at(int(p)) for p in idx]
    stp = make_stepper(model, states, sym=sym, strict=True)
    tok, ctx, feat = day.z["tok"], day.z["ctx"], day.z["feat"]
    rows = (idx - c)[:, None] + np.arange(c)[None, :]             # the messages in view (targets)
    prev = rows - 1                                               # the input row of a message is the one before it
    sym_t = None if stp.sym is None else stp.sym
    if model.cfg.n_clock:
        stp.clock = _pace.shifted_anchor(day.pace[idx], anchor_shift, anchor_value)[:, None]
        in_view = np.repeat(day.pace[idx][:, None], c, 1) if day.pace_forward else day.pace[rows]
        x = model.embed(stp._t(tok[prev]), stp._t(ctx[prev]), stp._t(feat[rows]), sym_t,
                        clock=stp._t(_pace.shifted_anchor(in_view, anchor_shift, anchor_value)[..., None]))
    else:
        x = model.embed(stp._t(tok[prev]), stp._t(ctx[prev]), stp._t(feat[rows]), sym_t)
    cache = model.new_cache(len(idx))
    # rotary positions by message count: the input row of message g has coordinate g (as Stepper.prime)
    model._run(x, cache, stp._t(rows.astype(np.float64)) if stp.rotary else None)
    stp.cache = cache
    stp.prev_tok[:] = tok[idx - 1]
    stp.prev_ctx[:] = ctx[idx - 1]
    stp.count[:] = idx
    return stp


LONG_OCTAVE = 24                 # time-octave classes 24 and above are gaps of 2^23 ns = 8.4 ms or more


def sample(stp, n_messages, rngs, max_tries=50, progress=None, time_tilt=0.0, time_long_bias=0.0,
           clock_ref=None, clock_horizon=64):
    """Draw n_messages for every stream of the Stepper. rngs: one numpy Generator per stream.
    Returns (int64 (B, n_messages, 10) stream rows, info).

    time_tilt (added 2026-12-01 10:30, default 0 = off, the sampler as it was): a clock repair.
    The probability of class k of the time-octave slot (a gap of 2^(k-1) to 2^k ns) is multiplied
    by exp(time_tilt * k) before the draw, i.e. the odds of every octave against the one below it
    by exp(time_tilt): positive values slow the simulated clock down. Nothing else is changed.

    time_long_bias (added 2026-12-01 10:45, default 0 = off): a second form of the same repair.
    One number is added to the logits of the octaves of 8.4 ms and more (classes >= LONG_OCTAVE),
    i.e. the odds of "a gap of 8.4 ms or more" against "a shorter gap" are multiplied by
    exp(time_long_bias); the distribution inside each of the two groups is the model's own. Unlike
    the tilt it cannot stretch the long gaps themselves, so it acts alike on fast and slow symbols.

    clock_ref (added 2026-12-01 11:25, default None = off): the clock governor, a repair with no
    number fitted to any day. clock_ref[j] = (level, spread) for stream j: the mean and the
    variance of the time octave of the real messages before its start (generate2 takes the last
    400). Each stream carries its own tilt b (0 at the start), applied to its time-octave
    distribution as in time_tilt, and after every message b moves by
        (level - mean octave of the distribution just sampled from) / (spread * clock_horizon),
    an integrating controller: it leaves the message-to-message movement of the model's clock
    alone and removes the slow drift of its level away from the level of the real past. b is
    kept within +-0.1, and octaves above 34 (gaps of 17 s and more) get no more weight than
    octave 34, so that the tilt can never make hour-long gaps likely."""
    B = len(stp.states)
    mvocab = np.asarray(stp.model.mpid_vocab)
    out = np.zeros((B, n_messages, len(T.STREAM_COLS)), np.int64)
    force_add = np.zeros(B, np.bool_)
    tilt = None
    if time_tilt or time_long_bias:
        k = np.arange(T2.VOCAB[T2.S_DT_OCT])
        tilt = np.exp(float(time_tilt) * k + float(time_long_bias) * (k >= LONG_OCTAVE))[None, :]

    gov = None
    if clock_ref is not None:
        ref = np.asarray(clock_ref, np.float64)
        kk = np.arange(T2.VOCAB[T2.S_DT_OCT], dtype=np.float64)
        gov = {"level": ref[:, 0].copy(), "spread": np.maximum(ref[:, 1], 1.0), "b": np.zeros(B), "k": np.minimum(kk, 34.0) - 24.0,
               "kk": kk, "sum": np.zeros(n_messages), "n": np.zeros(n_messages), "m": 0}

    def governed(rows, probs):
        """The octave distribution of the listed streams with each stream's tilt; the tilts then move."""
        w = probs * np.exp(gov["b"][rows][:, None] * gov["k"][None, :])
        first = tries[rows] == 0                         # the controller moves once per message
        if first.any():
            r = rows[first]
            mean = (w[first] @ gov["kk"]) / w[first].sum(1)
            gov["sum"][gov["m"]] += gov["b"][r].sum()
            gov["n"][gov["m"]] += len(r)
            gov["b"][r] = np.clip(gov["b"][r] + (gov["level"][r] - mean) / (gov["spread"][r] * float(clock_horizon)), -0.1, 0.1)
        return w

    def choose(s, rows, probs):
        if s == T2.S_TYPE and force_add[rows].any():
            probs = probs.copy()
            probs[force_add[rows], 1:] = 0.0
        if tilt is not None and s == T2.S_DT_OCT:
            probs = probs * tilt
        if gov is not None and s == T2.S_DT_OCT:
            probs = governed(rows, probs)
        cdf = np.cumsum(probs, 1)
        u = np.array([rngs[j].random() for j in rows]) * cdf[:, -1]
        return np.minimum((cdf < u[:, None]).sum(1), probs.shape[1] - 1)

    def choose_raw(col, rows, bits):
        if col == T.R_SUB:                               # a sub-cent remainder 1..99
            return np.array([rngs[j].integers(1, 100) for j in rows], np.int64)
        if col == T.R_MPID:                              # an MPID outside the vocabulary: any known one
            return np.array([mvocab[rngs[j].integers(0, len(mvocab))] for j in rows], np.int64)
        return np.array([rngs[j].integers(0, 1 << int(b)) for j, b in zip(rows, bits)], np.int64)

    info = {"messages": B * n_messages, "passes": 0, "draws": 0, "rejected_draws": 0, "rejected_no_such_order": 0,
            "rejected_by_the_book": 0, "messages_with_a_rejection": 0, "repaired_messages_forced_add": 0,
            "most_tries_for_one_message": 0, "rejected_draws_by_type": [0] * 7}
    t0 = time.time()
    tries = np.zeros(B, np.int64)
    for m in range(n_messages):
        stp.begin()
        todo = np.arange(B)
        tries[:] = 0
        force_add[:] = False
        if gov is not None:
            gov["m"] = m
        while len(todo):
            dead = stp.run(todo, choose, choose_raw)     # True: the slots name no order of that book
            info["passes"] += 1                          # one pass = the 23 head calls, for the streams still open
            bad = dead.copy()
            ok = np.flatnonzero(~dead)
            if len(ok):
                bad[ok] = stp.commit(todo[ok])           # True: the book refused the message
            info["draws"] += len(todo)
            info["rejected_draws"] += int(bad.sum())
            info["rejected_no_such_order"] += int(dead.sum())
            info["rejected_by_the_book"] += int(bad.sum() - dead.sum())
            for t in stp.tok[todo[bad], T2.S_TYPE]:
                info["rejected_draws_by_type"][int(t)] += 1
            tries[todo[bad]] += 1
            if (tries > 20 * max_tries).any():
                raise RuntimeError("sample: no valid message found, even as a forced add")
            force_add[todo[bad]] = tries[todo[bad]] >= max_tries
            todo = todo[bad]
        info["messages_with_a_rejection"] += int((tries > 0).sum())
        info["repaired_messages_forced_add"] += int(force_add.sum())
        info["most_tries_for_one_message"] = max(info["most_tries_for_one_message"], int(tries.max()) + 1)
        out[:, m] = stp.strm
        stp.advance()
        if progress is not None and (m + 1) % progress == 0:
            print(f"  sample: {m + 1}/{n_messages} messages, {time.time() - t0:.0f} s", flush=True)
    info["sample_seconds"] = time.time() - t0
    if gov is not None:                                  # what the governor did: its mean tilt, by quarter of the rollout
        q = max(n_messages // 4, 1)
        info["governor_tilt_sum_by_quarter"] = [float(gov["sum"][i * q:(i + 1) * q].sum()) for i in range(4)]
        info["governor_tilt_count_by_quarter"] = [float(gov["n"][i * q:(i + 1) * q].sum()) for i in range(4)]
    return out, info


def cache_bytes(model, batch):
    """Bytes of the attention cache of `batch` streams (what limits the batch on a small GPU)."""
    cfg = model.cfg
    width = next(model.parameters()).element_size()
    return batch * cfg.n_ctx * cfg.d_model * (2 * cfg.n_layer + 1) * width


def generate2(model, day, positions, n_messages=400, seed=0, batch=None, context=None, sym=None,
              max_tries=50, progress=None, cache_gb=1.0, time_tilt=0.0, time_long_bias=0.0,
              clock_governor=False, clock_horizon=64, clock_reference_messages=400, anchor_shift=0, anchor_value=None):
    """Continue the real day after each of `positions` (increasing stream indices: rollout j's
    first generated message takes the place of real message positions[j]).

    batch: rollouts advanced together (default: all, or as many as keep the attention cache
    under cache_gb). Returns (dict of stream columns, each (W, n_messages); info)."""
    positions = [int(p) for p in positions]
    if model.cfg.n_symbols and sym is None:
        raise ValueError("this model has a symbol embedding: pass sym=<the symbol's number in its training list>")
    if batch is None:
        batch = max(1, min(len(positions), int(cache_gb * 2**30 // max(cache_bytes(model, 1), 1))))
    rows, total = [], None
    t0 = time.time()
    for a in range(0, len(positions), batch):
        part = positions[a:a + batch]
        if model.cfg.n_clock:
            stp = start_stepper(day, part, context=context, sym=sym, anchor_shift=anchor_shift, anchor_value=anchor_value)
        else:
            stp = start_stepper(day, part, context=context, sym=sym)
        rngs = [np.random.default_rng([int(seed), p]) for p in part]
        ref = None
        if clock_governor:                               # mean and variance of the time octave of the real messages before each start
            octs = day.z["tok"][:, T2.S_DT_OCT].astype(np.float64)
            ref = np.array([[octs[max(p - clock_reference_messages, 0):p].mean(), octs[max(p - clock_reference_messages, 0):p].var()]
                            for p in part])
        out, info = sample(stp, n_messages, rngs, max_tries=max_tries, progress=progress, time_tilt=time_tilt,
                           time_long_bias=time_long_bias, clock_ref=ref, clock_horizon=clock_horizon)
        rows.append(out)
        if total is None:
            total = info
        else:
            for k, v in info.items():
                if k == "most_tries_for_one_message":
                    total[k] = max(total[k], v)
                elif isinstance(v, list):
                    total[k] = [x + y for x, y in zip(total[k], v)]
                else:
                    total[k] += v
    rows = np.concatenate(rows)
    total.update({"wall_seconds": time.time() - t0, "batch": batch, "rollouts": len(positions),
                  "passes_per_message_step": total["passes"] / (n_messages * -(-len(positions) // batch)),
                  "messages_per_second": total["messages"] / max(total["sample_seconds"], 1e-9),
                  "fraction_of_messages_with_a_rejection": total["messages_with_a_rejection"] / max(total["messages"], 1),
                  "seed": int(seed), "context_messages": model.cfg.n_ctx // 2 if context is None else int(context),
                  "max_tries_before_forced_add": max_tries, "device": str(next(model.parameters()).device),
                  "time_tilt": float(time_tilt), "time_long_bias": float(time_long_bias),
                  "clock_governor": bool(clock_governor)})
    if model.cfg.n_clock:                                # the anchors the rollouts were held at, and the real ones
        real = day.pace[np.asarray(positions, np.int64)]
        total.update({"anchor_shift": int(anchor_shift), "anchor_value": None if anchor_value is None else int(anchor_value),
                      "anchor_codes_real": [int(c) for c in real],
                      "anchor_codes_used": [int(c) for c in _pace.shifted_anchor(real, anchor_shift, anchor_value)]})
    if clock_governor:
        total.update({"clock_horizon": int(clock_horizon), "clock_reference_messages": int(clock_reference_messages),
                      "governor_mean_tilt_by_quarter": [a / max(b, 1.0) for a, b in zip(total["governor_tilt_sum_by_quarter"],
                                                                                         total["governor_tilt_count_by_quarter"])]})
    return {k: rows[:, :, j].astype(t) for j, (k, t) in enumerate(zip(T.STREAM_COLS, T.STREAM_TYPES))}, total
