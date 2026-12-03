"""The three calls later phases need.

    model = load_model(path)                       a frozen checkpoint (see data/models/03_neural)
    bits = codelengths(model, stream)              float32 (n, 8): bits per reporting group per message
    streams, info = generate(model, prime_stream, n_messages, n_parallel, seed)

codelengths is the ideal codelength of the frozen model: sum over a row = -log2 p(message | past)
plus the uniform cost of the bits the tokenization leaves unmodelled. Group order: time, type,
side, price, size, ref, misc, id (id is always 0: Track B).
"""
from __future__ import annotations

import numpy as np
import torch

from lobzip import data
from . import tokens as T
from .evaluate import day_nll, group_bits
from .model import load_model as _load
from .prep import TokData
from .stepper import Stepper


def load_model(path, device=None):
    return _load(path, device)


def _symbol_id(model, symbol):
    if not model.cfg.n_symbols:
        return 0
    if symbol is None:
        raise ValueError("this model has a symbol embedding: pass symbol='INTC' (a panel name)")
    return data.PANEL.index(symbol)


def _tokens_for(model, stream):
    """The stream tokenized in the model's schema, and the names of the extra inputs it wants."""
    cfg = model.cfg
    if cfg.n_clock or cfg.pos != "index":
        raise NotImplementedError("this model takes clock features or rotary positions; they are built "
                                  "in experiments/09_tokenization (pipeline.codelengths)")
    z = T.tokenize(stream, model.mpid_vocab)
    if cfg.schema == "v1" and not cfg.ref_exact:
        return z, ()
    from . import tokens2 as T2
    if cfg.schema == "v1":                       # v1 tokens, plus the referenced order's exact facts
        z["refx"] = T2.from_v1(z, 0, model.mpid_vocab)["refx"]
    else:
        z = T2.from_v1(z, T2.variant_flags(cfg.variant), model.mpid_vocab)
    return z, (("refx",) if cfg.ref_exact else ())


def codelengths(model, stream, symbol=None, amp=False, return_slots=False, adapt=None):
    """Bits per message and reporting group, float32 (n, 8). `stream` is a dict from
    lobzip.data.load_stream (a whole symbol-day from its first message: the book must start
    empty). amp=True uses bf16 autocast on the GPU (faster, numbers differ in the 3rd decimal).

    adapt=None: the weights stay frozen. adapt=(chunk, lr): dynamic evaluation, i.e. a COPY of
    the model takes gradient steps on every chunk of `chunk` messages after that chunk has been
    scored (train.adaptive_day; chunk must be a multiple of the model's window). `model` itself
    is never changed."""
    z, extra = _tokens_for(model, stream)
    td = TokData([("stream", "")], symbols=["stream"], parts=[z], extra=extra)
    td.sym[:] = _symbol_id(model, symbol)
    td.to(next(model.parameters()).device)
    if adapt is None:
        nll = day_nll(model, td, 0, amp=amp)
    else:
        import copy
        from .train import adaptive_day
        chunk, lr = adapt
        nll = adaptive_day(copy.deepcopy(model), td, 0, int(chunk), float(lr),
                           steps_per_chunk=max(int(chunk) // 2048, 1), amp=amp)
    bits = group_bits(nll, z["rawbits"])
    return (bits, nll) if return_slots else bits


def generate(model, prime_stream, n_messages, n_parallel=1, seed=0, symbol=None, max_tries=50):
    """Sample n_parallel continuations of `prime_stream`, n_messages each.

    Every message is sampled slot by slot from the model, checked against that stream's own
    book and applied to it (the numba engine), so the next message sees the new state. A draw
    that names no valid message (a pointer or level or rank that does not exist, more shares
    than the order has, an X for all its shares, an add or replace that would lock or cross)
    is rejected and the message is drawn again. After max_tries rejections the message is
    "repaired": drawn again with the type forced to A (an add).

    Returns (streams, info). streams: a list of n_parallel dicts with the ten stream columns:
    the prime (order ids relabelled 1, 2, 3, ... as in Track B) followed by the sampled
    messages; book.replay accepts each of them. info: counts of rejections and repairs.
    """
    rng = np.random.default_rng(seed)
    z = T.tokenize(prime_stream, model.mpid_vocab)     # the Stepper below refuses a model that is not v1
    n0 = len(z["tok"])
    base = T.State(model.mpid_vocab)
    strm0 = np.zeros((n0, len(T.STREAM_COLS)), np.int64)
    assert base.apply(z["tok"], z["rawv"], np.zeros((n0, len(T.CANON_COLS)), np.int64), strm0) < 0
    states = [base.copy() for _ in range(n_parallel)]
    sym = _symbol_id(model, symbol) if model.cfg.n_symbols else None
    stp = Stepper(model, states, sym=sym, strict=True)
    stp.prime(z["tok"], z["ctx"], z["feat"], n0)
    out = np.zeros((n_parallel, n_messages, len(T.STREAM_COLS)), np.int64)
    force_add = np.zeros(n_parallel, np.bool_)
    mvocab = np.asarray(model.mpid_vocab)

    def choose(s, rows, probs):
        if s == T.S_TYPE:
            probs = probs.copy()
            probs[force_add[rows], 1:] = 0.0
        cdf = np.cumsum(probs, 1)
        u = rng.random(len(rows)) * cdf[:, -1]
        return np.minimum((cdf < u[:, None]).sum(1), probs.shape[1] - 1)

    def choose_raw(col, rows, bits):
        if col == T.R_SUB:
            return rng.integers(1, 100, len(rows))
        if col == T.R_MPID:
            return mvocab[rng.integers(0, len(mvocab), len(rows))]
        return np.array([rng.integers(0, 1 << int(b)) for b in bits], np.int64)

    info = {"messages": n_parallel * n_messages, "rejected_draws": 0, "messages_with_a_rejection": 0,
            "repaired_messages": 0}
    for m in range(n_messages):
        stp.begin()
        todo = np.arange(n_parallel)
        tries = np.zeros(n_parallel, np.int64)
        force_add[:] = False
        while len(todo):
            dead = stp.run(todo, choose, choose_raw)
            bad = dead.copy()
            ok = np.flatnonzero(~dead)
            if len(ok):
                bad[ok] = stp.commit(todo[ok])
            tries[todo[bad]] += 1
            info["rejected_draws"] += int(bad.sum())
            if (tries > 2 * max_tries).any():
                raise RuntimeError("generate: no valid message found, even as a forced add")
            force_add[todo[bad]] = tries[todo[bad]] >= max_tries
            todo = todo[bad]
        info["messages_with_a_rejection"] += int((tries > 0).sum())
        info["repaired_messages"] += int(force_add.sum())
        out[:, m] = stp.strm
        stp.advance()
    info["fraction_rejected_or_repaired"] = info["messages_with_a_rejection"] / max(info["messages"], 1)
    streams = []
    for j in range(n_parallel):
        full = np.concatenate([strm0, out[j]])
        streams.append(T.rows_to_stream(full))
    info["n_prime"] = n0
    return streams, info
