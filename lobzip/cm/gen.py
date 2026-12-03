"""lobzip.cm.gen: the decoder as a generator.

The decoder turns bytes into messages. Fed the bytes an encoder wrote, it returns the
encoder's stream. Fed random bytes, every decision comes out 1 with the probability the
model gave it (to within the coder's 2^-32 rounding), so the output is a sample from the
model: decode random bits = sample a market.

    from lobzip import cm, data
    from lobzip.cm import gen
    s = data.load_stream("INTC", "2019-12-30")
    st = gen.state_at(s, 300_000)                    # model + book after 300,000 real messages
    sample, info = gen.generate(st, 1000, seed=1)    # 1000 generated messages, stream format
    many, _ = gen.continuations(s, 300_000, M=8, n_messages=1000)

Two things measured in experiments/02_lobzip_cm decide the defaults here:
  * adapt=False. A model that keeps learning from its own samples drifts within a few
    thousand messages (runs of zero gaps and a widening spread feed themselves). With the
    learned tables frozen the sample keeps a realistic type mix, spread and depth. Frozen
    generation also shares the big tables between copies, so a continuation costs no copy.
  * max_gap_ns. About one generated time gap in 5,000 comes from a part of the gap code the
    model has hardly ever used and is tens of seconds to hours long; a long sample therefore
    runs into midnight. Passing max_gap_ns makes the generator redraw any chunk that
    contains a longer gap (sampling conditioned on "no gap above the limit").

Order ids. Generation is Track B: a new order gets the next number 1, 2, 3, ... state_at()
therefore feeds the model the RELABELLED stream (book.relabel_ids), so that a sample appended
to relabel_ids(stream)[:pos] is one consistent stream that the book engine can replay.

Validity. Every value is decoded inside an alphabet the book allows where that was cheap to
arrange (an existing order, a level that exists, a rank inside the queue). Where the binary
code can still spell an impossible value (a queue rank beyond the queue in the escape code,
an execution larger than the order, a new order that would cross the book, a time past
midnight, an unseen MPID), the generator replaces it with the nearest allowed value and
counts the message in info["clamped"]. After that every generated message applies to the
book; `clamped / n` is the share that was not valid as decoded.
"""
from __future__ import annotations

import numpy as np

from lobzip import book, data
from . import codec, model
from .mix import P_ADAPT, P_GEN, P_TRACK


def snapshot(state: codec.State) -> codec.State:
    """A full copy of the model state plus book. Restore by using the copy (or restore())."""
    return state.copy()


def _branch(state: codec.State, share_tables: bool) -> codec.State:
    """A copy to generate from. With share_tables the learned tables T and W are the same
    arrays as in `state`: safe exactly when nothing writes them, i.e. with adapt=False."""
    if not share_tables:
        return state.copy()
    s = codec.State()
    s.T, s.W = state.T, state.W
    for k in ("Z", "F", "b", "om", "aux"):
        setattr(s, k, getattr(state, k).copy())
    s.params = dict(state.params)
    return s


def _rewind(s: codec.State, snap: codec.State) -> None:
    """Put the per-day arrays of s back (and the tables too, unless they are shared)."""
    for k in ("Z", "F", "b", "om", "aux"):
        setattr(s, k, getattr(snap, k).copy())
    if snap.T is not s.T:
        s.T, s.W = snap.T.copy(), snap.W.copy()


def restore(state: codec.State, snap: codec.State) -> None:
    """Put `state` back to what `snap` holds (arrays are copied, `snap` stays usable)."""
    for k in ("T", "W", "Z", "F", "b", "om", "aux"):
        setattr(state, k, getattr(snap, k).copy())
    state.params = dict(snap.params)


def state_at(stream, pos, primed_state=None, params=None) -> codec.State:
    """The codec state after the first `pos` messages of `stream`: what the model has learned
    (starting cold, or from `primed_state`), the message history and the book. The book holds
    the Track B order numbers (see the module docstring)."""
    target = book.relabel_ids(stream)
    head = {k: target[k][:pos] for k in data.CODED_COLUMNS}
    s = codec._start(primed_state, params, "B")
    codec._run(s, 0, codec._columns(head), pos, np.zeros(1, np.uint8))
    return s


def _decode_random(s: codec.State, n: int, rng, adapt: bool):
    """n messages decoded from fresh random bytes; s moves forward. Returns (stream, bits, clamped)."""
    buf = rng.integers(0, 256, size=32 * n + 4096, dtype=np.uint8)
    s.Z[P_GEN] = 1
    s.Z[P_TRACK] = 0
    s.Z[P_ADAPT] = 1 if adapt else 0
    clamped0 = int(s.Z[model.S_NCLAMP])
    cols = codec._columns(None, n)
    try:
        bits, used = codec._run(s, 2, cols, n, buf)
    finally:
        s.Z[P_GEN] = 0
        s.Z[P_ADAPT] = 1
    if used > len(buf):
        raise RuntimeError("the random buffer ran out; the tail of the sample is not random")
    out = {name: a for (name, _), a in zip(codec._COLS, cols)}
    return out, bits, int(s.Z[model.S_NCLAMP]) - clamped0


def generate(state: codec.State, n_messages: int, seed, adapt=False, inplace=False, max_gap_ns=None, chunk=256):
    """Run the decoder on random bytes from `state`. Returns (stream, info).

    stream   the ten stream columns of the generated messages (dict of arrays)
    info     "clamped": messages in which a decoded value had to be replaced (see above);
             "bits": float32 (n, 8), the model's own codelength of each generated message;
             "redrawn": chunks drawn again because of max_gap_ns;
             "state": the state after the last generated message (`state` itself if inplace)
    adapt=False freezes the learned tables while generating (the default, see the module
    docstring); adapt=True is the literal "decoder fed random bytes", which keeps learning from
    what it generates. `state` is not changed unless inplace=True. The same (state, seed, options)
    gives the same sample.
    max_gap_ns=None draws straight from the model. With a limit, the sample is built in chunks
    of `chunk` messages and a chunk containing a longer time gap is drawn again.
    """
    n = int(n_messages)
    rng = np.random.default_rng(seed)
    s = state if inplace else _branch(state, share_tables=not adapt)
    if max_gap_ns is None:
        out, bits, clamped = _decode_random(s, n, rng, adapt)
        return out, {"clamped": clamped, "bits": bits, "redrawn": 0, "state": s}
    pieces, bit_pieces, clamped, redrawn, done = [], [], 0, 0, 0
    while done < n:
        m = min(int(chunk), n - done)
        snap = _branch(s, share_tables=not adapt)
        last_ts = int(s.Z[model.S_TS])
        for attempt in range(200):
            out, bits, cl = _decode_random(s, m, rng, adapt)
            gaps = np.diff(np.concatenate([[last_ts], out["ts"]]))
            if gaps.max() <= max_gap_ns or attempt == 199:
                break
            _rewind(s, snap)
            redrawn += 1
        pieces.append(out)
        bit_pieces.append(bits)
        clamped += cl
        done += m
    out = {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
    return out, {"clamped": clamped, "bits": np.concatenate(bit_pieces), "redrawn": redrawn, "state": s}


def continuations(stream, pos, M, n_messages, seed=0, primed_state=None, params=None, adapt=False,
                  max_gap_ns=None):
    """M independent continuations of `n_messages` each from position `pos` of a real stream.
    Returns (list of M streams, the state at pos). Continuation m uses the seed (seed, m).
    To branch from many positions of one stream, call state_at() once per position (or walk a
    state forward with codec.codelengths(..., state=..., reset=False)) and use generate()."""
    base = state_at(stream, pos, primed_state, params)
    outs = [generate(base, n_messages, [int(seed), m], adapt=adapt, max_gap_ns=max_gap_ns)[0] for m in range(int(M))]
    return outs, base


def join(history, sample):
    """history[:pos] (relabelled) followed by a sample: one stream the book engine can replay."""
    return {k: np.concatenate([np.asarray(history[k]), np.asarray(sample[k]).astype(np.asarray(history[k]).dtype)])
            for k in data.CODED_COLUMNS}


def validate(history, sample) -> dict:
    """Independent check of a sample with the foundation's book (not the codec's own state):
    replay history + sample and count what would be wrong with it. `history` is the relabelled
    real prefix the sample continues (or None for a sample from an empty book)."""
    n = len(sample["ts"])
    if history is None:
        full, pos = {k: np.asarray(sample[k]) for k in data.CODED_COLUMNS}, 0
    else:
        full, pos = join(history, sample), len(history["ts"])
    out = {"n": n}
    try:
        canon = book.encode_canonical(full)
        derivable = book.check_derivable(full)
    except ValueError as exc:                           # a message the book cannot apply
        out["replay_error"] = str(exc)
        return out
    out["replay_error"] = None
    informational = ("c_at_resting_price", "live_at_end")
    out["derivable_disagreements"] = int(sum(v for k, v in derivable.items() if k not in informational))
    t = canon["type"][pos:]
    add = (t <= data.T_F) | (t == data.T_U)
    off_opp = canon["off_opp"][pos:]
    out["adds_locking_or_crossing"] = int(np.sum(add & (off_opp != book.NO_REF) & (off_opp <= 0)))
    ts = np.asarray(full["ts"])[max(pos - 1, 0):]
    out["time_going_backwards"] = int(np.sum(np.diff(ts) < 0))
    out["after_midnight"] = int(np.sum(np.asarray(sample["ts"]) > model.LAST_NS))
    out["nonpositive_price_or_size"] = int(np.sum((np.asarray(sample["price"]) <= 0) | (np.asarray(sample["size"]) <= 0)))
    return out
