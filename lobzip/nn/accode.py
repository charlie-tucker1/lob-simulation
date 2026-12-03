"""Arithmetic coding with the neural model: real bytes, decoded back by a separate process.

    python -m lobzip.nn.accode encode CKPT SYMBOL DATE T0 COUNT OUTDIR
    python -m lobzip.nn.accode decode CKPT OUTDIR
    python -m lobzip.nn.accode check  SYMBOL DATE T0 COUNT OUTDIR

encode writes OUTDIR/prefix.npz (the first T0 messages, which the decoder is given in the
clear, as if it had decoded them already), OUTDIR/code.bin (8 bytes of message count, then the
arithmetic code of messages T0 .. T0+COUNT-1) and OUTDIR/encode.json. decode reads only the
checkpoint, prefix.npz and code.bin, and writes OUTDIR/decoded.npz. check compares that with
book.relabel_ids(original)[T0 : T0+COUNT].

Each categorical slot is coded with lobzip.ac's binary coder as a walk down a balanced binary
tree over its classes; the probability of each branch comes from the model's distribution for
that slot (with a floor of 2^-20 per class so that no branch ever has probability zero). Raw
remainders are coded as plain bits. Encoder and decoder run the same Stepper, one message and
one slot at a time, so they compute the same floating-point numbers in the same order; this is
only exact on one machine with one thread (set below), which is the caveat of every neural
codec.

Schema v2 (tokens2.py; added 2026-11-19 by the independent check of experiment 09): a
checkpoint whose Config says schema "v2" is coded through tokens2.tokenize2 / State2 with the
switches its Config.variant names, and Stepper2. The commands, the files and the binary coder are
the same; a v1 checkpoint takes exactly the path it took before. The switches travel in the
checkpoint. Supported: the default inputs, with learned positions or with rotary positions by
message count (Config.pos = "count"; the count needs no side information, encoder and decoder
both know how many messages of the day they have coded). Models with ref_exact, clock features
or rotary positions by a clock are refused by Stepper2, which says why.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from lobzip import ac
from lobzip._jit import hot

FLOOR = 2.0 ** -20


@hot
def enc_symbol(st, buf, cdf, sym):
    """Code class `sym` under the cumulative distribution cdf (float64, cdf[0] = 0).
    Returns the ideal cost in bits of the 16-bit probabilities actually used."""
    lo = 0
    hi = len(cdf) - 1
    cost = 0.0
    while hi - lo > 1:
        mid = (lo + hi) >> 1
        p = int((cdf[hi] - cdf[mid]) / (cdf[hi] - cdf[lo]) * 65536.0)      # P(sym >= mid)
        bit = 1 if sym >= mid else 0
        ac.encode_bit(st, buf, bit, p)
        cost += ac.cost_bits(bit, p)
        if bit:
            lo = mid
        else:
            hi = mid
    return cost


@hot
def dec_symbol(st, code, cdf):
    lo = 0
    hi = len(cdf) - 1
    while hi - lo > 1:
        mid = (lo + hi) >> 1
        p = int((cdf[hi] - cdf[mid]) / (cdf[hi] - cdf[lo]) * 65536.0)
        if ac.decode_bit(st, code, p):
            lo = mid
        else:
            hi = mid
    return lo


@hot
def enc_raw(st, buf, value, nbits):
    for k in range(nbits - 1, -1, -1):
        ac.encode_bit(st, buf, (value >> k) & 1, 32768)


@hot
def dec_raw(st, code, nbits):
    v = 0
    for _ in range(nbits):
        v = (v << 1) | ac.decode_bit(st, code, 32768)
    return v


def make_cdf(p):
    """Cumulative distribution of one slot from the model's probabilities (1-D float64)."""
    q = p * (1.0 - FLOOR * len(p)) + FLOOR
    return np.concatenate([[0.0], np.cumsum(q)])


def _setup(ckpt):
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    from .model import load_model
    return load_model(ckpt, "cpu")


def _tokenize(model, stream):
    """The tokenizer's dict for `stream` in the schema of the model (v1, or v2 with its switches)."""
    from . import tokens as T
    z = T.tokenize(stream, model.mpid_vocab)
    if model.cfg.schema == "v1":
        return z
    from . import tokens2 as T2
    return T2.from_v1(z, T2.variant_flags(model.cfg.variant), model.mpid_vocab)


def _new_state(model):
    """An empty decoder state for the schema of the model."""
    from . import tokens as T
    if model.cfg.schema == "v1":
        return T.State(model.mpid_vocab)
    from . import tokens2 as T2
    return T2.State2(T2.variant_flags(model.cfg.variant), model.mpid_vocab)


def _stepper(model, prefix):
    """A Stepper positioned after the known prefix stream (a dict of stream columns)."""
    from .stepper import make_stepper
    z = _tokenize(model, prefix)
    state = _new_state(model)
    n = len(z["tok"])
    bad = state.apply(z["tok"], z["rawv"], np.zeros((n, 12), np.int64), np.zeros((n, 10), np.int64))
    assert bad < 0
    stp = make_stepper(model, [state])
    stp.prime(z["tok"], z["ctx"], z["feat"], n)
    return stp


def encode(ckpt, symbol, date, t0, count, outdir, per_message=False):
    """per_message=True also writes OUTDIR/encode_bits.npy: float64 (count, 2), the model bits
    (-log2 p of the float probabilities, summed over the slots) and the raw bits of each message."""
    from lobzip import data
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    model = _setup(ckpt)
    stream = data.load_stream(symbol, date)
    prefix = {k: v[:t0] for k, v in stream.items()}
    np.savez(outdir / "prefix.npz", **prefix)
    z = _tokenize(model, {k: v[:t0 + count] for k, v in stream.items()})
    stp = _stepper(model, prefix)
    per = np.zeros((count if per_message else 0, 2))
    st, buf = ac.new_encoder(16 * count + 1024)
    rows = np.zeros(1, np.int64)
    cost = {"model_bits_16bit": 0.0, "model_bits_float": 0.0, "raw_bits": 0}
    t_start = time.time()
    for g in range(t0, t0 + count):
        def choose(s, r, probs):
            v = int(z["tok"][g, s])
            assert v >= 0, f"message {g}: the stepper wants slot {s}, the tokenizer left it inactive"
            cost["model_bits_16bit"] += enc_symbol(st, buf, make_cdf(probs[0]), v)
            cost["model_bits_float"] += -np.log2(probs[0, v])
            if per_message:
                per[g - t0, 0] += -np.log2(probs[0, v])
            return [v]

        def choose_raw(col, r, bits):
            enc_raw(st, buf, int(z["rawv"][g, col]), int(bits[0]))
            cost["raw_bits"] += int(bits[0])
            if per_message:
                per[g - t0, 1] += int(bits[0])
            return [z["rawv"][g, col]]

        stp.begin()
        assert np.array_equal(stp.feat[0], z["feat"][g]), f"features differ at message {g}"
        dead = stp.run(rows, choose, choose_raw)
        assert not dead[0] and np.array_equal(stp.tok[0], z["tok"][g]), f"slots differ at message {g}"
        assert np.array_equal(stp.ctx[0], z["ctx"][g]), f"ctx differs at message {g}"
        assert not stp.commit(rows)[0]
        stp.advance()
    n = ac.finish_encoder(st, buf)
    assert n >= 0
    (outdir / "code.bin").write_bytes(int(count).to_bytes(8, "little") + buf[:n].tobytes())
    if per_message:
        np.save(outdir / "encode_bits.npy", per)
    info = {"symbol": symbol, "date": date, "t0": t0, "count": count, "code_bytes": int(n) + 8,
            "schema": model.cfg.schema, "variant": model.cfg.variant,
            "bits_per_message": 8 * (int(n) + 8) / count, "encode_sec": round(time.time() - t_start, 1),
            **{k: float(v) for k, v in cost.items()}}
    (outdir / "encode.json").write_text(json.dumps(info, indent=1))
    print(info)


def decode(ckpt, outdir):
    from . import tokens as T
    outdir = Path(outdir)
    model = _setup(ckpt)
    prefix = dict(np.load(outdir / "prefix.npz"))
    blob = (outdir / "code.bin").read_bytes()
    count = int.from_bytes(blob[:8], "little")
    code = np.frombuffer(blob, np.uint8, offset=8)
    stp = _stepper(model, prefix)
    st = ac.new_decoder(code)
    rows = np.zeros(1, np.int64)
    out = np.zeros((count, len(T.STREAM_COLS)), np.int64)
    t_start = time.time()

    def choose(s, r, probs):
        return [dec_symbol(st, code, make_cdf(probs[0]))]

    def choose_raw(col, r, bits):
        return [dec_raw(st, code, int(bits[0]))]

    for i in range(count):
        stp.begin()
        dead = stp.run(rows, choose, choose_raw)
        if dead[0] or stp.commit(rows)[0]:
            raise ValueError(f"corrupt data: message {i} does not fit the book")
        out[i] = stp.strm[0]
        stp.advance()
    np.savez(outdir / "decoded.npz", **T.rows_to_stream(out))
    (outdir / "decode.json").write_text(json.dumps({"count": count, "decode_sec": round(time.time() - t_start, 1)}))
    print("decoded", count, "messages in %.1f s" % (time.time() - t_start))


def check(symbol, date, t0, count, outdir):
    from lobzip import book, data
    ref = book.relabel_ids(data.load_stream(symbol, date))
    ref = {k: v[t0:t0 + count] for k, v in ref.items()}
    got = dict(np.load(Path(outdir) / "decoded.npz"))
    ok = book.streams_equal(ref, got)
    print("exact:", ok, "" if ok else book.first_difference(ref, got))
    (Path(outdir) / "check.json").write_text(json.dumps({"exact": bool(ok), "messages": count}))
    return ok


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "encode":
        encode(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), int(sys.argv[6]), sys.argv[7],
               per_message=len(sys.argv) > 8 and sys.argv[8] == "per_message")
    elif cmd == "decode":
        decode(sys.argv[2], sys.argv[3])
    elif cmd == "check":
        sys.exit(0 if check(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]) else 1)
