"""Codelengths of a model on a symbol-day, the reference codes, and the report tables.

Window policy. A day is scored in windows of n_ctx messages that start every n_ctx/2 messages.
The first window scores all its messages; every later one scores only its second half. So each
message is scored once, with between n_ctx/2 and n_ctx-1 earlier messages in view (fewer only
in the first window of the day). This is a causal code: the decoder can rebuild every window
from messages it has already decoded (stepper.py does exactly that).

The window length is the model's (Config.n_ctx; 128 unless a run asked for another one). Which
window scores a message depends only on the message's number in its day and on n_ctx, so a span
of a day gets the numbers the whole day would give it, wherever the span starts and ends.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from . import schema as _schema
from . import tokens as T

LN2 = math.log(2.0)
SLOT_GROUP = np.array(T.SLOT_GROUP)
EVENT_CLASSES = (("add", (0, 1)), ("delete", (2,)), ("cancel", (3,)), ("exec", (4, 5)), ("replace", (6,)))
RTH = (34_200_000_000_000, 57_600_000_000_000)        # 09:30 and 16:00 in ns


def gather(td, idx, device):
    """Rows `idx` (any shape, numpy) of a TokData, on `device`."""
    if td.tok.device.type == "cpu" and torch.device(device).type != "cpu":
        # A big training set stays in main memory. Index it with numpy (one thread): torch's
        # CPU indexing wakes a thread pool on every call, which cost 60 ms per step on a busy
        # machine (measured: 160 s against 45 s for the same run with the data on the GPU).
        idx = np.ascontiguousarray(idx)
        return tuple(torch.from_numpy(a.numpy()[idx]).to(device) for a in (td.tok, td.ctx, td.feat))
    i = torch.from_numpy(np.ascontiguousarray(idx)).to(td.tok.device)
    return td.tok[i].to(device), td.ctx[i].to(device), td.feat[i].to(device)


def gather_extra(td, idx, device):
    """The extra model inputs for rows `idx`, or None when the data set carries none.
    td.extra, if it exists, is a dict of tensors with one row per row of td.tok (see
    model.LobModel.forward for what a model may ask for)."""
    extra = getattr(td, "extra", None)
    if not extra:
        return None
    if td.tok.device.type == "cpu" and torch.device(device).type != "cpu":
        idx = np.ascontiguousarray(idx)
        return {k: torch.from_numpy(a.numpy()[idx]).to(device) for k, a in extra.items()}
    i = torch.from_numpy(np.ascontiguousarray(idx)).to(td.tok.device)
    return {k: a[i].to(device) for k, a in extra.items()}


@torch.no_grad()
def day_nll(model, td, day, lo=0, hi=None, windows_per_batch=None, amp=True, sym=None):
    """Bits per slot for messages lo..hi-1 of one day of a TokData: float32 (hi-lo, 19)
    (23 columns for a v2 model: one per slot of the model's schema).

    lo and hi are message numbers of the day, any (until 2026-12-01 they had to be multiples of
    n_ctx/2). Message m is scored by the window that scores it in a whole day: the one that
    starts at row (m // half - 1) * half, or the day's first window for m < n_ctx. A span that
    does not start or end on a multiple of n_ctx/2 runs one window more for its ends and keeps
    only its own messages of it, so checks on fixed spans (lobzip.scale.score.fixed_spans, the
    INTC spans of a training run) read the same messages for every window length."""
    n_ctx = model.cfg.n_ctx
    half = n_ctx // 2
    device = next(model.parameters()).device
    n = int(td.rows[day]) - 1
    hi = n if hi is None else min(hi, n)
    assert 0 <= lo <= hi and n_ctx % 2 == 0
    out = np.zeros((hi - lo, td.tok.shape[1]), np.float32)
    # window j starts at row j*half and scores messages (j+1)*half .. (j+2)*half-1 (j=0: 0..n_ctx-1)
    j0 = max(lo // half - 1, 0)
    j1 = max((hi - 1) // half - 1, 0)
    starts = np.arange(j0, j1 + 1) * half
    if windows_per_batch is None:
        # 16384 messages per batch for d_model <= 128, fewer for wider models (the same number of
        # messages for every window length, so at least one window). The head works on
        # about 7 rows per message; at 32768 messages the allocator's pool reached 7.2 GB in
        # float32 and the 7 M-parameter model touched the 8 GB limit (the grid runs of
        # experiments/03_neural were scored at 32768 with bf16, the saved arrays at 16384).
        windows_per_batch = max(1, (16384 * 128 // max(model.cfg.d_model, 128)) // n_ctx)
    model.eval()
    for a in range(0, len(starts), windows_per_batch):
        r0 = starts[a:a + windows_per_batch]
        idx, ok = td.windows(day, r0, n_ctx)
        tok, ctx, feat = gather(td, idx, device)
        extra = gather_extra(td, idx, device)
        s = None
        if model.cfg.n_symbols:
            s = torch.full((len(r0),), int(td.sym[day] if sym is None else sym), device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
            nll = model(tok, ctx, feat, s) if extra is None else model(tok, ctx, feat, s, extra=extra)
        nll = (nll.float() / LN2).cpu().numpy()
        msg = r0[:, None] + np.arange(n_ctx)[None, :]              # message index of each target
        score = ok[:, 1:] & ((np.arange(n_ctx)[None, :] >= half) | (r0[:, None] == 0))
        score &= (msg >= lo) & (msg < hi)
        out[msg[score] - lo] = nll[score]
    return out


def group_bits(nll_bits, rawbits):
    """(n, 19) model bits + (n, 8) raw bits -> (n, 8) bits per reporting group.
    The slots' groups follow from the number of columns (19: schema v1, 23: v2)."""
    out = np.asarray(rawbits, np.float32).copy()
    slot_group = SLOT_GROUP if nll_bits.shape[1] == T.N_SLOTS else np.array(_schema.of_width(nll_bits.shape[1]).slot_group)
    for g in range(8):
        cols = np.flatnonzero(slot_group == g)
        if len(cols):
            out[:, g] += nll_bits[:, cols].sum(1)
    return out


def order0_bits(tok, alpha=0.5, by_type=False):
    """Ideal codelength of an adaptive order-0 code over the tokens: float32 (n, 19).

    Every slot has one frequency table that starts empty and is updated after each message
    (probability (count + alpha) / (seen + alpha * classes)). With by_type=True there is one
    table per (message type, slot). Nothing but the messages already coded is used ("cold").
    Works for either schema: the classes per slot follow from the number of columns."""
    tok = np.asarray(tok)
    n = len(tok)
    vocab = _schema.of_width(tok.shape[1]).vocab
    out = np.zeros((n, len(vocab)), np.float32)
    typ = tok[:, T.S_TYPE].astype(np.int64)
    for s in range(len(vocab)):
        rows = np.flatnonzero(tok[:, s] >= 0)
        if not len(rows):
            continue
        x = tok[rows, s].astype(np.int64)
        table = typ[rows] if (by_type and s != T.S_TYPE) else np.zeros(len(rows), np.int64)
        key = table * vocab[s] + x
        seen_sym = _count_before(key)                  # earlier uses of this class in this table
        seen_tab = _count_before(table)                # earlier uses of this table
        p = (seen_sym + alpha) / (seen_tab + alpha * vocab[s])
        out[rows, s] = -np.log2(p)
    return out


def _count_before(key):
    """For each position, how many earlier positions hold the same key."""
    order = np.argsort(key, kind="stable")
    k = key[order]
    first = np.r_[True, k[1:] != k[:-1]]
    start = np.maximum.accumulate(np.where(first, np.arange(len(k)), 0))
    out = np.empty(len(k), np.int64)
    out[order] = np.arange(len(k)) - start
    return out


def tables(bits8, typ, chg, ts):
    """The contract's tables from per-message group bits.

    Returns {"n", "all": [8 group bpm], "total", "rth": {...}, "by_class": {...},
    "touch_change": {...}}. Every row is bits per message of that subset, by group."""
    def row(mask):
        m = int(mask.sum())
        g = bits8[mask].sum(0, dtype=np.float64) / max(m, 1)
        return {"n": m, "groups": dict(zip(T.GROUPS, [round(float(v), 4) for v in g])),
                "total": round(float(g.sum()), 4)}
    everything = np.ones(len(typ), bool)
    rth = (ts >= RTH[0]) & (ts < RTH[1])
    out = {"all": row(everything), "rth": row(rth), "outside_rth": row(~rth), "by_class": {},
           "touch_change": row(np.asarray(chg, bool))}
    for name, codes in EVENT_CLASSES:
        out["by_class"][name] = row(np.isin(typ, codes))
    return out


def markdown_table(tab, title=""):
    """One markdown table (rows = subsets, columns = groups) from the dict made by `tables`."""
    rows = [("all messages", tab["all"]), ("09:30 to 16:00", tab["rth"])]
    rows += [(k, v) for k, v in tab["by_class"].items()]
    rows += [("changes best bid/ask", tab["touch_change"])]
    lines = []
    if title:
        lines.append(f"**{title}**\n")
    lines.append("| subset | messages | " + " | ".join(T.GROUPS) + " | total |")
    lines.append("|---|---:|" + "---:|" * 9)
    for name, r in rows:
        lines.append(f"| {name} | {r['n']:,} | " + " | ".join(f"{r['groups'][g]:.3f}" for g in T.GROUPS)
                     + f" | {r['total']:.3f} |")
    return "\n".join(lines)
