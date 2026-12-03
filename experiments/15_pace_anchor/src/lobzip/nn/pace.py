# Author: Claude Code, 2026-12-01
"""The pace anchor and the pace noise of experiments/15_pace_anchor (its README says why).

    anchor_codes(ts)                       numpy: one byte per message of a symbol-day, the slow pace before it
    anchor_rate(code)                      messages per second a code stands for
    noisy_inputs(tok, ctx, feat, gen, ...) torch: the INPUT copies of a training batch with their absolute
                                           pace corrupted (targets are not touched: they are not returned)

The anchor. For message i the code describes the state before it (messages 0 .. i-1), like `feat`:
the message rate over the 30 minutes that end at the previous message, or since the day's first
message if that is less, but never over less than a minute; 8 codes per octave, code 96 = one message
per second, 0 = no message yet.

The noise. One shift k per window. A gap dt > 0 becomes dt * 2^(k * w(log2 dt)), where w rises from 0 at
`lo` to 1 at `hi` (octaves, i.e. log2 of ns); lo = hi = 0 is "every gap". Shifted with the same rule: the
ages in ns of the 16 recent orders (feat) and of the referenced order (ctx), which are bit lengths; and the
5-minute time-of-day bin (feat column 0), recomputed from the warped gaps. A zero gap stays zero. Where
nothing is shifted the input copy is the original, exactly.
"""
from __future__ import annotations

import numpy as np

from . import tokens as T

ANCHOR_WINDOW_NS = 30 * 60 * 10**9      # the trailing stretch
ANCHOR_MIN_NS = 60 * 10**9              # never a rate over less than this
ANCHOR_STEPS = 8                        # codes per octave
ANCHOR_ONE = 96                         # the code of one message per second
TOD_BIN_NS = 300 * 10**9                # tokens.fill_feat: 5-minute bins
OCT_MAX = 47                            # largest class of the time-octave slot (tokens.VOCAB[S_DT_OCT] - 1)
AGE_COLS = tuple(T.F_REC + T.REC_W * k + 4 for k in range(T.N_PTR))     # feat: age in ns of the k-th recent order
CTX_AGE_COL = 5                         # ctx: age in ns of the referenced order


def anchor_codes(ts):
    """uint8 (n,): the anchor of every message of one symbol-day with time stamps `ts` (ns, in feed order)."""
    ts = np.asarray(ts, np.int64)
    n = len(ts)
    out = np.zeros(n, np.uint8)
    if n < 2:
        return out
    t = ts[:-1]                                                   # the previous message's time, for messages 1 .. n-1
    first = np.searchsorted(ts, t - ANCHOR_WINDOW_NS, side="right")       # first message later than t - 30 min
    count = np.arange(1, n) - first                               # messages first .. i-1: at least the previous one
    stretch = np.maximum(np.minimum(ANCHOR_WINDOW_NS, t - ts[0]), ANCHOR_MIN_NS)
    code = np.rint(ANCHOR_STEPS * np.log2(count / (stretch / 1e9))) + ANCHOR_ONE
    out[1:] = np.clip(code, 1, 255)
    return out


GOAL_MESSAGES = 2048                    # the stretch of the forward pace feature, in messages


def _rate_code(count, stretch_ns):
    rate = count / (np.maximum(stretch_ns, 1) / 1e9)
    return np.clip(np.rint(ANCHOR_STEPS * np.log2(rate)) + ANCHOR_ONE, 1, 255)


def goal_codes(ts, m=GOAL_MESSAGES):
    """uint8 (n,): the FORWARD pace of every message of a symbol-day, on the anchor's scale: the message rate
    over the message itself and the m - 1 after it (fewer at the end of the day), i.e. those messages divided by
    the time from the previous message to the last of them. It reads the future: a model given it is told how
    fast the next stretch will go (a control input for simulation, not something a decoder has). 0 for the
    day's first message (no previous time)."""
    ts = np.asarray(ts, np.int64)
    n = len(ts)
    out = np.zeros(n, np.uint8)
    if n < 2:
        return out
    i = np.arange(1, n)
    last = np.minimum(i + m - 1, n - 1)
    out[1:] = _rate_code(last - i + 1, ts[last] - ts[i - 1])
    return out


def goal_stand_in(ts, m=GOAL_MESSAGES):
    """uint8 (n,): what a simulation that starts at message i holds in place of goal_codes: the rate of the m
    messages BEFORE it (fewer near the start of the day), i.e. it assumes the next stretch goes as the last one
    did. Reads messages before i only. 0 where there are not two earlier messages."""
    ts = np.asarray(ts, np.int64)
    n = len(ts)
    out = np.zeros(n, np.uint8)
    if n < 3:
        return out
    i = np.arange(2, n)
    first = np.maximum(i - 1 - m, 0)                       # the gaps of messages first+1 .. i-1
    out[2:] = _rate_code(i - 1 - first, ts[i - 1] - ts[first])
    return out


def anchor_rate(code):
    """Messages per second that an anchor code stands for (the middle of its step)."""
    return 2.0 ** ((np.asarray(code, np.float64) - ANCHOR_ONE) / ANCHOR_STEPS)


def shifted_anchor(code, shift=0, value=None):
    """The dial: `value` for every live code if given, else code + shift; 0 (no message yet) stays 0."""
    code = np.asarray(code)
    new = np.full(code.shape, int(value)) if value is not None else code.astype(np.int64) + int(shift)
    return np.where(code > 0, np.clip(new, 1, 255), 0).astype(np.uint8)


# ----------------------------------------------------------------------------- censoring (torch)

def censor_inputs(tok_prev, ctx_prev, feat, c):
    """The trunk's inputs with the LENGTH of every slow gap hidden (Config.censor = c, a time-octave class):
    a previous message whose gap has octave class >= c (c = 21: 1.05 ms or more) is shown with class c and no
    mantissa, and every age in ns of that size (feat: the 16 recent orders; ctx: the referenced order) as "that
    size or more". Faster gaps and ages are untouched; so are the time-of-day bin and everything else. The same
    in training, scoring and simulation (model.embed calls it), so nothing the trunk reads tells how long a
    slow gap was: only that it was slow. Returns new tensors; the arguments are not changed."""
    import torch
    tok = tok_prev.clone()
    slow = tok[..., T.S_DT_OCT] >= c
    tok[..., T.S_DT_OCT] = torch.where(slow, torch.full_like(tok[..., T.S_DT_OCT], c), tok[..., T.S_DT_OCT])
    for s in (T.S_DT_M1, T.S_DT_M2):
        tok[..., s] = torch.where(slow, torch.full_like(tok[..., s], -1), tok[..., s])
    ctx = ctx_prev.clone()
    ctx[..., CTX_AGE_COL] = ctx[..., CTX_AGE_COL].clamp(max=c + 1)          # the code is bit length + 1
    feat = feat.clone()
    cols = torch.tensor(AGE_COLS, device=feat.device)
    feat[..., cols] = feat[..., cols].clamp(max=c + 1)
    return tok, ctx, feat


# ----------------------------------------------------------------------------- the noise (torch)

def _mantissa_bits(n):
    """Bits of dt_m1 and of dt_m2 for the time-octave class n >= 1 (tokens._put_dt)."""
    nb = n - 1
    b1 = nb.clamp(max=4)
    b2 = (nb - b1).clamp(max=4)
    return b1, b2


def _ramp(x, lo, hi):
    import torch
    if hi > lo:
        return ((x - lo) / (hi - lo)).clamp(0.0, 1.0)
    return (x >= lo).to(torch.float64)


def warp_gaps(oct_, m1, m2, k, lo, hi, hold=None):
    """The three time slots of messages whose gap is warped by k (broadcastable, float64).
    oct_, m1, m2: integer tensors of one shape (-1 = inactive). hold: bool, True where a gap must stay as
    it is. Returns (oct, m1, m2, dt, dt_new): the new slots in the input's dtype and both gaps in ns as
    float64 (to the 8 mantissa bits the slots hold)."""
    import torch
    live = oct_ >= 1
    n = oct_.clamp(min=1).long()
    b1, b2 = _mantissa_bits(n)
    frac8 = (m1.clamp(min=0).long() << (8 - b1)) | (m2.clamp(min=0).long() << (8 - b1 - b2))    # the 8 bits below the leading one
    x = (n - 1).double() + torch.log2(1.0 + frac8.double() / 256.0)
    s = (k * _ramp(x, lo, hi)) * (live if hold is None else live & ~hold)
    x2 = x + s
    e = torch.floor(x2)
    f2 = torch.floor(256.0 * (torch.pow(2.0, x2 - e) - 1.0) + 1e-6).long().clamp(0, 255)
    f2 = torch.where(e < 0, torch.zeros_like(f2), f2)             # under 1 ns: 1 ns
    f2 = torch.where(e > OCT_MAX - 1, torch.full_like(f2, 255), f2)
    n2 = (e.long() + 1).clamp(1, OCT_MAX)
    c1, c2 = _mantissa_bits(n2)
    new_m1 = torch.where(c1 > 0, f2 >> (8 - c1), torch.full_like(f2, -1))
    new_m2 = torch.where(c2 > 0, (f2 >> (8 - c1 - c2)) & (torch.bitwise_left_shift(torch.ones_like(c2), c2) - 1),
                         torch.full_like(f2, -1))
    moved = live & (s != 0)
    out = tuple(torch.where(moved, new.to(old.dtype), old) for new, old in ((n2, oct_), (new_m1, m1), (new_m2, m2)))
    dt = torch.where(live, torch.pow(2.0, x), torch.zeros_like(x))
    dt2 = torch.where(moved, torch.pow(2.0, (n2 - 1).double()) * (1.0 + f2.double() / 256.0), dt)
    return (*out, dt, dt2)


def warp_ages(code, k, lo, hi, gen):
    """Age-in-ns codes (bit length + 1; 0 = no order, 1 = age 0) with the age warped by k. The bits below
    the leading one are not in the code: a uniform draw stands for them, so the rounding is random."""
    import torch
    live = code >= 2
    n = code.long() - 1                                           # the bit length
    u = torch.rand(code.shape, generator=gen, device=code.device, dtype=torch.float64)
    x = (n - 1).double() + u
    s = (k * _ramp(x, lo, hi)) * live
    n2 = (torch.floor(x + s).long() + 1).clamp(1, OCT_MAX)
    return torch.where(live & (s != 0), (n2 + 1).to(code.dtype), code)


def draw_shift(batch, gen, device, k_max, integer=False):
    """One shift per window, (batch, 1) float64: uniform in [-k_max, k_max], or an integer of -k_max .. k_max."""
    import torch
    if integer:
        return torch.randint(-int(k_max), int(k_max) + 1, (batch, 1), generator=gen, device=device).double()
    return (torch.rand((batch, 1), generator=gen, device=device, dtype=torch.float64) * 2.0 - 1.0) * float(k_max)


def noisy_inputs(tok, ctx, feat, gen, k_max=3.0, lo=20.0, hi=23.0, integer=False, k=None):
    """The input copies of a batch of training windows, pace-noised.

    tok (B, n+1, slots), ctx (B, n+1, 6), feat (B, n+1, 164): the rows of the windows, as the model's
    forward takes them. Returns {"tok_in": (B, n, slots), "ctx_in": (B, n, 6), "feat_in": (B, n, 164)}:
    what stands in for tok[:, :-1], ctx[:, :-1] and feat[:, 1:] as the model's inputs. The arguments are
    not changed. k (B, 1): the shifts, if the caller wants to choose them (tests); else drawn with `gen`."""
    import torch
    B = tok.shape[0]
    if k is None:
        k = draw_shift(B, gen, tok.device, k_max, integer)
    k = k.to(tok.device).double()
    tok_in = tok[:, :-1].clone()
    # a day's first message carries the time since midnight in its time slots, not a gap: it is not warped
    hold = torch.zeros(tok_in.shape[:2], dtype=torch.bool, device=tok.device)
    hold[:, 1:] = tok_in[:, :-1, T.S_TYPE] < 0
    o, m1, m2, dt, dt2 = warp_gaps(tok_in[..., T.S_DT_OCT], tok_in[..., T.S_DT_M1], tok_in[..., T.S_DT_M2], k, lo, hi, hold)
    tok_in[..., T.S_DT_OCT], tok_in[..., T.S_DT_M1], tok_in[..., T.S_DT_M2] = o, m1, m2
    ctx_in = ctx[:, :-1].clone()
    ctx_in[..., CTX_AGE_COL] = warp_ages(ctx_in[..., CTX_AGE_COL], k, lo, hi, gen)
    feat_in = feat[:, 1:].clone()
    cols = torch.tensor(AGE_COLS, device=feat.device)
    feat_in[..., cols] = warp_ages(feat_in[..., cols], k[:, :, None], lo, hi, gen)
    # The time-of-day bin of input row j (j = 0 .. n-1) is that of the time of window row j: the first one is
    # true, the others move by the warped gaps of rows 1 .. j. The phase inside the first bin is not in a
    # pool; it is drawn from the phases the true bins allow, so an unwarped window keeps its bins.
    zero = torch.zeros((B, 1), dtype=torch.float64, device=tok.device)
    el = torch.cat([zero, torch.cumsum(dt[:, 1:], 1)], 1) / TOD_BIN_NS         # true bins passed since row 0
    el2 = torch.cat([zero, torch.cumsum(dt2[:, 1:], 1)], 1) / TOD_BIN_NS       # the same on the warped clock
    tod = feat_in[..., T.F_TOD].long()
    crossed = (tod - tod[:, :1]).double()
    lo_u = (crossed - el).max(1, keepdim=True).values.clamp(0.0, 1.0)
    hi_u = (crossed + 1.0 - el).min(1, keepdim=True).values.clamp(0.0, 1.0)
    u = lo_u + torch.rand((B, 1), generator=gen, device=tok.device, dtype=torch.float64) * (hi_u - lo_u).clamp(min=0.0)
    new_tod = (tod[:, :1] + torch.floor(u + el2).long()).clamp(0, T.N_TOD - 1)
    feat_in[..., T.F_TOD] = torch.where(el2 != el, new_tod, tod).to(feat_in.dtype)
    return {"tok_in": tok_in, "ctx_in": ctx_in, "feat_in": feat_in}
