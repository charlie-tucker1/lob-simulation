"""Training, dynamic evaluation and online-from-scratch coding.

    train(model, td, steps, batch, lr)          ordinary training on random windows
    adaptive_day(model, td, day, chunk, lr)     code a day chunk by chunk, learning from each
                                                chunk only AFTER it has been coded
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from . import tokens as T
from .evaluate import LN2, day_nll, gather, gather_extra


def make_opt(model, lr, wd=0.01):
    decay = [p for p in model.parameters() if p.dim() >= 2]
    rest = [p for p in model.parameters() if p.dim() < 2]
    return torch.optim.AdamW([{"params": decay, "weight_decay": wd}, {"params": rest, "weight_decay": 0.0}],
                             lr=lr, betas=(0.9, 0.95), fused=torch.cuda.is_available())


def _loss(model, td, idx, sym, device, amp):
    tok, ctx, feat = gather(td, idx, device)
    extra = gather_extra(td, idx, device)           # None unless the data set carries extra inputs
    s = torch.from_numpy(sym).to(device) if model.cfg.n_symbols else None
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
        if extra is None:
            total = model(tok, ctx, feat, s, total_only=True)
        else:
            total = model(tok, ctx, feat, s, total_only=True, extra=extra)
    return total / (idx.shape[0] * (idx.shape[1] - 1))          # nats per message


def train(model, td, steps, batch, lr, *, warmup=200, wd=0.01, seed=0, lr_floor=0.1, amp=True,
          check=None, check_every=0, log=print, time_limit=None, on_best=None):
    """AdamW, linear warm-up then cosine decay to lr_floor * lr.

    check: a function model -> validation bits per message, called every check_every steps and
    at the end; the weights with the best value are restored before returning.
    on_best(state_dict, curve): called whenever a check gives a new best, so the caller can
    write the weights to disk and a kill loses minutes instead of the run.
    Returns a dict with the curve."""
    device = next(model.parameters()).device
    opt = make_opt(model, lr, wd)
    rng = np.random.default_rng(seed)
    n_ctx = model.cfg.n_ctx
    best, best_state, curve = float("inf"), None, []
    t0 = time.time()
    run = 0.0
    step = 0
    for step in range(1, steps + 1):
        frac = step / steps
        scale = step / warmup if step <= warmup else lr_floor + (1 - lr_floor) * 0.5 * (1 + math.cos(math.pi * frac))
        for g in opt.param_groups:
            g["lr"] = lr * scale
        model.train()
        idx, sym = td.sample(batch, n_ctx, rng)
        loss = _loss(model, td, idx, sym, device, amp)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run = loss.item() if step == 1 else 0.98 * run + 0.02 * loss.item()
        stop = time_limit is not None and time.time() - t0 > time_limit
        if check is not None and ((check_every and step % check_every == 0) or step == steps or stop):
            v = check(model)
            curve.append({"step": step, "train_bpm": round(run / LN2, 4), "val_bpm": round(v, 4),
                          "sec": round(time.time() - t0, 1)})
            log(f"  step {step:6d}  train {run / LN2:7.3f}  val {v:7.3f}  {time.time() - t0:6.0f}s")
            if v < best:
                best = v
                best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
                if on_best is not None:
                    on_best(best_state, curve)
        if stop:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return {"curve": curve, "best_val_subset": best, "steps_done": step, "train_sec": round(time.time() - t0, 1)}


def subset_check(td, day, spans, amp=True):
    """A cheap validation number: mean bits per message (model part only) over a few spans."""
    def check(model):
        tot, n = 0.0, 0
        for lo, hi in spans:
            nll = day_nll(model, td, day, lo, hi, amp=amp)
            tot += float(nll.sum())
            n += len(nll)
        return tot / n
    return check


def adaptive_day(model, td, day, chunk, lr, *, steps_per_chunk=1, batch=None, replay=0, wd=0.0, seed=0,
                 amp=True, hi=None, log=None):
    """Code one day in chunks of `chunk` messages; after a chunk is coded, take gradient steps on it.

    Order of events for chunk c: (1) its messages are scored with the current weights (windows
    may look back into earlier chunks), (2) the weights are updated on windows that lie inside
    the messages coded so far. A decoder that repeats the same arithmetic can therefore follow:
    nothing is learned from a message before it is coded.

    steps_per_chunk gradient steps use the chunk itself, cut into steps_per_chunk batches of
    non-overlapping windows (in a fixed order). `replay` extra steps per chunk draw `batch`
    random windows from everything coded so far (used when the model starts from random
    weights). Returns bits per slot, float32 (n, 19).
    """
    device = next(model.parameters()).device
    n_ctx = model.cfg.n_ctx
    n = int(td.rows[day]) - 1
    hi = n if hi is None else min(hi, n)
    assert chunk % n_ctx == 0
    opt = make_opt(model, lr, wd)
    rng = np.random.default_rng(seed)
    out = np.zeros((hi, td.tok.shape[1]), np.float32)
    sym = np.full(1, td.sym[day])
    for lo in range(0, hi, chunk):
        end = min(lo + chunk, hi)
        out[lo:end] = day_nll(model, td, day, lo, end, amp=amp, windows_per_batch=128)
        if end - lo < n_ctx:
            continue
        model.train()
        r0 = np.arange(lo, end - n_ctx + 1, n_ctx)             # windows covering the chunk
        per = max(1, math.ceil(len(r0) / steps_per_chunk))
        for a in range(0, len(r0), per):
            idx = td.start[day] + r0[a:a + per, None] + np.arange(n_ctx + 1)[None, :]
            loss = _loss(model, td, idx, np.repeat(sym, len(idx)), device, amp)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        for _ in range(replay):
            r = (rng.random(batch or len(r0)) * (end - n_ctx)).astype(np.int64)
            idx = td.start[day] + r[:, None] + np.arange(n_ctx + 1)[None, :]
            loss = _loss(model, td, idx, np.repeat(sym, len(idx)), device, amp)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if log is not None and (lo // chunk) % 20 == 0:
            log(f"  chunk at {lo:8d}: {out[lo:end].sum() / (end - lo):.3f} bits/msg (model part)")
    return out
