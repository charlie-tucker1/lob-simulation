"""The training recipe of lobzip.nn.train.train, cut into short jobs that can be continued.

    done, info = train_resumable(model, td, steps, batch, lr, state_path, time_limit=420, ...)

One call trains until `steps` is reached or `time_limit` seconds have passed, then writes
everything needed to go on (weights, optimizer, step, the window sampler's random state, the
best weights so far, the validation curve) to `state_path` and returns. The next call with the
same arguments continues from that file. A crash loses at most `save_every_sec` seconds.

The recipe is the one of experiments/03_neural (lobzip.nn.train.train with warmup=100): AdamW
(betas 0.9 and 0.95, weight decay 0.01 on matrices), linear warm-up then cosine decay to a
tenth of the peak rate, gradient clipping at 1, bf16 autocast, `batch` random windows per
step. The schedule depends on the TOTAL number of steps, so `steps` must be the same in every
call of one run. A continued run is not bit-identical to an uninterrupted one (GPU arithmetic
is not repeatable anyway); the sequence of training windows is identical.

Added for experiments/08_scale_up (remote machines, larger batches), all off by default so
that the runs of experiment 06 are untouched:
    extra_checks   more validation numbers per check (logged in the curve, never used to choose)
    prefetch       gather the next batches in a thread while the GPU works (same windows, same
                   order), the copying itself spread over `loader_threads` threads
    forward        a compiled stand-in for the model's forward pass (torch.compile)
    slots=2        two state files written in turn, for a disk where a file cannot be replaced
                   atomically (a mounted bucket): a kill during a write leaves the other one
    on_save        called after every state file is written (job.py logs it)

Token schema and positions (second part of experiment 08). The schema is the model's and the
data's business: the trainer passes whatever token rows `td` holds. A model with rotary
positions (Config.pos = "count") needs one extra input per row, which the data set offers in
`td.extra` (lobzip.scale.pool.PoolData(..., pos="count")); the Feeder gathers it with the
batch and `batch_loss` hands it on. With a default model none of this is touched.
"""
from __future__ import annotations

import io
import math
import os
import time

import numpy as np
import torch

from lobzip.nn.evaluate import LN2, gather, gather_extra
from lobzip.nn.train import make_opt


def lr_scale(step, steps, warmup=100, lr_floor=0.1):
    """Learning-rate factor at 1-based `step` of `steps` (same formula as lobzip.nn.train)."""
    if step <= warmup:
        return step / warmup
    return lr_floor + (1 - lr_floor) * 0.5 * (1 + math.cos(math.pi * step / steps))


def _save(path, obj):
    tmp = str(path) + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)                       # atomic: a kill leaves the old file or the new one


def slot_paths(state_path, slots):
    """The state file(s) of a run: the path itself, or with slots=2 `<path>.a` and `<path>.b`."""
    return [str(state_path)] if slots == 1 else [f"{state_path}.{c}" for c in "ab"[:slots]]


def load_state(state_path, slots=1, map_location="cpu", log=print):
    """The newest state that can be read, or None. A file that is missing, cut short or not a
    state at all is skipped (with slots=2 the other file then holds the write before)."""
    best = None
    for path in slot_paths(state_path, slots):
        if not os.path.exists(path):
            continue
        try:
            ck = torch.load(path, map_location=map_location, weights_only=False)
            step = ck["st"]["step"]
        except Exception as exc:                # noqa: BLE001  (a truncated file can fail in many ways)
            if slots == 1:
                raise
            log(f"  state file {path} cannot be read ({type(exc).__name__}); trying the other one")
            continue
        if best is None or step > best["st"]["step"]:
            best = ck
    return best


def batch_loss(fwd, cfg, tok, ctx, feat, sym, device, amp, extra=None):
    """Nats per message of one batch (the arithmetic of lobzip.nn.train._loss). extra: the
    extra inputs of the batch's rows, for a model that asks for them (None otherwise)."""
    s = torch.from_numpy(sym).to(device) if cfg.n_symbols else None
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
        if extra is None:
            total = fwd(tok, ctx, feat, s, total_only=True)
        else:
            total = fwd(tok, ctx, feat, s, total_only=True, extra=extra)
    return total / (tok.shape[0] * (tok.shape[1] - 1))


def needs_extra(cfg):
    """Does a model with this Config read extra inputs (lobzip.nn.model.LobModel.forward)?"""
    return bool(cfg.ref_exact or cfg.n_clock or cfg.pos != "index")


class Feeder:
    """Training batches in the order `td.sample` gives them with `rng`.

    ahead = 0: drawn and gathered when asked for. ahead > 0: a thread keeps that many batches
    ready, copying the windows with lobzip.scale.fastgather (`threads` threads, no interpreter
    lock), so the page faults of a memory-mapped pool overlap with each other and with the
    GPU's work. Pointless when the data is on the GPU already. `rng_state` is the generator's state after the last
    batch HANDED OUT, which is what a saved state must hold: batches that were prepared but
    not used are drawn again after a restart.

    `next()` gives (tok, ctx, feat, sym, extra). extra is None unless the data set carries
    extra model inputs (`td.extra`, e.g. the message count for rotary positions); then it is
    the dict of those inputs for the batch's rows.
    """

    def __init__(self, td, batch, n_ctx, rng, device, ahead, threads=8):
        self.td, self.batch, self.n_ctx, self.rng, self.device = td, batch, n_ctx, rng, device
        self.rng_state = rng.bit_generator.state
        self.thread = self.gatherer = None
        if ahead > 0:
            if td.tok.device.type == "cpu":
                from lobzip.scale.fastgather import Gatherer
                self.gatherer = Gatherer(threads)
            import queue
            import threading
            self.queue = queue.Queue(maxsize=ahead)
            self.stop = threading.Event()
            self.thread = threading.Thread(target=self._fill, daemon=True)
            self.thread.start()

    def _draw(self):
        idx, sym = self.td.sample(self.batch, self.n_ctx, self.rng)
        state = self.rng.bit_generator.state
        if self.gatherer is not None:
            # several threads, no interpreter lock: cold pages of a memory-mapped pool are fetched
            # side by side and the training loop is not held up meanwhile (lobzip.scale.fastgather)
            arrays = tuple(torch.from_numpy(self.gatherer(a.numpy(), idx)) for a in (self.td.tok, self.td.ctx, self.td.feat))
        elif self.td.tok.device.type == "cpu" and self.device.type != "cpu":
            idx = np.ascontiguousarray(idx)             # numpy indexing, as lobzip.nn.evaluate.gather does
            arrays = tuple(torch.from_numpy(a.numpy()[idx]) for a in (self.td.tok, self.td.ctx, self.td.feat))
        else:
            arrays = gather(self.td, idx, self.device)
        return arrays, sym, state, self._extra(idx)

    def _extra(self, idx):
        """The extra inputs of the rows `idx`: tensors on the CPU when the data is there (the
        training loop moves them, like the batch itself), None when the data set has none."""
        extra = getattr(self.td, "extra", None)
        if not extra:
            return None
        if self.td.tok.device.type == "cpu" and self.device.type != "cpu":
            idx = np.ascontiguousarray(idx)
            return {k: torch.from_numpy(a.numpy()[idx]) for k, a in extra.items()}
        return gather_extra(self.td, idx, self.device)

    def _fill(self):
        import queue
        try:
            while not self.stop.is_set():
                item = self._draw()
                while not self.stop.is_set():
                    try:
                        self.queue.put(item, timeout=0.1)
                        break
                    except queue.Full:
                        pass
        except BaseException as exc:                    # noqa: BLE001  (handed to the training loop)
            self.queue.put(exc)

    def next(self):
        if self.thread is None:
            arrays, sym, state, extra = self._draw()
        else:
            item = self.queue.get()
            if isinstance(item, BaseException):
                raise item
            arrays, sym, state, extra = item
        self.rng_state = state
        tok, ctx, feat = (a.to(self.device, non_blocking=True) for a in arrays)
        if extra is not None:
            extra = {k: a.to(self.device, non_blocking=True) for k, a in extra.items()}
        return tok, ctx, feat, sym, extra

    def close(self):
        if self.thread is not None:
            self.stop.set()
            while self.thread.is_alive():
                try:
                    self.queue.get(timeout=0.05)
                except Exception:                       # noqa: BLE001  (queue.Empty)
                    pass
            self.thread.join()
            self.thread = None
        if self.gatherer is not None:
            self.gatherer.close()
            self.gatherer = None


def train_resumable(model, td, steps, batch, lr, state_path, *, warmup=100, wd=0.01, seed=0,
                    lr_floor=0.1, amp=True, check=None, check_every=0, keep_best=True,
                    time_limit=None, save_every_sec=60.0, log=print, extra_checks=None, prefetch=0,
                    forward=None, slots=1, on_save=None, loader_threads=8, pace_noise=None):
    """Train `model` on random windows of `td` for `steps` steps in all, resumably.

    check: model -> validation bits per message; called every `check_every` steps and at the
    last step. keep_best=True restores the weights of the best check at the end (as
    lobzip.nn.train.train does); keep_best=False keeps the final weights, so that nothing
    about the validation data enters the model.
    extra_checks: {name: model -> bits per message}, evaluated with every check and stored in
    the curve under their names; they never decide which weights are kept.
    prefetch, forward, slots, on_save: see the module text.
    pace_noise (experiments/15_pace_anchor): None, or the keyword arguments of lobzip.nn.pace.noisy_inputs
    (k_max, lo, hi, integer). Every training batch then reads pace-noised INPUT copies; targets, checks
    and the kept weights' scoring are untouched. The noise of step s is drawn from a generator seeded by
    (seed, s), so a continued run draws what an uninterrupted one would.
    Returns (done, info). When done, the model holds the result and info has the curve, the
    number of training seconds summed over all calls, and messages seen (steps x batch x n_ctx).
    """
    device = next(model.parameters()).device
    n_ctx = model.cfg.n_ctx
    if td.tok.shape[1] != model.n_slots:
        raise ValueError(f"the model predicts the {model.n_slots} slots of schema {model.cfg.schema}, "
                         f"the training data has {td.tok.shape[1]} slots per message")
    if needs_extra(model.cfg) and not getattr(td, "extra", None):
        raise ValueError("this model reads extra inputs (positions, clock or reference facts) and the training "
                         "data carries none: open the pool with PoolData(name, pos=model.cfg.pos)")
    opt = make_opt(model, lr, wd)
    rng = np.random.default_rng(seed)
    st = {"step": 0, "curve": [], "best": float("inf"), "best_state": None, "run": 0.0, "sec": 0.0,
          "calls": 0}
    ck = load_state(state_path, slots, device, log)
    if ck is not None:
        if ck["steps"] != steps or ck["batch"] != batch or ck["lr"] != lr or ck["seed"] != seed:
            raise ValueError("the saved state belongs to a run with other settings")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        rng.bit_generator.state = ck["rng"]
        st = ck["st"]
        log(f"  resumed at step {st['step']} of {steps} ({st['sec']:.0f} s of training so far)")
    st["calls"] += 1
    del ck
    feeder = Feeder(td, batch, n_ctx, rng, device, prefetch, loader_threads)
    fwd = model if forward is None else forward
    paths = slot_paths(state_path, slots)
    if pace_noise is not None:
        from lobzip.nn.pace import noisy_inputs
        noise_gen = torch.Generator(device=device)

    def snapshot():
        obj = {"steps": steps, "batch": batch, "lr": lr, "seed": seed, "model": model.state_dict(),
               "opt": opt.state_dict(), "rng": feeder.rng_state, "st": st}
        if slots == 1:
            _save(paths[0], obj)
        else:                                   # in turn, in place: the other file is the fallback
            st["saves"] = st.get("saves", 0) + 1
            buf = io.BytesIO()                  # serialized in memory, then one write from start to end:
            torch.save(obj, buf)                # nothing is asked of the disk but to append
            with open(paths[st["saves"] % slots], "wb") as f:
                f.write(buf.getbuffer())
        if on_save is not None:
            on_save(st)

    t0 = time.time()
    sec0 = st["sec"]
    last_save = t0
    step = st["step"]
    while step < steps:
        step += 1
        for g in opt.param_groups:
            g["lr"] = lr * lr_scale(step, steps, warmup, lr_floor)
        model.train()
        tok, ctx, feat, sym, extra = feeder.next()
        if pace_noise is not None:
            noise_gen.manual_seed(int(seed) * 1_000_003 + step)
            extra = {**(extra or {}), **noisy_inputs(tok, ctx, feat, noise_gen, **pace_noise)}
        loss = batch_loss(fwd, model.cfg, tok, ctx, feat, sym, device, amp, extra)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        st["run"] = loss.item() if step == 1 else 0.98 * st["run"] + 0.02 * loss.item()
        st["step"] = step
        if check is not None and ((check_every and step % check_every == 0) or step == steps):
            v = float(check(model))
            more = {k: round(float(f(model)), 4) for k, f in (extra_checks or {}).items()}
            st["sec"] = sec0 + time.time() - t0
            st["curve"].append({"step": step, "train_bpm": round(st["run"] / LN2, 4), "val_bpm": round(v, 4),
                                **more, "sec": round(st["sec"], 1)})
            log(f"  step {step:6d}  train {st['run'] / LN2:7.3f}  val {v:7.3f}  "
                + "".join(f"{k} {x:7.3f}  " for k, x in more.items()) + f"{st['sec']:6.0f}s")
            if v < st["best"]:
                st["best"] = v
                st["best_state"] = {k: t.detach().clone() for k, t in model.state_dict().items()}
        now = time.time()
        out_of_time = time_limit is not None and now - t0 > time_limit
        if step < steps and (out_of_time or now - last_save > save_every_sec):
            st["sec"] = sec0 + now - t0
            snapshot()
            last_save = time.time()
        if out_of_time and step < steps:
            feeder.close()
            log(f"  time limit: stopped at step {step} of {steps}")
            return False, {"steps_done": step, "train_sec": round(st["sec"], 1)}
    feeder.close()
    st["sec"] = sec0 + time.time() - t0
    snapshot()                                  # the finished state, in case scoring is interrupted
    final_val = st["curve"][-1]["val_bpm"] if st["curve"] else None
    if keep_best and st["best_state"] is not None:
        model.load_state_dict(st["best_state"])
    return True, {"curve": st["curve"], "best_val_subset": st["best"], "final_val_subset": final_val,
                  "kept": "best check" if keep_best else "final weights", "steps_done": step,
                  "train_sec": round(st["sec"], 1), "calls": st["calls"],
                  "messages_seen": int(steps) * int(batch) * int(n_ctx)}
