# Author: Claude Code, 2026-12-01
"""Generate messages with an FsqModel: the baseline's Stepper2, with the code drawn first.

`lobzip.nn.stepper.Stepper2` drives a schema v2 model one message and one slot at a time and
owns everything about the slots: which slot is active, the order-level context, the checks
against each stream's own book. It asks the model for exactly four things: a trunk step, and
`head_probs`, `head_emb`, `head_ctx` of the slot head, all starting from one vector per stream
(`z0`, the hidden state passed through `h_proj`).

An FsqModel's decoder IS that slot head, started from another vector: g = dec_vec(code, book
inputs) in the place of the hidden state h. So this class changes one thing only, where z0
comes from:

    begin()   one trunk step as before -> h (kept, never shown to the slot head)
    run()     for the streams asked for: draw the code from prior(. | h), digit by digit;
              z0 = h_proj(dec_vec(code, book inputs)); then Stepper2.run fills the 23 slots

`run` draws a NEW code every time it is called for a stream, so a message that the book rejects
is drawn again as a whole (code and slots), not as new slots under the old code.

Nothing of the slot rules is written twice: they are Stepper2's.

`FsqStepper.adopt(fsq_model, stepper2, rngs)` takes over a Stepper2 that lobzip.nn.api2
(`start_stepper`) has put on real books with real history in its attention window, so the
start of a rollout is exactly the baseline sampler's; `api2.sample` then drives it unchanged.

For a test (experiments/11_fsq_tokenizer/sample_check.py) the codes can be given instead of
drawn: set `forced_digits` to an int array (streams, digits). `code_bits` then holds -log2 of
the prior probability of each stream's current code, drawn or given.
"""
from __future__ import annotations

import numpy as np
import torch

from . import tokens as T
from .fsq import digits_to_q
from .stepper import Stepper2


class FsqStepper(Stepper2):
    def __init__(self, fsq_model, states, code_rng, sym=None, strict=False):
        """fsq_model: lobzip.nn.fsq.FsqModel (eval mode). code_rng: the numpy Generator the codes
        are drawn with, or a list with one Generator per stream (then a stream's draws do not
        depend on which other streams share its batch, as in lobzip.nn.api2)."""
        super().__init__(fsq_model.base, states, sym=sym, strict=strict)       # self.model = the base LobModel
        self.fsq = fsq_model
        self.code_rng = code_rng
        B = len(states)
        self.digits = np.zeros((B, max(fsq_model.n_dim, 1)), np.int64)        # the code of the current message
        self.z0 = torch.zeros(B, fsq_model.cfg.d_head, device=self.dev)
        self.forced_digits = None                                             # (B, D) to replay known codes
        self.code_bits = np.zeros(B, np.float64)                              # -log2 prior of the current code

    @classmethod
    def adopt(cls, fsq_model, stp, code_rng):
        """An FsqStepper that continues where the Stepper2 `stp` (built on fsq_model.base)
        stands: same states, same attention cache, same previous message."""
        if stp.model is not fsq_model.base:
            raise ValueError("the Stepper2 must have been started on fsq_model.base")
        new = cls(fsq_model, stp.states, code_rng, strict=stp.strict)
        new.cache, new.sym = stp.cache, stp.sym
        new.prev_tok[:], new.prev_ctx[:], new.count[:] = stp.prev_tok, stp.prev_ctx, stp.count
        return new

    @torch.no_grad()
    def begin(self):
        for j, st in enumerate(self.states):
            T.fill_feat(st.b, st.rl, st.sc, self.feat, j)                     # as Stepper2.begin
        feat = self._t(self.feat)
        x = self.model.embed(self._t(self.prev_tok), self._t(self.prev_ctx), feat, self.sym)
        self.h = self.model.trunk_step(x, self.cache)                         # the history: for the prior only
        self.bookvec = self.fsq.book(feat)                                    # the book inputs: for the decoder

    @torch.no_grad()
    def draw_code(self, rows):
        """Sample the code of the current message for streams `rows` and set their z0."""
        fsq = self.fsq
        rows = np.asarray(rows, np.int64)
        it = self._t(rows)
        h = self.h[it]
        q = digits = None
        bits = np.zeros(len(rows), np.float64)
        forced = None if self.forced_digits is None else np.asarray(self.forced_digits)[rows]
        if fsq.n_dim:
            digits = torch.zeros(len(rows), fsq.n_dim, dtype=torch.long, device=self.dev)
            if fsq.fcfg.prior == "ar":
                for k in range(fsq.n_dim):
                    p = torch.softmax(fsq.digit_logits(h, digits, k).double(), -1).cpu().numpy()
                    val = self._draw(p, rows) if forced is None else forced[:, k]
                    bits -= np.log2(p[np.arange(len(rows)), val])
                    digits[:, k] = self._t(val)
            else:                                                             # one softmax over all codes
                p = torch.softmax(fsq.c_out(fsq._c_mlp(fsq.c_proj(h).float())).double(), -1).cpu().numpy()
                place = fsq.place.cpu().numpy()
                index = self._draw(p, rows) if forced is None else (forced * place).sum(1)
                bits -= np.log2(p[np.arange(len(rows)), index])
                for k in range(fsq.n_dim):
                    digits[:, k] = self._t((index // place[k]) % int(fsq.lev[k]))
            self.digits[rows] = digits.cpu().numpy()
            self.code_bits[rows] = bits
            q = digits_to_q(digits, fsq.lev) if fsq.learned else None
        g = fsq.dec_vec(q, digits, self.bookvec[it], h)                       # h enters only in control b
        self.z0[it] = self.model.h_proj(g).float()

    def _draw(self, probs, rows):
        """One class per row of probs (R, classes), by inverting the cumulative sum (the rule
        of api2.sample's `choose`). rows: the streams the rows of probs belong to."""
        cdf = np.cumsum(probs, 1)
        if isinstance(self.code_rng, (list, tuple)):
            u = np.array([self.code_rng[j].random() for j in rows]) * cdf[:, -1]
        else:
            u = self.code_rng.random(len(probs)) * cdf[:, -1]
        return np.minimum((cdf < u[:, None]).sum(1), probs.shape[1] - 1).astype(np.int64)

    @torch.no_grad()
    def run(self, rows, choose, choose_raw):
        self.draw_code(rows)
        return super().run(rows, choose, choose_raw)
