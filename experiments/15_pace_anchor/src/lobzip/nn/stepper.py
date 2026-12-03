"""Drive the model one message and one slot at a time, the way a decoder has to.

A Stepper holds B independent streams. Each stream has its own tokens.State (book, recency
list, clock); the transformer keeps one key/value cache for the batch. For every message:

    stepper.begin()                     features from each stream's own book, one trunk step
    dead = stepper.run(rows, choose, choose_raw)
                                        fill the 19 slots in order; `choose(s, rows, probs)`
                                        returns the class of slot s for the listed streams
                                        (decode it, sample it, or look it up), `choose_raw`
                                        supplies the raw remainders
    bad = stepper.commit(rows)          apply the finished messages to the books
    stepper.advance()                   the messages become "the previous message"

Whether a slot is active, and the order-level context (ctx), are worked out here from the slots
already chosen and from the stream's own book, with the same compiled helpers the tokenizer
uses. The arithmetic coder (accode.py) and the generator (api.generate) are both built on this
class, so a successful round trip also checks this logic against the tokenizer.

Two classes. `Stepper` drives the v1 model of experiment 03 (19 slots, tokens.py) and is what it
was. `Stepper2` (added 2026-11-19 by the independent check of experiment 09) drives a model
of token schema v2 (23 slots, tokens2.py, any combination of its three switches) with the
default inputs; it follows section 9 of experiments/09_tokenization/README.md. `make_stepper`
picks the class from the model's Config. Rotary positions by message count (`Config.pos =
"count"`) are supported by `Stepper2` (added 2026-11-19 after the scale question of experiment 08
chose them): the coordinate of the next input row is the number of the day's messages already
known, kept in `self.count`. Models with `ref_exact`, clock features or rotary positions by a
clock ("time", "volume") are refused by both classes.
"""
from __future__ import annotations

import numpy as np
import torch

from lobzip.book import best_price, level_index, order_level, order_side
from lobzip.data import TICK
from . import tokens as T
from .tokens import (S_DT_M1, S_DT_M2, S_DT_OCT, S_LESC, S_LEVEL, S_MPID, S_PESC, S_POFF, S_PRINT,
                     S_PTR, S_RANK, S_RESC, S_RSIDE, S_SIDE, S_SIZE, S_SIZE_M, S_SUB, S_SZEQ,
                     S_TYPE)

_RAW = T.raw_bits_table()


class Stepper:
    def __init__(self, model, states, sym=None, strict=False):
        cfg = model.cfg
        if cfg.schema != "v1" or cfg.ref_exact or cfg.n_clock or cfg.pos != "index":
            raise NotImplementedError("Stepper drives the v1 model of experiment 03 only. A schema v2 model with "
                                      "the default inputs goes through Stepper2 (make_stepper picks the class); "
                                      "no Stepper exists for ref_exact, clock features or rotary positions "
                                      "(experiments/09_tokenization/README.md, section 9, points 7 and 8)")
        self._setup(model, states, sym, strict, T.N_SLOTS)

    def _setup(self, model, states, sym, strict, n_slots):
        """The arrays of B streams whose token rows are n_slots wide (19: v1, 23: v2)."""
        self.model, self.states, self.strict = model, states, strict
        self.n_slots = n_slots
        self.dev = next(model.parameters()).device
        B = len(states)
        self.cache = model.new_cache(B)
        self.sym = None if sym is None else torch.full((B,), int(sym), device=self.dev)
        self.prev_tok = np.full((B, n_slots), -1, np.int16)
        self.prev_ctx = np.zeros((B, T.N_CTX), np.uint8)
        self.feat = np.zeros((B, T.N_FEAT), np.uint8)
        self.tok = np.full((B, n_slots), -1, np.int16)
        self.rawv = np.zeros((B, T.N_RAW), np.int64)
        self.ctx = np.zeros((B, T.N_CTX), np.uint8)
        self.canon = np.zeros((B, len(T.CANON_COLS)), np.int64)
        self.strm = np.zeros((B, len(T.STREAM_COLS)), np.int64)
        self._slot = np.full(B, -1, np.int64)          # book slot of the referenced order
        self._side = np.zeros(B, np.int64)             # its side
        self._level = np.zeros(B, np.int64)
        self._qlen = np.zeros(B, np.int64)
        self._same = np.zeros(B, np.bool_)             # the price's own side is not empty
        # messages of the day already known to each stream: the coordinate of the next input row for
        # a model with rotary positions by message count (experiment 09's pos_count of the previous row)
        self.count = np.zeros(B, np.float64)
        self.rotary = model.cfg.pos != "index"

    def _t(self, a):
        return torch.from_numpy(np.ascontiguousarray(a)).to(self.dev)

    # ------------------------------------------------------------------ the trunk

    @torch.no_grad()
    def prime(self, tok, ctx, feat, g0):
        """Start at message g0 of a known stream: feed the part of it that the window policy
        keeps in view (see evaluate.py) and make the last known message the previous one.
        tok, ctx, feat are the tokenizer's arrays for at least the first g0 messages."""
        n_ctx = self.model.cfg.n_ctx
        half = n_ctx // 2
        r0 = 0 if g0 < n_ctx else (g0 // half - 1) * half
        one = self.model.new_cache(1)
        if g0 > r0:
            prev_tok = np.full((g0 - r0, self.n_slots), -1, np.int16)
            prev_ctx = np.zeros((g0 - r0, T.N_CTX), np.uint8)
            lo = max(r0 - 1, 0)
            prev_tok[lo - (r0 - 1):] = tok[lo:g0 - 1]
            prev_ctx[lo - (r0 - 1):] = ctx[lo:g0 - 1]
            sym = None if self.sym is None else self.sym[:1]
            x = self.model.embed(self._t(prev_tok)[None], self._t(prev_ctx)[None], self._t(feat[r0:g0])[None], sym)
            # the input row of message g is the row of message g - 1, whose count is g
            pos = self._t(np.arange(r0, g0, dtype=np.float64))[None] if self.rotary else None
            self.model._run(x, one, pos)
        B = len(self.states)
        self.cache = {"kv": [(k.repeat(B, 1, 1, 1), v.repeat(B, 1, 1, 1)) for k, v in one["kv"]],
                      "x": one["x"].repeat(B, 1, 1), "used": one["used"]}
        if "p" in one:
            self.cache["p"] = one["p"].repeat(B, 1)
        self.count[:] = g0
        if g0 > 0:
            self.prev_tok[:] = tok[g0 - 1]
            self.prev_ctx[:] = ctx[g0 - 1]

    @torch.no_grad()
    def begin(self):
        for j, st in enumerate(self.states):
            st.feat(self.feat, j)
        x = self.model.embed(self._t(self.prev_tok), self._t(self.prev_ctx), self._t(self.feat), self.sym)
        h = self.model.trunk_step(x, self.cache)
        self.z0 = self.model.h_proj(h).float()

    def advance(self):
        self.prev_tok[:] = self.tok
        self.prev_ctx[:] = self.ctx
        self.count += 1

    # ------------------------------------------------------------------ one message

    def _active(self, s, tok):
        """Which of the rows of `tok` (R, 19) carry slot s, given the slots before it."""
        t = tok[:, S_TYPE]
        if s == S_TYPE or s == S_DT_OCT:
            return np.ones(len(tok), np.bool_)
        if s == S_DT_M1:
            return tok[:, S_DT_OCT] >= 2
        if s == S_DT_M2:
            return tok[:, S_DT_OCT] >= 6
        if s == S_SIDE:
            return t <= 1
        if s == S_PTR:
            return t >= 2
        if s == S_RSIDE or s == S_LEVEL:
            return tok[:, S_PTR] == T.N_PTR
        if s == S_LESC:
            return tok[:, S_LEVEL] == T.LEVEL_ESC
        if s == S_RESC:
            return tok[:, S_RANK] >= 2 * T.RANK_HALF
        if s == S_SZEQ:
            return t >= 4
        if s == S_SIZE:
            return (t <= 1) | (t == 3) | (tok[:, S_SZEQ] == 0)
        if s == S_SIZE_M:
            return tok[:, S_SIZE] >= T.SIZE_ESC0
        if s == S_SUB:
            return (t <= 1) | (t >= 5)
        if s == S_MPID:
            return t == 1
        if s == S_PRINT:
            return t == 5
        raise ValueError(s)

    def _raw_after(self, s, tok):
        """(raw column, bits per row) of the remainder that follows slot s, or None."""
        if s == S_DT_M2:
            return T.R_DT, _RAW["dt"][np.maximum(tok[:, S_DT_OCT], 0)]
        if s == S_LESC:
            return T.R_LESC, np.maximum(tok[:, S_LESC], 0)
        if s == S_RESC:
            return T.R_RESC, np.maximum(tok[:, S_RESC], 0)
        if s == S_SIZE_M:
            return T.R_SIZE, np.where(tok[:, S_SIZE] >= 0, _RAW["size"][np.maximum(tok[:, S_SIZE], 0)], 0)
        if s == S_PESC:
            return T.R_PESC, np.maximum(tok[:, S_PESC], 0)
        if s == S_SUB:
            return T.R_SUB, np.where(tok[:, S_SUB] == 1, T.SUB_BITS, 0)
        if s == S_MPID:
            return T.R_MPID, np.where(tok[:, S_MPID] == T.MPID_ESC, T.MPID_BITS, 0)
        return None

    def _hook_level(self, rows, dead):
        """Before the rank slot: the level is known (POS) or the whole order is (pointer)."""
        for r, j in enumerate(rows):
            t = self.tok[j, S_TYPE]
            if dead[r] or t < 2:
                continue
            st = self.states[j]
            k = self.tok[j, S_PTR]
            if k < T.N_PTR:
                slot = T.rec_at(st.rl, st.sc, k)
                if slot < 0:
                    dead[r] = True
                    continue
                side = order_side(st.b, slot)
                level = order_level(st.b, slot)
                self._qlen[j] = T.fill_ctx_level(st.b, side, level, self.ctx, j)
                ts = st.sc[1] + T._get_dt(self.tok, self.rawv, j)
                T.fill_ctx_order(st.b, slot, st.sc[2], ts, self.ctx, j)
                self._slot[j], self._side[j], self._level[j] = slot, side, level
            else:
                side = self.tok[j, S_RSIDE]
                level = self.tok[j, S_LEVEL]
                if level == T.LEVEL_ESC:
                    level = T.LEVEL_ESC + T._get_oct(self.tok, self.rawv, j, S_LESC, T.R_LESC)
                q = T.fill_ctx_level(st.b, side, level, self.ctx, j)
                if q == 0:
                    dead[r] = True
                    continue
                self._qlen[j], self._side[j], self._level[j] = q, side, level

    def _hook_order(self, rows, dead):
        """Before the szeq slot: a POS reference now names one order."""
        for r, j in enumerate(rows):
            if dead[r] or self.tok[j, S_TYPE] < 2 or self.tok[j, S_PTR] != T.N_PTR:
                continue
            st = self.states[j]
            extra = 0
            if self.tok[j, S_RANK] >= 2 * T.RANK_HALF:
                extra = T._get_oct(self.tok, self.rawv, j, S_RESC, T.R_RESC)
            slot = T.resolve_pos(st.b, self._side[j], self._level[j], self.tok[j, S_RANK], extra)
            if slot < 0:
                dead[r] = True
                continue
            ts = st.sc[1] + T._get_dt(self.tok, self.rawv, j)
            T.fill_ctx_order(st.b, slot, st.sc[2], ts, self.ctx, j)
            self._slot[j] = slot

    def _hook_price(self, rows, dead):
        """Before the price slots: is the price's own side of the book non-empty?"""
        for r, j in enumerate(rows):
            t = self.tok[j, S_TYPE]
            if dead[r] or (2 <= t <= 4):
                continue
            side = self.tok[j, S_SIDE] if t <= 1 else self._side[j]
            self._same[j] = best_price(self.states[j].b, side) > 0

    @torch.no_grad()
    def run(self, rows, choose, choose_raw):
        """Fill the current message of streams `rows` (1-D int array). Returns a bool array:
        True where the chosen slots name no order of that stream's book (nothing is applied
        for those; a generator draws again, a decoder has met corrupt data)."""
        model = self.model
        rows = np.asarray(rows, np.int64)
        R = len(rows)
        self.tok[rows] = -1
        self.rawv[rows] = 0
        self.ctx[rows] = 0
        self._qlen[rows] = 0
        self._same[rows] = False
        dead = np.zeros(R, np.bool_)
        z = self.z0[self._t(rows)].clone()
        l3 = model.cfg.use_l3
        for s in range(T.N_SLOTS):
            if s == S_RANK:
                self._hook_level(rows, dead)
                if l3:
                    z += model.head_ctx(self._t(self.ctx[rows]), 0, T.CTX_LEVEL)
            elif s == S_SZEQ:
                self._hook_order(rows, dead)
                if l3:
                    z += model.head_ctx(self._t(self.ctx[rows]), T.CTX_LEVEL, T.N_CTX)
            elif s == S_POFF:
                self._hook_price(rows, dead)
            tok = self.tok[rows]
            t = tok[:, S_TYPE]
            if s == S_RANK:
                act = (tok[:, S_PTR] == T.N_PTR) & (self._qlen[rows] > 1)
            elif s == S_POFF:
                act = ((t <= 1) | (t >= 5)) & self._same[rows]
            elif s == S_PESC:
                act = ((t <= 1) | (t >= 5)) & (~self._same[rows] | (tok[:, S_POFF] >= T.POFF_NEG))
            else:
                act = self._active(s, tok)
            act &= ~dead
            if act.any():
                ia = np.flatnonzero(act)
                it = self._t(ia)
                probs = model.head_probs(z[it], s).cpu().numpy()
                val = np.asarray(choose(s, rows[ia], probs), np.int64)
                self.tok[rows[ia], s] = val
                z[it] += model.head_emb(s, self._t(val))
            spec = self._raw_after(s, self.tok[rows])
            if spec is not None:
                col, bits = spec
                need = np.flatnonzero((bits > 0) & ~dead & (self.tok[rows, s] >= 0 if s != S_DT_M2 else True))
                if len(need):
                    self.rawv[rows[need], col] = choose_raw(col, rows[need], bits[need])
        return dead

    def commit(self, rows):
        """Apply the finished messages. Returns a bool array, True where the message was
        refused by the book (that stream is unchanged)."""
        bad = np.zeros(len(rows), np.bool_)
        for r, j in enumerate(rows):
            bad[r] = self.states[j].apply(self.tok, self.rawv, self.canon, self.strm, int(j), int(j) + 1,
                                          self.strict) >= 0
        return bad


# ----------------------------------------------------------------------------- schema v2
# Added by the independent check of experiment 09 (2026-11-19), following section 9 of
# experiments/09_tokenization/README.md. The v1 class above is unchanged in what it computes.

class Stepper2(Stepper):
    """The Stepper for a model of token schema v2 (tokens2.py): 23 slots, the states are
    tokens2.State2 (v1's state plus the two price lists), the switches (pmove, pcache, lcache)
    are read from the model's Config.variant and must be the ones the states were made with.

    What differs from v1 is which slot is active when, and how a deep level is found:
      lcache   LCACHE on and level = 63
      lesc     level = 63 and no lcache hit (LCACHE off, or lcache = 16)
      pmove    PMOVE on and the message is a replace
      poff     the price's own side is not empty and the type is A, F or C (U only with PMOVE off)
      pcache   PCACHE on, an add, and poff = 253 or 254
      pesc     the price's own side is empty; or poff >= 253 without a pcache hit; or pmove >= 129
      pcents   pcache = 16 (a miss)
    Raw remainders are v1's seven columns; the class of an octave slot is its number of raw
    bits, so `pesc` is followed by raw bits wherever it is active, whatever it holds.

    "The price's own side is not empty" is decided by the best PRICE (> 0), as the tokenizer
    does it, not by the best price in whole cents: a book whose best bid is $0.0001 is not
    empty. (The two decoders inside tokens2.py use the cents and lose such streams; see the
    notes of the independent check of experiment 09. `commit` goes through State2.apply and
    inherits that for a far add in that state until tokens2.py is fixed.)

    Supported: the default inputs, with learned positions or rotary positions by message count.
    A model with `ref_exact`, clock features or rotary positions by a clock is refused (points 7
    and 8 of that section are built only as far as the message count).
    """

    def __init__(self, model, states, sym=None, strict=False):
        from . import tokens2 as T2
        cfg = model.cfg
        if cfg.schema != "v2":
            raise NotImplementedError("Stepper2 drives a schema v2 model; use Stepper (or make_stepper) for v1")
        # experiments/15_pace_anchor: ONE clock feature is the pace anchor, which a stream holds fixed (self.clock)
        refused = [name for name, on in (("ref_exact (exact facts of the referenced order)", cfg.ref_exact),
                                         (f"n_clock={cfg.n_clock} (clock features)", cfg.n_clock > 1),
                                         (f"pos={cfg.pos!r} (rotary positions by a clock)",
                                          cfg.pos not in ("index", "count"))) if on]
        if refused:
            raise NotImplementedError(
                "Stepper2 supports schema v2 with the default inputs, and positions that are learned or rotary "
                "by message count. This model also uses: " + "; ".join(refused) + ". Those inputs would have to "
                "be rebuilt per stream, message by message (experiments/09_tokenization/README.md, section 9, "
                "points 7 and 8); that is not built, so no file can be coded or decoded with this model.")
        self.T2 = T2
        self.flags = T2.variant_flags(cfg.variant)
        for st in states:
            if getattr(st, "flags", None) != self.flags:
                raise ValueError(f"the model's tokens are variant {cfg.variant!r}: every state must be "
                                 f"tokens2.State2 with flags {self.flags}")
        self._setup(model, states, sym, strict, T2.N_SLOTS)
        # the pace anchor of each stream, uint8 (B, 1), for a model with Config.n_clock = 1: set by whoever
        # starts the streams (api2.start_stepper), then the same for every message of a stream
        self.clock = None

    @torch.no_grad()
    def begin(self):
        for j, st in enumerate(self.states):
            T.fill_feat(st.b, st.rl, st.sc, self.feat, j)        # what tokens.State.feat does
        if self.model.cfg.n_clock:
            if self.clock is None:
                raise ValueError("this model reads the pace anchor: set stepper.clock (uint8, one value per stream)")
            x = self.model.embed(self._t(self.prev_tok), self._t(self.prev_ctx), self._t(self.feat), self.sym,
                                 clock=self._t(self.clock))
        else:
            x = self.model.embed(self._t(self.prev_tok), self._t(self.prev_ctx), self._t(self.feat), self.sym)
        h = self.model.trunk_step(x, self.cache, self._t(self.count) if self.rotary else None)
        self.z0 = self.model.h_proj(h).float()

    # ------------------------------------------------------------------ one message

    def _active(self, s, tok):
        """Which rows of `tok` (R, 23) carry slot s, given the slots before it. The three slots
        that also need the book (rank, poff, pesc) get the book's part from the hooks."""
        T2 = self.T2
        t = tok[:, T2.S_TYPE]
        every = np.ones(len(tok), np.bool_)
        if s == T2.S_TYPE or s == T2.S_DT_OCT:
            return every
        if s == T2.S_DT_M1:
            return tok[:, T2.S_DT_OCT] >= 2
        if s == T2.S_DT_M2:
            return tok[:, T2.S_DT_OCT] >= 6
        if s == T2.S_SIDE:
            return t <= 1
        if s == T2.S_PTR:
            return t >= 2
        if s == T2.S_RSIDE or s == T2.S_LEVEL:
            return tok[:, T2.S_PTR] == T.N_PTR
        deep = tok[:, T2.S_LEVEL] == T.LEVEL_ESC
        if s == T2.S_LCACHE:
            return deep if self.flags & T2.LCACHE else ~every
        if s == T2.S_LESC:
            return deep & (tok[:, T2.S_LCACHE] == T2.LIST_MISS) if self.flags & T2.LCACHE else deep
        if s == T2.S_RANK:
            return tok[:, T2.S_PTR] == T.N_PTR                       # and a queue of several: see run
        if s == T2.S_RESC:
            return tok[:, T2.S_RANK] >= 2 * T.RANK_HALF
        if s == T2.S_SZEQ:
            return t >= 4
        if s == T2.S_SIZE:
            return (t <= 1) | (t == 3) | (tok[:, T2.S_SZEQ] == 0)
        if s == T2.S_SIZE_M:
            return tok[:, T2.S_SIZE] >= T.SIZE_ESC0
        moved = (t == 6) if self.flags & T2.PMOVE else ~every        # a replace coded by pmove
        if s == T2.S_PMOVE:
            return moved
        if s == T2.S_POFF:
            return ((t <= 1) | (t >= 5)) & ~moved                    # and a non-empty own side: see run
        far = tok[:, T2.S_POFF] >= T.POFF_NEG
        if s == T2.S_PCACHE:
            return (t <= 1) & far if self.flags & T2.PCACHE else ~every
        if s == T2.S_PESC:
            hit = (tok[:, T2.S_PCACHE] >= 0) & (tok[:, T2.S_PCACHE] < T2.LIST_MISS)
            return (far & ~hit) | (tok[:, T2.S_PMOVE] >= T2.PMOVE_NEG)   # or an empty own side: see run
        if s == T2.S_PCENTS:
            return tok[:, T2.S_PCACHE] == T2.LIST_MISS
        if s == T2.S_SUB:
            return (t <= 1) | (t >= 5)
        if s == T2.S_MPID:
            return t == 1
        if s == T2.S_PRINT:
            return t == 5
        raise ValueError(s)

    def _raw_after(self, s, tok):
        """(raw column, bits per row) of the remainder that follows slot s, or None."""
        T2 = self.T2
        if s == T2.S_DT_M2:
            return T.R_DT, _RAW["dt"][np.maximum(tok[:, T2.S_DT_OCT], 0)]
        if s == T2.S_LESC:
            return T.R_LESC, np.maximum(tok[:, T2.S_LESC], 0)
        if s == T2.S_RESC:
            return T.R_RESC, np.maximum(tok[:, T2.S_RESC], 0)
        if s == T2.S_SIZE_M:
            return T.R_SIZE, np.where(tok[:, T2.S_SIZE] >= 0, _RAW["size"][np.maximum(tok[:, T2.S_SIZE], 0)], 0)
        if s == T2.S_PESC:
            return T.R_PESC, np.maximum(tok[:, T2.S_PESC], 0)
        if s == T2.S_SUB:
            return T.R_SUB, np.where(tok[:, T2.S_SUB] == 1, T.SUB_BITS, 0)
        if s == T2.S_MPID:
            return T.R_MPID, np.where(tok[:, T2.S_MPID] == T.MPID_ESC, T.MPID_BITS, 0)
        return None

    def _hook_level(self, rows, dead):
        """Before the rank slot: the level is known (POS) or the whole order is (pointer). A deep
        level comes from the side's price list (lcache hit) or from lesc and its raw bits."""
        T2 = self.T2
        for r, j in enumerate(rows):
            t = self.tok[j, T2.S_TYPE]
            if dead[r] or t < 2:
                continue
            st = self.states[j]
            k = self.tok[j, T2.S_PTR]
            if k < T.N_PTR:
                slot = T.rec_at(st.rl, st.sc, k)
                if slot < 0:
                    dead[r] = True
                    continue
                side = order_side(st.b, slot)
                level = order_level(st.b, slot)
                self._qlen[j] = T.fill_ctx_level(st.b, side, level, self.ctx, j)
                ts = st.sc[1] + T._get_dt(self.tok, self.rawv, j)
                T.fill_ctx_order(st.b, slot, st.sc[2], ts, self.ctx, j)
                self._slot[j], self._side[j], self._level[j] = slot, side, level
                continue
            side = self.tok[j, T2.S_RSIDE]
            level = self.tok[j, T2.S_LEVEL]
            if level == T.LEVEL_ESC:
                c = self.tok[j, T2.S_LCACHE]
                if 0 <= c < T2.LIST_MISS:                            # the level at the c-th price of the list
                    base = side * (T2.N_LIST + 1)
                    if c >= st.pl[base]:
                        dead[r] = True                               # the list is shorter than the rank
                        continue
                    level = level_index(st.b, side, st.pl[base + 1 + c] * TICK)
                    if level < T.LEVEL_ESC:                          # no order rests there, or `level` names it itself
                        dead[r] = True
                        continue
                else:
                    level = T.LEVEL_ESC + T._get_oct(self.tok, self.rawv, j, T2.S_LESC, T.R_LESC)
            q = T.fill_ctx_level(st.b, side, level, self.ctx, j)
            if q == 0:
                dead[r] = True
                continue
            self._qlen[j], self._side[j], self._level[j] = q, side, level

    def _hook_order(self, rows, dead):
        """Before the szeq slot: a POS reference now names one order."""
        T2 = self.T2
        for r, j in enumerate(rows):
            if dead[r] or self.tok[j, T2.S_TYPE] < 2 or self.tok[j, T2.S_PTR] != T.N_PTR:
                continue
            st = self.states[j]
            extra = 0
            if self.tok[j, T2.S_RANK] >= 2 * T.RANK_HALF:
                extra = T._get_oct(self.tok, self.rawv, j, T2.S_RESC, T.R_RESC)
            slot = T.resolve_pos(st.b, self._side[j], self._level[j], self.tok[j, T2.S_RANK], extra)
            if slot < 0:
                dead[r] = True
                continue
            ts = st.sc[1] + T._get_dt(self.tok, self.rawv, j)
            T.fill_ctx_order(st.b, slot, st.sc[2], ts, self.ctx, j)
            self._slot[j] = slot

    def _hook_price(self, rows, dead):
        """Before the price slots: is the price's own side of the book non-empty? (By the best
        price itself: a best price under one cent is a price.)"""
        T2 = self.T2
        for r, j in enumerate(rows):
            t = self.tok[j, T2.S_TYPE]
            if dead[r] or (2 <= t <= 4):
                continue
            side = self.tok[j, T2.S_SIDE] if t <= 1 else self._side[j]
            self._same[j] = best_price(self.states[j].b, side) > 0

    def list_mask(self, s, rows):
        """For a generator: bool (len(rows), 17), True for the classes of slot s (lcache or
        pcache) that the stream's price list can answer now: ranks below its length, and the
        miss. Drawing outside it gives a message that `run` or `commit` rejects."""
        T2 = self.T2
        side_slot = T2.S_RSIDE if s == T2.S_LCACHE else T2.S_SIDE
        out = np.zeros((len(rows), T2.N_LIST + 1), np.bool_)
        for r, j in enumerate(rows):
            n = self.states[j].pl[self.tok[j, side_slot] * (T2.N_LIST + 1)]
            out[r, :n] = True
            out[r, T2.LIST_MISS] = True
        return out

    @torch.no_grad()
    def run(self, rows, choose, choose_raw):
        """Fill the current message of streams `rows` (1-D int array). Returns a bool array:
        True where the chosen slots name no order of that stream's book (as Stepper.run)."""
        T2 = self.T2
        model = self.model
        rows = np.asarray(rows, np.int64)
        R = len(rows)
        self.tok[rows] = -1
        self.rawv[rows] = 0
        self.ctx[rows] = 0
        self._qlen[rows] = 0
        self._same[rows] = False
        dead = np.zeros(R, np.bool_)
        z = self.z0[self._t(rows)].clone()
        l3 = model.cfg.use_l3
        for s in range(T2.N_SLOTS):
            if s == T2.S_RANK:
                self._hook_level(rows, dead)
                if l3:
                    z += model.head_ctx(self._t(self.ctx[rows]), 0, T.CTX_LEVEL)
            elif s == T2.S_SZEQ:
                self._hook_order(rows, dead)
                if l3:
                    z += model.head_ctx(self._t(self.ctx[rows]), T.CTX_LEVEL, T.N_CTX)
            elif s == T2.S_PMOVE:                                    # the first price slot
                self._hook_price(rows, dead)
            tok = self.tok[rows]
            act = self._active(s, tok)
            if s == T2.S_RANK:
                act &= self._qlen[rows] > 1
            elif s == T2.S_POFF:
                act &= self._same[rows]
            elif s == T2.S_PESC:
                t = tok[:, T2.S_TYPE]
                act |= ((t <= 1) | (t >= 5)) & ~self._same[rows]
            act &= ~dead
            if act.any():
                ia = np.flatnonzero(act)
                it = self._t(ia)
                probs = model.head_probs(z[it], s).cpu().numpy()
                val = np.asarray(choose(s, rows[ia], probs), np.int64)
                self.tok[rows[ia], s] = val
                z[it] += model.head_emb(s, self._t(val))
            spec = self._raw_after(s, self.tok[rows])
            if spec is not None:
                col, bits = spec
                need = np.flatnonzero((bits > 0) & ~dead & (self.tok[rows, s] >= 0 if s != T2.S_DT_M2 else True))
                if len(need):
                    self.rawv[rows[need], col] = choose_raw(col, rows[need], bits[need])
        return dead


def make_stepper(model, states, sym=None, strict=False):
    """The Stepper class that fits the model's token schema (v1: Stepper, v2: Stepper2)."""
    cls = Stepper2 if model.cfg.schema == "v2" else Stepper
    return cls(model, states, sym=sym, strict=strict)
