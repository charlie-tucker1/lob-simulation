# Author: Claude Code, 2026-12-01
"""A learned message code by finite scalar quantization (FSQ), scored as a two-part lossless code.

Written for experiments/11_fsq_tokenizer (read its README for what was measured). Nothing in
the package is changed: this file only imports lobzip.nn.model and builds on it.

The baseline (lobzip.nn.model.LobModel) predicts the 23 exact slots of the next message from
the transformer's hidden state h of the history. Here the same message is sent in two parts:

    1. the CODE   c = enc(message, book before it)      a few small integers ("digits"), by FSQ
                  bits: -log2 prior(c | h)              the transformer now predicts the code
    2. the SLOTS  the 23 exact slots given c            bits: -log2 dec(slots | c, book inputs)
                  The decoder does NOT see h. What the history knows about the message has to
                  travel through the code.

    total bits = code bits + slot bits + the tokenizer's raw bits            (per message)

Why this is a proper codelength (CONVENTIONS.md, honesty rule 3: "ideal codelength, causal"):
the receiver has the history, so it can form prior(. | h) and read c; it has the book before the
message and the slots decoded so far, so it can form each slot's distribution and read the slot.
The sender may pick ANY code c for a message and the two-part code stays decodable; the encoder
network is only the sender's rule for picking one, and it never has to be run by the receiver.
So nothing depends on the encoder being repeatable to the last bit. What must hold, and what
experiments/11_fsq_tokenizer/check.py tests: the prior at position p does not change when
message p changes, and the decoder at p uses the code, the book inputs of p, and the slots
before the one it predicts, nothing else.

FSQ (finite scalar quantization; the method is from the literature and is described here
from memory): the encoder's output has one number per code
dimension; each is squashed into a bounded range with tanh and rounded to the nearest of
`levels[k]` integers. The gradient passes through the rounding as if it were the identity
("straight-through"). There is no codebook to learn and no extra loss term.

Three switches for the controls and variants of the experiment (FsqConfig):
    levels = ()        no code at all: the decoder alone, from the book inputs (control a)
    enc_book = False   the code is a function of the message's 23 slots alone
    dec_embed          the decoder reads the code not only as D numbers through a linear layer but
                       also as a sum of D learned vectors, one per digit value (a lookup, which a
                       small decoder can use at once). "hard": plain lookup, no gradient to the
                       encoder through it. "soft": the same numbers, with a gradient that says
                       which neighbouring level's vector would have served better.
    enc_groups         "FSQ per field": code dimension k is a function of ONE group of slots (say,
                       digit 0 from the type, digit 1 from the octave of the time gap, digit 2
                       from the slots that name the order, ...). Each digit is then a learned
                       binning of one field, which a slot-by-slot decoder can undo exactly; a
                       digit of the plain encoder mixes all 23 slots and the decoder has to
                       un-mix them.
    aux_slots          a training aid for the prior. Without it the transformer learns from the
                       code alone (a few digits per message); with it a second slot head, used in
                       training only and thrown away afterwards, also asks the hidden state for
                       the 23 exact slots, as the baseline does. The reported total is unchanged
                       in meaning: code bits + decoder bits + raw bits.
    enc_frozen         two stages, as a large run would do it: the encoder (the tokenizer) comes
                       from an earlier run and is fixed, so the prior and the decoder learn a code
                       that does not move under them (`load_encoder`).
    hand_slots         a reference without any learning of the code: the code is the tuple of the
                       named slots (e.g. type and dt_oct); prior and decoder are trained as usual.
                       It shows what the two-part design costs when the code is clean.
    nograd_slots       the bits of these slots do not train the encoder. The decoder is unchanged
                       (it still sees the code at every slot); the encoder just is not rewarded
                       for putting, say, the noise-like low bits of the time gap into the code.
    dec_hidden         the decoder also sees h (control b: the code is then optional and the
                       total should come back to the baseline's)
    rate_weight > 0    the encoder also gets a gradient from the code's bits. Without it the
                       encoder only hears the decoder ("make the code informative") and never
                       the prior ("make the code predictable"). See `FsqModel.prior_nll`.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import tokens as T
from .model import N_L2, N_L3, Config, LobModel

LN2 = math.log(2.0)


@dataclass
class FsqConfig:
    levels: tuple = (5, 5, 5)     # classes per code dimension; () = no code
    prior: str = "ar"             # "ar": the digits one after another; "joint": one softmax over all codes
    dec_hidden: bool = False      # the decoder also sees the transformer's hidden state
    n_block: int = 2              # residual MLP blocks in the encoder, and in the decoder's input net
    rate_weight: float = 0.0      # weight of the code-bits gradient into the encoder (0 = none)
    rate_temp: float = 0.5        # softness of the level assignment that carries that gradient
    enc_book: bool = True         # False: the encoder reads the message's 23 slots only (no ctx, no book inputs)
    nograd_slots: tuple = ()      # slot names whose bits send no gradient to the encoder (e.g. the time mantissa)
    dec_embed: str = ""           # "hard" / "soft": the decoder also gets one learned vector per digit value
    hand_slots: tuple = ()        # not FSQ: the code IS these slots (a hand-made code, no encoder); sets levels
    enc_groups: tuple = ()        # one tuple of slot names per code dimension: digit k is computed from group k alone
    aux_slots: float = 0.0        # > 0: in training the transformer ALSO predicts the 23 slots (weight of that loss)
    enc_frozen: bool = False      # the encoder's weights are given (a trained tokenizer) and do not train


def fsq_quantize(z, levels):
    """z (..., D) float32, levels (D,) long tensor. Returns
        q        (..., D) the rounded values, with the gradient of the unrounded ones
        digits   (..., D) long, 0 .. levels[k]-1
        bounded  (..., D) the squashed values before rounding (digit k sits at digit - levels[k] // 2)
    An even number of levels is shifted by a half so that the rounding points are still integers."""
    eps = 1e-3
    half_l = (levels - 1) * (1 - eps) / 2
    offset = torch.where(levels % 2 == 0, 0.5, 0.0)
    shift = torch.atanh(offset / half_l)
    bounded = torch.tanh(z + shift) * half_l - offset
    rounded = torch.round(bounded).detach()
    q = rounded + (bounded - bounded.detach())       # value: exactly `rounded`; gradient: that of `bounded`
    return q, (rounded + levels // 2).long(), bounded


def digits_to_q(digits, levels):
    """What the receiver computes from the transmitted digits: the same numbers as `q` above."""
    return (digits - levels // 2).float()


class MlpBlock(nn.Module):
    """x + MLP(LayerNorm(x)): the feed-forward half of a transformer block."""

    def __init__(self, d):
        super().__init__()
        self.ln = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, 4 * d)
        self.fc2 = nn.Linear(4 * d, d)

    def forward(self, x):
        return x + self.fc2(F.gelu(self.fc1(self.ln(x))))


class BookVec(nn.Module):
    """The book-derived inputs of one message (`feat`: time-of-day bin, ten levels per side,
    recent live orders, front orders) as one vector, embedded the way the baseline embeds them."""

    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        self.tod = nn.Embedding(T.N_TOD, d)
        self.f2 = nn.Embedding(N_L2 * 256, cfg.d_feat)
        self.p2 = nn.Linear(N_L2 * cfg.d_feat, d)
        self.f3 = nn.Embedding(N_L3 * 256, cfg.d_feat)
        self.p3 = nn.Linear(N_L3 * cfg.d_feat, d)
        self.register_buffer("f2_off", torch.arange(N_L2) * 256, persistent=False)
        self.register_buffer("f3_off", torch.arange(N_L3) * 256, persistent=False)

    def forward(self, feat):
        x = self.tod(feat[..., T.F_TOD].long())
        x = x + self.p2(self.f2(feat[..., T.L2_COLS[0]:T.L2_COLS[1]].long() + self.f2_off).flatten(-2))
        return x + self.p3(self.f3(feat[..., T.L3_COLS[0]:T.L3_COLS[1]].long() + self.f3_off).flatten(-2))


class FsqModel(nn.Module):
    """Encoder + FSQ, prior (the baseline's transformer with a code head), decoder (the
    baseline's slot head, fed by the code and the book instead of the hidden state).

    `self.base` is a whole LobModel. Its input embedding and transformer are the prior's trunk;
    its slot head (h_proj .. out, with the masking and the rules for the ctx columns) is the
    decoder's output stage, called through `base.head_nll(g, ...)` with the decoder's own vector
    g in the place of h. So the slot rules are the baseline's by construction.
    """

    def __init__(self, cfg: Config, fcfg: FsqConfig):
        super().__init__()
        if not (cfg.use_l2 and cfg.use_l3) or cfg.ref_exact or cfg.n_clock or cfg.pos != "index" or cfg.n_symbols:
            raise ValueError("FsqModel is written for the plain baseline inputs (L2 + L3, index positions)")
        self.cfg, self.fcfg = cfg, fcfg
        self.base = LobModel(cfg)                    # built first: same seed -> the baseline's own initial weights
        self.n_slots = self.base.n_slots
        self.sch = self.base.sch
        d, dh = cfg.d_model, cfg.d_head
        levels = tuple(int(v) for v in fcfg.levels)
        self.hand_cols = [self.sch.slot(name) for name in fcfg.hand_slots]
        if self.hand_cols:                           # one digit per slot: 0 = slot inactive, c + 1 = class c
            levels = tuple(self.sch.vocab[c] + 1 for c in self.hand_cols)
        self.learned = bool(levels) and not self.hand_cols
        self.n_dim = D = len(levels)
        self.n_codes = int(np.prod(levels)) if D else 1
        self.out_cols = self.n_slots + D             # columns of forward(): 23 slots, then one per digit
        # --- the decoder's input net: book inputs (+ code) -> g
        self.book = BookVec(cfg)
        self.dec_blocks = nn.ModuleList(MlpBlock(d) for _ in range(fcfg.n_block))
        self.dec_ln = nn.LayerNorm(d)
        new = [self.book, self.dec_blocks, self.dec_ln]
        if D:
            self.register_buffer("lev", torch.tensor(levels), persistent=False)
            self.register_buffer("lev_off", torch.tensor([sum(levels[:k]) for k in range(D)]), persistent=False)
            # mixed-radix place values: code index = sum(digit[k] * place[k])
            self.register_buffer("place", torch.tensor([int(np.prod(levels[k + 1:])) for k in range(D)]),
                                 persistent=False)
            if self.learned:
                # --- encoder: the current message (slots, ctx) + its book vector -> D numbers
                self.enc_msg = nn.Embedding(self.base.msg_emb.num_embeddings, d)
                self.enc_ctx = nn.Embedding(T.N_CTX * 256, d)
                self.enc_blocks = nn.ModuleList(MlpBlock(d) for _ in range(fcfg.n_block))
                self.enc_ln = nn.LayerNorm(d)
                self.enc_out = nn.Linear(d, D)
                self.dec_code = nn.Linear(D, d)
                if fcfg.enc_groups:                  # which slots feed which code dimension
                    if len(fcfg.enc_groups) != D:
                        raise ValueError("enc_groups needs one group of slots per code dimension")
                    gmask = torch.zeros(D, self.n_slots)
                    for k, names in enumerate(fcfg.enc_groups):
                        gmask[k, [self.sch.slot(name) for name in names]] = 1.0
                    self.register_buffer("gmask", gmask, persistent=False)
                    self.enc_dim = nn.Parameter(torch.zeros(D, d))
                new += [self.enc_msg, self.enc_ctx, self.enc_blocks, self.enc_ln, self.enc_out, self.dec_code]
            if fcfg.dec_embed or self.hand_cols:     # one vector per digit value, for the decoder
                self.dec_emb = nn.Embedding(sum(levels), d)
                new.append(self.dec_emb)
            # --- prior head: h -> the code. The shape of the baseline's slot head.
            self.c_proj = nn.Linear(d, dh)
            self.c_ln = nn.LayerNorm(dh)
            self.c_fc1 = nn.Linear(dh, 2 * dh)
            self.c_fc2 = nn.Linear(2 * dh, dh)
            self.c_ln2 = nn.LayerNorm(dh)
            if fcfg.prior == "ar":
                self.c_dim = nn.Parameter(torch.zeros(D, dh))
                self.c_emb = nn.Embedding(sum(levels), dh)
                self.c_out = nn.Linear(dh, sum(levels))
            elif fcfg.prior == "joint":
                self.c_out = nn.Linear(dh, self.n_codes)
            else:
                raise ValueError(f"unknown prior {fcfg.prior!r}")
            new += [self.c_proj, self.c_ln, self.c_fc1, self.c_fc2, self.c_ln2, self.c_out]
            if fcfg.prior == "ar":
                new.append(self.c_emb)
        stop = torch.zeros(self.n_slots, dtype=torch.bool)
        for name in fcfg.nograd_slots:
            stop[self.sch.slot(name)] = True
        self.register_buffer("stop_slot", stop, persistent=False)
        for m in new:                                # the base model has initialized itself
            m.apply(LobModel._init)
        if self.learned:                             # start with codes spread over the levels, not all in the middle
            nn.init.normal_(self.enc_out.weight, std=1.0 / math.sqrt(d))
        if fcfg.aux_slots > 0:                       # built last, so the weights above start as they do without it
            self.aux = LobModel(cfg)                 # only its slot head is used: drop the rest
            for name in ("msg_emb", "pos", "tod", "f2", "p2", "f3", "p3", "ctx_in", "blocks", "ln_f"):
                delattr(self.aux, name)

    ENCODER_PARTS = ("enc_msg.", "enc_ctx.", "enc_blocks.", "enc_ln.", "enc_out.", "enc_dim")

    def load_encoder(self, state):
        """Take the encoder's weights from the state dict of a trained FsqModel of the same code
        (levels, groups) and stop training them. Only for encoders that read the slots alone."""
        if self.fcfg.enc_book and not self.fcfg.enc_groups:
            raise ValueError("an encoder that reads the book inputs shares their embedding with the decoder; "
                             "it cannot be frozen by itself")
        own = self.state_dict()
        picked = {k: v for k, v in state.items() if k.startswith(self.ENCODER_PARTS)}
        if not picked or any(k not in own or own[k].shape != v.shape for k, v in picked.items()):
            raise ValueError("the given weights do not hold an encoder of this shape")
        self.load_state_dict(picked, strict=False)
        for name, p in self.named_parameters():
            if name.startswith(self.ENCODER_PARTS):
                p.requires_grad_(False)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    # ------------------------------------------------------------------ the three parts

    def encode(self, tok, ctx, book):
        """The sender's rule. tok (..., 23), ctx (..., 6): the CURRENT message; book: BookVec of
        the state before it. Returns (q, digits, bounded) of fsq_quantize."""
        b = self.base
        lead = tok.shape[:-1]
        if self.fcfg.enc_groups:                     # one vector per code dimension, from its own slots only
            E = self.enc_msg(tok.long() + b.in_off)                           # (..., 23, d)
            e = torch.einsum("ks,...sd->...kd", self.gmask.to(E.dtype), E) + self.enc_dim
            for blk in self.enc_blocks:
                e = blk(e)                                                    # (..., D, d): the dimensions never meet
            z = torch.diagonal(self.enc_out(self.enc_ln(e)).float(), dim1=-2, dim2=-1)
            return fsq_quantize(z, self.lev)
        e = F.embedding_bag((tok.long() + b.in_off).view(-1, self.n_slots), self.enc_msg.weight,
                            mode="sum").view(*lead, -1)
        if self.fcfg.enc_book:
            e = e + F.embedding_bag((ctx.long() + b.c_off).view(-1, T.N_CTX), self.enc_ctx.weight,
                                    mode="sum").view(*lead, -1)
            e = e + book
        for blk in self.enc_blocks:
            e = blk(e)
        z = self.enc_out(self.enc_ln(e)).float()     # float32 from here: the rounding should not depend on bf16
        return fsq_quantize(z, self.lev)

    def dec_vec(self, q, digits, book, h=None, bounded=None):
        """The vector that conditions the slot head: from the code and the book inputs (and,
        for control b only, plus the transformer's hidden state). The code enters as q (the
        digits as centred numbers, through a linear layer) and, if asked for, as a sum of one
        learned vector per digit. bounded (training, dec_embed "soft"): the unrounded values;
        the vectors then carry a gradient to the encoder through a soft choice of the level."""
        g = book
        if self.learned:
            g = g + self.dec_code(q.to(self.dec_code.weight.dtype))
        if self.n_dim and hasattr(self, "dec_emb"):
            g = g + self.dec_emb(digits + self.lev_off).sum(-2)
            if bounded is not None and self.fcfg.dec_embed == "soft":
                soft = 0
                for k in range(self.n_dim):
                    lo, hi = int(self.lev_off[k]), int(self.lev_off[k] + self.lev[k])
                    value = torch.arange(hi - lo, device=g.device) - self.lev[k] // 2
                    w = torch.softmax(-(bounded[..., k, None] - value) ** 2 / self.fcfg.rate_temp, -1)
                    soft = soft + w.to(self.dec_emb.weight.dtype) @ self.dec_emb.weight[lo:hi]
                g = g + (soft - soft.detach())       # adds a gradient, not a value
        for blk in self.dec_blocks:
            g = blk(g)
        g = self.dec_ln(g)
        if self.fcfg.dec_hidden:
            g = g + h
        return g

    def slot_nll_stop(self, g, g_stop, tok, ctx, total_only=False):
        """LobModel.head_nll (copied: -ln p of every active slot, same rules) with one addition:
        the slots marked in `stop_slot` are conditioned on g_stop instead of g. g_stop holds the
        same numbers as g but is cut off from the encoder, so the VALUES are those of
        base.head_nll(g, ...) and only the gradient differs. Used in training only."""
        b = self.base
        B, n, _ = tok.shape
        mask = tok >= 0
        bi, ti, si = mask.nonzero(as_tuple=True)
        target = tok[mask].long()
        msg = bi * n + ti
        E = b.h_emb(target + b.in_off[si])
        Et = E.t().contiguous()
        run = (Et.cumsum(1) - Et).t()                                # sum of the rows before this one
        first = (si == 0).nonzero(as_tuple=True)[0]
        zg = b.h_proj(g).float().view(B * n, -1).index_select(0, msg)
        zs = b.h_proj(g_stop).float().view(B * n, -1).index_select(0, msg)
        z = torch.where(self.stop_slot.index_select(0, si)[:, None], zs, zg) + b.h_slot.index_select(0, si)
        z = z + run - run.index_select(0, first.index_select(0, msg))
        c = b.h_ctx(ctx.long() + b.c_off)
        ca = c[:, :, :T.CTX_LEVEL].sum(2).view(B * n, -1).index_select(0, msg)
        cb = c[:, :, T.CTX_LEVEL:].sum(2).view(B * n, -1).index_select(0, msg)
        z = z + ca * (si >= b.s_rank)[:, None] + cb * (si >= b.s_szeq)[:, None]
        order = torch.argsort(si, stable=True)
        za = b._head_mlp(z.index_select(0, order))
        target = target.index_select(0, order)
        counts = torch.bincount(si, minlength=self.n_slots).tolist()
        off = b.out_off
        parts, lo = [], 0
        for s in range(self.n_slots):
            hi = lo + counts[s]
            if hi > lo:
                logits = F.linear(za[lo:hi], b.out.weight[off[s]:off[s + 1]], b.out.bias[off[s]:off[s + 1]])
                parts.append(F.cross_entropy(logits.float(), target[lo:hi], reduction="sum" if total_only else "none"))
            lo = hi
        if total_only:
            return torch.stack(parts).sum()
        flat = torch.zeros(len(za), device=g.device)
        flat[order] = torch.cat(parts)
        nll = torch.zeros(tok.shape, device=g.device)
        nll[mask] = flat
        return nll

    def _c_mlp(self, z):
        z = z + self.c_fc2(F.gelu(self.c_fc1(self.c_ln(z))))
        return self.c_ln2(z)

    def digit_logits(self, h, digits, k):
        """Logits of digit k given h (..., d) and the digits before it (..., >= k). This is the
        one-digit-at-a-time form a decoder uses; `prior_nll` computes the same for all k at once."""
        z = self.c_proj(h).float() + self.c_dim[k]
        for j in range(k):
            z = z + self.c_emb(digits[..., j] + self.lev_off[j])
        lo, hi = int(self.lev_off[k]), int(self.lev_off[k] + self.lev[k])
        return F.linear(self._c_mlp(z), self.c_out.weight[lo:hi], self.c_out.bias[lo:hi]).float()

    def code_index(self, digits):
        return (digits * self.place).sum(-1)

    def prior_nll(self, h, digits, bounded=None):
        """-ln prior of the code. h (B, n, d), digits (B, n, D). Returns (nll (B, n, D), soft).
        "ar": column k is digit k given h and digits 0..k-1. "joint": all in column 0.

        soft (only when `bounded` is given, i.e. in training with rate_weight > 0): the code's
        nats with each digit replaced by a soft assignment of the unrounded value to the levels,
        weights softmax(-(value - level)^2 / rate_temp), and the prior's log-probabilities held
        fixed. Its gradient reaches only the encoder and says "move towards levels the prior
        finds likely". The prior itself is always trained on the hard digits (column sums of nll).
        """
        B, n, D = digits.shape
        z = self.c_proj(h).float()                   # (B, n, dh)
        soft = None
        if self.fcfg.prior == "joint":
            logits = self.c_out(self._c_mlp(z)).float().view(B * n, -1)
            nll = torch.zeros(B, n, D, device=h.device)
            nll[:, :, 0] = F.cross_entropy(logits, self.code_index(digits).view(-1), reduction="none").view(B, n)
            return nll, soft
        E = self.c_emb(digits + self.lev_off)        # (B, n, D, dh)
        za = self._c_mlp(z[:, :, None, :] + self.c_dim + (E.cumsum(2) - E))      # digit k sees digits < k
        parts = []
        for k in range(D):
            lo, hi = int(self.lev_off[k]), int(self.lev_off[k] + self.lev[k])
            logits = F.linear(za[:, :, k], self.c_out.weight[lo:hi], self.c_out.bias[lo:hi]).float()
            parts.append(F.cross_entropy(logits.view(B * n, -1), digits[:, :, k].reshape(-1), reduction="none"))
            if bounded is not None:
                value = torch.arange(hi - lo, device=h.device) - self.lev[k] // 2
                w = torch.softmax(-(bounded[:, :, k, None] - value) ** 2 / self.fcfg.rate_temp, -1)
                s = -(w * torch.log_softmax(logits, -1).detach()).sum()
                soft = s if soft is None else soft + s
        return torch.stack(parts, -1).view(B, n, D), soft

    # ------------------------------------------------------------------ whole windows

    def forward(self, tok, ctx, feat, sym=None, total_only=False, extra=None, with_codes=False):
        """tok, ctx, feat: (B, n+1, .) rows, as LobModel.forward. Returns nats, (B, n, 23 + D):
        the 23 slot columns (decoder) and one column per code digit (prior); or their sum with
        total_only (what the trainer minimizes). with_codes: also the digits (B, n, D)."""
        b = self.base
        h = b.trunk(b.embed(tok[:, :-1], ctx[:, :-1], feat[:, 1:], sym))      # history < p and the book before p
        tok1, ctx1 = tok[:, 1:], ctx[:, 1:]          # message p itself: encoder input, decoder target
        book = self.book(feat[:, 1:])
        q = digits = bounded = pri = soft = None
        if self.hand_cols:                           # the hand-made code: the named slots themselves
            digits = tok1[..., self.hand_cols].long() + 1
            pri, _ = self.prior_nll(h, digits)
        elif self.n_dim:
            q, digits, bounded = self.encode(tok1, ctx1, book)
            want_soft = self.training and self.fcfg.rate_weight > 0
            pri, soft = self.prior_nll(h, digits, bounded if want_soft else None)
        g = self.dec_vec(q, digits, book, h, bounded if self.training else None)
        if self.training and q is not None and bool(self.stop_slot.any()):
            dec = self.slot_nll_stop(g, self.dec_vec(q.detach(), digits, book, h), tok1, ctx1, total_only)
        else:
            dec = b.head_nll(g, tok1, ctx1, total_only)
        if total_only:
            total = dec if pri is None else dec + pri.sum()
            if soft is not None:                     # adds a gradient, not a value
                total = total + self.fcfg.rate_weight * (soft - soft.detach())
            if self.training and self.fcfg.aux_slots > 0:      # the transformer's extra lesson; not part of the code
                aux = self.aux.head_nll(h, tok1, ctx1, True)
                total = total + self.fcfg.aux_slots * (aux - aux.detach())
            return total
        out = dec if pri is None else torch.cat([dec, pri], -1)
        return (out, digits) if with_codes else out


# ----------------------------------------------------------------------------- files

def save_fsq(model, path, extra=None):
    torch.save({"kind": "fsq", "cfg": asdict(model.cfg), "fcfg": asdict(model.fcfg), "state": model.state_dict(),
                "extra": extra or {}}, path)


def load_fsq(path, device="cuda"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    fcfg = dict(ck["fcfg"])
    fcfg["levels"] = tuple(fcfg["levels"])
    fcfg["nograd_slots"] = tuple(fcfg.get("nograd_slots", ()))
    fcfg["hand_slots"] = tuple(fcfg.get("hand_slots", ()))
    fcfg["enc_groups"] = tuple(tuple(g) for g in fcfg.get("enc_groups", ()))
    model = FsqModel(Config(**ck["cfg"]), FsqConfig(**fcfg))
    model.load_state_dict(ck["state"])
    model.extra = ck.get("extra", {})
    return model.to(device).eval()


# ----------------------------------------------------------------------------- scoring

@torch.no_grad()
def day_cols(model, td, day, lo=0, hi=None, windows_per_batch=64, amp=True, with_codes=False):
    """Bits for messages lo..hi-1 of one day, one column per column of the model's forward():
    the window policy and arithmetic of lobzip.nn.evaluate.day_nll (windows of n_ctx messages
    every n_ctx/2; the first scores all its messages, later ones their second half), for a model
    whose forward may return more than the 23 slot columns. Works for a LobModel too.
    with_codes (FsqModel): also the code index of every message, int32 (hi-lo,)."""
    from .evaluate import gather
    n_ctx = model.cfg.n_ctx
    half = n_ctx // 2
    device = next(model.parameters()).device
    n = int(td.rows[day]) - 1
    hi = n if hi is None else min(hi, n)
    assert lo % half == 0 and (hi % half == 0 or hi == n)
    width = getattr(model, "out_cols", td.tok.shape[1])
    out = np.zeros((hi - lo, width), np.float32)
    codes = np.zeros(hi - lo, np.int32) if with_codes else None
    j0 = max(lo // half - 1, 0)
    j1 = max((hi - 1) // half - 1, 0)
    starts = np.arange(j0, j1 + 1) * half
    model.eval()
    for a in range(0, len(starts), windows_per_batch):
        r0 = starts[a:a + windows_per_batch]
        idx, ok = td.windows(day, r0, n_ctx)
        tok, ctx, feat = gather(td, idx, device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
            if with_codes:
                nll, digits = model(tok, ctx, feat, None, with_codes=True)
            else:
                nll = model(tok, ctx, feat, None)
        nll = (nll.float() / LN2).cpu().numpy()
        msg = r0[:, None] + np.arange(n_ctx)[None, :]
        score = ok[:, 1:] & ((np.arange(n_ctx)[None, :] >= half) | (r0[:, None] == 0))
        score &= (msg >= lo) & (msg < hi)
        out[msg[score] - lo] = nll[score]
        if with_codes:
            codes[msg[score] - lo] = model.code_index(digits).cpu().numpy()[score]
    return (out, codes) if with_codes else out
