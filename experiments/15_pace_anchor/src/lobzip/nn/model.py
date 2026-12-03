"""The sequence model: a causal transformer over messages with a small autoregressive head.

Position p of a window holds two things: the message that came just before (sum of the
embeddings of its 19 slots) and the state of the book before the message to be predicted
(features from tokens.fill_feat). The transformer output h at that position conditions the
head, which predicts the 19 slots of the next message one after the other: slot s sees h, the
active slots among 0..s-1 of the same message, and, when the order-level context is switched on, the facts
about the referenced order from the moment a decoder knows them (ctx columns 0..2 from the
rank slot on, columns 3..5 from the szeq slot on).

Three input sets (Config.use_l2, Config.use_l3):
    neither   messages only (plus the time of day, which is the running sum of the time gaps)
    use_l2    + ten price levels per side, spread, level counts
    use_l3    + the 16 most recent live orders, the front order of each touch, and the ctx
              columns of the referenced order (in the head, and as part of the previous message)

`forward` scores whole windows with teacher forcing (training and codelengths). `Stepper` in
stepper.py drives the same network one message and one slot at a time (decoding, sampling)
through `trunk_step`, `head_probs`, `head_emb` and `head_ctx`.

Added for experiments/09_tokenization, all off by default (the default Config is the model of
experiment 03, with the same parameters in the same order, so old checkpoints load unchanged):
    schema      "v2": the 23 slots of tokens2.py instead of the 19 of tokens.py
    ref_exact   the referenced order's distance from its side's best and its shares left, as
                classes of the poff and size slots, embedded with those slots' own tables: in
                the previous message, and in the head from the rank slot on (the distance) and
                from the szeq slot on (the shares). Needs extra["refx"].
    n_clock     that many clock features of the state before the message (extra["clock"])
    pos         "time" / "volume": no learned embedding of the place in the window; queries and
                keys are rotated by the coordinate in extra["pos"] instead (seconds, or traded
                volume in bars), so attention sees differences of that coordinate
The extra inputs come in a dict of (B, n+1, .) tensors whose rows are those of tok. The
Stepper (decoding, sampling) only knows the default model.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import pace as _pace
from . import schema as _schema
from . import tokens as T


@dataclass
class Config:
    n_ctx: int = 128          # messages in a window
    d_model: int = 256
    n_layer: int = 6
    n_head: int = 8
    d_head: int = 256
    d_feat: int = 8           # embedding width of one state feature
    use_l2: bool = True
    use_l3: bool = True
    n_symbols: int = 0        # > 0: add a learned embedding of the symbol
    dropout: float = 0.0
    schema: str = "v1"        # token schema: "v1" (tokens.py) or "v2" (tokens2.py)
    variant: str = ""         # v2 only: the switches the tokens were made with ("p", "pcl", ...);
                              # the network does not use it, a decoder needs it
    ref_exact: bool = False   # exact facts about the referenced order through the slot tables
    n_clock: int = 0          # number of clock features (0 = none)
    pos: str = "index"        # "index", or rotary positions by "time", "volume" or "count"
    censor: int = 0           # experiments/15_pace_anchor: > 0 hides from the trunk how long a gap of that time-octave
                              # class or more was (lobzip.nn.pace.censor_inputs); 0 = the model as it was


def _offsets(sizes):
    out = [0]
    for v in sizes:
        out.append(out[-1] + v)
    return out


IN_OFF = _offsets([v + 1 for v in T.VOCAB])     # input index of slot s, class c: IN_OFF[s] + c + 1
OUT_OFF = _offsets(T.VOCAB)                     # rows of the output layer that belong to slot s
N_L2 = T.L2_COLS[1] - T.L2_COLS[0]
N_L3 = T.L3_COLS[1] - T.L3_COLS[0]
# rotary positions: shortest and longest period of the rotations, in the coordinate's unit
ROT_PERIODS = {"time": (1e-5, 1e4),             # seconds
               "volume": (1e-3, 1e2),           # bars of traded volume
               "count": (2.0, 2e3)}             # messages (the control: rotary positions, ordinary clock)


def _rotate(x, rot):
    """Rotate neighbouring pairs of the last axis of x (B, heads, n, hd) by the angles whose
    cosines and sines are rot = (cos, sin), each (B, 1, n, hd/2)."""
    cos, sin = rot[0].to(x.dtype), rot[1].to(x.dtype)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)


class Block(nn.Module):
    def __init__(self, d, n_head, dropout):
        super().__init__()
        self.n_head = n_head
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, 4 * d)
        self.fc2 = nn.Linear(4 * d, d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, cache=None, used=0, rot=None):
        """cache = (K, V) tensors (B, heads, n_ctx, d/heads) holding `used` earlier positions,
        or None for a whole window at once. rot: rotary positions of the n positions of x (the
        cached keys were rotated when they were stored, each by its own coordinate)."""
        B, n, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, n, 3, self.n_head, d // self.n_head).permute(2, 0, 3, 1, 4)
        if rot is not None:
            q, k = _rotate(q, rot), _rotate(k, rot)
        if cache is None:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            K, V = cache
            K[:, :, used:used + n] = k
            V[:, :, used:used + n] = v
            mask = None
            if n > 1:                       # new position j may look at old ones and at new ones <= j
                mask = torch.ones(n, used + n, dtype=torch.bool, device=x.device).tril(used)
            a = F.scaled_dot_product_attention(q, K[:, :, :used + n], V[:, :, :used + n], attn_mask=mask)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, n, d)))
        return x + self.drop(self.fc2(F.gelu(self.fc1(self.ln2(x)))))


class LobModel(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        d, dh = cfg.d_model, cfg.d_head
        sch = self.sch = _schema.get(cfg.schema)
        in_off = _offsets([v + 1 for v in sch.vocab])        # as IN_OFF / OUT_OFF, for this schema
        self.out_off = _offsets(sch.vocab)
        self.n_slots = sch.n_slots
        self.s_rank, self.s_szeq = sch.slot("rank"), sch.slot("szeq")
        if cfg.pos != "index" and cfg.pos not in ROT_PERIODS:
            raise ValueError(f"unknown position kind {cfg.pos!r}")
        self.msg_emb = nn.Embedding(in_off[-1], d)
        if cfg.pos == "index":
            self.pos = nn.Embedding(cfg.n_ctx, d)
        self.tod = nn.Embedding(T.N_TOD, d)
        if cfg.use_l2:
            self.f2 = nn.Embedding(N_L2 * 256, cfg.d_feat)
            self.p2 = nn.Linear(N_L2 * cfg.d_feat, d)
        if cfg.use_l3:
            self.f3 = nn.Embedding(N_L3 * 256, cfg.d_feat)
            self.p3 = nn.Linear(N_L3 * cfg.d_feat, d)
            self.ctx_in = nn.Embedding(T.N_CTX * 256, d)
            self.h_ctx = nn.Embedding(T.N_CTX * 256, dh)
        if cfg.n_symbols:
            self.sym = nn.Embedding(cfg.n_symbols, d)
        if cfg.n_clock:
            self.fc = nn.Embedding(cfg.n_clock * 256, cfg.d_feat)
            self.pc = nn.Linear(cfg.n_clock * cfg.d_feat, d)
        self.blocks = nn.ModuleList(Block(d, cfg.n_head, cfg.dropout) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(d)
        self.h_proj = nn.Linear(d, dh)
        self.h_emb = nn.Embedding(in_off[-1], dh)
        self.h_slot = nn.Parameter(torch.zeros(self.n_slots, dh))
        self.h_ln = nn.LayerNorm(dh)
        self.h_fc1 = nn.Linear(dh, 2 * dh)
        self.h_fc2 = nn.Linear(2 * dh, dh)
        self.h_ln2 = nn.LayerNorm(dh)
        self.out = nn.Linear(dh, self.out_off[-1])
        self.register_buffer("in_off", torch.tensor(in_off[:-1]) + 1, persistent=False)
        self.register_buffer("f2_off", torch.arange(N_L2) * 256, persistent=False)
        self.register_buffer("f3_off", torch.arange(N_L3) * 256, persistent=False)
        self.register_buffer("c_off", torch.arange(T.N_CTX) * 256, persistent=False)
        if cfg.ref_exact:                    # refx column 0 uses the poff slot's rows, column 1 the size slot's
            self.register_buffer("rx_off", torch.tensor([in_off[sch.slot("poff")], in_off[sch.slot("size")]]) + 1,
                                 persistent=False)
        if cfg.n_clock:
            self.register_buffer("fc_off", torch.arange(cfg.n_clock) * 256, persistent=False)
        if cfg.pos != "index":               # one rotation speed per pair of dimensions of a head
            lo, hi = ROT_PERIODS[cfg.pos]
            half = d // cfg.n_head // 2
            periods = lo * (hi / lo) ** (torch.arange(half, dtype=torch.float64) / (half - 1))
            self.register_buffer("rot_w", 2 * math.pi / periods, persistent=False)
        self.apply(self._init)
        for blk in self.blocks:              # residual branches start small
            nn.init.normal_(blk.proj.weight, std=0.02 / math.sqrt(2 * cfg.n_layer))
            nn.init.normal_(blk.fc2.weight, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    # ------------------------------------------------------------------ inputs

    def embed(self, tok_prev, ctx_prev, feat, sym=None, clock=None, refx_prev=None):
        """Input vectors. tok_prev (..., 19), ctx_prev (..., 6): the previous message;
        feat (..., 164): the state before the message to predict; sym (B,) or None.
        clock (..., n_clock): clock features of that same state; refx_prev (..., 2): the exact
        facts about the order the previous message referred to (only if the Config asks)."""
        cfg = self.cfg
        if cfg.censor:                       # every path to the trunk comes through here: training, scoring, simulation
            tok_prev, ctx_prev, feat = _pace.censor_inputs(tok_prev, ctx_prev, feat, cfg.censor)
        lead = tok_prev.shape[:-1]
        # embedding_bag sums the 19 slot embeddings without building a (.., 19, d) tensor
        x = F.embedding_bag((tok_prev.long() + self.in_off).view(-1, self.n_slots), self.msg_emb.weight,
                            mode="sum").view(*lead, -1)
        x = x + self.tod(feat[..., T.F_TOD].long())
        if cfg.use_l2:
            e = self.f2(feat[..., T.L2_COLS[0]:T.L2_COLS[1]].long() + self.f2_off)
            x = x + self.p2(e.flatten(-2))
        if cfg.use_l3:
            e = self.f3(feat[..., T.L3_COLS[0]:T.L3_COLS[1]].long() + self.f3_off)
            x = x + self.p3(e.flatten(-2))
            x = x + F.embedding_bag((ctx_prev.long() + self.c_off).view(-1, T.N_CTX), self.ctx_in.weight,
                                    mode="sum").view(*lead, -1)
        if cfg.n_symbols and sym is not None:
            s = self.sym(sym)
            x = x + (s[:, None, :] if x.dim() == 3 else s)
        if cfg.ref_exact:                    # -1 (no referenced order) is the slot's "inactive" row
            x = x + self.msg_emb(refx_prev.long() + self.rx_off).sum(-2)
        if cfg.n_clock:
            x = x + self.pc(self.fc(clock.long() + self.fc_off).flatten(-2))
        return x

    # ------------------------------------------------------------------ whole windows

    def trunk(self, x, pos=None):
        """x (B, n, d). pos (B, n): the coordinate of each position, for rotary positions only."""
        rot = None
        if self.cfg.pos == "index":
            x = x + self.pos.weight[:x.shape[1]]
        else:                                # float64: a day in seconds times a fast rotation needs the digits
            ang = pos.double()[:, None, :, None] * self.rot_w
            rot = (torch.cos(ang).float(), torch.sin(ang).float())
        for blk in self.blocks:
            x = blk(x, rot=rot)
        return self.ln_f(x)

    def head_nll(self, h, tok, ctx, total_only=False, refx=None):
        """-ln p of every active slot. h (B, n, d); tok (B, n, 19) targets; ctx (B, n, 6).
        Returns (B, n, 19) float32, zero where the slot is inactive (or, with total_only, just
        the sum, which is all that training needs).

        Only the active slots are computed (about 7 of 19 per message). They are laid out as
        one long list ordered by (window, position, slot); the input of a slot is h plus the
        embeddings of the ACTIVE slots before it in the same message, obtained as a running
        sum over the list minus the running sum at the start of the message. The list is then
        sorted by slot so that each slot's output layer works on one contiguous block.
        (index_select is used throughout: its backward pass is much cheaper than x[idx].)"""
        B, n, _ = tok.shape
        mask = tok >= 0
        bi, ti, si = mask.nonzero(as_tuple=True)
        target = tok[mask].long()
        msg = bi * n + ti
        E = self.h_emb(target + self.in_off[si])                     # (M, dh)
        Et = E.t().contiguous()                                      # CUDA cumsum is only fast along the last axis
        run = (Et.cumsum(1) - Et).t()                                # sum of the rows before this one
        first = (si == 0).nonzero(as_tuple=True)[0]                  # the type slot opens every message
        z = self.h_proj(h).float().view(B * n, -1).index_select(0, msg) + self.h_slot.index_select(0, si)
        z = z + run - run.index_select(0, first.index_select(0, msg))
        if self.cfg.use_l3:
            c = self.h_ctx(ctx.long() + self.c_off)                  # (B, n, 6, dh)
            ca = c[:, :, :T.CTX_LEVEL].sum(2).view(B * n, -1).index_select(0, msg)
            cb = c[:, :, T.CTX_LEVEL:].sum(2).view(B * n, -1).index_select(0, msg)
            z = z + ca * (si >= self.s_rank)[:, None] + cb * (si >= self.s_szeq)[:, None]
        if self.cfg.ref_exact:               # legal from the same slots on as the two halves of ctx
            r = self.h_emb(refx.long() + self.rx_off)                # (B, n, 2, dh)
            ra = r[:, :, 0].reshape(B * n, -1).index_select(0, msg)
            rb = r[:, :, 1].reshape(B * n, -1).index_select(0, msg)
            z = z + ra * (si >= self.s_rank)[:, None] + rb * (si >= self.s_szeq)[:, None]
        order = torch.argsort(si, stable=True)
        za = self._head_mlp(z.index_select(0, order))
        target = target.index_select(0, order)
        counts = torch.bincount(si, minlength=self.n_slots).tolist()
        off = self.out_off
        parts, lo = [], 0
        for s in range(self.n_slots):
            hi = lo + counts[s]
            if hi > lo:
                logits = F.linear(za[lo:hi], self.out.weight[off[s]:off[s + 1]],
                                  self.out.bias[off[s]:off[s + 1]])
                parts.append(F.cross_entropy(logits.float(), target[lo:hi], reduction="sum" if total_only else "none"))
            lo = hi
        if total_only:
            return torch.stack(parts).sum()
        flat = torch.zeros(len(za), device=h.device)
        flat[order] = torch.cat(parts)
        nll = torch.zeros(tok.shape, device=h.device)
        nll[mask] = flat
        return nll

    def _head_mlp(self, z):
        z = z + self.h_fc2(F.gelu(self.h_fc1(self.h_ln(z))))
        return self.h_ln2(z)

    def forward(self, tok, ctx, feat, sym=None, total_only=False, extra=None):
        """tok, ctx, feat: (B, n+1, .) rows of TokData. Row j is the input for target row j+1.
        extra: {"refx": (B, n+1, 2), "clock": (B, n+1, n_clock), "pos": (B, n+1)}, the ones the
        Config asks for. clock describes the state before a row's message (like feat), refx the
        order a row's message refers to (like ctx), pos the row's own message (its time, or the
        volume traded up to and including it).
        Also (experiments/15_pace_anchor) "tok_in", "ctx_in", "feat_in": (B, n, .) stand-ins for tok[:, :-1],
        ctx[:, :-1] and feat[:, 1:] as INPUTS (pace noise in training). With n_clock = 1 the clock feature is
        the pace anchor (lobzip.nn.pace.anchor_codes).
        Returns nll (B, n, 19) in nats, or their sum with total_only."""
        cfg = self.cfg
        # experiments/15_pace_anchor: a training batch may bring its own INPUT copies of the previous message
        # and of the state (lobzip.nn.pace.noisy_inputs); the targets below are always the true rows
        noised = extra is not None and "tok_in" in extra
        tok_in = extra["tok_in"] if noised else tok[:, :-1]
        ctx_in = extra["ctx_in"] if noised else ctx[:, :-1]
        feat_in = extra["feat_in"] if noised else feat[:, 1:]
        if not (cfg.ref_exact or cfg.n_clock or cfg.pos != "index"):
            x = self.embed(tok_in, ctx_in, feat_in, sym)
            return self.head_nll(self.trunk(x), tok[:, 1:], ctx[:, 1:], total_only)
        refx = extra["refx"] if cfg.ref_exact else None
        x = self.embed(tok_in, ctx_in, feat_in, sym,
                       clock=extra["clock"][:, 1:] if cfg.n_clock else None,
                       refx_prev=refx[:, :-1] if cfg.ref_exact else None)
        h = self.trunk(x, extra["pos"][:, :-1] if cfg.pos != "index" else None)
        return self.head_nll(h, tok[:, 1:], ctx[:, 1:], total_only,
                             refx=refx[:, 1:] if cfg.ref_exact else None)

    # ------------------------------------------------------------------ one message at a time

    def new_cache(self, batch, device=None):
        cfg = self.cfg
        ref = self.pos.weight if cfg.pos == "index" else self.ln_f.weight     # a rotary model has no table
        device = ref.device if device is None else device
        dtype = ref.dtype
        shape = (batch, cfg.n_head, cfg.n_ctx, cfg.d_model // cfg.n_head)
        cache = {"kv": [(torch.zeros(shape, device=device, dtype=dtype), torch.zeros(shape, device=device, dtype=dtype))
                        for _ in range(cfg.n_layer)],
                 "x": torch.zeros(batch, cfg.n_ctx, cfg.d_model, device=device, dtype=dtype), "used": 0}
        if cfg.pos != "index":               # the coordinate of every cached position, for the half-window re-run
            cache["p"] = torch.zeros(batch, cfg.n_ctx, device=device, dtype=torch.float64)
        return cache

    def _run(self, x, cache, pos=None):
        """x (B, n, d): the next n positions. pos (B, n): their coordinates (rotary models only)."""
        used, n = cache["used"], x.shape[1]
        cache["x"][:, used:used + n] = x
        rot = None
        if self.cfg.pos == "index":
            x = x + self.pos.weight[used:used + n]
        else:                                # the arithmetic of trunk(): float64 angles, float32 cos and sin
            cache["p"][:, used:used + n] = pos
            ang = pos.double()[:, None, :, None] * self.rot_w
            rot = (torch.cos(ang).float(), torch.sin(ang).float())
        for blk, kv in zip(self.blocks, cache["kv"]):
            x = blk(x, kv, used, rot)
        cache["used"] = used + n
        return self.ln_f(x)

    def trunk_step(self, x, cache, pos=None):
        """x (B, d): the input vector of the next position. Returns h (B, d).
        pos (B,): the coordinate of that position, for a model with rotary positions.

        Window policy (the same as in evaluate.day_nll): when the window is full, the older half
        is dropped and the newer half is run again from position 0 (with rotary positions each
        kept position keeps its own coordinate)."""
        half = self.cfg.n_ctx // 2
        if cache["used"] == self.cfg.n_ctx:
            keep = cache["x"][:, half:].clone()
            keep_p = cache["p"][:, half:].clone() if "p" in cache else None
            cache["used"] = 0
            self._run(keep, cache, keep_p)
        return self._run(x[:, None, :], cache, None if pos is None else pos[:, None])[:, -1]

    def head_probs(self, z, s):
        """z (B, dh): h_proj(h) + embeddings of the slots before s (+ ctx). Returns (B, V_s)."""
        za = self._head_mlp(z + self.h_slot[s])
        off = self.out_off
        logits = F.linear(za, self.out.weight[off[s]:off[s + 1]], self.out.bias[off[s]:off[s + 1]])
        return torch.softmax(logits.double(), -1)

    def head_emb(self, s, tok_s):
        """Embedding of slot s holding class tok_s (B,). Only active slots are added to z."""
        return self.h_emb(tok_s.long() + self.in_off[s])

    def head_ctx(self, ctx, lo, hi):
        """Sum of the embeddings of ctx columns lo..hi-1. ctx (B, 6)."""
        return self.h_ctx(ctx[:, lo:hi].long() + self.c_off[lo:hi]).sum(1)


def save_model(model, path, extra=None):
    torch.save({"cfg": asdict(model.cfg), "state": model.state_dict(), "vocab": tuple(model.sch.vocab),
                "mpid_vocab": T.default_mpid_vocab(), "extra": extra or {}}, path)


def load_model(path, device=None):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = Config(**ck["cfg"])                # a checkpoint from before the schema field is "v1"
    if tuple(ck["vocab"]) != tuple(_schema.get(cfg.schema).vocab):
        raise ValueError("checkpoint was made with a different tokenization")
    model = LobModel(cfg)
    model.load_state_dict(ck["state"])
    model.extra = ck.get("extra", {})
    model.mpid_vocab = ck["mpid_vocab"]
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return model.to(device).eval()
