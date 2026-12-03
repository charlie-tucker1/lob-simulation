# Author: Claude Code, 2026-12-01; reviewed-by: unreviewed; see ATTRIBUTION.md
"""EXPLORATORY, added 2026-12-01 after the registered analysis; enters no registered correlation.

A flow-matching output side for the causal backbone of lobfid.model (same blocks, same token inputs: the 40 prefix
tokens and five binned tokens per past message). The next message is produced in two parts:

  class head   one softmax over the discrete part: event type x side, and, when atoms are switched on, which
               point mass each continuous field sits on (0 = none);
  flow head    one small MLP v(x_t, t | backbone state, class) trained by conditional flow matching on the linear
               path x_t = (1 - t) x_0 + t x_1, x_0 ~ N(0, I), target x_1 - x_0. x_1 is the standardized triple
               (price offset in ticks + u - 1/2,  log(size + u),  log(1 + dt_ns + u)),  u ~ U[0, 1): uniform
               dequantization of the exact integers. Sampling integrates with Euler steps and floors back.

A field that sits on an atom (say dt_ns == 0, or size == 100) is not a flow target: its coordinate keeps x_1 = x_0,
so the path of that coordinate is pure noise with velocity 0, in training and in sampling alike, and the value is
read from the class instead.

Design after the public post named in results/fm-README.md (categorical head for the event kind, flow-matching head
for the continuous features conditioned on the backbone state and the kind, spikes moved into the categories). No
code and no number is taken from it. Flow matching gives no exact likelihood: there are no bits per message here."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from lobfid.model import Block

N_TYPE, N_SIDE, N_CONT = 4, 2, 3          # continuous fields, in this order: offset (ticks), size, dt_ns
FIELDS = ("offset", "size", "dt")
N_PREFIX_TOKENS = 40


class Codec:
    """Exact integers (offset, size, dt_ns) <-> standardized flow targets and atom indices; the joint class id.
    atoms: three tuples of integer values, one per field; atom index 0 means "no atom, the flow carries the value"."""

    def __init__(self, K, atoms=((), (), ()), mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0), size_max=10**6, dt_max=10**11, offset_dequant=1.0):
        self.K = int(K)
        self.offset_dequant = float(offset_dequant)                    # width of the uniform noise on the tick offset; 1 = the whole tick
        self.atoms = tuple(tuple(int(v) for v in a) for a in atoms)
        self.n_atom = tuple(len(a) + 1 for a in self.atoms)            # classes per field, "none" included
        self.mean = tuple(float(v) for v in mean)
        self.std = tuple(float(v) for v in std)
        self.size_max, self.dt_max = int(size_max), int(dt_max)
        self.factor_sizes = (N_TYPE, N_SIDE) + self.n_atom
        self.n_classes = int(math.prod(self.factor_sizes))

    def state(self):
        return {"K": self.K, "atoms": [list(a) for a in self.atoms], "mean": list(self.mean), "std": list(self.std),
                "size_max": self.size_max, "dt_max": self.dt_max, "offset_dequant": self.offset_dequant}

    @classmethod
    def from_state(cls, s):
        return cls(s["K"], s["atoms"], s["mean"], s["std"], s["size_max"], s["dt_max"], s.get("offset_dequant", 1.0))

    # ---- discrete part ----
    def atom_index(self, values):
        """values[..., 3] int64 -> [..., 3] int64: for each field, 1 + the position of the atom it equals, or 0."""
        out = torch.zeros_like(values)
        for f, atoms in enumerate(self.atoms):
            for j, a in enumerate(atoms):
                out[..., f] = torch.where(values[..., f] == a, torch.full_like(out[..., f], j + 1), out[..., f])
        return out

    def class_id(self, type_idx, side_idx, atom_idx):
        c = type_idx * N_SIDE + side_idx
        for f in range(N_CONT):
            c = c * self.n_atom[f] + atom_idx[..., f]
        return c

    def factors(self, class_id):
        """class id -> [..., 5] int64: type index (0..3), side index (0 = bid, 1 = ask), then the three atom indices."""
        parts, c = [], class_id
        for f in reversed(range(N_CONT)):
            parts.append(c % self.n_atom[f])
            c = torch.div(c, self.n_atom[f], rounding_mode="floor")
        parts.append(c % N_SIDE)
        parts.append(torch.div(c, N_SIDE, rounding_mode="floor"))
        return torch.stack(parts[::-1], dim=-1)

    # ---- continuous part ----
    def raw(self, values, u):
        """Dequantized, transformed, not yet standardized. values[..., 3] int64, u[..., 3] in [0, 1). The offset gets
        noise of width offset_dequant centred on the integer (under 1 leaves a gap between neighbouring ticks, so that a
        blurred sample still rounds to the tick it came from); size and gap get the whole unit before the logarithm."""
        v = values.to(torch.float64)
        u = u.to(torch.float64)
        return torch.stack([v[..., 0] + (u[..., 0] - 0.5) * self.offset_dequant, torch.log(v[..., 1].clamp(min=1) + u[..., 1]), torch.log1p(v[..., 2].clamp(min=0) + u[..., 2])], dim=-1)

    def to_cont(self, values, u):
        r = self.raw(values, u)
        mean = torch.tensor(self.mean, dtype=torch.float64, device=r.device)
        std = torch.tensor(self.std, dtype=torch.float64, device=r.device)
        return ((r - mean) / std).float()

    def from_cont(self, x, atom_idx):
        """Standardized sample x[..., 3] and atom indices -> (values[..., 3] int64, clips dict). Floors the dequantized
        value back to its integer, puts the atom value where an atom was drawn, and snaps what falls outside the range
        a message can have (size >= 1, dt >= 0, or >= 1 when dt == 0 is an atom and was not drawn); every snap is counted."""
        mean = torch.tensor(self.mean, dtype=torch.float64, device=x.device)
        std = torch.tensor(self.std, dtype=torch.float64, device=x.device)
        r = x.to(torch.float64) * std + mean
        off = torch.floor(r[..., 0].clamp(-1e6, 1e6) + 0.5)
        size = torch.floor(torch.exp(r[..., 1].clamp(max=math.log(4.0 * self.size_max))))
        dt = torch.floor(torch.expm1(r[..., 2].clamp(max=math.log(4.0 * self.dt_max))))
        vals = torch.stack([off, size, dt], dim=-1).to(torch.int64)
        dt_floor = 1 if 0 in self.atoms[2] else 0
        lo = torch.tensor([-10**6, 1, dt_floor], dtype=torch.int64, device=x.device)
        hi = torch.tensor([10**6, self.size_max, self.dt_max], dtype=torch.int64, device=x.device)
        free = atom_idx == 0
        clips = {}
        for f, name in enumerate(FIELDS):
            clips[f"snap_{name}_low"] = int(((vals[..., f] < lo[f]) & free[..., f]).sum())
            clips[f"snap_{name}_high"] = int(((vals[..., f] > hi[f]) & free[..., f]).sum())
        vals = torch.minimum(torch.maximum(vals, lo), hi)
        for f, atoms in enumerate(self.atoms):
            if atoms:
                table = torch.tensor((0,) + atoms, dtype=torch.int64, device=x.device)
                vals[..., f] = torch.where(free[..., f], vals[..., f], table[atom_idx[..., f]])
        return vals, clips


def fit_codec(values, K, atoms=((), (), ()), seed=0, offset_dequant=1.0):
    """Mean and standard deviation of each dequantized field over the rows that are not on an atom of that field,
    and the largest size and gap seen: all from the train days only. values[N, 3] int64 (a torch tensor)."""
    codec = Codec(K, atoms, offset_dequant=offset_dequant)
    gen = torch.Generator().manual_seed(seed)
    v = values.cpu()
    r = codec.raw(v, torch.rand(v.shape, generator=gen, dtype=torch.float64))
    free = codec.atom_index(v) == 0
    mean = [float(r[free[:, f], f].mean()) for f in range(N_CONT)]
    std = [max(float(r[free[:, f], f].std()), 1e-6) for f in range(N_CONT)]
    return Codec(K, atoms, mean, std, size_max=int(v[:, 1].max()), dt_max=int(v[:, 2].max()), offset_dequant=offset_dequant)


def time_features(t, dim):
    """Sinusoidal features of the flow time t in [0, 1]; t[..., 1] -> [..., dim]."""
    half = dim // 2
    freq = torch.exp(torch.arange(half, device=t.device, dtype=torch.float32) * (-math.log(1000.0) / max(1, half - 1)))
    ang = t.float() * 1000.0 * freq
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class FlowHead(nn.Module):
    """v(x_t, t | h, class factors): residual MLP; the condition (backbone state + factor embeddings + time) is added
    to the input and again inside every block. fourier > 0 adds sin/cos features of x_t at that many octaves."""

    def __init__(self, d_cond, factor_sizes, width=256, blocks=4, t_dim=64, fourier=0):
        super().__init__()
        self.t_dim, self.fourier = t_dim, int(fourier)
        self.h_ln = nn.LayerNorm(d_cond)
        self.h_proj = nn.Linear(d_cond, width)
        self.emb = nn.ModuleList([nn.Embedding(n, width) for n in factor_sizes])
        self.t_mlp = nn.Sequential(nn.Linear(t_dim, width), nn.SiLU(), nn.Linear(width, width))
        self.x_proj = nn.Linear(N_CONT * (1 + 2 * self.fourier), width)
        self.ln = nn.ModuleList([nn.LayerNorm(width) for _ in range(blocks)])
        self.l1 = nn.ModuleList([nn.Linear(width, width) for _ in range(blocks)])
        self.lc = nn.ModuleList([nn.Linear(width, width) for _ in range(blocks)])
        self.l2 = nn.ModuleList([nn.Linear(width, width) for _ in range(blocks)])
        self.out_ln = nn.LayerNorm(width)
        self.out = nn.Linear(width, N_CONT)

    def condition(self, h, factors):
        c = self.h_proj(self.h_ln(h.float()))
        for f, emb in enumerate(self.emb):
            c = c + emb(factors[..., f])
        return c

    def forward(self, x_t, t, cond):
        """x_t[N, 3], t[N, 1], cond[N, width] from condition() (computed once per sample, reused over Euler steps)."""
        xf = x_t
        if self.fourier:
            k = (2.0 ** torch.arange(self.fourier, device=x_t.device, dtype=torch.float32)) * math.pi
            ang = x_t[..., None] * k
            xf = torch.cat([x_t, torch.sin(ang).flatten(-2), torch.cos(ang).flatten(-2)], dim=-1)
        c = cond + self.t_mlp(time_features(t, self.t_dim))
        z = self.x_proj(xf) + c
        for ln, l1, lc, l2 in zip(self.ln, self.l1, self.lc, self.l2):
            z = z + l2(F.silu(l1(ln(z)) + lc(c)))
        return self.out(self.out_ln(z))


class FlowLOB(nn.Module):
    """The backbone of lobfid.model.LOBTransformer (token and position embeddings, the same Block, final LayerNorm)
    without the vocabulary head; a class head and a flow head read its state at the last token of each message."""

    def __init__(self, vocab, factor_sizes, d=256, layers=6, heads=4, ffn=1024, max_len=540, head_width=256, head_blocks=4, fourier=0):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList([Block(d, heads, ffn) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.n_classes = int(math.prod(factor_sizes))
        self.cls = nn.Linear(d, self.n_classes)
        self.flow = FlowHead(d, factor_sizes, width=head_width, blocks=head_blocks, fourier=fourier)
        self.max_len = max_len
        self.config = {"vocab": vocab, "factor_sizes": list(factor_sizes), "d": d, "layers": layers, "heads": heads, "ffn": ffn, "max_len": max_len,
                       "head_width": head_width, "head_blocks": head_blocks, "fourier": fourier}

    def backbone(self, idx):
        B, L = idx.shape
        if L > self.max_len:
            raise ValueError(f"sequence {L} longer than max_len {self.max_len}")
        x = self.tok(idx) + self.pos(torch.arange(L, device=idx.device))[None]
        for b in self.blocks:
            x = b(x)
        return self.ln(x)

    def n_params(self):
        count = lambda m: sum(p.numel() for p in m.parameters())
        return {"backbone_non_embedding": count(self.blocks) + count(self.ln), "embeddings": count(self.tok) + count(self.pos),
                "class_head": count(self.cls), "flow_head": count(self.flow)}


def message_states(h, n_prefix=N_PREFIX_TOKENS):
    """Backbone states that predict a message: the last prefix token predicts message 0, the last token of message
    j - 1 predicts message j. h[B, n_prefix + 5 m, d] -> [B, m + 1, d]."""
    return h[:, n_prefix - 1::5]


def flow_matching_loss(model, codec, h, class_id, values, gen, repeats=1):
    """h[N, d] float32 states, class_id[N], values[N, 3] exact integers. Each target is used `repeats` times with fresh
    (t, x_0, u). Returns the mean over samples of the squared error summed over the three coordinates."""
    N, dev = h.shape[0], h.device
    factors = codec.factors(class_id)
    cond = model.flow.condition(h, factors)
    on_atom = factors[:, 2:] > 0
    total = 0.0
    for _ in range(repeats):
        u = torch.rand((N, N_CONT), generator=gen, device=dev)
        x0 = torch.randn((N, N_CONT), generator=gen, device=dev)
        t = torch.rand((N, 1), generator=gen, device=dev)
        x1 = torch.where(on_atom, x0, codec.to_cont(values, u))
        xt = (1.0 - t) * x0 + t * x1
        v = model.flow(xt, t, cond)
        total = total + ((v - (x1 - x0)) ** 2).sum(-1).mean()
    return total / repeats


@torch.no_grad()
def sample_messages(model, codec, h, gen, n_steps=16, temperature=1.0, solver="euler"):
    """One next message per row of h[N, d]: draw the class, integrate the flow from noise, floor back.
    Returns (type 1..4, side +1/-1, values[N, 3] = (offset, size, dt_ns), clips, velocity evaluations)."""
    dev = h.device
    logits = model.cls(h.float())
    cls = torch.multinomial(torch.softmax(logits / temperature, dim=-1), 1, generator=gen)[:, 0]
    factors = codec.factors(cls)
    cond = model.flow.condition(h, factors)
    x = torch.randn((h.shape[0], N_CONT), generator=gen, device=dev)
    evals = 0
    for i in range(n_steps):
        t = torch.full((h.shape[0], 1), i / n_steps, device=dev)
        v = model.flow(x, t, cond)
        evals += 1
        if solver == "heun" and i + 1 < n_steps:
            v2 = model.flow(x + v / n_steps, t + 1.0 / n_steps, cond)
            evals += 1
            v = 0.5 * (v + v2)
        x = x + v / n_steps
    values, clips = codec.from_cont(x, factors[:, 2:])
    return factors[:, 0] + 1, 1 - 2 * factors[:, 1], values, clips, evals
