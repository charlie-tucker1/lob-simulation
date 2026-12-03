# Author: Claude Code, 2026-10-27; reviewed-by: unreviewed; see ATTRIBUTION.md
"""Decoder-only transformer (directive §11.3): 6 layers x d 256, 4 heads, FFN 1024, learned positions to 540,
pre-norm, dropout 0, one shared vocabulary, next-token cross-entropy over message tokens (prefix tokens are context,
not targets), SDPA only. Parameters ~ 6 x 12 x 256^2 ~ 4.7 M non-embedding (hand count; (estimate))."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, d, heads, ffn):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.ff1 = nn.Linear(d, ffn)
        self.ff2 = nn.Linear(ffn, d)
        self.heads = heads

    def forward(self, x):
        B, L, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(d, dim=-1)
        q = q.view(B, L, self.heads, d // self.heads).transpose(1, 2)
        k = k.view(B, L, self.heads, d // self.heads).transpose(1, 2)
        v = v.view(B, L, self.heads, d // self.heads).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, L, d))
        return x + self.ff2(F.gelu(self.ff1(self.ln2(x))))


class LOBTransformer(nn.Module):
    def __init__(self, vocab, d=256, layers=6, heads=4, ffn=1024, max_len=540):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList([Block(d, heads, ffn) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.max_len = max_len
        self.config = {"vocab": vocab, "d": d, "layers": layers, "heads": heads, "ffn": ffn, "max_len": max_len}

    def forward(self, idx):
        B, L = idx.shape
        if L > self.max_len:
            raise ValueError(f"sequence {L} longer than max_len {self.max_len}: contexts are sampled shorter than trained, never longer")
        x = self.tok(idx) + self.pos(torch.arange(L, device=idx.device))[None]
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln(x))

    def n_params(self, non_embedding=True):
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.tok.weight.numel() + self.pos.weight.numel() + self.head.weight.numel()
        return n


def loss_on_message_tokens(logits, targets, n_prefix):
    """Cross-entropy over positions >= n_prefix (the message tokens); prefix tokens are context, not targets."""
    lg = logits[:, n_prefix - 1:-1]
    tg = targets[:, n_prefix:]
    return F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), tg.reshape(-1))


def per_field_perplexity(logits, targets, n_prefix, field_ranges):
    """Token-level perplexity overall and per field (type, side, offset, size, dt) on the message tokens."""
    lg = logits[:, n_prefix - 1:-1].float()
    tg = targets[:, n_prefix:]
    nll = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tg.reshape(-1), reduction="none").view(tg.shape)
    pos = torch.arange(tg.shape[1], device=tg.device) % 5
    out = {"token_level": float(torch.exp(nll.mean()))}
    for i, name in enumerate(field_ranges):
        m = pos == i
        out[name] = float(torch.exp(nll[:, m].mean())) if m.any() else None
    return out
