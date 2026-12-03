"""Stage B, test 6: the model of an arm with 32 positions of closed-bar summaries in front of the
128 message positions.

The bar positions are filled once per window, with the 32 bars that were closed before the window's
first input message (bars.py), so they hold nothing a decoder would not have at any position of the
window. Attention is causal over all 160 positions; only the 128 message positions feed the head.
"""
import torch
import torch.nn as nn

from bars import N_BAR, N_BARF
from lobzip.nn.model import LobModel


class BarModel(LobModel):
    def __init__(self, cfg):
        super().__init__(cfg)
        d = cfg.d_model
        self.bar_emb = nn.Embedding(N_BARF * 256, 16)
        self.bar_proj = nn.Linear(N_BARF * 16, d)
        self.bar_pos = nn.Embedding(N_BAR, d)
        for m in (self.bar_emb, self.bar_proj, self.bar_pos):
            self._init(m)
        self.register_buffer("bar_off", torch.arange(N_BARF) * 256, persistent=False)
        self.bar_table = None           # uint8 (rows, 6) on the model's device: set by the caller

    def hidden(self, tok, ctx, feat, sym=None, extra=None):
        """The trunk's output at the 128 message positions (B, n, d), and the target rows' refx."""
        cfg = self.cfg
        refx = extra["refx"] if cfg.ref_exact else None
        x = self.embed(tok[:, :-1], ctx[:, :-1], feat[:, 1:], sym,
                       clock=extra["clock"][:, 1:] if cfg.n_clock else None,
                       refx_prev=refx[:, :-1] if cfg.ref_exact else None)
        x = x + self.pos.weight[:x.shape[1]]
        first = extra["bar"][:, 0].long()                               # the bars known at the window's first row
        rows = self.bar_table[first[:, None] + torch.arange(N_BAR, device=first.device)]      # (B, 32, 6)
        xb = self.bar_proj(self.bar_emb(rows.long() + self.bar_off).flatten(-2)) + self.bar_pos.weight
        h = torch.cat([xb, x], 1)
        for blk in self.blocks:
            h = blk(h)
        return self.ln_f(h)[:, N_BAR:], (refx[:, 1:] if cfg.ref_exact else None)

    def forward(self, tok, ctx, feat, sym=None, total_only=False, extra=None):
        h, refx = self.hidden(tok, ctx, feat, sym, extra)
        return self.head_nll(h, tok[:, 1:], ctx[:, 1:], total_only, refx=refx)
