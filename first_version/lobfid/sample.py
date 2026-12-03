# Author: Claude Code, 2026-10-27; revised 2026-11-09; reviewed-by: unreviewed; see ATTRIBUTION.md
"""Structural-masking sampler (directive §11.1): at each of the five positions only that field's tokens are legal;
logits divided by the temperature; semantic validity is judged by the loop (lobfid.simulate), not here."""
from __future__ import annotations

import torch

from lobfid.tokenizer import field_ranges


class ModelSampler:
    """sampler(context_tokens, book_row) -> five tokens; the book row is unused by the model (the loop uses it)."""

    def __init__(self, model, bins, temperature=1.0, device="cpu", seed=0):
        self.model = model.eval().to(device)
        self.bins = bins
        self.temperature = float(temperature)
        self.device = device
        self.gen = torch.Generator(device=device).manual_seed(int(seed))
        self.ranges = list(field_ranges(bins).values())
        self.vocab = model.config["vocab"]

    @torch.no_grad()
    def __call__(self, context_tokens, book_row):
        ctx = list(context_tokens)[-(self.model.max_len - 5):]
        out = []
        for lo, hi in self.ranges:
            idx = torch.tensor([ctx + out], dtype=torch.long, device=self.device)
            with torch.autocast(self.device if self.device != "cpu" else "cpu", dtype=torch.bfloat16, enabled=self.device != "cpu"):
                logits = self.model(idx)[0, -1].float()
            mask = torch.full_like(logits, float("-inf"))
            mask[lo:hi] = 0.0
            probs = torch.softmax(logits / self.temperature + mask, dim=-1)
            tok = int(torch.multinomial(probs, 1, generator=self.gen).item())
            out.append(tok)
        return out


class ModelBatchSampler:
    """batch_sampler(contexts[B, L], rows[B, 40]) -> tokens[B, 5] for lobfid.rollouts.rollout_batch: the same five
    masked draws as ModelSampler, for B windows in one model call per field. zero_prefix serves the no-prefix
    ablation, whose model was trained with the 40 prefix tokens zeroed."""

    def __init__(self, model, bins, temperature=1.0, device="cpu", seed=0, zero_prefix=False):
        self.model = model.eval().to(device)
        self.temperature = float(temperature)
        self.device = device
        self.gen = torch.Generator(device=device).manual_seed(int(seed))
        self.ranges = list(field_ranges(bins).values())
        self.zero_prefix = zero_prefix

    @torch.no_grad()
    def __call__(self, contexts, rows):
        x = torch.as_tensor(contexts, dtype=torch.long, device=self.device)
        if self.zero_prefix:
            x[:, :40] = 0
        out = []
        for lo, hi in self.ranges:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device == "cuda"):
                logits = self.model(x)[:, -1, lo:hi].float()
            tok = torch.multinomial(torch.softmax(logits / self.temperature, dim=-1), 1, generator=self.gen) + lo
            x = torch.cat([x, tok], dim=1)
            out.append(tok)
        return torch.cat(out, dim=1).cpu().numpy()
