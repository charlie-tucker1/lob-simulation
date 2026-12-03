# Author: Claude Code, 2026-10-27; reviewed-by: unreviewed; see ATTRIBUTION.md
"""GPU smoke (directive §6.5): imports torch only; no project code.

Exit codes: 2 = capability is not (12, 0); 3 = wrong wheel (no kernel image); 4 = SDPA raised.
Prints measurements, never claims. Appends its printout under a dated heading to env/README.md.
"""
import datetime
import os
import platform
import sys
import time

import torch
import torch.nn.functional as F

lines = []


def say(s):
    print(s)
    lines.append(s)


def main():
    say(f"platform: {platform.platform()}")
    say(f"python: {sys.version.split()[0]} ({sys.executable})")
    say(f"torch: {torch.__version__}  cuda: {torch.version.cuda}")
    if not torch.cuda.is_available():
        say("cuda.is_available(): False")
        return 2
    dev = torch.device("cuda:0")
    name = torch.cuda.get_device_name(dev)
    cap = torch.cuda.get_device_capability(dev)
    total_gib = torch.cuda.get_device_properties(dev).total_memory / 2**30
    say(f"device: {name}  capability: {cap}  total VRAM: {total_gib:.2f} GiB")
    if cap != (12, 0):
        say("capability != (12, 0): exit 2")
        return 2
    # (2) 4096 x 4096 bf16 matmul, measured
    try:
        a = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
        b = torch.randn(4096, 4096, device=dev, dtype=torch.bfloat16)
        torch.cuda.synchronize()
        (a @ b).sum().item()  # warm-up
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            c = a @ b
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / 10 * 1000
        say(f"matmul 4096x4096 bf16: {ms:.2f} ms per call (mean of 10, measured here)")
    except RuntimeError as e:
        say(f"matmul RuntimeError: {e}")
        if "no kernel image" in str(e):
            say("wrong wheel for this GPU: exit 3")
            return 3
        raise
    # (3) one bf16-autocast forward + backward of a 2-layer d=256 toy transformer with SDPA, 540 tokens x batch 8
    try:
        torch.cuda.reset_peak_memory_stats(dev)
        d, heads, L, B = 256, 4, 540, 8
        emb = torch.nn.Embedding(128, d).to(dev)
        layers = torch.nn.ModuleList()
        for _ in range(2):
            layers.append(torch.nn.ModuleDict({
                "ln1": torch.nn.LayerNorm(d), "qkv": torch.nn.Linear(d, 3 * d), "proj": torch.nn.Linear(d, d),
                "ln2": torch.nn.LayerNorm(d), "ff1": torch.nn.Linear(d, 4 * d), "ff2": torch.nn.Linear(4 * d, d),
            }).to(dev))
        head = torch.nn.Linear(d, 128).to(dev)
        x = torch.randint(0, 128, (B, L), device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = emb(x)
            for lyr in layers:
                q, k, v = lyr["qkv"](lyr["ln1"](h)).split(d, dim=-1)
                q = q.view(B, L, heads, d // heads).transpose(1, 2)
                k = k.view(B, L, heads, d // heads).transpose(1, 2)
                v = v.view(B, L, heads, d // heads).transpose(1, 2)
                att = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                h = h + lyr["proj"](att.transpose(1, 2).reshape(B, L, d))
                h = h + lyr["ff2"](F.gelu(lyr["ff1"](lyr["ln2"](h))))
            logits = head(h)
            loss = F.cross_entropy(logits.view(-1, 128).float(), x.view(-1))
        loss.backward()
        torch.cuda.synchronize()
        peak_gib = torch.cuda.max_memory_allocated(dev) / 2**30
        say(f"toy transformer fwd+bwd (2 layers, d=256, 540 tokens, batch 8, bf16 autocast, SDPA): loss {loss.item():.3f}, peak VRAM {peak_gib:.3f} GiB")
    except RuntimeError as e:
        say(f"SDPA RuntimeError: {e}: exit 4")
        return 4
    return 0


if __name__ == "__main__":
    rc = main()
    stamp = datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
    readme = os.path.join(os.path.dirname(os.path.abspath(__file__)), "README.md")
    with open(readme, "a", encoding="utf-8") as f:
        f.write(f"\n## smoke_gpu.py printout — {stamp} (exit {rc})\n\n```\n" + "\n".join(lines) + "\n```\n")
    sys.exit(rc)
