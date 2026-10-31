"""Which causal GQA attention variants work on this GPU, how fast, and what they keep for backward.

    python tools/probe_attention.py

Shapes of Qwen2.5-1.5B (12 query heads, 2 KV heads, head_dim 128), one packed batch of rows of the
given lengths. Variants: SDPA on repeated K/V (what Soup and our packed path do), SDPA with
enable_gqa=True, and the efficient-attention aten ops called directly with un-repeated K/V kept
for backward. Prints forward+backward time, bytes saved for backward, and the max difference of
output and gradients against the first variant.
"""

import time

import torch
from torch.nn import functional as F

NQ, NKV, D = 12, 2, 128
LENS = [512, 380, 300, 235]


def repeat(x, groups):
    b, h, s, d = x.shape
    return x[:, :, None].expand(b, h, groups, s, d).reshape(b, h * groups, s, d)


def sdpa_repeat(q, k, v):
    return F.scaled_dot_product_attention(q, repeat(k, NQ // NKV), repeat(v, NQ // NKV),
                                          is_causal=True)


def sdpa_gqa(q, k, v):
    return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)


class Direct(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v):
        g = NQ // NKV
        out, lse, seed, off = torch.ops.aten._scaled_dot_product_efficient_attention(
            q, repeat(k, g), repeat(v, g), None, True, 0.0, True)
        ctx.save_for_backward(q, k, v, out, lse, seed, off)
        return out

    @staticmethod
    def backward(ctx, grad):
        q, k, v, out, lse, seed, off = ctx.saved_tensors
        g = NQ // NKV
        gq, gk, gv, _ = torch.ops.aten._scaled_dot_product_efficient_attention_backward(
            grad.contiguous(), q, repeat(k, g), repeat(v, g), None, out, lse, seed, off, 0.0,
            [True, True, True, False], True)
        b, _, s, d = gk.shape
        return gq, gk.view(b, NKV, g, s, d).sum(2), gv.view(b, NKV, g, s, d).sum(2)


def direct(q, k, v):
    return Direct.apply(q, k, v)


def run(fn, inputs, grads):
    saved = [0]

    def pack(t):
        saved[0] += t.numel() * t.element_size()
        return t

    outs, dq = [], []
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        for (q, k, v), g in zip(inputs, grads):
            q, k, v = (t.detach().requires_grad_() for t in (q, k, v))
            o = fn(q, k, v)
            o.backward(g)
            outs.append(o.detach())
            dq.append((q.grad, k.grad, v.grad))
    return outs, dq, saved[0]


def main():
    torch.manual_seed(0)
    dev = "cuda"
    inputs = [tuple(torch.randn(1, h, n, D, device=dev, dtype=torch.float16)
                    for h in (NQ, NKV, NKV)) for n in LENS]
    grads = [torch.randn(1, NQ, n, D, device=dev, dtype=torch.float16) for n in LENS]
    ref = None
    for name, fn in (("sdpa_repeat", sdpa_repeat), ("sdpa_gqa", sdpa_gqa), ("direct", direct)):
        try:
            outs, dgrads, saved = run(fn, inputs, grads)
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(20):
                run(fn, inputs, grads)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - start) / 20 * 1000
            if ref is None:
                ref = (outs, dgrads)
            err_o = max((a - b).abs().max().item() for a, b in zip(outs, ref[0]))
            err_g = max((a - b).abs().max().item() for x, y in zip(dgrads, ref[1])
                        for a, b in zip(x, y))
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as p:
                run(fn, inputs[:1], grads[:1])
            kernels = sorted({e.key[:60] for e in p.key_averages()
                              if "attention" in e.key.lower() or "fmha" in e.key.lower()
                              or "flash" in e.key.lower() or "bmm" in e.key.lower()
                              or "softmax" in e.key.lower()})
            print(f"{name:12s} fwd+bwd {ms:7.3f} ms  saved {saved / 2**20:7.2f} MiB  "
                  f"max|dout| {err_o:.2e} max|dgrad| {err_g:.2e}  kernels {kernels}")
        except Exception as exc:  # noqa: BLE001 - report what does not work here
            print(f"{name:12s} FAILED: {type(exc).__name__}: {str(exc)[:200]}")


if __name__ == "__main__":
    main()
