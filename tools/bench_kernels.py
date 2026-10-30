"""Our kernels against the PyTorch ops they replace, at the real shapes (batch 4 x 512, Qwen2.5-1.5B).

    python tools/bench_kernels.py                 # -> runs/bench_kernels.json

Each experiment times forward + backward of the base-Soup op sequence and of our kernel with CUDA
events (median of 20 after 5 warm-up runs), records the peak memory the op allocates on top of
its inputs and the max abs error, and writes everything to JSON. Not part of the measured runs.
"""

import json
import statistics
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

B, T, H, I, V = 4, 512, 1536, 8960, 151936
NQ, NK, D = 12, 2, 128


def timed(fn, reps=20, warmup=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


def peak_extra(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / 2**20


def experiment(name, kernel, reference, ours, check):
    row = {"experiment": name, "kernel": kernel,
           "baseline_latency_ms": round(timed(reference), 3),
           "optimized_latency_ms": round(timed(ours), 3),
           "memory_before_mb": round(peak_extra(reference), 1),
           "memory_after_mb": round(peak_extra(ours), 1)}
    row["speedup"] = round(row["baseline_latency_ms"] / row["optimized_latency_ms"], 3)
    row["max_abs_error"] = float(check())
    row["correctness"] = row["max_abs_error"] < 1e-1
    print(json.dumps(row), flush=True)
    return row


def bench_rmsnorm():
    from solution.kernels.rmsnorm import fused_add_rmsnorm

    x = torch.randn(B, T, H, device="cuda", requires_grad=True)
    o = torch.randn(B, T, H, device="cuda", dtype=torch.float16, requires_grad=True)
    w = torch.rand(H, device="cuda") + 0.5
    g16 = torch.randn(B, T, H, device="cuda", dtype=torch.float16)

    def reference():  # residual add, Qwen2RMSNorm, the two casts gate/up do, backward
        s = x + o
        v = s.pow(2).mean(-1, keepdim=True)
        y = w * (s * torch.rsqrt(v + 1e-6))
        torch.autograd.backward([y.half(), y.half(), s], [g16, g16, x.detach()])

    def ours():
        s, a, b = fused_add_rmsnorm(x, o, w, 1e-6, write32=False, n_out16=2)
        torch.autograd.backward([a, b, s], [g16, g16, x.detach()])

    def check():
        s = x + o
        y = w * (s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + 1e-6))
        return (fused_add_rmsnorm(x, o, w, 1e-6, write32=True)[1] - y).abs().max()

    return experiment("rmsnorm_add_fwd_bwd", "rmsnorm_fwd_kernel+rmsnorm_bwd_kernel",
                      reference, ours, check)


def bench_rope():
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

    from solution.kernels.rope import qk_rope

    q = torch.randn(B, T, NQ * D, device="cuda", dtype=torch.float16, requires_grad=True)
    ql = torch.randn_like(q, requires_grad=True)
    k = torch.randn(B, T, NK * D, device="cuda", dtype=torch.float16, requires_grad=True)
    ang = torch.arange(T, device="cuda").float()[None, :, None] * torch.rand(D, device="cuda")
    cos, sin = ang.cos(), ang.sin()
    gq, gk = torch.randn_like(q), torch.randn_like(k)

    def reference():  # base: fp32 q (+ LoRA), fp32 rope, SDPA's fp16 cast, backward
        qq = (q.float() + ql.float()).view(B, T, NQ, D).transpose(1, 2)
        kk = k.float().view(B, T, NK, D).transpose(1, 2)
        a, b = apply_rotary_pos_emb(qq, kk, cos, sin)
        torch.autograd.backward([a.half(), b.half()], [gq.view(B, T, NQ, D).transpose(1, 2),
                                                      gk.view(B, T, NK, D).transpose(1, 2)])

    def ours():
        a, b = qk_rope(q, ql, k, None, cos, sin, NQ, NK, D)
        torch.autograd.backward([a, b], [gq, gk])

    def check():
        a, _ = qk_rope(q, ql, k, None, cos, sin, NQ, NK, D)
        qq = (q.float() + ql.float()).view(B, T, NQ, D).transpose(1, 2)
        ref, _ = apply_rotary_pos_emb(qq, qq[:, :NK], cos, sin)
        return (a.float() - ref.transpose(1, 2).reshape(B, T, -1).half().float()).abs().max()

    return experiment("lora_rope_fwd_bwd", "qk_rope_kernel", reference, ours, check)


def bench_cross_entropy():
    from transformers.loss.loss_utils import ForCausalLMLoss

    from solution.kernels.cross_entropy import causal_lm_cross_entropy

    logits = (torch.randn(B, T, V, device="cuda") * 3).half().requires_grad_()
    labels = torch.randint(0, V, (B, T), device="cuda")
    labels[:, :100] = -100
    n = (labels[:, 1:] != -100).sum()

    def reference():  # loss + backward + TRL's entropy pass
        loss = ForCausalLMLoss(logits.float(), labels, V, num_items_in_batch=n)
        with torch.no_grad():
            from trl.trainer.utils import entropy_from_logits
            entropy_from_logits(logits.float())
        loss.backward()

    def ours():
        loss, _tok, _ent = causal_lm_cross_entropy(logits, labels, n)
        loss.backward()

    def check():
        a = causal_lm_cross_entropy(logits, labels, n)[0]
        return (a - ForCausalLMLoss(logits.float(), labels, V, num_items_in_batch=n)).abs()

    return experiment("cross_entropy_fwd_bwd_entropy", "ce_fwd_kernel+ce_bwd_kernel",
                      reference, ours, check)


def bench_nf4():
    import bitsandbytes.functional as F

    from solution.kernels.nf4 import dequantize_nf4

    w = torch.randn(I, H, device="cuda", dtype=torch.float16) * 0.02
    packed, qs = F.quantize_4bit(w, blocksize=64, compress_statistics=True, quant_type="nf4")

    def reference():  # base forward: dequant to fp32 (fp32 input), autocast cast to fp16
        F.dequantize_4bit(packed, qs).float().half()

    def ours():
        dequantize_nf4(packed, qs)

    def check():
        return (dequantize_nf4(packed, qs).float() - F.dequantize_4bit(packed, qs).float()).abs().max()

    return experiment("nf4_dequant_8960x1536", "nf4_dequant_kernel", reference, ours, check)


def main():
    assert torch.cuda.is_available(), "needs the T4"
    rows = [fn() for fn in (bench_rmsnorm, bench_rope, bench_cross_entropy, bench_nf4)]
    out = REPO / "runs" / "bench_kernels.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"gpu": torch.cuda.get_device_name(0), "experiments": rows},
                              indent=2))
    print(f"written: {out}")


if __name__ == "__main__":
    main()
