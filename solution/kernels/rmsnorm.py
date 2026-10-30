"""Fused residual add + RMSNorm with several output dtypes, forward and backward in Triton.

Qwen2RMSNorm computes `weight * (x * rsqrt(mean(x^2) + eps))` in fp32. Under Soup's fp16 autocast
every consumer of that fp32 output then casts it to fp16 on its own (q/k/v, gate/up, LoRA), and
autograd keeps ~5 fp32 intermediates of the [tokens, 1536] row for backward.

One launch here reads the fp32 residual stream (optionally adding the fp16 output of the previous
sub-block to it first, `residual + hidden_states` of Qwen2DecoderLayer), and writes in one pass:
the new residual (fp32), the normalized row in fp32 (for the LoRA dropout, which must see the same
values as in base Soup), and up to three fp16 copies (one per consumer, so their gradients come
back separately and are summed in fp32 here, exactly as autograd sums them in base Soup). Only the
fp32 input and one fp32 `rstd` per row are saved for backward.

Precision follows the PyTorch reference: fp32 math, `x * rsqrt(var + eps)` then `weight * ...`,
fp16 outputs rounded once from the same fp32 value base Soup casts.
"""

import torch
import triton
import triton.language as tl

MAX_FP16_OUTPUTS = 3
NUM_WARPS = 8  # 256 threads per row; a 1536-wide fp32 row is 6 values per thread


@triton.jit(do_not_specialize=["n_cols", "has_delta", "write32", "n_out16"])
def rmsnorm_fwd_kernel(x_ptr, delta_ptr, w_ptr, sum_ptr, out32_ptr, o16a_ptr, o16b_ptr, o16c_ptr,
                       rstd_ptr, n_cols, inv_n, eps, has_delta, write32, n_out16,
                       BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    offs = row * n_cols + cols
    x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if has_delta != 0:
        x = x + tl.load(delta_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(sum_ptr + offs, x, mask=mask)
    variance = tl.sum(x * x, axis=0) * inv_n
    rstd = tl.rsqrt(variance + eps)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    y = w * (x * rstd)
    tl.store(rstd_ptr + row, rstd)
    if write32 != 0:
        tl.store(out32_ptr + offs, y, mask=mask)
    if n_out16 > 0:
        y16 = y.to(tl.float16)
        tl.store(o16a_ptr + offs, y16, mask=mask)
        if n_out16 > 1:
            tl.store(o16b_ptr + offs, y16, mask=mask)
            if n_out16 > 2:
                tl.store(o16c_ptr + offs, y16, mask=mask)


@triton.jit(do_not_specialize=["n_cols", "has_g32", "n_g16", "has_gsum", "write_ddelta"])
def rmsnorm_bwd_kernel(x_ptr, w_ptr, rstd_ptr, g32_ptr, g16a_ptr, g16b_ptr, g16c_ptr, gsum_ptr,
                       dx_ptr, ddelta_ptr, n_cols, inv_n, has_g32, n_g16, has_gsum, write_ddelta,
                       BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    offs = row * n_cols + cols
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    rstd = tl.load(rstd_ptr + row)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    # gradient of the normalized output, summed over every consumer in fp32
    g = tl.zeros([BLOCK], dtype=tl.float32)
    if has_g32 != 0:
        g = g + tl.load(g32_ptr + offs, mask=mask, other=0.0)
    if n_g16 > 0:
        g = g + tl.load(g16a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if n_g16 > 1:
            g = g + tl.load(g16b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            if n_g16 > 2:
                g = g + tl.load(g16c_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    a = w * g
    # d/dx of w * x * rstd(x):  rstd * a - x * rstd^3 * mean(a * x)
    dot = tl.sum(a * x, axis=0) * inv_n
    dx = rstd * a - x * (rstd * rstd * rstd * dot)
    if has_gsum != 0:
        dx = dx + tl.load(gsum_ptr + offs, mask=mask, other=0.0)
    tl.store(dx_ptr + offs, dx, mask=mask)
    if write_ddelta != 0:
        tl.store(ddelta_ptr + offs, dx.to(ddelta_ptr.dtype.element_ty), mask=mask)


def _block(n_cols):
    return triton.next_power_of_2(n_cols)


_DUMMIES = {}


def _fp16_dummy(device):
    """A placeholder fp16 pointer for unused outputs. Triton specializes on pointer dtypes, so
    every call site must pass the same dtypes to share one compiled kernel."""
    key = str(device)
    if key not in _DUMMIES:
        _DUMMIES[key] = torch.empty(16, dtype=torch.float16, device=device)
    return _DUMMIES[key]


class FusedAddRMSNorm(torch.autograd.Function):
    """outputs = ([x + delta], [normed fp32], normed fp16 * n_out16); the weight is frozen."""

    @staticmethod
    def forward(ctx, x, delta, weight, eps, write32, n_out16):
        ctx.set_materialize_grads(False)  # unused outputs come back as None, not zero tensors
        shape = x.shape
        n_cols = shape[-1]
        x2 = x.reshape(-1, n_cols)
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        n_rows = x2.shape[0]
        has_delta = delta is not None
        dummy16 = _fp16_dummy(x.device)
        d2 = delta.reshape(-1, n_cols).contiguous() if has_delta else dummy16
        s = torch.empty_like(x2) if has_delta else x2
        out32 = torch.empty_like(x2) if write32 else x2
        outs16 = [torch.empty(x2.shape, dtype=torch.float16, device=x.device)
                  for _ in range(n_out16)]
        pads = outs16 + [dummy16] * (MAX_FP16_OUTPUTS - n_out16)
        rstd = torch.empty(n_rows, dtype=torch.float32, device=x.device)
        if n_rows:
            rmsnorm_fwd_kernel[(n_rows,)](
                x2, d2, weight, s, out32, pads[0], pads[1], pads[2], rstd, n_cols,
                1.0 / n_cols, eps, int(has_delta), int(write32), n_out16, BLOCK=_block(n_cols),
                num_warps=NUM_WARPS)
        ctx.save_for_backward(s, weight, rstd)
        ctx.has_delta, ctx.write32, ctx.n_out16 = has_delta, write32, n_out16
        ctx.shape, ctx.delta_dtype = shape, delta.dtype if has_delta else None
        results = []
        if has_delta:
            results.append(s.view(shape))
        if write32:
            results.append(out32.view(shape))
        results += [o.view(shape) for o in outs16]
        return tuple(results)

    @staticmethod
    def backward(ctx, *grads):
        s, weight, rstd = ctx.saved_tensors
        grads = list(grads)
        n_cols = s.shape[-1]
        gsum = grads.pop(0) if ctx.has_delta else None
        g32 = grads.pop(0) if ctx.write32 else None
        g16 = [g.reshape(-1, n_cols).contiguous() for g in grads if g is not None]
        need_x = ctx.needs_input_grad[0]
        need_delta = ctx.has_delta and ctx.needs_input_grad[1]
        if not (need_x or need_delta):
            return None, None, None, None, None, None
        if gsum is not None:
            gsum = gsum.reshape(-1, n_cols).contiguous()
        if g32 is not None:
            g32 = g32.reshape(-1, n_cols).contiguous()
        dx = torch.empty_like(s)
        dummy16 = _fp16_dummy(s.device)
        ddelta = torch.empty(s.shape, dtype=ctx.delta_dtype, device=s.device) if need_delta \
            else dummy16
        pads = g16 + [dummy16] * (MAX_FP16_OUTPUTS - len(g16))
        n_rows = s.shape[0]
        if n_rows:
            rmsnorm_bwd_kernel[(n_rows,)](
                s, weight, rstd, g32 if g32 is not None else s, pads[0], pads[1], pads[2],
                gsum if gsum is not None else s, dx, ddelta, n_cols, 1.0 / n_cols,
                int(g32 is not None), len(g16), int(gsum is not None), int(need_delta),
                BLOCK=_block(n_cols), num_warps=NUM_WARPS)
        dx_out = dx.view(ctx.shape) if need_x else None
        ddelta_out = ddelta.view(ctx.shape) if need_delta else None
        return dx_out, ddelta_out, None, None, None, None


def fused_add_rmsnorm(x, delta, weight, eps, write32=True, n_out16=0):
    """RMSNorm of `x` (+ `delta`) with Qwen2RMSNorm numerics.

    x: fp32 [..., H]; delta: None or a tensor of the same shape (fp16 sub-block output);
    weight: fp32 [H], frozen. Returns a tuple: the new residual `x + delta` (only when delta is
    given), the normalized row in fp32 (when write32), then `n_out16` fp16 copies of it.
    """
    if not 0 <= n_out16 <= MAX_FP16_OUTPUTS:
        raise ValueError(f"n_out16 must be 0..{MAX_FP16_OUTPUTS}")
    if weight.requires_grad:
        raise ValueError("fused_add_rmsnorm does not train the norm weight")
    return FusedAddRMSNorm.apply(x, delta, weight, float(eps), bool(write32), int(n_out16))
