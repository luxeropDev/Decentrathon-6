"""bitsandbytes 4-bit matmul with our NF4 dequantization kernel.

`bnb.nn.Linear4bit.forward` calls `bitsandbytes.matmul_4bit`, looked up at call time. For a
training batch with fp16 input this does what bitsandbytes' own dequant + F.linear fallback does
(and what base Soup does for every training batch), with the weight dequantized by
`dequantize_nf4` in one launch: forward `F.linear(A, W16, bias)`, backward `grad @ W16` with the
weight dequantized again (nothing but the 4-bit weight is kept between them, as in bitsandbytes).
Everything else (other quant types, fp32/bf16 input, tiny batches, a trainable bias or `out=`)
goes to the original function.
"""

import torch

from ..kernels.nf4 import can_dequantize, dequantize_nf4
from ..warmup import wait as warmup_done

MIN_ROWS = 8  # below this bitsandbytes uses its fused GEMV kernel; leave those to it


class NF4Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, B, quant_state, bias):
        weight = dequantize_nf4(B, quant_state)
        ctx.B, ctx.quant_state = B, quant_state
        return torch.nn.functional.linear(A, weight, bias)

    @staticmethod
    def backward(ctx, grad_output):
        grad_A = None
        if ctx.needs_input_grad[0]:
            weight = dequantize_nf4(ctx.B, ctx.quant_state)
            grad_A = torch.matmul(grad_output, weight.to(grad_output.dtype))
        return grad_A, None, None, None


def _ours(A, B, quant_state, out, bias):
    if out is not None or not torch.is_tensor(A) or not A.is_cuda or A.dtype != torch.float16:
        return False
    if A.dim() < 2 or A.numel() < MIN_ROWS * A.shape[-1] or getattr(B, "requires_grad", True):
        return False
    if bias is not None and (bias.dtype != A.dtype or bias.requires_grad):
        return False
    return can_dequantize(quant_state) and A.shape[-1] == quant_state.shape[1]


def install():
    import bitsandbytes

    original = bitsandbytes.matmul_4bit

    def matmul_4bit(A, B, quant_state, out=None, bias=None):
        warmup_done()
        if _ours(A, B, quant_state, out, bias):
            return NF4Linear.apply(A, B, quant_state, bias)
        return original(A, B, quant_state, out=out, bias=bias)

    matmul_4bit.__wrapped__ = original
    bitsandbytes.matmul_4bit = matmul_4bit
    return ["bitsandbytes.matmul_4bit"]
