"""fp32 -> fp16 copy of a frozen weight, for the tied embedding / lm_head.

`prepare_model_for_kbit_training` keeps the tied 151,936 x 1536 embedding in fp32 (933 MB); under
autocast the lm_head matmul casts it to a fresh fp16 copy (467 MB) on every forward and keeps that
copy alive until backward, i.e. through the peak of the step. Fp16LMHead (patches/qwen2.py) casts
one vocabulary slice (1/8, 58 MB) at a time here, right before its matmul, in forward and again in
backward, so neither the full fp16 copy nor a copy across the step exists.
"""

import torch
import triton
import triton.language as tl

BLOCK = 4096
NUM_WARPS = 4


@triton.jit(do_not_specialize=["n_elements"])
def cast_fp16_kernel(src_ptr, dst_ptr, n_elements, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    tl.store(dst_ptr + offs, tl.load(src_ptr + offs, mask=mask).to(tl.float16), mask=mask)


def to_fp16(src):
    """A new contiguous fp16 copy of `src` (round to nearest even, like Tensor.half())."""
    src = src.contiguous()
    dst = torch.empty(src.shape, dtype=torch.float16, device=src.device)
    n = src.numel()
    if n:
        cast_fp16_kernel[(triton.cdiv(n, BLOCK),)](src, dst, n, BLOCK=BLOCK, num_warps=NUM_WARPS)
    return dst
