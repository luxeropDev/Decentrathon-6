"""NF4 (double-quantized) weight to fp16 in one Triton launch.

bitsandbytes stores each frozen projection as 4-bit NF4 codes, two per byte, with one absmax per
64 weights; with double quantization those absmax values are themselves 8-bit codes with one fp32
scale per 256 of them plus a global offset. For a training batch (M > 512 rows) bitsandbytes
dequantizes the whole weight and calls F.linear. In base Soup the projection input is fp32, so it
dequantizes to fp32 (two extra launches for the absmax, 4 bytes written per weight) and autocast
then casts that fp32 weight to fp16 (another 4 bytes read, 2 written).

This kernel decodes the 8-bit absmax and the NF4 code together and writes fp16 directly:
w = lut[code] * (absmax_code[q] * absmax_scale + offset), the same fp32 products as
bitsandbytes (no FMA contraction), rounded once to fp16 - the value its fp16 GEMM receives.
"""

import torch
import triton
import triton.language as tl

EXACT = {"enable_fp_fusion": False}
BLOCK = 2048
NUM_WARPS = 4


@triton.jit(do_not_specialize=["n_elements"])
def nf4_dequant_kernel(packed_ptr, absmax_ptr, absmax_code_ptr, absmax_scale_ptr, offset_ptr,
                       lut_ptr, out_ptr, n_elements, QBLOCK: tl.constexpr,
                       QBLOCK2: tl.constexpr, NESTED: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    byte = tl.load(packed_ptr + offs // 2, mask=mask, other=0).to(tl.int32)
    code = (byte >> ((1 - (offs % 2).to(tl.int32)) * 4)) & 0xF  # element 2i is the high nibble
    value = tl.load(lut_ptr + code)
    block = offs // QBLOCK
    if NESTED:
        q = tl.load(absmax_ptr + block, mask=mask, other=0).to(tl.int32)
        scale = tl.load(absmax_scale_ptr + block // QBLOCK2, mask=mask, other=0.0)
        absmax = tl.load(absmax_code_ptr + q) * scale
        absmax = absmax + tl.load(offset_ptr)
    else:
        absmax = tl.load(absmax_ptr + block, mask=mask, other=0.0)
    tl.store(out_ptr + offs, (value * absmax).to(tl.float16), mask=mask)


def can_dequantize(quant_state):
    """True when `dequantize_nf4` reproduces bitsandbytes for this weight."""
    qs = quant_state
    if qs is None or getattr(qs, "quant_type", None) != "nf4" or len(qs.shape) != 2:
        return False
    if qs.dtype != torch.float16 or qs.code is None or qs.code.numel() != 16:
        return False
    if qs.nested:
        s2 = qs.state2
        return s2 is not None and s2.absmax.dtype == torch.float32 and s2.code.numel() == 256 \
            and qs.offset is not None and qs.absmax.dtype == torch.uint8
    return qs.absmax.dtype == torch.float32


def dequantize_nf4(packed, quant_state):
    """fp16 [N, K] weight from a bitsandbytes Params4bit and its QuantState."""
    qs = quant_state
    n = qs.shape[0] * qs.shape[1]
    out = torch.empty(tuple(qs.shape), dtype=torch.float16, device=packed.device)
    lut = qs.code.to(device=packed.device, dtype=torch.float32)
    if qs.nested:
        s2 = qs.state2
        args = (qs.absmax, s2.code, s2.absmax, qs.offset.reshape(1).to(torch.float32))
        qblock2 = s2.blocksize
    else:
        args = (qs.absmax, lut, lut, lut)  # placeholders, unused when NESTED is False
        qblock2 = 1
    nf4_dequant_kernel[(triton.cdiv(n, BLOCK),)](
        packed.reshape(-1), *args, lut, out, n, QBLOCK=qs.blocksize, QBLOCK2=qblock2,
        NESTED=bool(qs.nested), BLOCK=BLOCK, num_warps=NUM_WARPS, **EXACT)
    return out
