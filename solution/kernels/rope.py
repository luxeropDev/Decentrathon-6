"""Fused LoRA add + rotary embedding + fp16 cast for the query and key projections.

In base Soup a 4-bit projection returns fp32 (bitsandbytes casts its fp16 result back to the
fp32 input dtype), peft clones it and adds the fp16 LoRA term in fp32, `apply_rotary_pos_emb`
runs ~6 fp32 element-wise ops per tensor (keeping fp32 copies of q and rotate_half(q) for
backward) and SDPA finally casts q and k to fp16.

Here the projections stay in fp16 and one launch per token does all of it in registers:
`x = base + lora` (fp32), `x * cos + rotate_half(x) * sin` (fp32, no FMA contraction, the same
operations as the reference), rounded once to fp16 - the value SDPA receives in base Soup. Nothing
but cos/sin (shared by all layers) is kept for backward; the same kernel with `inverse=1` applies
the transposed rotation to the fp16 gradient in fp32 and rounds once, which is the gradient both
the base projection and the LoRA branch receive in base Soup.
"""

import torch
import triton
import triton.language as tl

EXACT = {"enable_fp_fusion": False}  # keep a*b + c as two roundings, like PyTorch's kernels
NUM_WARPS = 4


@triton.jit(do_not_specialize=["seq_len", "cos_bstride", "q_has_add", "k_has_add", "inverse"])
def qk_rope_kernel(q_ptr, q_add_ptr, k_ptr, k_add_ptr, cos_ptr, sin_ptr, q_out_ptr, k_out_ptr,
                   seq_len, cos_bstride, q_has_add, k_has_add, inverse,
                   NQ: tl.constexpr, NQ_P2: tl.constexpr, NK: tl.constexpr, NK_P2: tl.constexpr,
                   HALF: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)  # one token: b * seq_len + t
    b = row // seq_len
    t = row % seq_len
    d = tl.arange(0, HALF)[None, :]
    trig = b * cos_bstride + t * (2 * HALF) + d
    c1 = tl.load(cos_ptr + trig).to(tl.float32)
    c2 = tl.load(cos_ptr + trig + HALF).to(tl.float32)
    s1 = tl.load(sin_ptr + trig).to(tl.float32)
    s2 = tl.load(sin_ptr + trig + HALF).to(tl.float32)

    # queries: [NQ heads, HALF] pairs (x1 = first half of each head, x2 = second half)
    hq = tl.arange(0, NQ_P2)[:, None]
    mq = hq < NQ
    oq = row * (NQ * 2 * HALF) + hq * (2 * HALF) + d
    x1 = tl.load(q_ptr + oq, mask=mq, other=0.0).to(tl.float32)
    x2 = tl.load(q_ptr + oq + HALF, mask=mq, other=0.0).to(tl.float32)
    if q_has_add != 0:
        x1 = x1 + tl.load(q_add_ptr + oq, mask=mq, other=0.0).to(tl.float32)
        x2 = x2 + tl.load(q_add_ptr + oq + HALF, mask=mq, other=0.0).to(tl.float32)
    if inverse != 0:  # gradient of [x1*c1 - x2*s1, x2*c2 + x1*s2] with respect to [x1, x2]
        y1 = x1 * c1 + x2 * s2
        y2 = x2 * c2 - x1 * s1
    else:
        y1 = x1 * c1 - x2 * s1
        y2 = x2 * c2 + x1 * s2
    tl.store(q_out_ptr + oq, y1.to(tl.float16), mask=mq)
    tl.store(q_out_ptr + oq + HALF, y2.to(tl.float16), mask=mq)

    # keys: the same rotation for the NK key heads
    hk = tl.arange(0, NK_P2)[:, None]
    mk = hk < NK
    ok = row * (NK * 2 * HALF) + hk * (2 * HALF) + d
    z1 = tl.load(k_ptr + ok, mask=mk, other=0.0).to(tl.float32)
    z2 = tl.load(k_ptr + ok + HALF, mask=mk, other=0.0).to(tl.float32)
    if k_has_add != 0:
        z1 = z1 + tl.load(k_add_ptr + ok, mask=mk, other=0.0).to(tl.float32)
        z2 = z2 + tl.load(k_add_ptr + ok + HALF, mask=mk, other=0.0).to(tl.float32)
    if inverse != 0:
        w1 = z1 * c1 + z2 * s2
        w2 = z2 * c2 - z1 * s1
    else:
        w1 = z1 * c1 - z2 * s1
        w2 = z2 * c2 + z1 * s2
    tl.store(k_out_ptr + ok, w1.to(tl.float16), mask=mk)
    tl.store(k_out_ptr + ok + HALF, w2.to(tl.float16), mask=mk)


def _launch(q, q_add, k, k_add, cos, sin, n_q, n_k, head_dim, inverse):
    batch, seq = q.shape[0], q.shape[1]
    q_out = torch.empty(q.shape, dtype=torch.float16, device=q.device)
    k_out = torch.empty(k.shape, dtype=torch.float16, device=k.device)
    rows = batch * seq
    if rows:
        cos_bstride = cos.stride(0) if cos.shape[0] > 1 else 0
        qk_rope_kernel[(rows,)](
            q, q if q_add is None else q_add, k, k if k_add is None else k_add, cos, sin,
            q_out, k_out, seq, cos_bstride, int(q_add is not None), int(k_add is not None),
            int(inverse), NQ=n_q, NQ_P2=triton.next_power_of_2(n_q), NK=n_k,
            NK_P2=triton.next_power_of_2(n_k), HALF=head_dim // 2, num_warps=NUM_WARPS, **EXACT)
    return q_out, k_out


class QKRope(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, q_add, k, k_add, cos, sin, n_q, n_k, head_dim):
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(cos, sin)
        ctx.meta = (n_q, n_k, head_dim, q_add is not None, k_add is not None)
        ctx.shapes = (q.shape, k.shape)
        return _launch(q, q_add, k, k_add, cos, sin, n_q, n_k, head_dim, inverse=False)

    @staticmethod
    def backward(ctx, grad_q, grad_k):
        cos, sin = ctx.saved_tensors
        n_q, n_k, head_dim, q_has_add, k_has_add = ctx.meta
        grads = []
        for grad, shape in zip((grad_q, grad_k), ctx.shapes):
            if grad is None:  # an output that did not reach the loss
                grad = torch.zeros(shape, dtype=torch.float16, device=cos.device)
            grads.append(grad.to(torch.float16).contiguous())
        dq, dk = _launch(grads[0], None, grads[1], None, cos, sin, n_q, n_k, head_dim,
                         inverse=True)
        return (dq, dq if q_has_add else None, dk, dk if k_has_add else None,
                None, None, None, None, None)


def qk_rope(q, q_add, k, k_add, cos, sin, n_q, n_k, head_dim):
    """Rotary embedding of q (+ q_add) and k (+ k_add), returned in fp16 with the input layout.

    q, q_add: [B, T, n_q * head_dim] fp16, contiguous; k, k_add: [B, T, n_k * head_dim];
    q_add / k_add may be None (no LoRA on that projection). cos, sin: [1 or B, T, head_dim].
    Matches `apply_rotary_pos_emb(q.float() + q_add.float(), ...)` followed by `.half()`.
    """
    for t in (q, q_add, k, k_add):
        if t is not None and (t.dtype != torch.float16 or not t.is_contiguous()):
            raise ValueError("qk_rope expects contiguous fp16 projections")
    if head_dim % 2 or triton.next_power_of_2(head_dim) != head_dim:
        raise ValueError("qk_rope expects a power-of-two head_dim")
    if cos.shape[-2] != q.shape[1] or cos.shape[-1] != head_dim:
        raise ValueError("cos/sin do not match the sequence or head size")
    cos, sin = cos.contiguous(), sin.contiguous()
    return QKRope.apply(q, q_add, k, k_add, cos, sin, n_q, n_k, head_dim)
