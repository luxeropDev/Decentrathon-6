"""Causal-LM cross-entropy over the 151,936-token vocabulary straight from fp16 logits.

Base Soup (transformers' ForCausalLMLoss) upcasts the [tokens, vocab] logits to fp32 (1.2 GB at
batch 4 x 512), keeps the fp32 log-softmax for backward (another 1.2 GB) and then backpropagates
two fp32 tensors of that size; TRL then computes the entropy metric from the logits again and
Soup's rewind recorder runs a third cross-entropy per row for `rewind.jsonl`.

The forward kernel reads each fp16 row once, with an online max / sum-exp in fp32, and writes per
row: the token loss, the log-sum-exp (all backward needs) and the entropy `lse - sum(p * z)`.
These are the exact quantities TRL and Soup compute in fp32, so the metrics reuse them instead of
reading the logits again. The backward kernel recomputes `softmax - onehot` from the fp16 logits
and the saved lse and writes the fp16 gradient that base Soup obtains by casting its fp32 one.
Idea: the online-softmax recurrence of Milakov & Gimelshein, "Online normalizer calculation for
softmax" (2018); the entropy term is carried along with the same rescaling.
"""

import torch
import triton
import triton.language as tl

from .cast import to_fp16

FWD_BLOCK, BWD_BLOCK = 4096, 4096
NUM_WARPS = 8


@triton.jit(do_not_specialize=["n_cols", "ignore_index"])
def ce_fwd_kernel(logits_ptr, labels_ptr, loss_ptr, lse_ptr, ent_ptr, argmax_ptr, n_cols,
                  ignore_index, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    base = logits_ptr + row * n_cols
    m = -1e30  # running max (finite, so the first rescale is exp(-huge) = 0, never nan)
    s = 0.0    # sum exp(z - m)
    t = 0.0    # sum exp(z - m) * (z - m)
    best = -float("inf")  # argmax: first index of the largest value, as torch.argmax
    best_idx = 0
    for start in range(0, n_cols, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < n_cols
        z = tl.load(base + cols, mask=mask, other=float("-inf")).to(tl.float32)
        c_max, c_idx = tl.max(z, axis=0, return_indices=True, return_indices_tie_break_left=True)
        if c_max > best:
            best = c_max
            best_idx = start + c_idx
        m_new = tl.maximum(m, c_max)
        alpha = tl.exp(m - m_new)
        e = tl.exp(z - m_new)
        zc = tl.where(mask, z - m_new, 0.0)
        t = alpha * (t + (m - m_new) * s) + tl.sum(e * zc, axis=0)
        s = alpha * s + tl.sum(e, axis=0)
        m = m_new
    log_s = tl.log(s)
    lse = m + log_s
    label = tl.load(labels_ptr + row)
    valid = label != ignore_index
    target = tl.load(base + label, mask=valid, other=0.0).to(tl.float32)
    tl.store(loss_ptr + row, tl.where(valid, lse - target, 0.0))
    tl.store(lse_ptr + row, lse)
    tl.store(ent_ptr + row, log_s - t / s)
    tl.store(argmax_ptr + row, best_idx)


@triton.jit(do_not_specialize=["n_cols", "ignore_index"])
def ce_bwd_kernel(logits_ptr, labels_ptr, lse_ptr, scale_ptr, grad_ptr, n_cols, ignore_index,
                  BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    label = tl.load(labels_ptr + row)
    g = tl.load(scale_ptr)  # d loss / d (sum of token losses), already divided by the count
    g = tl.where(label != ignore_index, g, 0.0)
    lse = tl.load(lse_ptr + row)
    base = row * n_cols
    for start in range(0, n_cols, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < n_cols
        z = tl.load(logits_ptr + base + cols, mask=mask, other=0.0).to(tl.float32)
        p = tl.exp(z - lse) * g
        p = tl.where(cols == label, p - g, p)
        tl.store(grad_ptr + base + cols, p.to(tl.float16), mask=mask)


class FusedCausalLMCrossEntropy(torch.autograd.Function):
    """loss = sum of token losses / denom; also returns per-token loss, entropy and argmax.

    With `inplace_grad` the backward writes the gradient over the logits it saved (each element
    is read, then overwritten by the same thread), so no second [tokens, vocab] buffer exists at
    the start of backward. Only for logits nothing else reads after the loss: the caller
    guarantees that (Qwen2ForCausalLM's fast path does not return them in that case).
    """

    @staticmethod
    def forward(ctx, logits, shift_labels, denom, ignore_index, inplace_grad):
        n_cols = logits.shape[-1]
        flat = logits.reshape(-1, n_cols)
        if not flat.is_contiguous():
            flat = flat.contiguous()
        labels = shift_labels.reshape(-1).contiguous()
        n_rows = flat.shape[0]
        token_loss = torch.empty(n_rows, dtype=torch.float32, device=logits.device)
        lse = torch.empty_like(token_loss)
        entropy = torch.empty_like(token_loss)
        argmax = torch.empty(n_rows, dtype=torch.int32, device=logits.device)
        if n_rows:
            ce_fwd_kernel[(n_rows,)](flat, labels, token_loss, lse, entropy, argmax, n_cols,
                                     ignore_index, BLOCK=FWD_BLOCK, num_warps=NUM_WARPS)
        if denom is None:  # reduction="mean" over the supervised tokens
            denom = (labels != ignore_index).sum()
        loss = token_loss.sum() / denom
        ctx.save_for_backward(flat, labels, lse)
        ctx.denom, ctx.ignore_index, ctx.shape = denom, ignore_index, logits.shape
        ctx.inplace_grad = inplace_grad
        ctx.mark_non_differentiable(token_loss, entropy, argmax)
        return loss, token_loss, entropy, argmax

    @staticmethod
    def backward(ctx, grad_loss, *_unused):
        flat, labels, lse = ctx.saved_tensors
        scale = (grad_loss / ctx.denom).to(torch.float32).reshape(1)
        grad = flat if ctx.inplace_grad else torch.empty_like(flat)
        n_rows, n_cols = flat.shape
        if n_rows:
            ce_bwd_kernel[(n_rows,)](flat, labels, lse, scale, grad, n_cols, ctx.ignore_index,
                                     BLOCK=BWD_BLOCK, num_warps=NUM_WARPS)
        return grad.view(ctx.shape), None, None, None, None


HEAD_ROWS = 512  # tokens per lm_head chunk: 256 x 151,936 fp16 logits = 78 MB at a time


class FusedHeadCrossEntropy(torch.autograd.Function):
    """lm_head matmul + cross-entropy without the [tokens, vocab] logits, forward and backward in
    one pass over token chunks (the idea of Wijmans et al., "Cut Your Losses in Large-Vocabulary
    Language Models", 2024, done here with cuBLAS GEMMs and our CE kernels).

    For every chunk of HEAD_ROWS tokens: logits = h16 @ W16^T (the fp16 GEMM base Soup runs under
    autocast), `ce_fwd_kernel` (loss, lse, entropy, argmax), and for the supervised tokens only
    `ce_bwd_kernel` in place, giving fp16((softmax - onehot) * g), then grad_h16 = G @ W16 (fp16,
    the GEMM of base Soup's backward). g = grad_loss / denom is the gradient base Soup's CE
    backward applies; its grad_loss is the GradScaler's scale (`scaler.scale(loss).backward()`),
    known before the backward, so `expected_grad` passes it in. The backward multiplies the stored
    fp16 rows by grad_loss / expected_grad, exactly 1.0 when the expectation held (then every
    value equals base Soup's); otherwise the result is still the right gradient, rounded at
    another scale. Unsupervised tokens (prompt, last position) get only the forward: their
    gradient is zero, so their rows of the backward GEMM are skipped.
    """

    @staticmethod
    def forward(ctx, hidden, weight, shift_labels, denom, ignore_index, expected_grad):
        n_rows, n_cols = hidden.shape[0], weight.shape[0]
        device = hidden.device
        labels = shift_labels.reshape(-1).contiguous()
        if denom is None:
            denom = (labels != ignore_index).sum()
        supervised = labels != ignore_index
        # supervised rows first: the chunks of the backward GEMM hold no zero rows
        order = torch.argsort((~supervised).to(torch.int8), stable=True)
        n_sup = int(supervised.sum())  # host sync: chunk bounds
        h16 = to_fp16_rows(hidden, order)
        lab = labels.index_select(0, order)
        token_loss = torch.empty(n_rows, dtype=torch.float32, device=device)
        lse = torch.empty_like(token_loss)
        entropy = torch.empty_like(token_loss)
        argmax = torch.empty(n_rows, dtype=torch.int32, device=device)
        grad16 = torch.zeros((n_rows, hidden.shape[1]), dtype=torch.float16, device=device)
        g = (expected_grad / denom).to(torch.float32).reshape(1)
        bounds = list(range(0, n_sup, HEAD_ROWS)) + list(range(n_sup, n_rows, HEAD_ROWS))
        ends = bounds[1:] + [n_rows]
        for lo, hi in zip(bounds, ends):
            logits = torch.mm(h16[lo:hi], weight.t())
            ce_fwd_kernel[(hi - lo,)](logits, lab[lo:hi], token_loss[lo:hi], lse[lo:hi],
                                      entropy[lo:hi], argmax[lo:hi], n_cols, ignore_index,
                                      BLOCK=FWD_BLOCK, num_warps=NUM_WARPS)
            if lo < n_sup:
                ce_bwd_kernel[(hi - lo,)](logits, lab[lo:hi], lse[lo:hi], g, logits, n_cols,
                                          ignore_index, BLOCK=BWD_BLOCK, num_warps=NUM_WARPS)
                torch.mm(logits, weight, out=grad16[lo:hi])
            del logits
        loss = token_loss.sum() / denom
        inverse = torch.empty_like(order)
        inverse[order] = torch.arange(n_rows, device=device)
        ctx.save_for_backward(grad16, inverse, expected_grad)
        ctx.hidden_dtype = hidden.dtype
        outs = [t.index_select(0, inverse) for t in (token_loss, entropy, argmax)]
        ctx.mark_non_differentiable(*outs)
        return (loss, *outs)

    @staticmethod
    def backward(ctx, grad_loss, *_unused):
        grad16, inverse, expected_grad = ctx.saved_tensors
        ratio = (grad_loss / expected_grad).to(torch.float32)
        grad = grad16.index_select(0, inverse).float() * ratio
        return grad.to(ctx.hidden_dtype), None, None, None, None, None


def to_fp16_rows(x, order):
    """fp16 copy of the rows `order` of x (round to nearest even, as Tensor.half())."""
    return to_fp16(x.index_select(0, order))


def causal_lm_cross_entropy(logits, labels, num_items_in_batch=None, ignore_index=-100,
                            inplace_grad=False):
    """ForCausalLMLoss on fp16 logits [B, T, V] without an fp32 copy.

    Returns (loss, token_loss, entropy, argmax), each per position [B*T]: token_loss[b*T + t] is
    the cross-entropy of labels[b, t + 1] (0 where ignored and at the last position), entropy the
    Shannon entropy of softmax(logits[b, t]) (fp32), argmax the first index of its maximum.
    """
    if logits.dtype != torch.float16 or logits.dim() != 3:
        raise ValueError("causal_lm_cross_entropy expects fp16 logits [B, T, V]")
    shift_labels = torch.nn.functional.pad(labels, (0, 1), value=ignore_index)[..., 1:]
    shift_labels = shift_labels.to(logits.device)
    denom = num_items_in_batch
    if torch.is_tensor(denom):
        denom = denom.to(logits.device)
    return FusedCausalLMCrossEntropy.apply(logits, shift_labels, denom, ignore_index,
                                           bool(inplace_grad))
