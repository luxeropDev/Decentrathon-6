"""Our kernels against plain PyTorch (and bitsandbytes), forward and backward.

    python -m pytest solution -q                         # on a CUDA GPU
    TRITON_INTERPRET=1 python -m pytest solution -q      # CPU, Triton interpreter, small shapes

The references are the operations base Soup runs: Qwen2RMSNorm in fp32, apply_rotary_pos_emb on
the fp32 sum of projection and LoRA term followed by the fp16 cast SDPA does, ForCausalLMLoss on
fp32-upcast logits, TRL's entropy and Soup's per-row losses, bitsandbytes' dequantize_4bit.
Each test prints max abs / max rel / mean abs error and nan/inf counts (`pytest -s`).
"""

import os

import pytest
import torch

ON_GPU = torch.cuda.is_available()
INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
DEVICE = "cuda" if ON_GPU else "cpu"
pytestmark = pytest.mark.skipif(not (ON_GPU or INTERPRET),
                                reason="needs a CUDA GPU (or TRITON_INTERPRET=1)")
# Real Qwen2.5-1.5B shapes at batch 4 x 512 on the GPU; small odd shapes in the interpreter.
HIDDEN = 1536


def report(name, out, ref):
    out, ref = out.float(), ref.float()
    diff = (out - ref).abs()
    rel = diff / ref.abs().clamp(min=1e-6)
    print(f"\n{name}: max_abs={diff.max().item():.3e} max_rel={rel.max().item():.3e} "
          f"mean_abs={diff.mean().item():.3e} nan={int(torch.isnan(out).sum())} "
          f"inf={int(torch.isinf(out).sum())}")
    assert not torch.isnan(out).any() and not torch.isinf(out).any()


def fp16_ulps(out, ref):
    """Distance in fp16 units in the last place between fp16 tensors (both finite)."""
    a = out.to(torch.float16).view(torch.int16).to(torch.int32)
    b = ref.to(torch.float16).view(torch.int16).to(torch.int32)
    a = torch.where(a < 0, -(a & 0x7FFF), a)  # sign-magnitude -> ordered integers
    b = torch.where(b < 0, -(b & 0x7FFF), b)
    return (a - b).abs()


# ---------------------------------------------------------------- RMSNorm

def norm_reference(x, delta, weight, eps):
    s = x + delta if delta is not None else x
    variance = s.pow(2).mean(-1, keepdim=True)
    return s, weight * (s * torch.rsqrt(variance + eps))


NORM_SHAPES = [(4, 512, HIDDEN), (3, 77, 1001)] if ON_GPU else [(2, 5, 96), (1, 3, 1001)]


@pytest.mark.parametrize("shape", NORM_SHAPES)
@pytest.mark.parametrize("with_delta", [False, True])
def test_rmsnorm_matches_qwen2(shape, with_delta):
    from solution.kernels.rmsnorm import fused_add_rmsnorm

    torch.manual_seed(0)
    x = (torch.randn(shape, device=DEVICE) * 3).requires_grad_()
    delta = torch.randn(shape, device=DEVICE, dtype=torch.float16).requires_grad_() \
        if with_delta else None
    weight = torch.rand(shape[-1], device=DEVICE) + 0.5
    eps = 1e-6
    outs = fused_add_rmsnorm(x, delta, weight, eps, write32=True, n_out16=3)
    s_ref, y_ref = norm_reference(x, delta, weight, eps)
    if with_delta:
        s, y32, a, b, c = outs
        torch.testing.assert_close(s, s_ref, rtol=0, atol=0)
    else:
        y32, a, b, c = outs
    report("rmsnorm fp32 out", y32, y_ref)
    torch.testing.assert_close(y32, y_ref, rtol=2e-6, atol=2e-6)
    for y16 in (a, b, c):
        assert y16.dtype == torch.float16
        assert fp16_ulps(y16, y_ref.detach().half()).max() <= 1

    # gradients: every consumer gets its own grad; they are summed in fp32
    g32 = torch.randn(shape, device=DEVICE)
    g16 = [torch.randn(shape, device=DEVICE, dtype=torch.float16) for _ in range(3)]
    gs = torch.randn(shape, device=DEVICE) if with_delta else None
    outputs = list(outs)
    grads = ([gs] if with_delta else []) + [g32] + g16
    torch.autograd.backward(outputs, grads)
    dx, ddelta = x.grad.clone(), (delta.grad.clone() if with_delta else None)
    x.grad = None
    if with_delta:
        delta.grad = None
    g_total = g32 + sum(g.float() for g in g16)
    torch.autograd.backward([y_ref] + ([s_ref] if with_delta else []),
                            [g_total] + ([gs] if with_delta else []))
    report("rmsnorm dx", dx, x.grad)
    torch.testing.assert_close(dx, x.grad, rtol=1e-4, atol=1e-4)
    if with_delta:
        # the fp16 gradient of the sub-block output is the kernel's fp32 dx rounded once (as
        # autograd's cast does in base Soup), and as close to the reference as dx plus half an
        # fp16 ulp; an ulp count alone is meaningless where dx cancels to ~0
        assert ddelta.dtype == torch.float16
        assert torch.equal(ddelta, dx.half())
        torch.testing.assert_close(ddelta.float(), x.grad, rtol=1e-3, atol=1e-4)


# ---------------------------------------------------------------- RoPE

def rope_reference(q32, k32, cos, sin, n_q, n_k, head_dim):
    from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

    b, t = q32.shape[:2]
    q = q32.view(b, t, n_q, head_dim).transpose(1, 2)
    k = k32.view(b, t, n_k, head_dim).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    return q.transpose(1, 2).reshape(b, t, -1), k.transpose(1, 2).reshape(b, t, -1)


ROPE_SHAPES = [(4, 512, 12, 2, 128), (2, 33, 3, 1, 64)] if ON_GPU else [(2, 5, 3, 1, 32)]


def _angles(batch, seq, head_dim, per_row):
    inv_freq = 1.0 / (1e6 ** (torch.arange(0, head_dim, 2, device=DEVICE).float() / head_dim))
    pos = torch.arange(seq, device=DEVICE).float()[None].expand(batch if per_row else 1, seq)
    if per_row:
        pos = pos + torch.arange(batch, device=DEVICE).float()[:, None] * 7
    freqs = pos[..., None] * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


@pytest.mark.parametrize("shape", ROPE_SHAPES)
@pytest.mark.parametrize("per_row", [False, True])
def test_rope_matches_transformers(shape, per_row):
    from solution.kernels.rope import qk_rope

    batch, seq, n_q, n_k, head_dim = shape
    torch.manual_seed(0)
    mk = lambda n: torch.randn(batch, seq, n * head_dim, device=DEVICE,  # noqa: E731
                               dtype=torch.float16).requires_grad_()
    q, q_add, k = mk(n_q), mk(n_q), mk(n_k)
    cos, sin = _angles(batch, seq, head_dim, per_row)
    q_out, k_out = qk_rope(q, q_add, k, None, cos, sin, n_q, n_k, head_dim)
    q_ref, k_ref = rope_reference(q.float() + q_add.float(), k.float(), cos, sin, n_q, n_k,
                                  head_dim)
    report("rope q", q_out, q_ref)
    assert torch.equal(q_out, q_ref.half()) and torch.equal(k_out, k_ref.half())

    gq = torch.randn_like(q_out)
    gk = torch.randn_like(k_out)
    torch.autograd.backward([q_out, k_out], [gq, gk])
    dq, dq_add, dk = q.grad.clone(), q_add.grad.clone(), k.grad.clone()
    q.grad = q_add.grad = k.grad = None
    torch.autograd.backward([q_ref.half(), k_ref.half()], [gq, gk])
    report("rope dq", dq, q.grad)
    assert torch.equal(dq, q.grad) and torch.equal(dq_add, q_add.grad)
    assert torch.equal(dk, k.grad)


# ---------------------------------------------------------------- cross-entropy

def soup_row_losses(logits, labels):
    """soup_cli.trainer.rewind_hf.row_losses (v0.77.0), on fp32 logits as base Soup sees them."""
    out = []
    for i in range(labels.size(0)):
        targets = labels[i, 1:]
        ce = torch.nn.functional.cross_entropy(logits[i, :-1].float(), targets, reduction="none",
                                               ignore_index=-100)
        mask = (targets != -100).float()
        out.append(float((ce * mask).sum() / mask.sum().clamp(min=1.0)))
    return out


CE_SHAPES = [(4, 512, 151936), (3, 37, 1001)] if ON_GPU else [(2, 9, 1001), (1, 4, 4096)]


@pytest.mark.parametrize("shape", CE_SHAPES)
@pytest.mark.parametrize("with_count", [True, False])
def test_cross_entropy_matches_transformers(shape, with_count):
    from transformers.loss.loss_utils import ForCausalLMLoss

    from solution.kernels.cross_entropy import causal_lm_cross_entropy

    batch, seq, vocab = shape
    torch.manual_seed(0)
    logits = (torch.randn(batch, seq, vocab, device=DEVICE) * 4).half().requires_grad_()
    labels = torch.randint(0, vocab, (batch, seq), device=DEVICE)
    labels[:, : seq // 3] = -100  # the prompt is not supervised
    labels[-1, -2:] = -100        # padding
    count = (labels[..., 1:] != -100).sum() if with_count else None

    loss, token_loss, entropy, argmax = causal_lm_cross_entropy(logits, labels, count)
    ref = ForCausalLMLoss(logits, labels, vocab, num_items_in_batch=count)
    assert torch.equal(argmax.long(), logits.detach().argmax(-1).reshape(-1))
    report("ce loss", loss.detach(), ref.detach())
    torch.testing.assert_close(loss, ref, rtol=1e-5, atol=1e-6)

    with torch.no_grad():
        logp = torch.log_softmax(logits.float(), dim=-1)
        ent_ref = -(logp.exp() * logp).sum(-1).reshape(-1)
    report("entropy", entropy, ent_ref)
    torch.testing.assert_close(entropy, ent_ref, rtol=1e-4, atol=1e-4)
    rows = token_loss.view(batch, seq)[:, :-1]
    mask = (labels[:, 1:] != -100).float()
    mine = ((rows * mask).sum(1) / mask.sum(1).clamp(min=1)).tolist()
    for a, b in zip(mine, soup_row_losses(logits.detach(), labels)):
        assert abs(a - b) <= 1e-5 * max(1.0, abs(b))

    grad_scale = torch.tensor(1024.0, device=DEVICE)  # like the fp16 GradScaler
    (loss * grad_scale).backward()
    mine_grad = logits.grad.clone()
    logits.grad = None
    (ForCausalLMLoss(logits, labels, vocab, num_items_in_batch=count) * grad_scale).backward()
    report("ce grad", mine_grad, logits.grad)
    assert fp16_ulps(mine_grad, logits.grad).max() <= 2

    # in-place gradient: written over a copy of the logits, which is then the gradient
    copy = logits.detach().clone().requires_grad_()
    head = copy * 1  # a non-leaf, like the lm_head output
    loss2 = causal_lm_cross_entropy(head, labels, count, inplace_grad=True)[0]
    (loss2 * grad_scale).backward()
    assert torch.equal(copy.grad, mine_grad)


# ---------------------------------------------------------------- NF4

def nf4_reference(packed, qabsmax, absmax_code, absmax_scale, offset, lut, shape, qblock, qblock2):
    """The bitsandbytes NF4 + double-quant decoding, written in PyTorch."""
    absmax = absmax_code[qabsmax.long()] * absmax_scale.repeat_interleave(qblock2)[:qabsmax.numel()]
    absmax = absmax + offset
    hi, lo = (packed >> 4).long(), (packed & 0xF).long()
    codes = torch.stack([hi, lo], dim=-1).reshape(-1)
    n = shape[0] * shape[1]
    values = lut[codes[:n]] * absmax.repeat_interleave(qblock)[:n]
    return values.half().view(shape)


@pytest.mark.parametrize("shape", [(256, 1536), (192, 320)])
def test_nf4_kernel_matches_reference_decoding(shape):
    from types import SimpleNamespace

    from solution.kernels.nf4 import dequantize_nf4

    torch.manual_seed(0)
    n = shape[0] * shape[1]
    packed = torch.randint(0, 256, (n // 2, 1), device=DEVICE, dtype=torch.uint8)
    qabsmax = torch.randint(0, 256, (n // 64,), device=DEVICE, dtype=torch.uint8)
    absmax_code = torch.sort(torch.rand(256, device=DEVICE) * 2 - 1).values
    absmax_scale = torch.rand(triton_cdiv(n // 64, 256), device=DEVICE) * 0.1
    offset = torch.tensor(0.03, device=DEVICE)
    lut = torch.sort(torch.rand(16, device=DEVICE) * 2 - 1).values
    state2 = SimpleNamespace(absmax=absmax_scale, code=absmax_code, blocksize=256)
    qs = SimpleNamespace(shape=torch.Size(shape), dtype=torch.float16, quant_type="nf4",
                         blocksize=64, nested=True, absmax=qabsmax, offset=offset, code=lut,
                         state2=state2)
    out = dequantize_nf4(packed, qs)
    ref = nf4_reference(packed.view(-1), qabsmax, absmax_code, absmax_scale, offset, lut, shape,
                        64, 256)
    report("nf4", out, ref)
    assert torch.equal(out, ref)


def triton_cdiv(a, b):
    return (a + b - 1) // b


@pytest.mark.skipif(not ON_GPU, reason="bitsandbytes needs a CUDA GPU")
@pytest.mark.parametrize("shape", [(1536, 1536), (256, 1536), (8960, 1536), (1536, 8960)])
@pytest.mark.parametrize("nested", [True, False])
def test_nf4_matches_bitsandbytes(shape, nested):
    bnb_functional = pytest.importorskip("bitsandbytes.functional")
    from solution.kernels.nf4 import can_dequantize, dequantize_nf4

    torch.manual_seed(0)
    weight = torch.randn(shape, device="cuda", dtype=torch.float16) * 0.02
    packed, qs = bnb_functional.quantize_4bit(weight, blocksize=64, compress_statistics=nested,
                                              quant_type="nf4")
    assert can_dequantize(qs)
    ref = bnb_functional.dequantize_4bit(packed, qs)
    out = dequantize_nf4(packed, qs)
    report("nf4 vs bitsandbytes", out, ref)
    assert torch.equal(out, ref)


@pytest.mark.skipif(not ON_GPU, reason="bitsandbytes needs a CUDA GPU")
def test_nf4_linear_matches_bitsandbytes_matmul():
    bnb = pytest.importorskip("bitsandbytes")
    from solution.patches.bnb import NF4Linear

    torch.manual_seed(0)
    weight = torch.randn(1536, 1536, device="cuda", dtype=torch.float16) * 0.02
    packed, qs = bnb.functional.quantize_4bit(weight, blocksize=64, compress_statistics=True,
                                              quant_type="nf4")
    bias = torch.randn(1536, device="cuda", dtype=torch.float16)
    x = torch.randn(4, 512, 1536, device="cuda", dtype=torch.float16, requires_grad=True)
    out = NF4Linear.apply(x, packed, qs, bias)
    w16 = bnb.functional.dequantize_4bit(packed, qs)
    ref_x = x.detach().requires_grad_()
    ref = torch.nn.functional.linear(ref_x, w16, bias)
    assert torch.equal(out, ref)
    g = torch.randn_like(out)
    out.backward(g)
    ref.backward(g)
    assert torch.equal(x.grad, ref_x.grad)


# ---------------------------------------------------------------- cast

def test_cast_matches_half():
    from solution.kernels.cast import to_fp16

    x = torch.randn(1000, 77, device=DEVICE) * 1e4
    assert torch.equal(to_fp16(x), x.half())


# ---------------------------------------------------------------- lm_head

@pytest.mark.parametrize("shape", [(1, 512, 1536, 151936)] if ON_GPU else [(2, 7, 64, 1003)])
def test_lm_head_matches_autocast_linear(shape):
    from solution.patches.qwen2 import Fp16LMHead

    batch, seq, hidden, vocab = shape
    torch.manual_seed(0)
    h = torch.randn(batch, seq, hidden, device=DEVICE, requires_grad=True)
    w = torch.randn(vocab, hidden, device=DEVICE) * 0.02
    out = Fp16LMHead.apply(h, w)
    ref = torch.nn.functional.linear(h.half(), w.half())  # what autocast computes in base Soup
    report("lm_head logits", out, ref)
    torch.testing.assert_close(out.float(), ref.float(), rtol=2e-3, atol=2e-3)
    g = torch.randn_like(out)
    out.backward(g)
    mine = h.grad.clone()
    h.grad = None
    ref.backward(g)
    report("lm_head grad", mine, h.grad)
    torch.testing.assert_close(mine, h.grad, rtol=1e-2, atol=1e-2 * h.grad.abs().max().item())
