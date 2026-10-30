"""The training forward of Qwen2ForCausalLM on the real tokens only (padding removed in the batch).

TRL's collator pads every batch to its longest row: on the public rows ~43% of the [4, L] tokens
are padding, and base Soup runs every projection, norm, MLP and the 151,936-wide lm_head on them.
The rules allow removing padding inside a batch in our own code. Here the decoder runs on the
packed [N_real, 1536] rows:

- embedding, every norm, projection, LoRA, RoPE, MLP and the lm_head see only real tokens;
- attention runs per row on that row's tokens with a causal mask, which is exactly what the
  padded batch computes for its real tokens (right or left padding: a real token never attends to
  a pad, and positions keep the values base Soup gives them);
- the LoRA dropout masks are drawn on the padded [B, L, 1536] shape with the same RNG calls in the
  same order as peft (q_proj then v_proj, layer by layer), so every real token gets the very mask
  it gets in base Soup; only the keep-mask of the real rows is kept (1 byte per value);
- the per-token loss, entropy and argmax come back in the padded [B * L] layout (zero at pads)
  for Soup's metrics and rewind log, which only read them where the mask / labels say.

Values match the padded path up to the summation order inside cuBLAS / SDPA for the smaller
shapes. Anything unexpected (no attention mask, holes inside a row, KV cache, hooks, sliding
window, other attention implementations) returns None and the padded path runs.
"""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from ..kernels.cross_entropy import FusedCausalLMCrossEntropy, FusedHeadCrossEntropy
from ..kernels.rmsnorm import fused_add_rmsnorm
from ..kernels.rope import qk_rope
from ..swiglu import swiglu
from . import metrics, qwen2
from .storage import Fp16StorageEmbedding


class KeepMask(torch.autograd.Function):
    """x * keep * scale with a bool keep-mask: nn.Dropout's forward and backward for a mask drawn
    elsewhere. Both directions compute `value * scale` or 0, as the fused dropout kernel does."""

    @staticmethod
    def forward(ctx, x, keep, scale):
        ctx.save_for_backward(keep)
        ctx.scale = scale
        return torch.where(keep, x * scale, 0.0)

    @staticmethod
    def backward(ctx, grad):
        (keep,) = ctx.saved_tensors
        return torch.where(keep, grad * ctx.scale, 0.0), None, None


class Packing:
    """Where the real tokens of a [B, L] batch are: flat indices, per-row offsets and lengths."""

    def __init__(self, attention_mask):
        mask = attention_mask.bool()
        batch, seq = mask.shape
        lens = mask.sum(1)
        first = mask.int().argmax(1)
        pos = torch.arange(seq, device=mask.device)
        expected = (pos[None] >= first[:, None]) & (pos[None] < (first + lens)[:, None])
        holes = (expected != mask).sum().reshape(1).to(lens.dtype)
        stats = torch.cat([lens, first, holes]).tolist()  # the one host sync of the packed step
        # right padding only (TRL's collator): every row starts at position 0
        self.ok = stats[-1] == 0 and sum(stats[:batch]) > 0 and not any(stats[batch:2 * batch])
        stats = [stats[:batch], stats[batch:2 * batch]]
        self.batch, self.seq = batch, seq
        self.lens, self.firsts = stats[0], stats[1]
        self.index = mask.reshape(-1).nonzero().squeeze(1)
        self.n = int(sum(self.lens))

    def gather(self, tensor):
        """[B, L, ...] -> [N, ...] (real tokens, row-major)."""
        return tensor.reshape(self.batch * self.seq, *tensor.shape[2:]).index_select(0, self.index)

    def scatter(self, values, fill=0):
        """[N] -> [B * L], `fill` at the pads."""
        out = torch.full((self.batch * self.seq,), fill, dtype=values.dtype, device=values.device)
        return out.index_copy_(0, self.index, values)

    def rows(self):
        start = 0
        for length in self.lens:
            yield start, length
            start += length


def _dropout_keep(dropout, packing, hidden, device):
    """nn.Dropout of the padded [B, L, H] fp32 activation, reduced to the real rows' keep-mask.
    Dropping a tensor of ones of the same shape, dtype and device draws the same mask with the
    same RNG offsets as dropping the activation itself."""
    ones = torch.ones((packing.batch, packing.seq, hidden), dtype=torch.float32, device=device)
    return packing.gather(dropout(ones) != 0)


def _project(module, kind, x16, x32, packing):
    if kind != "lora":
        return module(x16), None
    name = module.active_adapters[0]
    dropout = module.lora_dropout[name]
    x = x32
    if isinstance(dropout, nn.Dropout) and dropout.training and dropout.p > 0:
        keep = _dropout_keep(dropout, packing, x32.shape[-1], x32.device)
        x = KeepMask.apply(x32, keep, 1.0 / (1.0 - dropout.p))
    lora = module.lora_B[name](module.lora_A[name](x))
    return module.base_layer(x16), lora * module.scaling[name]


def _attention(attn, q, k, v, packing):
    """Causal attention of each row on its own tokens. q: [N, nq * d], k / v: [N, nk * d] fp16."""
    from transformers.models.qwen2.modeling_qwen2 import repeat_kv

    d = attn.head_dim
    groups = attn.num_key_value_groups
    outs = []
    for start, length in packing.rows():
        qi = q[start:start + length].view(1, length, -1, d).transpose(1, 2)
        ki = repeat_kv(k[start:start + length].view(1, length, -1, d).transpose(1, 2), groups)
        vi = repeat_kv(v[start:start + length].view(1, length, -1, d).transpose(1, 2), groups)
        o = torch.nn.functional.scaled_dot_product_attention(
            qi, ki, vi, dropout_p=0.0, scale=attn.scaling, is_causal=length > 1)
        outs.append(o.transpose(1, 2).reshape(length, -1))
    return torch.cat(outs) if len(outs) > 1 else outs[0].contiguous()


def _layer(layer, hidden, cos, sin, kinds, packing):
    attn, mlp = layer.self_attn, layer.mlp
    norm = layer.input_layernorm
    need32 = "lora" in kinds
    outs = fused_add_rmsnorm(hidden, None, norm.weight, norm.variance_epsilon, write32=need32,
                             n_out16=3)
    x32 = outs[0] if need32 else None
    xq, xk, xv = outs[-3:]
    q, q_add = _project(attn.q_proj, kinds[0], xq, x32, packing)
    k, k_add = _project(attn.k_proj, kinds[1], xk, x32, packing)
    v, v_add = _project(attn.v_proj, kinds[2], xv, x32, packing)
    if v_add is not None:
        v = v + v_add
    d = attn.head_dim
    q, k = qk_rope(q[None], None if q_add is None else q_add[None], k[None],
                   None if k_add is None else k_add[None], cos, sin, q.shape[-1] // d,
                   k.shape[-1] // d, d)
    attn_output = attn.o_proj(_attention(attn, q[0], k[0], v, packing))
    norm = layer.post_attention_layernorm
    residual, xg, xu = fused_add_rmsnorm(hidden, attn_output, norm.weight, norm.variance_epsilon,
                                         write32=False, n_out16=2)
    return residual + mlp.down_proj(swiglu(mlp.gate_proj(xg), mlp.up_proj(xu)))


ACT_BUDGET_MIB = 100000  # activations kept for backward by the decoder layers, at most


def _layers_to_recompute(config, n_layers, n_tokens):
    """How many decoder layers keep only their input (and run their forward again in backward)
    so that the activations all layers keep for backward stay under ACT_BUDGET_MIB.

    Bytes kept per token by one layer of this path: fp32 residual inputs of the two norms (2 x 4H),
    LoRA dropout keep-mask + fp16 lora_A input (3H per adapted projection, q and v), SDPA's q,
    repeated k / v and output (4 x 2H), the SwiGLU inputs gate and up (2 x 2I); a recomputed layer
    keeps its fp32 input (4H). The peak of the run comes from the step with the most real tokens,
    so short batches recompute nothing and long ones only what the budget needs."""
    h, i = config.hidden_size, config.intermediate_size
    full, kept = 22 * h + 4 * i, 4 * h
    excess = n_tokens * n_layers * full - ACT_BUDGET_MIB * 2**20
    if excess <= 0:
        return 0
    return min(n_layers, -(-excess // (n_tokens * (full - kept))))


def _plan(model, input_ids, attention_mask, kwargs):
    """Per-layer projection kinds when the packed path applies, else None."""
    inner = model.model
    if input_ids is None or not qwen2._on_device(input_ids) or attention_mask is None or \
            attention_mask.dim() != 2 or \
            attention_mask.shape != input_ids.shape or kwargs.get("inputs_embeds") is not None:
        return None
    if kwargs.get("output_hidden_states") or kwargs.get("output_attentions") or \
            kwargs.get("past_key_values") is not None or kwargs.get("use_cache"):
        return None
    config = inner.config
    if getattr(config, "_attn_implementation", None) != "sdpa" or \
            any(t != "full_attention" for t in config.layer_types[:config.num_hidden_layers]):
        return None
    embed = inner.embed_tokens
    if type(embed) not in (nn.Embedding, Fp16StorageEmbedding) or embed.weight.requires_grad or \
            not qwen2._no_hooks(inner, embed, inner.norm, inner.rotary_emb) or \
            inner.norm.weight.dtype != torch.float32 or inner.norm.weight.requires_grad:
        return None
    if qwen2._global_hooks() or not qwen2._fp16_autocast(input_ids.device.type):
        return None
    plans = []
    for layer in inner.layers[:config.num_hidden_layers]:
        attn, mlp = layer.self_attn, layer.mlp
        norms = (layer.input_layernorm, layer.post_attention_layernorm)
        if not qwen2._no_hooks(layer, attn, mlp, *norms) or attn.training and attn.attention_dropout:
            return None
        if any(n.weight.dtype != torch.float32 or n.weight.requires_grad for n in norms):
            return None
        if getattr(mlp.config, "hidden_act", None) != "silu" or attn.sliding_window:
            return None
        d = attn.head_dim
        if d % 2 or d & (d - 1):
            return None
        kinds = tuple(qwen2._projection_kind(m) for m in (attn.q_proj, attn.k_proj, attn.v_proj))
        if None in kinds or not all(qwen2._linear_kind(m) for m in (mlp.gate_proj, mlp.up_proj,
                                                                     mlp.down_proj)):
            return None
        plans.append(kinds)
    return plans


def packed_loss(model, input_ids, attention_mask, position_ids, labels, kwargs):
    """(loss, token_loss, entropy, argmax) of the training step on the real tokens, the last
    three in the padded [B * L] layout; None when the packed path does not apply."""
    plans = _plan(model, input_ids, attention_mask, kwargs)
    if plans is None:
        return None
    packing = Packing(attention_mask)
    if not packing.ok:
        return None
    inner = model.model
    if position_ids is None:
        position_ids = torch.arange(packing.seq, device=input_ids.device)[None]
    position_ids = position_ids.expand(packing.batch, packing.seq)
    ids = packing.gather(input_ids)
    hidden = inner.embed_tokens(ids)
    cos, sin = inner.rotary_emb(hidden[None], packing.gather(position_ids)[None])
    recompute = _layers_to_recompute(inner.config, len(plans), packing.n)
    for i, (layer, kinds) in enumerate(zip(inner.layers, plans)):
        if i < recompute and torch.is_grad_enabled():
            hidden = checkpoint(_layer, layer, hidden, cos, sin, kinds, packing,
                                use_reentrant=False, preserve_rng_state=True)
        else:
            hidden = _layer(layer, hidden, cos, sin, kinds, packing)
    norm = inner.norm
    hidden = fused_add_rmsnorm(hidden, None, norm.weight, norm.variance_epsilon)[0]

    ignore_index = kwargs.get("ignore_index", -100)
    weight = model.lm_head.weight
    shift = torch.nn.functional.pad(labels, (0, 1), value=ignore_index)[..., 1:]
    shift = packing.gather(shift.to(hidden.device))
    denom = kwargs.get("num_items_in_batch")
    if torch.is_tensor(denom):
        denom = denom.to(hidden.device)
    expected = metrics.expected_grad()
    if qwen2.FUSED_HEAD and weight.dtype == torch.float16 and expected is not None:
        loss, token_loss, entropy, argmax = FusedHeadCrossEntropy.apply(
            hidden, weight, shift, denom, ignore_index, expected)
    else:
        logits = qwen2.Fp16LMHead.apply(hidden, weight)
        loss, token_loss, entropy, argmax = FusedCausalLMCrossEntropy.apply(
            logits, shift, denom, ignore_index, True)
    return loss, packing.scatter(token_loss), packing.scatter(entropy), packing.scatter(argmax)
