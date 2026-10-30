"""Qwen2 decoder layer, RMSNorm and causal-LM head on our kernels (class patches).

The fast path of `Qwen2DecoderLayer.forward` keeps every projection in fp16, which is where base
Soup spends most of its element-wise time and activation memory: bitsandbytes returns each 4-bit
projection in its input dtype, and the RMSNorm output is fp32, so base Soup runs q/k/v and the
whole MLP (gate, up, silu, product: 4 x [tokens, 8960] fp32 tensors, three kept for backward) in
fp32 with casts around every matmul. All matmuls run in fp16 in both cases, so the values agree:

    base Soup                                   here
    x32 = rmsnorm(h)                            x32, xq, xk, xv = rmsnorm(h)   (fp16 copies)
    q = q_proj(x32) -> fp32 copy of fp16 GEMM    q = q_proj.base(xq) fp16, q_add = lora(x32)
    q += lora(x32); rope(q) fp32; SDPA casts    q, k = rope(q + q_add, k) in one kernel, fp16
    o = o_proj(attn) fp16; h2 = h + o            h2, xg, xu = rmsnorm(h + o)   (one kernel)
    silu(gate(x)) * up(x) in fp32                swiglu(gate(xg), up(xu)) in fp16 (example op)
    h2 + down(...) (fp32 copy of fp16 GEMM)      h2 + down(...) (fp16 GEMM result)

The LoRA branch gets the same fp32 input and the same dropout (same RNG calls, same order) as in
peft. Gradients reach each fp16 copy separately and are summed in fp32 by the norm backward, as
autograd sums them in base Soup. Anything unexpected (eval, no fp16 autocast, KV cache, hooks,
LoRA variants, other module types) runs the original forward.

`Qwen2ForCausalLM.forward`, in training with labels, casts the frozen fp32 tied embedding to
fp16 for the lm_head matmul without keeping the copy and computes the loss with the fused
cross-entropy kernel. Inside the trainer's compute_loss it hands the kernel's per-token loss,
entropy and argmax to the metrics and returns no logits (metrics.py).
"""

import torch
from torch import nn

from ..kernels.cast import to_fp16
from ..kernels.cross_entropy import causal_lm_cross_entropy
from ..kernels.rmsnorm import fused_add_rmsnorm
from ..kernels.rope import qk_rope
from ..swiglu import swiglu
from ..warmup import wait as warmup_done
from . import metrics
from .storage import Fp16StorageLinear, compact_tied_embedding

ORIGINALS = {}
_TYPES = {}
DEVICES = ("cuda",)  # the integration test adds "cpu" to run the same path in the interpreter


def _on_device(tensor):
    return tensor.device.type in DEVICES


def _fp16_autocast(device_type):
    return torch.is_autocast_enabled(device_type) and \
        torch.get_autocast_dtype(device_type) == torch.float16


def _no_hooks(*modules):
    for m in modules:
        if m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or \
                getattr(m, "_backward_pre_hooks", None):
            return False
    return True


def _global_hooks():
    mod = torch.nn.modules.module
    return any(getattr(mod, name, None) for name in (
        "_global_forward_hooks", "_global_forward_pre_hooks", "_global_backward_hooks",
        "_global_backward_pre_hooks"))


def _linear_kind(module):
    """True for a frozen projection (4-bit or plain nn.Linear) that returns, for fp16 input under
    fp16 autocast, the fp16 GEMM result it returns as fp32 for fp32 input. A Linear4bit whose
    compute dtype became fp32 (first called with fp32 input) still does: it casts the input to
    fp32, the GEMM runs in fp16 under autocast and the result comes back as fp16."""
    linear4bit = _TYPES.get("Linear4bit")
    if linear4bit is not None and isinstance(module, linear4bit):
        ok = getattr(module, "compute_dtype", None) in (None, torch.float16, torch.float32)
    else:
        ok = type(module) is nn.Linear
    return ok and not module.weight.requires_grad and _no_hooks(module)


def _projection_kind(module):
    """'plain', 'lora' (one vanilla LoRA adapter on a frozen projection) or None."""
    if _linear_kind(module):
        return "plain"
    lora_layer = _TYPES.get("LoraLayer")
    if lora_layer is None or not isinstance(module, lora_layer) or not _no_hooks(module):
        return None
    if module.merged or module.disable_adapters or len(module.active_adapters) != 1:
        return None
    name = module.active_adapters[0]
    if name not in module.lora_A or name in getattr(module, "lora_variant", {}):
        return None
    if not isinstance(module.lora_dropout[name], (nn.Dropout, nn.Identity)):
        return None
    base = getattr(module, "base_layer", None)
    return "lora" if base is not None and _linear_kind(base) else None


def _project(module, kind, x16, x32):
    """(fp16 projection, fp16 LoRA term or None), as peft's Linear4bit.forward computes them."""
    if kind == "lora":
        name = module.active_adapters[0]
        lora = module.lora_B[name](module.lora_A[name](module.lora_dropout[name](x32)))
        return module.base_layer(x16), lora * module.scaling[name]
    return module(x16), None


def _layer_plan(layer, hidden_states, past_key_values, position_embeddings, kwargs):
    if not (_on_device(hidden_states) and hidden_states.dtype == torch.float32
            and hidden_states.dim() == 3 and hidden_states.is_contiguous()):
        return None
    if past_key_values is not None or position_embeddings is None or \
            kwargs.get("output_attentions") or not _fp16_autocast(hidden_states.device.type) or \
            _global_hooks():
        return None
    attn, mlp = layer.self_attn, layer.mlp
    norms = (layer.input_layernorm, layer.post_attention_layernorm)
    if not _no_hooks(attn, mlp, *norms):
        return None
    for norm in norms:
        if norm.weight.dtype != torch.float32 or norm.weight.requires_grad:
            return None
    if getattr(mlp.config, "hidden_act", None) != "silu" or not hasattr(attn, "head_dim"):
        return None
    head_dim = attn.head_dim
    if head_dim % 2 or head_dim & (head_dim - 1):
        return None
    kinds = tuple(_projection_kind(m) for m in (attn.q_proj, attn.k_proj, attn.v_proj))
    if None in kinds or not all(_linear_kind(m) for m in (mlp.gate_proj, mlp.up_proj,
                                                           mlp.down_proj)):
        return None
    return kinds


def _layer_forward(self, hidden_states, attention_mask=None, position_ids=None,
                   past_key_values=None, use_cache=False, position_embeddings=None, **kwargs):
    warmup_done()
    kinds = _layer_plan(self, hidden_states, past_key_values, position_embeddings, kwargs)
    if kinds is None:
        return ORIGINALS["Qwen2DecoderLayer.forward"](
            self, hidden_states, attention_mask=attention_mask, position_ids=position_ids,
            past_key_values=past_key_values, use_cache=use_cache,
            position_embeddings=position_embeddings, **kwargs)
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.qwen2 import modeling_qwen2

    attn, mlp = self.self_attn, self.mlp
    norm = self.input_layernorm
    need32 = "lora" in kinds
    outs = fused_add_rmsnorm(hidden_states, None, norm.weight, norm.variance_epsilon,
                             write32=need32, n_out16=3)
    x32 = outs[0] if need32 else None
    xq, xk, xv = outs[-3:]
    q, q_add = _project(attn.q_proj, kinds[0], xq, x32)
    k, k_add = _project(attn.k_proj, kinds[1], xk, x32)
    v, v_add = _project(attn.v_proj, kinds[2], xv, x32)
    if v_add is not None:
        v = v + v_add  # fp32 sum rounded to fp16: the value SDPA receives in base Soup
    head_dim = attn.head_dim
    cos, sin = position_embeddings
    q, k = qk_rope(q, q_add, k, k_add, cos, sin, q.shape[-1] // head_dim,
                   k.shape[-1] // head_dim, head_dim)

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, head_dim)
    q = q.view(hidden_shape).transpose(1, 2)
    k = k.view(hidden_shape).transpose(1, 2)
    v = v.view(hidden_shape).transpose(1, 2)
    interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        attn.config._attn_implementation, modeling_qwen2.eager_attention_forward)
    attn_output, _ = interface(
        attn, q, k, v, attention_mask, dropout=0.0 if not attn.training else attn.attention_dropout,
        scaling=attn.scaling, sliding_window=attn.sliding_window, position_ids=position_ids,
        use_cache=use_cache, **kwargs)
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = attn.o_proj(attn_output)

    norm = self.post_attention_layernorm
    residual, xg, xu = fused_add_rmsnorm(hidden_states, attn_output, norm.weight,
                                         norm.variance_epsilon, write32=False, n_out16=2)
    return residual + mlp.down_proj(swiglu(mlp.gate_proj(xg), mlp.up_proj(xu)))


def _rmsnorm_forward(self, hidden_states):
    warmup_done()
    weight = self.weight
    if _on_device(hidden_states) and hidden_states.dtype == torch.float32 and \
            weight.dtype == torch.float32 and not weight.requires_grad:
        return fused_add_rmsnorm(hidden_states, None, weight, self.variance_epsilon)[0]
    return ORIGINALS["Qwen2RMSNorm.forward"](self, hidden_states)


PACKED = True  # training forward on the real tokens only (packed.py)
COMPACT_EMBEDDING = True  # tied fp32 embedding stored in fp16 when exact (storage.py)
FUSED_HEAD = True  # lm_head + cross-entropy in token chunks, no logits tensor (packed path)
HEAD_CHUNKS = 8  # vocabulary slices of the lm_head: 151,936 / 8 = 18,992 rows, 58 MB in fp16


class Fp16LMHead(torch.autograd.Function):
    """F.linear(hidden.half(), weight.half()) for a frozen fp32 weight, one vocabulary slice of
    the weight at a time: each slice is cast to fp16 right before its matmul and dropped after,
    in forward and again in backward, so at most 1/HEAD_CHUNKS of the fp16 weight copy (instead of
    all 467 MB of it) exists next to the logits at the peak of the step. The forward writes each
    slice's logits straight into its columns of the output; the backward sums the slices'
    contributions to the hidden-state gradient in fp32."""

    @staticmethod
    def forward(ctx, hidden, weight):
        ctx.save_for_backward(weight)
        ctx.hidden_dtype = hidden.dtype
        h16 = to_fp16(hidden).reshape(-1, hidden.shape[-1])
        vocab = weight.shape[0]
        if weight.dtype == torch.float16:  # stored in fp16 (storage.py): one GEMM, as autocast
            return torch.mm(h16, weight.t()).view(*hidden.shape[:-1], vocab)
        logits = torch.empty((h16.shape[0], vocab), dtype=torch.float16, device=hidden.device)
        for lo, hi in _slices(vocab):
            torch.mm(h16, to_fp16(weight[lo:hi]).t(), out=logits[:, lo:hi])
        return logits.view(*hidden.shape[:-1], vocab)

    @staticmethod
    def backward(ctx, grad_logits):
        (weight,) = ctx.saved_tensors
        g = grad_logits.to(torch.float16).reshape(-1, weight.shape[0])
        if weight.dtype == torch.float16:
            grad_hidden = torch.mm(g, weight)
        else:
            grad_hidden = torch.zeros((g.shape[0], weight.shape[1]), dtype=torch.float32,
                                      device=g.device)
            for lo, hi in _slices(weight.shape[0]):
                grad_hidden += torch.mm(g[:, lo:hi], to_fp16(weight[lo:hi]))
        return grad_hidden.view(*grad_logits.shape[:-1], -1).to(ctx.hidden_dtype), None


def _slices(vocab):
    step = -(-vocab // HEAD_CHUNKS)
    step += -step % 16  # keep every slice 16-row aligned
    return [(lo, min(lo + step, vocab)) for lo in range(0, vocab, step)]


def _head_fast(model, labels, logits_to_keep, kwargs):
    from transformers.loss.loss_utils import ForCausalLMLoss

    head = model.lm_head
    if not model.training or labels is None or logits_to_keep != 0 or \
            not _on_device(head.weight) or not _fp16_autocast(head.weight.device.type):
        return False
    if "shift_labels" in kwargs or kwargs.get("return_dict") is False or \
            not getattr(model.config, "return_dict", True):
        return False
    if type(head) not in (nn.Linear, Fp16StorageLinear) or head.bias is not None or \
            not _no_hooks(head) or head.weight.requires_grad:
        return False
    if head.weight.dtype != (torch.float16 if type(head) is Fp16StorageLinear else torch.float32):
        return False
    if model.loss_function is not ForCausalLMLoss:
        return False
    if COMPACT_EMBEDDING:
        compact_tied_embedding(model)
    return True


def _causal_lm_forward(self, input_ids=None, attention_mask=None, position_ids=None,
                       past_key_values=None, inputs_embeds=None, labels=None, use_cache=None,
                       logits_to_keep=0, **kwargs):
    warmup_done()
    if not _head_fast(self, labels, logits_to_keep, kwargs):
        return ORIGINALS["Qwen2ForCausalLM.forward"](
            self, input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
            past_key_values=past_key_values, inputs_embeds=inputs_embeds, labels=labels,
            use_cache=use_cache, logits_to_keep=logits_to_keep, **kwargs)
    from transformers.modeling_outputs import CausalLMOutputWithPast

    withhold = metrics.capturing()
    if withhold and PACKED:
        from .packed import packed_loss

        result = packed_loss(self, input_ids, attention_mask, position_ids, labels,
                             dict(kwargs, past_key_values=past_key_values,
                                  inputs_embeds=inputs_embeds, use_cache=use_cache))
        if result is not None:
            loss, token_loss, entropy, argmax = result
            metrics.record(metrics.make_step(token_loss, entropy, argmax, labels,
                                             kwargs.get("ignore_index", -100)))
            return CausalLMOutputWithPast(loss=loss, logits=None)

    outputs = self.model(input_ids=input_ids, attention_mask=attention_mask,
                         position_ids=position_ids, past_key_values=past_key_values,
                         inputs_embeds=inputs_embeds, use_cache=use_cache, **kwargs)
    logits = Fp16LMHead.apply(outputs.last_hidden_state, self.lm_head.weight)
    ignore_index = kwargs.get("ignore_index", -100)
    # Inside the trainer's compute_loss (metrics.capture) the metrics come from the kernel and
    # nobody reads the logits again: they are not returned and their buffer takes the gradient.
    loss, token_loss, entropy, argmax = causal_lm_cross_entropy(
        logits, labels, num_items_in_batch=kwargs.get("num_items_in_batch"),
        ignore_index=ignore_index, inplace_grad=withhold)
    if withhold:
        metrics.record(metrics.make_step(token_loss, entropy, argmax, labels, ignore_index))
        logits = None
    return CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=outputs.past_key_values,
                                  hidden_states=outputs.hidden_states,
                                  attentions=outputs.attentions)


def install():
    from transformers.models.qwen2 import modeling_qwen2

    try:
        import bitsandbytes

        _TYPES["Linear4bit"] = bitsandbytes.nn.Linear4bit
    except ImportError:
        pass
    try:
        from peft.tuners.lora import LoraLayer

        _TYPES["LoraLayer"] = LoraLayer
    except ImportError:
        pass
    targets = {
        "Qwen2DecoderLayer.forward": (modeling_qwen2.Qwen2DecoderLayer, _layer_forward),
        "Qwen2RMSNorm.forward": (modeling_qwen2.Qwen2RMSNorm, _rmsnorm_forward),
        "Qwen2ForCausalLM.forward": (modeling_qwen2.Qwen2ForCausalLM, _causal_lm_forward),
    }
    for name, (cls, fn) in targets.items():
        if name not in ORIGINALS:
            ORIGINALS[name] = cls.forward
        cls.forward = fn
    return list(targets)
