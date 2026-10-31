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
        self.ones = None  # the [B, L, H] fp32 ones the dropout masks are drawn on (CUDA)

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
    same RNG offsets as dropping the activation itself. On CUDA, nn.Dropout in training runs
    aten::native_dropout (the fused kernel, for 0 < p < 1), which also returns that keep-mask:
    called directly on one ones tensor per step, it gives the same mask from the same RNG draw
    without the fill, the scaled output and the comparison."""
    shape = (packing.batch, packing.seq, hidden)
    if torch.device(device).type == "cuda" and 0.0 < dropout.p < 1.0:
        if packing.ones is None or packing.ones.shape != shape:
            packing.ones = torch.ones(shape, dtype=torch.float32, device=device)
        return packing.gather(torch.native_dropout(packing.ones, dropout.p, True)[1])
    ones = torch.ones(shape, dtype=torch.float32, device=device)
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


class RowAttention(torch.autograd.Function):
    """Causal GQA attention of each packed row on its own tokens with the kernels SDPA runs on the
    T4 (memory-efficient attention, aten._scaled_dot_product_efficient_attention), keeping for
    backward q, the un-repeated k / v, the output and the log-sum-exp instead of SDPA's repeated
    k / v. Backward repeats k / v again per row, calls the same backward kernel and sums the
    repeated heads' gradients, as autograd does through repeat_kv's expand."""

    @staticmethod
    def forward(ctx, q, k, v, lens, d, groups, scale):
        ops = torch.ops.aten
        out = torch.empty_like(q)
        stats, start = [], 0
        for length in lens:
            qi, ki, vi = _row_views(q, k, v, start, length, d, groups)
            o, lse, seed, offset = ops._scaled_dot_product_efficient_attention(
                qi, ki, vi, None, True, 0.0, length > 1, scale=scale)
            out[start:start + length].view(1, length, -1, d).copy_(o.transpose(1, 2))
            stats += [lse, seed, offset]
            start += length
        ctx.save_for_backward(q, k, v, out, *stats)
        ctx.meta = (lens, d, groups, scale)
        return out

    @staticmethod
    def backward(ctx, grad):
        q, k, v, out, *stats = ctx.saved_tensors
        lens, d, groups, scale = ctx.meta
        grad = grad.contiguous()
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        start = 0
        for i, length in enumerate(lens):
            qi, ki, vi = _row_views(q, k, v, start, length, d, groups)
            oi = out[start:start + length].view(1, length, -1, d).transpose(1, 2)
            gi = grad[start:start + length].view(1, length, -1, d).transpose(1, 2)
            lse, seed, offset = stats[3 * i:3 * i + 3]
            gq, gk, gv, _ = torch.ops.aten._scaled_dot_product_efficient_attention_backward(
                gi, qi, ki, vi, None, oi, lse, seed, offset, 0.0, [True, True, True, False],
                length > 1, scale=scale)
            dq[start:start + length].view(1, length, -1, d).copy_(gq.transpose(1, 2))
            for full, part in ((dk, gk), (dv, gv)):
                part = part.reshape(1, -1, groups, length, d).sum(2)  # repeat_kv's backward
                full[start:start + length].view(1, length, -1, d).copy_(part.transpose(1, 2))
            start += length
        return dq, dk, dv, None, None, None, None


def _row_views(q, k, v, start, length, d, groups):
    from transformers.models.qwen2.modeling_qwen2 import repeat_kv

    qi = q[start:start + length].view(1, length, -1, d).transpose(1, 2)
    ki = repeat_kv(k[start:start + length].view(1, length, -1, d).transpose(1, 2), groups)
    vi = repeat_kv(v[start:start + length].view(1, length, -1, d).transpose(1, 2), groups)
    return qi, ki, vi


def _attention(attn, q, k, v, packing):
    """Causal attention of each row on its own tokens. q: [N, nq * d], k / v: [N, nk * d] fp16."""
    from transformers.models.qwen2.modeling_qwen2 import repeat_kv

    d = attn.head_dim
    if ROW_ATTENTION and q.is_cuda and all(t.is_contiguous() for t in (q, k, v)):
        return RowAttention.apply(q, k, v, packing.lens, d, attn.num_key_value_groups,
                                  attn.scaling)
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


ACT_BUDGET_MIB = 1100  # activations kept for backward by the decoder layers, at most
ROW_ATTENTION = True  # RowAttention on CUDA (un-repeated k / v kept for backward)
OFFLOAD = True  # over the budget, offload the lowest layers' activations to pinned host memory
OFFLOAD_IN_FLIGHT = 2  # offloaded layers whose device -> host copies may still be running
OFFLOAD_MIN_BYTES = 1 << 18  # smaller saved tensors (rstd, lse, lora_B input) stay on the GPU
OFFLOAD_CPU = False  # offload on CPU tensors too (host copies are clones): exercises the wiring


class _Group:
    """The saved tensors of one offloaded layer."""

    __slots__ = ("index", "gpu", "versions", "host", "done", "loaded", "ready", "waited")

    def __init__(self, index):
        self.index, self.gpu, self.versions, self.host = index, [], [], None
        self.done = self.loaded = self.ready = None
        self.waited = False


class Offload:
    """Activation offloading for the packed decoder (our own code; the rules allow it, its time
    counts). Inside `layer(i)` every tensor autograd saves for backward goes through
    saved_tensors_hooks. In an offloaded layer the large ones are copied after the layer's forward
    to pinned host memory on a side stream (which first waits for the compute stream), and the GPU
    tensors are released once those copies are done (at most OFFLOAD_IN_FLIGHT layers behind, all
    of them by the end of the second layer above the offloaded ones, see `retire`). In backward the first unpack of layer i+1 (offloaded or not)
    starts the host -> device copy of layer i on the side stream, so it overlaps layer i+1's
    backward; layer i's backward makes the compute stream wait for that copy. The copies move
    bytes only: the values autograd gets back are the ones it saved.

    Memory safety: a forward copy reads a tensor the compute stream wrote before the side stream's
    wait; the tensor is released only after the host saw the copy's event. A backward copy
    writes into a tensor allocated on the compute stream, after the side stream waited for every
    compute-stream use of that memory enqueued before; the compute stream waits for the copy
    before reading it (or, if autograd never unpacks it, before it is freed at the end of
    backward). Pinned host blocks are recycled by PyTorch's host allocator only after the copies
    that use them are done. Saved-tensor hooks bypass autograd's in-place check, so an offloaded
    tensor's version counter is compared at pack time and at copy time.
    """

    def __init__(self, device, offloaded, skip):
        self.cuda = device.type == "cuda"
        self.stream = _side_stream(device) if self.cuda else None
        self.offloaded = offloaded
        self.skip = {id(t) for t in skip}
        self.groups = {}
        self.pending = []
        self.callback = False

    def layer(self, index):
        group = _Group(index) if index in self.offloaded else None
        if group is not None:
            self.groups[index] = group

        def pack(t):
            if group is None or id(t) in self.skip or not t.is_contiguous() or \
                    t.numel() * t.element_size() < OFFLOAD_MIN_BYTES or \
                    isinstance(t, nn.Parameter) or t.device.type != ("cuda" if self.cuda else "cpu"):
                return index, t
            group.gpu.append(t)
            group.versions.append(t._version)
            return group, len(group.gpu) - 1

        def unpack(packed):
            owner, item = packed
            if not self.callback:
                self.callback = True
                torch.autograd.Variable._execution_engine.queue_callback(self._release)
            if not isinstance(owner, int) and owner.loaded is None:
                self._load(owner)  # (not prefetched: the top offloaded layer when all are)
            below = self.groups.get((owner if isinstance(owner, int) else owner.index) - 1)
            if below is not None and below.loaded is None:
                self._load(below)
            if isinstance(owner, int):
                return item
            if not owner.waited:
                if self.cuda:
                    torch.cuda.current_stream(owner.ready.device).wait_event(owner.ready)
                owner.waited = True
            t, owner.loaded[item] = owner.loaded[item], None
            return t

        return torch.autograd.graph.saved_tensors_hooks(pack, unpack), group

    def copy_out(self, group):
        """After the layer's forward: its saved tensors to host memory."""
        if group is None:
            self.retire(force=False)
            return
        for t, version in zip(group.gpu, group.versions):
            if t._version != version:
                raise RuntimeError("a tensor saved for backward was modified in place")
        if not group.gpu:
            group.host = []
            return
        if not self.cuda:
            group.host, group.gpu = [t.clone() for t in group.gpu], None
            return
        self.stream.wait_stream(torch.cuda.current_stream(self.stream.device))
        with torch.cuda.stream(self.stream):
            group.host = [torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
                          .copy_(t, non_blocking=True) for t in group.gpu]
            group.done = torch.cuda.Event()
            group.done.record(self.stream)
        self.pending.append(group)
        while len(self.pending) > OFFLOAD_IN_FLIGHT:
            self._retire(self.pending.pop(0))

    def retire(self, force=True):
        """Release the GPU tensors of the offloaded layers whose copies are done (all of them,
        waiting for the copies, when `force`)."""
        while self.pending and (force or self.pending[0].done.query()):
            self._retire(self.pending.pop(0))

    finish_forward = retire

    @staticmethod
    def _retire(group):
        group.done.synchronize()  # host waits for the copy; then the GPU tensors can go
        group.gpu = None

    def _load(self, group):
        if group.host is None:
            raise RuntimeError("Offload supports one backward per forward")
        if not self.cuda:
            group.loaded, group.host = list(group.host), None
            return
        # allocated on the compute stream (its pool, its order); the side stream writes them only
        # after every compute-stream use of that memory enqueued so far
        group.loaded = [torch.empty(h.shape, dtype=h.dtype, device=self.stream.device)
                        for h in group.host]
        self.stream.wait_stream(torch.cuda.current_stream(self.stream.device))
        with torch.cuda.stream(self.stream):
            for t, h in zip(group.loaded, group.host):
                t.copy_(h, non_blocking=True)
            group.ready = torch.cuda.Event()
            group.ready.record(self.stream)
        group.host = None

    def _release(self):
        """End of backward: anything loaded but never unpacked is dropped after the compute
        stream waited for its copy."""
        for group in self.groups.values():
            if group.loaded is not None and not group.waited and self.cuda:
                torch.cuda.current_stream(group.ready.device).wait_event(group.ready)
            group.loaded = group.host = group.gpu = None


_STREAMS = {}


def _side_stream(device):
    key = str(device)
    if key not in _STREAMS:
        _STREAMS[key] = torch.cuda.Stream(device)
    return _STREAMS[key]


def _layer_bytes(config, row_attention):
    """Bytes kept per token for backward by one decoder layer of this path: fp32 residual inputs
    of the two norms (2 x 4H), LoRA dropout keep-mask + fp16 lora_A input (3H per adapted
    projection, q and v), the SwiGLU inputs gate and up (2 x 2I), and attention's q and output
    (2 x 2H) with k / v un-repeated (RowAttention, 2 x 2 x kv width) or repeated by SDPA (2 x 2H)."""
    h, i = config.hidden_size, config.intermediate_size
    if row_attention:
        kv = config.num_key_value_heads * getattr(config, "head_dim", h // config.num_attention_heads)
        return 18 * h + 4 * kv + 4 * i
    return 22 * h + 4 * i


def _layers_over_budget(config, n_layers, n_tokens, kept_per_token, row_attention=False):
    """How many layers must not keep their activations on the GPU so that what all layers keep
    for backward stays under ACT_BUDGET_MIB (a layer that does not keep them still keeps
    `kept_per_token` bytes per token)."""
    full = _layer_bytes(config, row_attention)
    excess = n_tokens * n_layers * full - ACT_BUDGET_MIB * 2**20
    if excess <= 0:
        return 0
    return min(n_layers, -(-excess // (n_tokens * (full - kept_per_token))))


def _layers_to_recompute(config, n_layers, n_tokens, row_attention=False):
    """How many decoder layers keep only their input (and run their forward again in backward)
    so that the activations all layers keep for backward stay under ACT_BUDGET_MIB; a recomputed
    layer keeps its fp32 input (4H). The peak of the run comes from the step with the most real
    tokens, so short batches recompute nothing and long ones only what the budget needs."""
    return _layers_over_budget(config, n_layers, n_tokens, 4 * config.hidden_size, row_attention)


def _layers_to_offload(config, n_layers, n_tokens, row_attention=False):
    """How many of the lowest decoder layers send their activations to host memory (they keep
    almost nothing on the GPU) so that what all layers keep stays under ACT_BUDGET_MIB."""
    return _layers_over_budget(config, n_layers, n_tokens, 0, row_attention)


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
    row_attention = ROW_ATTENTION and hidden.is_cuda
    offload = recompute = 0
    if torch.is_grad_enabled():
        if OFFLOAD and (hidden.is_cuda or OFFLOAD_CPU):
            offload = _layers_to_offload(inner.config, len(plans), packing.n, row_attention)
        else:
            recompute = _layers_to_recompute(inner.config, len(plans), packing.n, row_attention)
    mover = Offload(hidden.device, range(offload), (cos, sin)) if offload else None
    for i, (layer, kinds) in enumerate(zip(inner.layers, plans)):
        if mover is not None and i <= offload:  # layer `offload` starts the first prefetch
            hooks, group = mover.layer(i)
            with hooks:
                hidden = _layer(layer, hidden, cos, sin, kinds, packing)
            mover.copy_out(group)
        elif mover is not None and i == offload + 1:
            hidden = _layer(layer, hidden, cos, sin, kinds, packing)
            mover.retire()  # (enqueued first, so the GPU has work while the host waits)
        elif i < recompute:
            hidden = checkpoint(_layer, layer, hidden, cos, sin, kinds, packing,
                                use_reentrant=False, preserve_rng_state=True)
        else:
            hidden = _layer(layer, hidden, cos, sin, kinds, packing)
    if mover is not None:
        mover.finish_forward()
    packing.ones = None  # not needed past the decoder (recomputed layers draw it again)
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
