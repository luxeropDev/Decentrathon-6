"""The frozen tied embedding / lm_head weight stored in fp16 instead of fp32, losslessly.

On a T4 Soup loads the checkpoint in fp16 (`resolve_frozen_base_load_dtype`: no bf16 storage on
pre-Ampere cards) and `prepare_model_for_kbit_training` then upcasts the tied 151,936 x 1536
embedding to fp32: 933 MB holding values that are all exactly fp16. Every training step base Soup
casts it back to fp16 for the lm_head matmul under autocast.

`compact_tied_embedding` checks that every value round-trips through fp16 bit for bit and only then
stores the weight (the same Parameter, still tied) in fp16, -467 MB for the whole run. The two
modules that read it switch to subclasses that compute what the fp32 weight gives:
- the embedding returns the fp32 rows (an fp16 value widened to fp32 is the stored fp32 value);
- the lm_head runs on the fp16 weight under fp16 autocast (autocast would cast the fp32 weight to
  exactly this fp16 copy) and on an fp32 copy without autocast.
"""

import torch
from torch import nn
from torch.nn import functional as F

from ..kernels.cast import to_fp16

CHECK_ROWS = 8192  # rows per block of the bit-exact check: 8,192 x 1536 fp32 = 50 MB


class Fp16StorageEmbedding(nn.Embedding):
    def forward(self, input):
        out = F.embedding(input, self.weight, self.padding_idx, self.max_norm, self.norm_type,
                          self.scale_grad_by_freq, self.sparse)
        return out.float()


class Fp16StorageLinear(nn.Linear):
    def forward(self, input):
        device = input.device.type
        if torch.is_autocast_enabled(device) and torch.get_autocast_dtype(device) == torch.float16:
            return F.linear(input, self.weight, self.bias)
        return F.linear(input, self.weight.to(input.dtype), self.bias)


def compact_tied_embedding(model):
    """Store the tied fp32 embedding of a causal LM in fp16 when that is exact; True if it is
    (or already was) stored that way."""
    head = getattr(model, "lm_head", None)
    embed = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    if type(head) is Fp16StorageLinear and type(embed) is Fp16StorageEmbedding:
        return True
    if type(head) is not nn.Linear or type(embed) is not nn.Embedding or head.bias is not None:
        return False
    weight = head.weight
    if embed.weight is not weight or weight.dtype != torch.float32 or weight.requires_grad or \
            embed.max_norm is not None or embed.sparse:
        return False
    with torch.no_grad():
        w16 = to_fp16(weight)
        # bit-exact check in row blocks: a full fp32 copy of w16 (891 MB) next to the fp32 weight
        # and w16 was the peak of the whole run
        rows = CHECK_ROWS
        for lo in range(0, weight.shape[0], rows):
            if not torch.equal(w16[lo:lo + rows].float(), weight[lo:lo + rows]):
                return False
        weight.data = w16
    # The fp32 weight (891 MB) is free now; hand the allocator's cached blocks back once, as
    # prepare_model_for_kbit_training does after its own casts, so training does not carve its
    # tensors out of that region (it showed up as ~350 MB of reserved-but-unallocated memory
    # at the training peak).
    if weight.is_cuda:
        torch.cuda.empty_cache()
    head.__class__ = Fp16StorageLinear
    embed.__class__ = Fp16StorageEmbedding
    return True
