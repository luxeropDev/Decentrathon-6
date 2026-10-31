"""Our solution: fp16 data flow through Qwen2 with our own Triton kernels.

The harness imports this package and calls `apply()` once, in the same process as `soup train`,
before Soup builds the model and the trainer.

Our `@triton.jit` kernels (solution/kernels/):
- rmsnorm.py        `rmsnorm_fwd_kernel`, `rmsnorm_bwd_kernel`: residual add + RMSNorm with
                    fp32 and several fp16 outputs;
- rope.py           `qk_rope_kernel`: LoRA add + rotary embedding + fp16 cast of q and k
                    (forward, and backward with inverse=1);
- cross_entropy.py  `ce_fwd_kernel`, `ce_bwd_kernel`: loss, log-sum-exp and entropy straight from
                    the fp16 logits;
- nf4.py            `nf4_dequant_kernel`: double-quantized NF4 weight to fp16 in one pass;
- cast.py           `cast_fp16_kernel`: fp16 copy of the frozen tied embedding for the lm_head.

The patches that route Soup's training step through them are in solution/patches/. The SwiGLU
example kernel of the starter kit (swiglu.py) still runs the MLP activation; it is not counted as
ours.
"""

import logging

from . import warmup
from .patches import install
from .swiglu import patch_qwen2_mlp

log = logging.getLogger("solution")
_installed = []


def apply():
    if _installed:
        return list(_installed)
    patch_qwen2_mlp()  # the example, for the paths that fall back to Qwen2MLP.forward
    _installed.extend(["Qwen2MLP.forward (example)"] + install())
    warmup.start()  # compile our kernels while Soup imports and loads the model
    print("[solution] patched: " + ", ".join(_installed), flush=True)
    return list(_installed)
