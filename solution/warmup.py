"""Compile our Triton kernels in a background thread while Soup imports and loads the model.

Every run starts with an empty Triton cache, so the first training step of a solution pays for
compiling each kernel (MLIR, LLVM, ptxas) and building its launcher: 6.4 s for our first step
against 1.3 s for base Soup's on the T4, while `solution.apply()` runs ~15 s before that step,
when Soup still imports its modules, tokenizes the data and loads the 4-bit model.

`start()` (from `apply()`) runs each kernel once on tiny CUDA inputs of the real dtypes and
compile-time constants (Qwen2.5-1.5B's sizes), on a separate thread; the compiled kernels land in
the in-process JIT cache. `wait()` blocks until that thread is done; the fast paths call it before
their first launch, so a kernel is never compiled twice. Nothing it computes is used: the outputs
are dropped, the training run itself is unchanged. If a size differs from the guesses below, that
variant is simply compiled at its first real use, as before.
"""

import logging
import threading

import torch

log = logging.getLogger("solution")
HIDDEN, HEADS, KV_HEADS, HEAD_DIM = 1536, 12, 2, 128  # Qwen2.5-1.5B
_thread = None


def start():
    global _thread
    if _thread is None and torch.cuda.is_available():
        _thread = threading.Thread(target=_run, name="solution-triton-warmup", daemon=True)
        _thread.start()


def wait():
    if _thread is not None and _thread.is_alive():
        _thread.join()


def _run():
    try:
        with torch.cuda.device(0):
            _compile_all(torch.device("cuda", 0))
            torch.cuda.synchronize()
    except Exception as exc:  # noqa: BLE001 - a failed warm-up only costs the compile time later
        log.warning("solution: Triton warm-up failed (%s); kernels compile on first use", exc)


def _compile_all(dev):
    from types import SimpleNamespace

    from .kernels.cast import to_fp16
    from .kernels.cross_entropy import FusedCausalLMCrossEntropy, FusedHeadCrossEntropy
    from .kernels.nf4 import dequantize_nf4
    from .kernels.rmsnorm import fused_add_rmsnorm
    from .kernels.rope import qk_rope
    from .swiglu import swiglu

    rows = 2
    x = torch.randn(rows, HIDDEN, device=dev, requires_grad=True)
    delta = torch.randn(rows, HIDDEN, device=dev, dtype=torch.float16, requires_grad=True)
    w = torch.ones(HIDDEN, device=dev)
    s, y32, a, b = fused_add_rmsnorm(x, delta, w, 1e-6, write32=True, n_out16=2)
    (s.sum() + y32.sum() + a.float().sum() + b.float().sum()).backward()

    q = torch.randn(1, rows, HEADS * HEAD_DIM, device=dev, dtype=torch.float16,
                    requires_grad=True)
    k = torch.randn(1, rows, KV_HEADS * HEAD_DIM, device=dev, dtype=torch.float16,
                    requires_grad=True)
    cos = torch.ones(1, rows, HEAD_DIM, device=dev)
    qo, ko = qk_rope(q, q.detach(), k, None, cos, cos, HEADS, KV_HEADS, HEAD_DIM)
    (qo.float().sum() + ko.float().sum()).backward()

    g = torch.randn(rows, 64, device=dev, dtype=torch.float16, requires_grad=True)
    u = torch.randn(rows, 64, device=dev, dtype=torch.float16, requires_grad=True)
    swiglu(g, u).float().sum().backward()

    to_fp16(torch.randn(64, device=dev))

    vocab = 64
    weight = torch.randn(vocab, HIDDEN, device=dev, dtype=torch.float16)
    labels = torch.tensor([3, -100], device=dev)
    h = torch.randn(rows, HIDDEN, device=dev, requires_grad=True)
    loss = FusedHeadCrossEntropy.apply(h, weight, labels, None, -100,
                                       torch.ones((), device=dev))[0]
    loss.backward()
    logits = torch.randn(1, rows, vocab, device=dev, dtype=torch.float16, requires_grad=True)
    FusedCausalLMCrossEntropy.apply(logits, labels[None], None, -100, False)[0].backward()

    state2 = SimpleNamespace(absmax=torch.ones(1, device=dev), code=torch.ones(256, device=dev),
                             blocksize=256)
    qs = SimpleNamespace(shape=torch.Size([1, 64]), blocksize=64, nested=True, state2=state2,
                         absmax=torch.zeros(1, device=dev, dtype=torch.uint8),
                         offset=torch.zeros((), device=dev), code=torch.ones(16, device=dev),
                         dtype=torch.float16)
    dequantize_nf4(torch.zeros(32, device=dev, dtype=torch.uint8), qs)
