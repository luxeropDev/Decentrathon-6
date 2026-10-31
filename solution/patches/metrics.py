"""TRL's and Soup's per-step metrics from the fused cross-entropy, without materialized logits.

Every training step TRL's `SFTTrainer.compute_loss` computes `entropy` and `mean_token_accuracy`
from the full [tokens, 151,936] logits, and Soup's rewind recorder computes a cross-entropy per
row for `rewind.jsonl`; under fp16 accelerate first turns the logits into an fp32 copy (1.2 GB)
for them, and TRL's accuracy makes another contiguous copy.

Soup 0.77.0 already has the path for a forward that returns no logits (#1693,
`soup_cli.utils.stream_loss_chunk`): the trainer logs TRL's three columns from per-token terms
(`_log_trl_metrics`, TRL's formulas) and the rewind recorder takes the per-row losses from
`trainer._soup_chunked_step.token_loss`. We use exactly that path. Our patch of
`trl.SFTTrainer.compute_loss` runs transformers' `Trainer.compute_loss` while `capture()` is
active; the fast path of `Qwen2ForCausalLM.forward` then records a `ChunkedStep` built from the
cross-entropy kernel (per-token loss, entropy and argmax, all computed in fp32 from the fp16
logits, i.e. the values base Soup computes from its fp32 copy) and returns `logits=None`. If the
model did not take the fast path, the step is built from the returned logits with TRL's own
functions. Any other case (eval, liger, prompt tuning, aux loss, a custom loss) runs TRL's
original `compute_loss`.
"""

import contextlib

import torch

_capture = None  # list receiving the step of the forward running inside `capture()`
_expected = None  # the gradient the loss of that forward will receive in backward


@contextlib.contextmanager
def capture(expected_grad=None):
    """While active, Qwen2ForCausalLM's fast path records its step here and returns no logits."""
    global _capture, _expected
    previous = _capture, _expected
    _capture, _expected = [], expected_grad
    try:
        yield _capture
    finally:
        _capture, _expected = previous


def capturing():
    return _capture is not None


def expected_grad():
    """A 0-dim fp32 tensor: d(backward root)/d(loss) of the step being captured, or None."""
    return _expected


def _loss_grad(trainer, device):
    """What `accelerator.backward(loss)` hands the loss: the GradScaler's current scale under fp16
    (`scaler.scale(loss).backward()`), 1 without a scaler. Only a hint for FusedHeadCrossEntropy,
    which stays correct (if not bit-identical) when it does not hold."""
    scaler = getattr(getattr(trainer, "accelerator", None), "scaler", None)
    value = 1.0
    if scaler is not None and getattr(scaler, "is_enabled", lambda: False)():
        value = float(scaler.get_scale())
    return torch.full((), value, dtype=torch.float32, device=device)


def make_step(token_loss, entropy, argmax, labels, ignore_index=-100):
    """Soup's ChunkedStep from the cross-entropy kernel's per-position outputs."""
    from soup_cli.utils.stream_loss_chunk import ChunkedStep

    batch, seq = labels.shape
    shift = labels[:, 1:]
    labelled = shift != ignore_index
    correct = (argmax.view(batch, seq)[:, :-1].to(shift.dtype) == shift) & labelled
    return ChunkedStep(token_entropy=entropy.view(batch, seq),
                       token_loss=token_loss.view(batch, seq), correct=correct,
                       labelled=labelled)


def record(step):
    _capture.append(step)


def _step_from_logits(logits, labels):
    """The same ChunkedStep from real logits, with TRL's formulas (fp32, as base Soup sees them)."""
    from soup_cli.utils.stream_loss_chunk import ChunkedStep
    from trl.trainer.utils import entropy_from_logits

    with torch.no_grad():
        logits = logits.float()
        shift = labels[:, 1:]
        labelled = shift != -100
        correct = (logits[:, :-1].argmax(dim=-1) == shift) & labelled
        token_loss = torch.nn.functional.cross_entropy(
            logits[:, :-1].transpose(1, 2), shift, ignore_index=-100, reduction="none")
        token_loss = torch.nn.functional.pad(token_loss, (0, 1))
        return ChunkedStep(token_entropy=entropy_from_logits(logits), token_loss=token_loss,
                           correct=correct, labelled=labelled)


def _eligible(trainer, model, inputs):
    return (getattr(model, "training", False) and "labels" in inputs
            and "shift_labels" not in inputs
            and not getattr(trainer.args, "use_liger_kernel", False)
            and not getattr(trainer, "num_virtual_tokens", 0)
            and not getattr(trainer, "aux_loss_enabled", False)
            and getattr(trainer, "label_smoother", None) is None
            and getattr(trainer, "compute_loss_func", None) is None
            and hasattr(trainer, "_metrics"))


@contextlib.contextmanager
def _known_distributions():
    """While trl is imported here: `importlib.metadata.packages_distributions()` returns the
    mapping transformers computed at its own import a few seconds earlier in this process,
    instead of scanning every installed package again (~2.1 s on the Kaggle image). Nothing is
    installed in between, so trl gets the same mapping; the function is restored right after."""
    import importlib.metadata
    import sys

    utils = sys.modules.get("transformers.utils.import_utils")
    known = getattr(utils, "PACKAGE_DISTRIBUTION_MAPPING", None)
    if "trl" in sys.modules or not isinstance(known, dict):
        yield
        return
    original = importlib.metadata.packages_distributions
    importlib.metadata.packages_distributions = lambda: {k: list(v) for k, v in known.items()}
    try:
        yield
    finally:
        importlib.metadata.packages_distributions = original


def install():
    with _known_distributions():
        import trl
    from soup_cli.utils.stream_loss_chunk import STEP_ATTR, _log_trl_metrics
    from transformers import Trainer

    original = trl.SFTTrainer.compute_loss

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if not _eligible(self, model, inputs):
            return original(self, model, inputs, return_outputs=return_outputs,
                            num_items_in_batch=num_items_in_batch)
        # as TRL's compute_loss does before it delegates
        inputs.pop("_prediction_loss_only", None)
        inputs["use_cache"] = False
        device = inputs["labels"].device
        with capture(_loss_grad(self, device)) as steps:
            loss, outputs = Trainer.compute_loss(self, model, inputs, return_outputs=True,
                                                 num_items_in_batch=num_items_in_batch)
        logits = getattr(outputs, "logits", None)
        step = steps[-1] if steps and logits is None else _step_from_logits(logits,
                                                                             inputs["labels"])
        # the rewind recorder reads the per-row losses from here when there are no logits
        setattr(self, STEP_ATTR, step if logits is None else None)
        _log_trl_metrics(self, "train", inputs, step)
        return (loss, outputs) if return_outputs else loss

    compute_loss.__wrapped__ = original
    trl.SFTTrainer.compute_loss = compute_loss
    return ["trl.SFTTrainer.compute_loss"]
