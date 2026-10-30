"""Soup's per-step metrics from the fused cross-entropy, instead of new passes over the logits.

Every training step TRL computes the token entropy from the full logits, Soup's rewind recorder
computes a cross-entropy per row for `rewind.jsonl`, and accelerate first turns the fp16 logits
into an fp32 copy (1.2 GB) for both. The fused cross-entropy kernel already computed, in fp32 and
from the same logits, the per-token loss and entropy these metrics are made of. The logits it
saw are registered here (by identity, through a weak reference), and:

- accelerate's `convert_to_fp32` leaves exactly that tensor in fp16 (all other outputs as before);
- TRL's `entropy_from_logits` returns the kernel's per-token entropy for it;
- Soup's `row_losses` builds each row's mean loss from the kernel's per-token losses, with the
  same masking and fp32 reduction as Soup.

Any other tensor goes to the original functions. Token accuracy is computed by TRL itself from
the fp16 logits: argmax of the fp16 values is the argmax of their exact fp32 upcast.
"""

import weakref

import torch

_last = None  # (weakref to the logits, token loss [B*T], entropy [B*T]) of the latest step


def register(logits, token_loss, entropy):
    global _last
    _last = (weakref.ref(logits), token_loss, entropy)


def lookup(logits):
    """(token_loss, entropy) computed for exactly this tensor, else None."""
    if _last is None or not torch.is_tensor(logits):
        return None
    ref, token_loss, entropy = _last
    return (token_loss, entropy) if ref() is logits else None


def current_logits():
    return _last[0]() if _last is not None else None


def _install_accelerate():
    from accelerate.utils import operations

    original = operations.convert_to_fp32

    def convert_to_fp32(tensor):
        keep = current_logits()
        if keep is None:
            return original(tensor)

        def is_half(value):
            return (torch.is_tensor(value) or hasattr(value, "dtype")) and value is not keep \
                and value.dtype in (torch.float16, torch.bfloat16)

        return operations.recursively_apply(lambda value: value.float(), tensor, test_type=is_half)

    convert_to_fp32.__wrapped__ = original
    operations.convert_to_fp32 = convert_to_fp32


def _install_trl():
    from trl.trainer import sft_trainer

    original = sft_trainer.entropy_from_logits

    def entropy_from_logits(logits, chunk_size=128):
        hit = lookup(logits)
        if hit is None:
            return original(logits, chunk_size)
        return hit[1].view(logits.shape[:-1])

    entropy_from_logits.__wrapped__ = original
    sft_trainer.entropy_from_logits = entropy_from_logits


def _install_soup():
    from soup_cli.trainer import rewind_hf

    original = rewind_hf.row_losses

    def row_losses(logits, labels):
        hit = lookup(logits)
        if hit is None:
            return original(logits, labels)
        batch, seq = logits.shape[0], logits.shape[1]
        with torch.no_grad():
            token_ce = hit[0].view(batch, seq)[:, :-1]  # position t scores labels[:, t + 1]
            mask = (labels[:, 1:] != -100).to(token_ce.dtype)
            tokens = mask.sum(dim=1)
            means = (token_ce * mask).sum(dim=1) / tokens.clamp(min=1.0)
        return [float(v) for v in means.tolist()], [int(n) for n in tokens.tolist()]

    row_losses.__wrapped__ = original
    rewind_hf.row_losses = row_losses


def install():
    """Install the three hooks; returns the names of those that could be installed."""
    done = []
    for name, fn in (("accelerate.convert_to_fp32", _install_accelerate),
                     ("trl.entropy_from_logits", _install_trl),
                     ("soup.rewind_hf.row_losses", _install_soup)):
        try:
            fn()
            done.append(name)
        except ImportError:
            pass
    return done
