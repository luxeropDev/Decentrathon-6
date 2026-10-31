"""The patched Qwen2 training step against the original one, end to end.

A small Qwen2 (GQA, tied embedding) with LoRA r=16 / alpha=32 / dropout 0.05 on q_proj and v_proj,
prepared like Soup prepares Qwen2.5-1.5B (prepare_model_for_kbit_training: frozen, fp32 norms and
embedding), one forward and backward under fp16 autocast with the same dropout seed, once through
the original transformers / bitsandbytes code and once through our patches. On a GPU the model is
loaded in 4-bit NF4 with double quantization exactly as Soup does; in the Triton interpreter
(TRITON_INTERPRET=1, CPU) it uses plain linears, which still exercises every kernel and the wiring.

Compared: loss, every LoRA gradient, the entropy / accuracy / token count TRL logs and Soup's
rewind per-row losses and token counts.
"""

import os

import pytest
import torch

ON_GPU = torch.cuda.is_available()
INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
pytestmark = pytest.mark.skipif(not (ON_GPU or INTERPRET),
                                reason="needs a CUDA GPU (or TRITON_INTERPRET=1)")
DEVICE = "cuda" if ON_GPU else "cpu"


def build_model(tmp_path):
    pytest.importorskip("peft")
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import Qwen2Config, Qwen2ForCausalLM

    config = Qwen2Config(vocab_size=1000, hidden_size=128, intermediate_size=320,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         max_position_embeddings=256, tie_word_embeddings=True,
                         attn_implementation="sdpa")
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(config).to(torch.float16)
    if ON_GPU:
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig

        model.save_pretrained(tmp_path / "tiny")
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=torch.float16)
        model = AutoModelForCausalLM.from_pretrained(tmp_path / "tiny", quantization_config=quant,
                                                     dtype=torch.float16, device_map={"": 0},
                                                     attn_implementation="sdpa")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                                             target_modules=["q_proj", "v_proj"],
                                             task_type="CAUSAL_LM"))
    with torch.no_grad():  # a trained-looking adapter, so the LoRA branch is not zero
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_(0.0, 0.05)
    return model.to(DEVICE).train()


def make_batch(left=False):
    torch.manual_seed(1)
    input_ids = torch.randint(0, 1000, (3, 40), device=DEVICE)
    attention_mask = torch.ones_like(input_ids)
    if left:
        attention_mask[1, :7] = 0
        attention_mask[2, :25] = 0
    else:
        attention_mask[1, -7:] = 0  # right padding, as TRL's collator does
        attention_mask[2, -25:] = 0
    labels = input_ids.clone()
    labels[:, :11] = -100       # the prompt is not supervised
    labels[attention_mask == 0] = -100
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def reset_bnb(model):
    """Each run starts with the 4-bit layers as loaded (bitsandbytes fixes its compute dtype at
    the first call)."""
    for module in model.modules():
        if hasattr(module, "compute_type_is_set"):
            module.compute_type_is_set = False
            module.compute_dtype = torch.float16


class StandInTrainer:
    """What transformers' Trainer.compute_loss and TRL's metric logging read from a trainer."""

    def __init__(self):
        from collections import defaultdict
        from types import SimpleNamespace

        self.args = SimpleNamespace(use_liger_kernel=False, average_tokens_across_devices=False)
        # the loss is backpropagated as `loss * 1024`, as a GradScaler at scale 1024 does
        scaler = SimpleNamespace(is_enabled=lambda: True, get_scale=lambda: 1024.0)
        self.accelerator = SimpleNamespace(gather_for_metrics=lambda x: x,
                                           unwrap_model=lambda m: m, parallelism_config=None,
                                           num_processes=1, scaler=scaler)
        self.label_smoother = self.compute_loss_func = None
        self.model_accepts_loss_kwargs = True
        self.num_virtual_tokens, self.aux_loss_enabled = 0, False
        self._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
        self._total_train_tokens = 0


def lora_grads(model):
    grads = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            grads[name] = param.grad.detach().float().clone()
            param.grad = None
    return grads


def base_step(model, batch):
    """Base Soup: the model output upcast by accelerate, TRL's metric formulas, Soup's rewind."""
    from accelerate.utils.operations import convert_to_fp32
    from soup_cli.trainer.rewind_hf import row_losses
    from trl.trainer.utils import entropy_from_logits

    reset_bnb(model)
    torch.manual_seed(2)  # the LoRA dropout masks
    count = (batch["labels"][:, 1:] != -100).sum()
    with torch.autocast(DEVICE, dtype=torch.float16):
        out = convert_to_fp32(model(**batch, use_cache=False, num_items_in_batch=count))
    with torch.no_grad():
        mask = batch["attention_mask"]
        entropy = (torch.sum(entropy_from_logits(out.logits) * mask) / mask.sum()).item()
        shift = batch["labels"][:, 1:]
        labelled = shift != -100
        accuracy = (((out.logits[:, :-1].argmax(-1) == shift) & labelled).sum()
                    / labelled.sum()).item()
        rows = row_losses(out.logits, batch["labels"])
    (out.loss * 1024.0).backward()
    metrics = {"entropy": entropy, "mean_token_accuracy": accuracy,
               "num_tokens": int(mask.sum())}
    return out.loss.detach().float(), metrics, rows, lora_grads(model)


def our_step(model, batch):
    """Ours: the patched trl.SFTTrainer.compute_loss, as Soup's trainer calls it."""
    import trl
    from soup_cli.trainer.rewind_hf import row_losses_from_token_losses
    from soup_cli.utils.stream_loss_chunk import STEP_ATTR

    reset_bnb(model)
    torch.manual_seed(2)
    trainer = StandInTrainer()
    count = (batch["labels"][:, 1:] != -100).sum()
    with torch.autocast(DEVICE, dtype=torch.float16):
        loss, outputs = trl.SFTTrainer.compute_loss(trainer, model, dict(batch),
                                                    return_outputs=True,
                                                    num_items_in_batch=count)
    assert outputs.logits is None, "the fast path did not run"
    step = getattr(trainer, STEP_ATTR)
    rows = row_losses_from_token_losses(step.token_loss, batch["labels"])
    (loss * 1024.0).backward()
    logged = trainer._metrics["train"]
    metrics = {"entropy": logged["entropy"][0],
               "mean_token_accuracy": logged["mean_token_accuracy"][0],
               "num_tokens": logged["num_tokens"][0]}
    return loss.detach().float(), metrics, rows, lora_grads(model)


@pytest.mark.parametrize("packed,left,fused,budget,offload", [
    (False, False, False, None, False), (True, False, False, None, False),
    (True, False, True, None, False), (True, False, True, 0, False),
    (True, False, True, 0, True), (True, True, True, None, False)],
    ids=["padded", "packed-right", "packed-right-fused-head", "packed-recompute-all",
         "packed-offload-all", "packed-left"])
def test_patched_step_matches_original(tmp_path, monkeypatch, packed, left, fused, budget,
                                       offload):
    pytest.importorskip("trl")
    pytest.importorskip("soup_cli")
    import solution
    from solution.patches import packed as packed_module
    from solution.patches import qwen2

    solution.apply()
    model = build_model(tmp_path)
    batch = make_batch(left)

    calls = {"norm": 0}
    real_norm = qwen2.fused_add_rmsnorm

    def counting_norm(*args, **kwargs):
        calls["norm"] += 1
        return real_norm(*args, **kwargs)

    with monkeypatch.context() as m:  # the reference: the original functions of every patch
        import bitsandbytes
        from transformers.models.qwen2 import modeling_qwen2

        for name, original in qwen2.ORIGINALS.items():
            cls_name, attr = name.split(".")
            m.setattr(getattr(modeling_qwen2, cls_name), attr, original)
        m.setattr(bitsandbytes, "matmul_4bit", bitsandbytes.matmul_4bit.__wrapped__)
        m.setattr(modeling_qwen2.Qwen2MLP, "forward", lambda self, x: self.down_proj(
            self.act_fn(self.gate_proj(x)) * self.up_proj(x)))
        ref = base_step(model, batch)

    with monkeypatch.context() as m:
        m.setattr(qwen2, "DEVICES", ("cuda", "cpu"))
        m.setattr(qwen2, "fused_add_rmsnorm", counting_norm)
        m.setattr(packed_module, "fused_add_rmsnorm", counting_norm)
        m.setattr(qwen2, "PACKED", packed)
        m.setattr(qwen2, "FUSED_HEAD", fused)
        if budget is not None:  # every decoder layer recomputed (or offloaded) in backward
            m.setattr(packed_module, "ACT_BUDGET_MIB", budget)
        m.setattr(packed_module, "OFFLOAD", offload)
        m.setattr(packed_module, "OFFLOAD_CPU", True)  # also on the CPU (Triton interpreter)
        m.setattr(packed_module, "OFFLOAD_MIN_BYTES", 0)  # the tiny model's tensors too
        moved = []
        real_copy_out = packed_module.Offload.copy_out

        def watched_copy_out(self, group):
            moved.append(0 if group is None else len(group.gpu))
            return real_copy_out(self, group)

        m.setattr(packed_module.Offload, "copy_out", watched_copy_out)
        used = []
        real_packed_loss = packed_module.packed_loss

        def watched_packed_loss(*args):
            out = real_packed_loss(*args)
            used.append(out is not None)
            return out

        m.setattr(packed_module, "packed_loss", watched_packed_loss)
        ours = our_step(model, batch)
    recomputed = 2 * 2 if budget == 0 and not offload else 0  # both layers' norms run again
    assert calls["norm"] == 2 * 2 + 1 + recomputed, "the decoder fast path did not run"
    if offload:  # both layers offloaded, each with its large saved tensors
        assert len(moved) == 2 and all(moved), moved
    # left padding (not what TRL's collator makes) falls back to the padded path
    assert any(used) == (packed and not left), used
    from solution.patches.storage import Fp16StorageEmbedding, Fp16StorageLinear

    inner = model.get_base_model()
    assert type(inner.lm_head) is Fp16StorageLinear and inner.lm_head.weight.dtype == torch.float16
    assert type(inner.model.embed_tokens) is Fp16StorageEmbedding
    assert inner.model.embed_tokens.weight is inner.lm_head.weight

    loss_tol, grad_tol = (1e-4, 2e-2) if ON_GPU else (5e-3, 5e-2)
    print(f"\nloss ours {ours[0].item():.6f} base {ref[0].item():.6f}")
    print(f"metrics ours {ours[1]} base {ref[1]}")
    assert abs(ours[0] - ref[0]) <= loss_tol * abs(ref[0])
    assert ours[1]["num_tokens"] == ref[1]["num_tokens"]
    assert abs(ours[1]["entropy"] - ref[1]["entropy"]) <= 1e-3 * abs(ref[1]["entropy"])
    assert abs(ours[1]["mean_token_accuracy"] - ref[1]["mean_token_accuracy"]) <= 0.02
    assert ours[2][1] == ref[2][1]  # rewind token counts
    for a, b in zip(ours[2][0], ref[2][0]):
        assert abs(a - b) <= 1e-3 * abs(b)
    for name, g in ref[3].items():
        err = (ours[3][name] - g).norm() / g.norm().clamp(min=1e-12)
        print(f"{name}: relative grad error {err.item():.2e}")
        assert err <= grad_tol, name
