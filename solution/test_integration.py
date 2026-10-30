"""The patched Qwen2 training step against the original one, end to end.

A small Qwen2 (GQA, tied embedding) with LoRA r=16 / alpha=32 / dropout 0.05 on q_proj and v_proj,
prepared like Soup prepares Qwen2.5-1.5B (prepare_model_for_kbit_training: frozen, fp32 norms and
embedding), one forward and backward under fp16 autocast with the same dropout seed, once through
the original transformers / bitsandbytes code and once through our patches. On a GPU the model is
loaded in 4-bit NF4 with double quantization exactly as Soup does; in the Triton interpreter
(TRITON_INTERPRET=1, CPU) it uses plain linears, which still exercises every kernel and the wiring.

Compared: loss, logits, every LoRA gradient, TRL's entropy and Soup's per-row losses.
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


def make_batch():
    torch.manual_seed(1)
    input_ids = torch.randint(0, 1000, (3, 40), device=DEVICE)
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, -7:] = 0  # right padding, as TRL's collator does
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


def train_step(model, batch, upcast_logits):
    from trl.trainer import sft_trainer
    from soup_cli.trainer import rewind_hf

    reset_bnb(model)
    torch.manual_seed(2)  # the LoRA dropout masks
    with torch.autocast(DEVICE, dtype=torch.float16):
        out = model(**batch, use_cache=False)
    logits = out.logits
    with torch.no_grad():
        # base Soup sees fp32 logits here (accelerate upcasts the model outputs under fp16);
        # ours keeps the fp16 logits the fused cross-entropy registered
        seen = logits.float() if upcast_logits else logits
        entropy = sft_trainer.entropy_from_logits(seen)
        mask = batch["attention_mask"]
        entropy = (torch.sum(entropy * mask) / mask.sum()).item()
        rows, tokens = rewind_hf.row_losses(seen, batch["labels"])
    (out.loss * 1024.0).backward()
    grads = {}
    for name, param in model.named_parameters():
        if param.requires_grad:
            grads[name] = param.grad.detach().float().clone()
            param.grad = None
    return out.loss.detach().float(), logits.detach().float(), entropy, rows, tokens, grads


def test_patched_step_matches_original(tmp_path, monkeypatch):
    pytest.importorskip("trl")
    pytest.importorskip("soup_cli")
    import solution
    from solution.patches import qwen2

    solution.apply()
    model = build_model(tmp_path)
    batch = make_batch()

    calls = {"norm": 0}
    real_norm = qwen2.fused_add_rmsnorm

    def counting_norm(*args, **kwargs):
        calls["norm"] += 1
        return real_norm(*args, **kwargs)

    with monkeypatch.context() as m:  # the reference: the original functions of every patch
        import bitsandbytes
        from accelerate.utils import operations
        from soup_cli.trainer import rewind_hf
        from trl.trainer import sft_trainer
        from transformers.models.qwen2 import modeling_qwen2

        for name, original in qwen2.ORIGINALS.items():
            cls_name, attr = name.split(".")
            m.setattr(getattr(modeling_qwen2, cls_name), attr, original)
        for module, attr in ((bitsandbytes, "matmul_4bit"), (operations, "convert_to_fp32"),
                             (sft_trainer, "entropy_from_logits"), (rewind_hf, "row_losses")):
            m.setattr(module, attr, getattr(module, attr).__wrapped__)
        from transformers.models.qwen2.modeling_qwen2 import Qwen2MLP

        m.setattr(Qwen2MLP, "forward", lambda self, x: self.down_proj(
            self.act_fn(self.gate_proj(x)) * self.up_proj(x)))
        ref = train_step(model, batch, upcast_logits=True)

    with monkeypatch.context() as m:
        m.setattr(qwen2, "DEVICES", ("cuda", "cpu"))
        m.setattr(qwen2, "fused_add_rmsnorm", counting_norm)
        ours = train_step(model, batch, upcast_logits=False)
    assert calls["norm"] == 2 * 2 + 1, "the fast path did not run"

    loss_tol, grad_tol = (1e-4, 2e-2) if ON_GPU else (5e-3, 5e-2)
    print(f"\nloss ours {ours[0].item():.6f} base {ref[0].item():.6f}")
    assert abs(ours[0] - ref[0]) <= loss_tol * abs(ref[0])
    torch.testing.assert_close(ours[1], ref[1], rtol=2e-2, atol=2e-2)
    assert abs(ours[2] - ref[2]) <= 1e-3 * abs(ref[2])
    assert ours[4] == ref[4]
    for a, b in zip(ours[3], ref[3]):
        assert abs(a - b) <= 1e-3 * abs(b)
    for name, g in ref[5].items():
        err = (ours[5][name] - g).norm() / g.norm().clamp(min=1e-12)
        print(f"{name}: relative grad error {err.item():.2e}")
        assert err <= grad_tol, name
