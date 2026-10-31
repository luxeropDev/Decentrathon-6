# Repository analysis: how the starter kit runs and measures a solution

Read from the starter kit (commit `c7c2fcd`) and the pinned wheels: soup-cli 0.77.0,
transformers 5.16.1, peft 0.20.0, trl 0.29.1, bitsandbytes 0.50.2, accelerate 1.14.0.

## Flow of one measured run

```
harness/run_task.py          base and solution runs in fresh processes, nvidia-smi poller outside
 └─ harness/_train.py        CUDA context on GPU 0 (allocator expandable_segments:True)
     ├─ TritonWatch          wraps triton JITFunction.run: counts every launch by kernel name and,
     │                       from step 3 on, times launches of kernels defined under solution/
     ├─ solution.apply()     (only with --solution) before Soup builds anything
     ├─ Probe callback       step times; trainer settings copied into metrics.json
     └─ soup_cli.cli.run()   `soup train --config task.yaml`
         └─ SFTTrainerWrapper.setup -> _setup_transformers -> train
harness/eval_adapter.py      held-out loss of the saved adapter, plain transformers + peft
harness/check_rules.py       10 checks (runs/checks.json); harness/score.py: ratios and points
```

## The training step that base Soup runs on a T4

- Model: `AutoModelForCausalLM.from_pretrained(..., quantization_config=nf4 + double quant,
  compute dtype fp16, torch_dtype fp16)`, then `prepare_model_for_kbit_training` (all params
  frozen; every non-4-bit param - norms, biases, the tied 151,936 x 1536 embedding / lm_head -
  cast to **fp32**), then `get_peft_model` with LoRA r=16, alpha=32, dropout 0.05 on q_proj,
  v_proj. No gradient checkpointing, SDPA attention.
- Trainer: `RewindSFTTrainer` = `make_rewind_trainer_class(trl.SFTTrainer)`; `fp16=True`, so
  accelerate wraps `model.forward` with fp16 autocast **and `convert_outputs_to_fp32`**.
- Per step (`trl.SFTTrainer.compute_loss`): model forward -> loss (`ForCausalLMLoss`: logits
  `.float()`, cross-entropy, sum / num_items_in_batch); entropy from the logits
  (`entropy_from_logits`, chunks of 128 rows); token accuracy (`logits[..., :-1, :].contiguous()
  .argmax(-1)`); Soup's rewind recorder (`rewind_hf.row_losses`): one cross-entropy per row for
  `rewind.jsonl`. Then GradScaler backward and AdamW on the LoRA params.

### Where dtypes come from (the key observation)

- The residual stream is fp32 (fp32 embedding), so every RMSNorm output is fp32.
- `bnb.nn.Linear4bit.forward` sets its compute dtype from the **first input** (fp32), dequantizes
  the NF4 weight to **fp32**, autocast casts weight and input to fp16 for the GEMM, and the fp16
  result is cast back to the **input dtype (fp32)**.
- Hence q/k/v, gate, up, down outputs are fp32 copies of fp16 GEMM results; the MLP runs
  `silu(gate) * up` on four [tokens, 8960] fp32 tensors (three kept for backward); RoPE runs in
  fp32 (cos/sin are fp32) and SDPA casts q, k, v to fp16 again.
- Logits are fp16 from the autocast lm_head (whose fp32 weight is cast to a fresh 467 MB fp16 copy
  every forward, kept until backward); the loss upcasts them to fp32 (1.2 GB) and keeps the fp32
  log-softmax (1.2 GB); accelerate then upcasts the returned logits to fp32 (1.2 GB) and TRL's
  accuracy makes a contiguous fp32 copy (1.2 GB) at the peak of the step.

## Integration points we use (all looked up at call time)

| Patched | Why |
|---|---|
| `Qwen2DecoderLayer.forward` (class) | fp16 projections, fused norm / RoPE kernels |
| `Qwen2RMSNorm.forward` (class) | final norm and fallback paths on the norm kernel |
| `Qwen2ForCausalLM.forward` (class) | fp16 lm_head without a kept weight copy, fused cross-entropy |
| `bitsandbytes.matmul_4bit` | NF4 dequant kernel for fp16 training batches |
| `trl.SFTTrainer.compute_loss` | Soup's own no-logits path (#1693): TRL metrics via `stream_loss_chunk._log_trl_metrics`, rewind rows via `trainer._soup_chunked_step`, fed by the CE kernel; logits never returned |

Not patched: accelerate (not in the rules' list of patchable libraries). Its fp32 conversion of
the outputs has nothing to convert because the fast path returns no logits.

Every patch checks for the training case it was written for (CUDA, fp16 autocast, frozen
fp32 norms, single vanilla LoRA adapter, no hooks, no KV cache, ...) and otherwise calls the
original, which keeps Soup's 79 regression tests (with fake modules) passing.

## Constraints that shaped the design

- Kernels count only if defined in `solution/` with `@triton.jit`, launched normally (no CUDA
  graphs), not named `example_*` and not >= 0.95 similar to the example SwiGLU (we are <= 0.48).
- Check 5/6/7: same tokens per step, entropy / accuracy / rewind row losses within 3%, first-step
  loss within 1%, eval loss <= +0.5%: we keep the same math (fp16 GEMMs, fp32 element-wise math,
  identical rounding points, identical dropout RNG calls) rather than approximating.
- Check 9: allocator settings and GPU fixed by the harness; we do not touch them.
- Compilation time counts (fresh Triton cache each run): few kernels, runtime flags instead of
  constexpr variants, `do_not_specialize` on sizes so varying sequence lengths do not recompile.

## Required tests and commands (from the kit)

```bash
python task/prepare_data.py
python -m pytest solution -q                         # our kernel + integration tests (GPU)
SOUP_APPLY_SOLUTION=1 python -m pytest tests -q      # Soup's 79 tests with our patches
python harness/run_task.py                           # base + solution -> runs/result.json
python harness/check_rules.py                        # 10 checks -> runs/checks.json
python harness/score.py runs/result.json
```
