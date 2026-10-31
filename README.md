# Soup Kernel Challenge — Qwen2 LoRA training on real tokens, with our own Triton kernels

Decentrathon 6.0, case of [Soup](https://github.com/MakazhanAlpamys/Soup). `soup train`
(soup-cli 0.77.0) fine-tunes Qwen2.5-1.5B-Instruct (NF4, LoRA r=16 / alpha 32 / dropout 0.05 on
q_proj and v_proj, batch 4 x 512, 64 steps, fp16) on a Kaggle T4. Our `solution/` makes the same
run **x1.486 faster with x6.207 less GPU memory** (official harness, all 10 checks passed),
without changing what is trained.

| | Base Soup | Ours | Ratio |
|---|---|---|---|
| `soup train` wall time, median of 2 | 81.33 s | **54.73 s** | **x1.486** |
| Peak GPU memory (nvidia-smi) | 14,345 MiB | **2,311 MiB** | **x6.207** |
| Eval loss (public rows) | 2.04964 | 2.04963 | −0.000 % |
| Our Triton kernels' share of training time (check 4) | | 13.9 % | ≥ 5 % |

Final solution code: commit `ae8cb0cbeba6c84c6b255cdff966c97561bb309c` (branch `p3f-b400`).

## Where base Soup spends time and memory

- **fp32 detours.** On a T4 Soup trains under fp16 autocast, but the residual stream, norms and
  the tied embedding stay fp32 (`prepare_model_for_kbit_training`), bitsandbytes returns every
  projection in its input dtype and dequantizes NF4 weights to fp32 first. Every fp16 GEMM is
  wrapped in fp32 copies and casts, and autograd keeps them.
- **Logits.** Around the 151,936-token head, the loss, accelerate and TRL's metrics make several
  fp32 copies of the [tokens, vocab] logits (1.2 GB each).
- **Padding.** TRL pads each batch to its longest row: on the public rows 43 % of the processed
  tokens are padding (52,890 real tokens of 91,856), and every layer runs on them.
- **Start-up.** ~22 s of every run is imports, model load and trainer setup.

Profiles: [docs/BASELINE_PROFILE.md](docs/BASELINE_PROFILE.md),
[docs/OPTIMIZATION_PHASE_2.md](docs/OPTIMIZATION_PHASE_2.md).

## What we did

All GEMMs stay the same fp16 cuBLAS GEMMs on the same NF4 weights; every rounding point of base
Soup is kept. Work is removed, fused or moved, in three phases (all measured on the T4):

1. **fp16 data flow with 7 own Triton kernels** (phase 1, x1.218 / x2.234): fused residual-add +
   RMSNorm forward/backward writing the fp16 copies each consumer needs; LoRA add + RoPE + fp16
   cast of q and k; NF4 (double-quant) dequantization straight to fp16 in one pass; single-pass
   cross-entropy that also yields TRL's entropy and accuracy and Soup's per-row loss.
2. **Less work and less kept memory** (phase 2, C2: x1.457 / x5.230):
   - *packed decoder*: the decoder runs only on real tokens (padding removed inside the batch,
     never across batches); attention runs per row with a causal mask; LoRA dropout masks are
     drawn on the padded shape with the same RNG calls in the same order, so every token gets
     the mask base Soup gives it;
   - *fused chunked lm_head + cross-entropy* (no [tokens, vocab] logits tensor; backward GEMM only
     on supervised rows);
   - *frozen tied embedding stored in fp16* — only after a bit-exact check that every fp32 value
     is an fp16 value (see Limits);
   - recomputation of layers under an activation budget; Triton compilation on a background
     thread during Soup's imports (deterministic inputs, no RNG use; its time counts).
3. **Activation offloading and leaner activations** (phase 3, final: x1.486 / x6.207):
   - *activation offloading* instead of recomputation: the saved activations of the lowest
     layers over a 400 MiB budget go to pinned host memory on a side CUDA stream after each
     layer's forward and come back one layer ahead during backward (`Offload` in
     [solution/patches/packed.py](solution/patches/packed.py); PCIe measured at 13 GB/s on the
     T4). Copies move bytes only; tensors are released only after their copy's event;
   - *RowAttention*: the same memory-efficient attention kernels SDPA runs, but saving k / v
     un-repeated (GQA 12/2 heads) for backward;
   - LoRA dropout keep-masks taken directly from `aten::native_dropout` (the kernel nn.Dropout
     runs; same RNG draw, checked bit for bit);
   - `import trl` reuses the installed-packages mapping transformers already computed in the same
     process instead of scanning all packages again (−2 s of start-up).

Measured history of every step, with the numbers of each Kaggle session:
[docs/OPTIMIZATION_PHASE_2.md](docs/OPTIMIZATION_PHASE_2.md),
[docs/OPTIMIZATION_PHASE_3.md](docs/OPTIMIZATION_PHASE_3.md).

## Custom Triton kernels

GPU time per kernel in the official run of `ae8cb0c` (solution run 1, steps 3–64, CUDA events of
the harness):

| Kernel | File | Replaces | GPU time |
|---|---|---|---|
| `nf4_dequant_kernel` | [solution/kernels/nf4.py](solution/kernels/nf4.py) | bitsandbytes absmax decode + NF4 decode to fp32 + fp16 cast: one pass to fp16 | 2,499 ms |
| `rmsnorm_fwd_kernel` | [solution/kernels/rmsnorm.py](solution/kernels/rmsnorm.py) | residual add + Qwen2RMSNorm + the fp16 casts of each consumer | 403 ms |
| `rmsnorm_bwd_kernel` | same | autograd's ~10 backward ops, consumer grads summed in fp32 | 381 ms |
| `ce_fwd_kernel` | [solution/kernels/cross_entropy.py](solution/kernels/cross_entropy.py) | fp32 upcast + log-softmax CE, TRL entropy / accuracy, Soup per-row CE: one online pass | 358 ms |
| `qk_rope_kernel` | [solution/kernels/rope.py](solution/kernels/rope.py) | peft LoRA add + RoPE in fp32 + fp16 cast for q, k (forward and backward) | 233 ms |
| `ce_bwd_kernel` | same as CE | softmax − onehot from fp16 logits and saved lse, in place | 136 ms |
| `cast_fp16_kernel` | [solution/kernels/cast.py](solution/kernels/cast.py) | fp32 → fp16 copies: the final hidden rows for the fused lm_head, the tied embedding (once) | 6 ms |
| **ours, check 4** | | | **14.1 % / 13.9 %** of training time (2 runs) |

The kit's example SwiGLU kernel still runs the MLP activation; it is not counted as ours.

## Integration — `solution.apply()`

`apply()` patches functions that Soup, transformers, peft, bitsandbytes and TRL look up at call
time ([solution/patches/](solution/patches/)): `Qwen2ForCausalLM.forward` / decoder layer / RMSNorm
([qwen2.py](solution/patches/qwen2.py), [packed.py](solution/patches/packed.py)),
`bitsandbytes.matmul_4bit` ([bnb.py](solution/patches/bnb.py)), `trl.SFTTrainer.compute_loss`
(Soup 0.77.0's own no-logits path logs the same entropy / accuracy / token counts and rewind rows;
[metrics.py](solution/patches/metrics.py)), the tied embedding storage
([storage.py](solution/patches/storage.py)). Every fast path checks its preconditions (CUDA, fp16
autocast, frozen fp32 norms, one vanilla LoRA adapter, no hooks, no KV cache, right padding…) and
otherwise calls the original code. Model, data, batches and their order, steps, LoRA settings,
optimizer, schedule, Soup switches and Soup outputs are unchanged.

## Correctness

- `python -m pytest solution -q` on the Kaggle T4 for `ae8cb0c`: **40 passed**. Covers every
  kernel against PyTorch / bitsandbytes (NF4 bitwise equal, RoPE bitwise equal, RMSNorm and CE
  within fp16 ulps), RowAttention (forward bitwise; gradients within SDPA's own run-to-run
  spread), the dropout masks (bitwise, same RNG state after), offloading (gradients bitwise equal
  to keeping the activations), and a full training step through the patched trainer in 6 variants
  (padded, packed, fused head, recompute-all, offload-all, left padding) against the original
  transformers/peft/bnb step: loss, LoRA gradients, entropy, accuracy, token counts, rewind rows.
- `SOUP_APPLY_SOLUTION=1 python -m pytest tests -q`: **79 passed** (Soup's regression tests).
- Quality in the official run: eval loss 2.04963 vs 2.04964; loss curve first step ≤ 0.03 %,
  mean of all steps 0.01 % from the base (check 6).

## Results (Kaggle Tesla T4, official harness)

`harness/run_task.py --repeats 2` (base, solution, solution, base in one session), then
`harness/check_rules.py` and `harness/score.py`, commit `ae8cb0c`:

| Metric | Base Soup | Ours | |
|---|---|---|---|
| `soup train` wall, runs | 78.9 / 83.73 s | 54.1 / 55.36 s | |
| median | 81.33 s | **54.73 s** | **x1.486** |
| 64 training steps | 58.32 s | 32.41 s | x1.80 |
| Peak GPU memory (nvidia-smi, max of 2) | 14,345 MiB | **2,311 MiB** | **x6.207** |
| Eval loss | 2.04964 | 2.04963 | −0.000 % |
| `check_rules.py` | | **ALL 10 CHECKS PASSED** | |

The first base and solution times are derived from the printed medians (the log tail showed the
second runs). Base Soup's own time varies between Kaggle sessions (76.7–88.5 s in ours), so only
ratios within one session are comparable. Previous official results: phase 1 `07de768` x1.218 /
x2.234; phase 2 C2 `bba395e` x1.457 / x5.230.

## How to run

Kaggle: import [kaggle_notebook.ipynb](kaggle_notebook.ipynb) (**File → Import Notebook**),
**Accelerator GPU T4 x2**, **Internet on**, **Run All** (~25 min). `COMMIT` in it is the final
solution commit. If the repository is private, add a Kaggle secret `GITHUB_TOKEN` with a
fine-grained token (Contents: Read-only for this repository).

Locally on Linux with a CUDA GPU:

```bash
pip install "soup-cli[train]==0.77.0" "transformers==5.16.1" "peft==0.20.0" "trl==0.29.1" \
    "bitsandbytes==0.50.2" "accelerate==1.14.0" pytest
python task/prepare_data.py
python -m pytest solution -q
SOUP_APPLY_SOLUTION=1 python -m pytest tests -q
python harness/run_task.py --repeats 2   # base, solution, solution, base -> runs/result.json
python harness/check_rules.py
python harness/score.py runs/result.json
python tools/summarize.py                # per-kernel times and launches
```

Tools used for the measurements: `tools/profile_phase2.py`, `tools/analyze_phase2.py`,
`tools/run_variants.py` (several commits against one base run), `tools/probe_offload.py` (PCIe
bandwidth), `tools/p3_table.py`, `tools/bench_kernels.py`.

## Kaggle notebook

Public notebook (saved version with `COMMIT` = `ae8cb0c…`): _link pending_.

## Limits

- Measured on the public rows; the jury's hidden rows and seed change batch lengths, so the
  number of offloaded layers per step changes too (it follows each batch's real token count).
- Offloading needs host RAM (pinned, up to ~2 GB on the longest batch) and PCIe bandwidth; it is
  hidden behind compute at 13 GB/s on the T4. Below ~400 MiB of kept activations the peak no longer
  drops (2,057 MiB allocated is set by weights, the fp16 embedding and the head), and offloading
  everything becomes PCIe-bound.
- The frozen tied embedding is stored in fp16 only if all its fp32 values are exact fp16 values
  (true here: Soup loads the checkpoint in fp16 on a T4); otherwise it stays fp32. No value changes.
- The fast path covers this task's case (Qwen2, fp16 autocast, NF4 or plain frozen linears, one
  vanilla LoRA adapter on attention, right padding). Anything else runs the original code.
- RowAttention calls PyTorch's memory-efficient attention operators directly
  (`aten::_scaled_dot_product_efficient_attention[_backward]`, torch 2.11); its backward, like
  SDPA's, is not bitwise deterministic on long rows.
- Saved-tensor hooks bypass autograd's in-place version check for offloaded layers; no saved
  tensor is modified in place in this path (reviewed). `OFFLOAD == "test"` is a switch used only
  by the CPU test of the offload wiring; on CUDA the path is the same.
- Triton compile time counts in the measured wall time.

## References

- Online softmax: M. Milakov, N. Gimelshein, *Online normalizer calculation for softmax*, 2018.
- Chunked lm_head + cross-entropy without the logits tensor: E. Wijmans et al., *Cut Your Losses
  in Large-Vocabulary Language Models*, 2024 (idea; our code uses cuBLAS GEMMs + our CE kernels).
- Fused cross-entropy / activation offloading ideas also appear in Liger Kernel, Unsloth and
  PyTorch's `save_on_cpu` — ideas only; nothing used or copied.
- RMSNorm (Zhang & Sennrich 2019), RoPE (Su et al., RoFormer 2021), NF4 / double quantization
  (Dettmers et al., QLoRA 2023); Triton tutorials (row-per-program normalization).

## License

Apache-2.0, see `LICENSE` and `NOTICE`. The five test files come from Soup v0.77.0 (Apache-2.0).
Data: [AmanMussa/kazakh-instruction-v2](https://huggingface.co/datasets/AmanMussa/kazakh-instruction-v2)
(MIT on its card), a Kazakh translation of [Stanford Alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca)
(CC BY-NC 4.0). Model: [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) (Apache-2.0).
