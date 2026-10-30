# Soup Kernel Challenge — fp16 data flow through Qwen2 with our own Triton kernels

Decentrathon 6.0, case of [Soup](https://github.com/MakazhanAlpamys/Soup). `soup train`
(soup-cli 0.77.0) fine-tunes Qwen2.5-1.5B-Instruct (NF4, LoRA r=16 on q_proj/v_proj, batch 4 x
512, 64 steps) on a Kaggle T4. This solution makes the same run lighter and faster with seven
`@triton.jit` kernels of our own in `solution/kernels/`, without changing what is trained.

## Overview and problem

On a T4 Soup trains in fp16 autocast, but most of the step is not fp16. The residual stream is
fp32 (`prepare_model_for_kbit_training` keeps the embedding and norms fp32), and bitsandbytes'
`Linear4bit` returns every projection in its *input* dtype. Every fp16 GEMM result therefore
becomes an fp32 tensor: q/k/v, the MLP's gate/up (two [2048, 8960] fp32 tensors) and down. All
element-wise work between the GEMMs (RoPE, SiLU, the product, residual adds, norms) runs in fp32
with casts around each matmul, and autograd keeps those fp32 tensors for backward. Around the
151,936-token head, the loss, accelerate and TRL's metrics make four fp32 copies of the logits
(1.2 GB each).

The starter kit's profile: element-wise + casts ≈ 44% of GPU time, matmuls ≈ 36%, vocab
softmax/CE ≈ 7%; peak 14,350 MiB. Our estimate of what autograd keeps per layer is in
[docs/BASELINE_PROFILE.md](docs/BASELINE_PROFILE.md).

## What we did

The GEMMs stay exactly as they were: the same NF4 weights, fp16 cuBLAS GEMMs, same inputs. We
remove the fp32 detours around them and fuse what is left, keeping every rounding point base
Soup has:

```
base Soup                                        ours
x32 = rmsnorm(h)              fp32, 6 kernels    x32, xq, xk, xv = rmsnorm(h)            1 kernel
q = q_proj(x32) -> fp32 copy  (+ casts)          q = q_proj.base(xq)  fp16, lora(x32) as peft does
q += lora; rope(q) fp32; SDPA casts to fp16      q, k = rope(q + lora, k) -> fp16         1 kernel
h2 = h + o_proj(attn)                            h2, xg, xu = rmsnorm(h + o)              1 kernel
silu(gate(x)) * up(x)          4 x fp32 [T,8960] swiglu(gate(xg), up(xu)) fp16 (kit example)
weight NF4 -> fp32 -> fp16      3+ kernels        weight NF4 -> fp16                       1 kernel
lm_head weight fp16 copy (467 MB) kept to bwd    cast in 8 slices of 58 MB, fwd and bwd   1 kernel
CE on fp32 logits; metrics re-read 3 fp32 copies CE + lse + entropy + argmax, fp16 logits 2 kernels
```

## Custom Triton kernels

| Kernel | File | Replaces |
|---|---|---|
| `rmsnorm_fwd_kernel` | [solution/kernels/rmsnorm.py](solution/kernels/rmsnorm.py) | residual add + Qwen2RMSNorm (pow, mean, rsqrt, 2 muls) + the fp16 casts of each consumer; writes the new residual, the fp32 output (for LoRA dropout) and up to 3 fp16 copies; keeps only input + `rstd` for backward |
| `rmsnorm_bwd_kernel` | same | autograd's ~10 backward ops; sums the grads of all consumers in fp32 as autograd does |
| `qk_rope_kernel` | [solution/kernels/rope.py](solution/kernels/rope.py) | peft's `result.clone() + lora`, `apply_rotary_pos_emb` in fp32 and SDPA's fp16 cast, for q and k; same kernel with `inverse=1` is the backward. Bitwise equal to the reference |
| `ce_fwd_kernel` | [solution/kernels/cross_entropy.py](solution/kernels/cross_entropy.py) | `ForCausalLMLoss` (fp32 upcast + log-softmax), TRL's entropy and accuracy passes and Soup's per-row CE: one online pass over each fp16 row gives loss, log-sum-exp, entropy and argmax |
| `ce_bwd_kernel` | same | log-softmax/NLL backward and the fp32→fp16 cast: `softmax − onehot` from fp16 logits + saved lse, written in place over the logits |
| `nf4_dequant_kernel` | [solution/kernels/nf4.py](solution/kernels/nf4.py) | bitsandbytes' double-quant absmax decode + NF4 decode to fp32 + autocast's fp16 cast: one pass to fp16 |
| `cast_fp16_kernel` | [solution/kernels/cast.py](solution/kernels/cast.py) | autocast's fp16 copy of the fp32 tied embedding for lm_head: cast one 58 MB vocabulary slice at a time, in forward and again in backward, instead of a 467 MB copy kept across the step |

The kit's example SwiGLU kernel still does the MLP activation, now on fp16 tensors; it does not
count as ours, and our kernels were checked against `check_rules.py`'s similarity test (max 0.48).

## Integration — `solution.apply()`

`apply()` installs class/function patches that are looked up at call time
([solution/patches/](solution/patches/)):

- `Qwen2DecoderLayer.forward`, `Qwen2RMSNorm.forward`, `Qwen2ForCausalLM.forward` — the fast path
  above ([qwen2.py](solution/patches/qwen2.py));
- `bitsandbytes.matmul_4bit` — dequant with our kernel + `F.linear`, backward `grad @ W`
  ([bnb.py](solution/patches/bnb.py));
- `trl.SFTTrainer.compute_loss` — uses Soup 0.77.0's own path for a forward without logits
  (#1693, `soup_cli.utils.stream_loss_chunk`): TRL's `entropy`, `mean_token_accuracy` and
  `num_tokens` are logged by Soup's `_log_trl_metrics` (TRL's formulas) from the CE kernel's
  per-token entropy and argmax, and the rewind recorder takes each row's loss from
  `trainer._soup_chunked_step`. The logits are then not returned at all, so nobody upcasts or
  copies them, and the CE backward writes its gradient into their buffer
  ([metrics.py](solution/patches/metrics.py)). Only libraries the rules name are patched.

Each fast path checks its preconditions (CUDA, fp16 autocast, frozen fp32 norms, one vanilla LoRA
adapter, no hooks, no KV cache, …) and otherwise calls the original. Nothing about the task
changes: same model, data, batches, LoRA (dropout uses the same RNG calls in the same order),
optimizer, schedule, Soup settings and outputs (`rewind.jsonl`, entropy, accuracy, token counts).

## Numerical correctness

`python -m pytest solution -q` (GPU) or `TRITON_INTERPRET=1 python -m pytest solution -q` (CPU):

Measured on the Kaggle T4 (run 4, commit `07de768`: **30 passed, 0 failed**; real shapes
4 x 512 tokens, hidden 1536, 12/2 heads x 128, vocabulary 151,936):

| Test | Reference | Result on the T4 |
|---|---|---|
| RMSNorm fwd/bwd, with/without residual add | Qwen2RMSNorm in fp32 + autograd | fp32 out ≤ 2e-6, fp16 outs ≤ 1 ulp, dx ≤ 1e-4, fp16 dx = round(dx) exactly |
| RoPE + LoRA add, fwd/bwd, shared and per-row positions | `apply_rotary_pos_emb` + `.half()` | bitwise equal, forward and backward |
| Cross-entropy at 4 x 512 x 151,936, sum/mean reduction, padding, prompt masking, in-place grad | `ForCausalLMLoss` on fp32 logits, TRL entropy, `argmax`, Soup row losses | loss error 0.0, entropy ≤ 2.9e-6, argmax equal, grad ≤ 2 fp16 ulp |
| NF4 dequant, 4 real shapes x double quant on/off | bitsandbytes `dequantize_4bit` | **bitwise equal** (8/8) |
| NF4Linear forward and backward | bitsandbytes `matmul_4bit` path | bitwise equal |
| Whole training step through the patched `SFTTrainer.compute_loss`, tiny Qwen2 in 4-bit NF4 + LoRA | original transformers/peft/bnb, fp32 logits as accelerate gives them, TRL formulas, Soup `row_losses` | loss 6.918153 vs 6.918151; entropy, accuracy, token and rewind counts equal; LoRA grads rel. ≤ 7.5e-4 |
| lm_head in 8 vocabulary slices, fwd/bwd, 1 x 512 x 1536 x 151,936 | autocast `F.linear` on fp16 | passed |
| Soup's 79 regression tests with `apply()` | — | **79 passed** |

The same tests run on CPU in the Triton interpreter with small shapes
(`TRITON_INTERPRET=1 python -m pytest solution -q`).

## Performance and memory (Kaggle T4)

Official `harness/run_task.py --repeats 2` (base, solution, solution, base in one Kaggle
session) and `harness/check_rules.py`, commit `07de768`, Tesla T4 (all runs, every kernel's
time: [docs/RESULTS.md](docs/RESULTS.md)):

| Metric | Base Soup | Optimized | Improvement |
|---|---|---|---|
| Training time (`soup train`, median of 2) | 76.25 s | **62.62 s** | **x1.218** faster |
| 64 training steps | 54.26 s | 40.43 s | x1.342 |
| Peak GPU VRAM (nvidia-smi, max of 2) | 14,345 MiB | **6,421 MiB** | **x2.234** less (−7,924 MiB) |
| Evaluation loss (public rows 40000–40255) | 2.04968 | 2.04967 | −0.000 % |
| Our kernels' share of training time (check 4) | | 14.7 % | ≥ 5 % required |
| `check_rules.py` | | **ALL 10 CHECKS PASSED** | |
| GPU tests (`pytest solution`) / Soup tests | | 30 / 30 passed, 79 / 79 passed | |

Earlier runs, same harness: run 1 (`cbbbb09`, 1 repeat) 85.09 → 64.67 s (x1.316), 14,345 →
6,821 MiB (x2.103), own kernels 20.1 %; run 2 (`2a1414d`, faster NF4 kernel) 76.36 → 62.77 s
(x1.216), 6,821 MiB (x2.103); run 3 (`9e89c05`, lm_head in slices) 76.55 → 62.77 s (x1.220),
6,421 MiB (x2.234). All 10 checks passed in every run. Base
Soup's own wall time varies between Kaggle sessions (85.1 s vs 76.4 s), so compare ratios within
a run.

Per-kernel benchmark against the PyTorch ops of base Soup (`tools/bench_kernels.py`, T4, real
shapes, forward + backward):

| | Base ops | Ours | Speedup | Extra memory |
|---|---|---|---|---|
| residual add + RMSNorm (+ fp16 copies) | 2.639 ms | 0.909 ms | x2.90 | 96 → 42 MB |
| LoRA add + RoPE + fp16 cast (q, k) | 2.926 ms | 0.613 ms | x4.77 | 85 → 14 MB |
| cross-entropy + entropy, 4 x 512 x 151,936 | 129.4 ms | 18.2 ms | x7.12 | 3,564 → 594 MB |
| NF4 dequant 8960 x 1536 | 1.016 ms | 0.222 ms | x4.58 | 79 → 26 MB |

## Reproducibility

Kaggle: **Create → New Notebook → File → Import Notebook** → [kaggle_notebook.ipynb](kaggle_notebook.ipynb),
**Accelerator GPU T4 x2**, **Internet on**, **Run All** (~25 min with the jury's two repeats).
The repository is private: add a Kaggle secret `GITHUB_TOKEN` (or `GITHUB_TOKENS`) with a
fine-grained token, Contents: Read-only for this repository. Locally on Linux with a CUDA GPU:

```bash
pip install "soup-cli[train]==0.77.0" "transformers==5.16.1" "peft==0.20.0" "trl==0.29.1" \
    "bitsandbytes==0.50.2" "accelerate==1.14.0" pytest
python task/prepare_data.py
python -m pytest solution -q
SOUP_APPLY_SOLUTION=1 python -m pytest tests -q
python tools/bench_kernels.py          # per-kernel latency / memory vs PyTorch -> runs/bench_kernels.json
python harness/run_task.py --repeats 2 # base, solution, solution, base -> runs/result.json
python harness/check_rules.py
python harness/score.py runs/result.json
```

## Kaggle notebook

Public notebook: _link pending (saved version with `COMMIT` = the final commit)_.

## Final commit

_link pending_

## Limitations

- Measured on the public rows with the official harness; the jury's hidden rows and seed can
  move the numbers (base Soup's own time already varies by ~10 % between Kaggle sessions).
- The fast path is written for this task's case: Qwen2, fp16 autocast, NF4 (double-quant) or
  plain frozen linears, one vanilla LoRA adapter on attention projections, no LoRA on the MLP.
  Other cases (bf16 GPUs, DoRA, gradient checkpointing, generation) run the original code.
- Triton compile time counts in the measured wall time (7 kernels + the example's 2).
- The MLP's gate/up activations (2 x fp16 [tokens, 8960] per layer) are the largest remaining
  memory.
- `trl.SFTTrainer.compute_loss` is replaced for the plain training case (no liger, prompt tuning,
  aux loss, label smoothing or custom loss; those run TRL's original). The metric columns it
  logs are Soup's own no-logits path, so they follow Soup 0.77.0 / TRL 0.29.1 exactly.
- The k gradient is summed over GQA groups in fp16 (by `repeat_kv`'s backward) before the
  inverse rotation, one rounding more than base Soup (fp32); v and q are unchanged.

## References

- Online softmax normalizer: M. Milakov, N. Gimelshein, *Online normalizer calculation for
  softmax*, 2018 — used for the single-pass loss/entropy kernel.
- Fused cross-entropy on chunks of the vocabulary and in-place gradients: Liger Kernel
  (LinkedIn), Unsloth — ideas only; not used, not copied.
- RMSNorm: B. Zhang, R. Sennrich, *Root Mean Square Layer Normalization*, 2019; RoPE: J. Su et
  al., *RoFormer*, 2021; NF4 / double quantization: T. Dettmers et al., *QLoRA*, 2023.
- Triton tutorials (fused softmax, layer norm) for the row-per-program pattern.

## License

Apache-2.0, see `LICENSE` and `NOTICE`. The five test files come from Soup v0.77.0 (Apache-2.0).
Data: [AmanMussa/kazakh-instruction-v2](https://huggingface.co/datasets/AmanMussa/kazakh-instruction-v2)
(MIT on its card), a Kazakh translation of [Stanford Alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca)
(CC BY-NC 4.0). Model: [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) (Apache-2.0).
