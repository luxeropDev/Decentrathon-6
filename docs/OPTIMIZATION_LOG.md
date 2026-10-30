# Optimization log

GPU numbers come from `tools/bench_kernels.py` (`runs/bench_kernels.json`) and
`harness/run_task.py` on a Kaggle T4. **Rows marked "pending T4" have no measurement yet**;
nothing here is estimated and presented as measured.

## Decisions

| ID | Kernel / change | Configuration | Correctness (where verified) | Decision |
|---|---|---|---|---|
| E1 | fp16 data flow through the decoder layer (fp16 projections, fp16 MLP via the example SwiGLU) | — | integration test, CPU interpreter: loss rel. diff 1.6e-6, LoRA grads rel. err ≤ 1.4e-3 | in production |
| E2 | `rmsnorm_fwd_kernel` / `rmsnorm_bwd_kernel` (+ residual add, fp32 + 3 fp16 outputs) | 1 row / program, BLOCK=2048, 8 warps; runtime flags (1 compile each) | tests vs Qwen2RMSNorm: fp32 out ≤ 2e-6, fp16 outs ≤ 1 ulp, dx ≤ 1e-4 | in production |
| E3 | `qk_rope_kernel` (LoRA add + RoPE + fp16, fwd and bwd) | 1 token / program, 4 warps, FMA contraction off | bitwise equal to apply_rotary_pos_emb + `.half()`, fwd and bwd | in production |
| E4 | `ce_fwd_kernel` / `ce_bwd_kernel` (loss, lse, entropy from fp16 logits) | 1 row / program, BLOCK=4096, 8 warps | loss ≤ 1e-5 rel., entropy ≤ 1e-4, Soup row losses ≤ 1e-5, grad ≤ 2 fp16 ulp | in production |
| E5 | `nf4_dequant_kernel` (double-quant absmax + NF4 -> fp16) | BLOCK=2048, 4 warps, FMA off | bitwise vs reference decoding (CPU); vs bitsandbytes: test on T4 | in production (pending T4 bitwise test) |
| E6 | `cast_fp16_kernel` (lm_head weight, not kept across the step) | BLOCK=4096, 4 warps | equal to `.half()` | in production |
| E7 | metrics from the CE kernel; accelerate keeps the registered logits fp16 | — | entropy / row losses match fp32 references | in production |

## Measurements

| ID | Baseline latency | Optimized latency | Speedup | Memory before → after | Max abs error |
|---|---|---|---|---|---|
| E2 | pending T4 | | | | |
| E3 | pending T4 | | | | |
| E4 | pending T4 | | | | |
| E5 | pending T4 | | | | |
| whole run (`run_task.py`) | pending T4 | | | | |

## Next experiments (after the first T4 run)

1. Block sizes / warps of the CE kernels (4096/8 vs 2048/4, 8192/8) and RMSNorm (4 vs 8 warps).
2. Override TRL's accuracy to use an argmax from the CE kernel, then write the CE gradient in
   place into the logits buffer (−622 MB at the peak, Liger-style in-place gradient).
3. Warm-up compile of the kernels in a thread while Soup loads the model (compile time counts).
