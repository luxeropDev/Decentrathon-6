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
| E7 | metrics from the CE kernel through Soup's no-logits path (first version patched accelerate's `convert_to_fp32`; replaced because accelerate is not in the rules' list) | — | entropy, token counts, rewind counts equal to base; loss 1.6e-6 | in production |
| E8 | CE gradient written in place over the logits (they are not returned any more) | — | equal to the out-of-place gradient | in production |
| E9 | NF4 dequant one quantization block per row (absmax once per block, nibbles interleaved in registers) | 64 blocks / program, 4 warps | bitwise equal to bitsandbytes on the T4 (8/8) | in production: 4,264 → 2,055 ms per run |
| E10 | lm_head in 8 vocabulary slices (fp16 weight slice 58 MB instead of the 467 MB copy) | 8 slices, 16-row aligned | logits equal (CPU); end-to-end step test passed on the T4 | in production: peak 6,821 → 6,421 MiB |

## Measurements (Kaggle T4, `tools/bench_kernels.py` and `harness/run_task.py`)

| ID | Baseline latency | Optimized latency | Speedup | Memory before → after | Max abs error |
|---|---|---|---|---|---|
| E2 RMSNorm + residual add, fwd+bwd | 2.639 ms | 0.909 ms | x2.90 | 96 → 42 MB | 9.5e-7 |
| E3 LoRA add + RoPE, fwd+bwd | 2.926 ms | 0.613 ms | x4.77 | 85 → 14 MB | 0.0 |
| E4 cross-entropy + entropy, fwd+bwd | 129.383 ms | 18.184 ms | x7.12 | 3,564 → 593.5 MB | 1.9e-6 |
| E9 NF4 dequant 8960 x 1536 | 1.016 ms | 0.222 ms | x4.58 | 78.8 → 26.2 MB | 0.0 |
| whole run, run 1 (`cbbbb09`, 1 repeat) | 85.09 s, 14,345 MiB | 64.67 s, 6,821 MiB | x1.316 | x2.103 | eval −0.000 % |
| whole run, run 2 (`2a1414d`, E9) | 76.36 s, 14,345 MiB | 62.77 s, 6,821 MiB | x1.216 | x2.103 | eval −0.001 % |
| whole run, run 3 (`9e89c05`, E10) | 76.55 s, 14,345 MiB | 62.77 s, 6,421 MiB | x1.220 | x2.234 | eval +0.000 % |

All rows: [docs/RESULTS.md](RESULTS.md).

## Next experiments (after the first T4 run)

Our kernels already run near the T4's memory bandwidth (RMSNorm ~0.14 ms per 44 MB call, cast
~5 ms per 1.4 GB); what is left of a step is mostly cuBLAS GEMMs, SDPA and the example SwiGLU.
Remaining ideas, not done: block-size sweeps of the CE kernels; recomputing the MLP gate/up
projections in backward (−2 GB activations, but ~+20 % step time).
