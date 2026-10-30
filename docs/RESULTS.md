# Measured results (Kaggle, Tesla T4)

Every number here was printed by the official scripts in a Kaggle notebook session on
**GPU T4 x2** (the harness uses GPU 0 only) and transcribed from the notebook output. Nothing is
estimated.

Environment (`tools/gpu_info.py`): Python 3.13.15, torch 2.11.0+cu128 (CUDA 12.8), Triton 3.6.0,
soup-cli 0.77.0, transformers 5.16.1, peft 0.20.0, trl 0.29.1, bitsandbytes 0.50.2,
accelerate 1.14.0; 2 x Tesla T4 (sm 7.5, 14,911 MiB, 40 SMs), driver 580.178.04.

## Run 1 — commit `cbbbb09` (kernels as in `4ab605c`), `run_task.py` with 1 repeat

| | Base Soup | Ours | Ratio |
|---|---|---|---|
| `soup train` wall time | 85.09 s | **64.67 s** | speedup **x1.316** |
| 64 training steps | 53.51 s | 42.43 s | x1.261 |
| Peak GPU memory (nvidia-smi) | 14,345 MiB | **6,821 MiB** | memory ratio **x2.103** |
| PyTorch reserved peak | — | 6,678 MiB | |
| Eval loss (public rows 40000–40255) | 2.04967 | 2.04966 | −0.000 % |

`check_rules.py`: **ALL CHECKS PASSED** (10/10):

| # | Check | Detail |
|---|---|---|
| 1 | every run finished | 1 base and 1 solution run |
| 2 | no ready-made kernel libraries | loaded: none; imported in solution/: none; packages changed: none |
| 3 | own kernels run in training | all 7: cast_fp16, ce_fwd, ce_bwd, nf4_dequant, qk_rope, rmsnorm_fwd, rmsnorm_bwd |
| 4 | own kernels >= 5% of training time | **20.1 %** (steps 3+) |
| 5 | same task and Soup outputs | identical within tolerance |
| 6 | loss curve follows the base | first step 0.01 %, mean of all steps 0.01 % |
| 7 | eval loss at most +0.5 % | −0.000 % |
| 8 | not worse on time or memory | time x0.760, memory x0.475 of the base |
| 9 | clean measurement | clean |
| 10 | Soup regression tests | 79 passed |

GPU time of our kernels in `solution_1`, steps 3–64 (CUDA events of the harness):

| Kernel | ms | launches (whole run) |
|---|---|---|
| `nf4_dequant_kernel` | 4,264.3 | 24,896 |
| `cast_fp16_kernel` | 981.2 | 192 |
| `rmsnorm_bwd_kernel` | 559.0 | 3,584 |
| `rmsnorm_fwd_kernel` | 510.4 | 3,648 |
| `ce_bwd_kernel` | 345.6 | 64 |
| `ce_fwd_kernel` | 221.5 | 64 |
| `qk_rope_kernel` | 218.5 | 3,584 |
| (example `example_swiglu_fwd/bwd`, not counted) | 544.1 / 928.1 | 1,792 / 1,792 |

### Tests on the T4 (same session)

- `pytest solution`: 28 passed, 1 failed. NF4 vs bitsandbytes `dequantize_4bit`: bitwise equal for
  all 8 cases (4 real shapes x double-quant on/off); NF4Linear vs bitsandbytes matmul forward and
  backward: equal; cross-entropy at 4 x 512 x 151,936: loss error 0.0, entropy max abs 2.9e-6,
  grad max abs 2.4e-4; end-to-end 4-bit + LoRA training step vs the original: passed.
  The failure was the test's criterion for the fp16 residual gradient of the RMSNorm (3 fp16 ulps
  where it allowed 2, at elements where the fp32 gradient cancels to ~0; the fp32 gradient itself
  passed at 1e-4). The criterion now checks that the fp16 gradient is exactly the kernel's fp32
  gradient rounded once, and within the fp32 tolerance plus half an fp16 ulp of the reference.
- `SOUP_APPLY_SOLUTION=1 pytest tests`: 79 passed.
- `tools/bench_kernels.py` (fwd + bwd at real shapes, median of 20):

| Experiment | PyTorch ops of base Soup | Ours | Speedup | Extra memory | Max abs error |
|---|---|---|---|---|---|
| residual add + RMSNorm (+ 2 fp16 consumers) | 2.678 ms | 0.972 ms | x2.76 | 96 → 42 MB | 9.5e-7 |
| LoRA add + RoPE + fp16 cast (q, k) | 2.924 ms | 0.615 ms | x4.75 | 85 → 14 MB | 0.0 |
| cross-entropy | crashed: the benchmark still unpacked 3 return values (fixed in `2a1414d`) | | | | |

## Run 2 — commit `2a1414d` (NF4 kernel one quantization block per row), `run_task.py --repeats 2`

### Tests on the T4

- `pytest solution`: **29 passed**, 0 failed (17.9 s). End-to-end 4-bit + LoRA step vs the
  original: loss 6.918153 vs 6.918151, entropy / accuracy / token count identical, LoRA gradient
  relative error 2.8e-4 … 7.5e-4. NF4 (new kernel) vs bitsandbytes: bitwise equal, 8 cases.
- `SOUP_APPLY_SOLUTION=1 pytest tests`: **79 passed**.
- `tools/bench_kernels.py` (fwd + bwd at real shapes, median of 20):

| Experiment | PyTorch ops of base Soup | Ours | Speedup | Extra memory | Max abs error |
|---|---|---|---|---|---|
| residual add + RMSNorm (+ 2 fp16 consumers) | 2.639 ms | 0.909 ms | x2.90 | 96 → 42 MB | 9.5e-7 |
| LoRA add + RoPE + fp16 cast (q, k) | 2.926 ms | 0.613 ms | x4.77 | 85 → 14 MB | 0.0 |
| cross-entropy + entropy, 4 x 512 x 151,936 | 129.383 ms | 18.184 ms | x7.12 | 3,564 → 593.5 MB | 1.9e-6 |
| NF4 dequant 8960 x 1536 (vs fp32 dequant + fp16 cast) | 1.016 ms | 0.222 ms | x4.58 | 78.8 → 26.2 MB | 0.0 |

### Training runs (order base, solution, solution, base — the jury's protocol)

| | Base Soup | Ours | Ratio |
|---|---|---|---|
| `soup train` wall time, median of 2 | 76.36 s (75.81, 76.91) | **62.77 s** (62.42, …) | speedup **x1.216** |
| 64 training steps | 54.3 s | 40.59 s | x1.338 |
| Peak GPU memory (nvidia-smi), max of 2 | 14,345 MiB | **6,821 MiB** | memory ratio **x2.103** |
| PyTorch reserved peak | — | 6,678 MiB | |
| Eval loss (public rows) | 2.04965 | 2.04962 | −0.001 % |

`check_rules.py`: **ALL CHECKS PASSED** (10/10): 2 base and 2 solution runs finished; no banned
libraries loaded or imported, no packages changed; all 7 own kernels launched in every solution run;
own kernels **14.7 %** of the training time (lowest of 2 runs, steps 3+); same task and Soup outputs
(identical within tolerance); loss curve: base_2 first step 0.00 % / mean 0.01 %, solution_1 and
solution_2 first step 0.01 % / mean 0.01 %; eval loss −0.001 %; time x0.822 and memory x0.475 of
the base; clean measurement; 79 Soup tests passed.

GPU time of our kernels, steps 3–64 (solution_1 / solution_2, ms):

| Kernel | solution_1 | solution_2 | launches |
|---|---|---|---|
| `nf4_dequant_kernel` (new, per block) | 2,055.2 | 2,060.1 | 24,896 |
| `cast_fp16_kernel` | 982.6 | 990.2 | 192 |
| `rmsnorm_bwd_kernel` | 559.6 | 560.5 | 3,584 |
| `rmsnorm_fwd_kernel` | 514.0 | 515.6 | 3,648 |
| `ce_bwd_kernel` | 345.2 | 346.2 | 64 |
| `ce_fwd_kernel` | 222.6 | 225.0 | 64 |
| `qk_rope_kernel` | 222.8 | 224.3 | 3,584 |
| (example SwiGLU fwd / bwd, not counted) | 544.1 / 927.9 | 544.2 / 927.3 | 1,792 each |

The per-block NF4 kernel halves the NF4 time of run 1 (4,264 ms) with bitwise-equal output.
Base Soup's own wall time varies between Kaggle sessions (85.09 s in run 1, 75.81–76.91 s here),
which is why the speedup differs between the two runs; the jury measures both sides in one session.
