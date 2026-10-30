# Baseline profile

**Status: preliminary analysis, not our measurement.** The numbers below are either the starter
kit's own Kaggle T4 measurement (README of the kit) or analytical estimates derived from the code
paths in `docs/REPOSITORY_ANALYSIS.md`. Our measured profile comes from
`python harness/run_task.py --profile` (`runs/solution_profile/profile.json`) on Kaggle and will
replace this file.

## Measured by the kit (base Soup 0.77.0, Kaggle T4)

| | |
|---|---|
| Whole `soup train` | 79–83 s (56–61 s are the 64 steps) |
| Peak GPU memory (nvidia-smi) | ~14,350 MiB |
| GPU time split | matmul ~36%, element-wise + casts ~44%, vocab softmax/CE ~7%, attention ~5%, NF4 dequant ~5% |

## Estimated activation memory kept for backward (batch 4 x 512 = 2048 tokens)

U = one fp16 [2048, 1536] tensor = 6.3 MB. Per decoder layer, base Soup:

| Op | Kept for backward | Size |
|---|---|---|
| input RMSNorm (fp32) | input, normalized output | 4U |
| LoRA q, v | dropout mask, fp16 cast of the dropout output | 3U |
| RoPE q, k (fp32) | q, rotate_half(q), k, rotate_half(k) | ~4.7U |
| SDPA | q, repeated k/v, output (fp16) | ~4U |
| post-attention RMSNorm (fp32) | input, normalized output | 4U |
| MLP (fp32 because bnb returns the input dtype) | gate, silu(gate), up: 3 x [2048, 8960] fp32 | 35U |
| **total** | | **~55U ≈ 345 MB, x 28 layers ≈ 9.7 GB** |

Head of the model at the peak (estimates): fp16 lm_head weight copy 467 MB, fp32 log-softmax
1.2 GB, fp32 logits returned by accelerate 1.2 GB, TRL accuracy's contiguous fp32 copy 1.2 GB.

## Element-wise traffic (estimate)

The MLP alone moves ~0.77 GB per layer forward in fp32 casts / silu / product (≈ 21 GB per step
forward, ~2x that in backward) — at ~250 GB/s on a T4 this is a large part of the 44%
element-wise share. NF4 weights are dequantized to fp32 (4 B/weight) and cast again to fp16 on
every forward (~10.5 B/weight of traffic vs 2.5 B for a direct fp16 dequant).

## What this predicts for our solution (to be verified)

| | per layer kept | whole model |
|---|---|---|
| ours | ~21U ≈ 133 MB | ≈ 3.7 GB activations, head ≈ 1.2 GB at the peak |

Optimization potential, in order: MLP dtype flow (memory and element-wise time), lm_head / loss /
metrics (memory), norms and RoPE (element-wise time), NF4 dequant (traffic).
