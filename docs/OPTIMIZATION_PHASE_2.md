# Optimization phase 2

Branch `optimization-phase-2`, started from `612bb32` (validated code `07de768`: x1.218 speed,
x2.234 memory). Every number below was measured on a Kaggle **Tesla T4** (GPU T4 x2 session, the
harness uses GPU 0) and read from the notebook output; nothing is estimated unless the row says
"estimate". Base and solution are always compared within one session.

Tools added for this phase:

- `tools/profile_phase2.py`: runs `harness/_train.py` (base or solution) three times under
  different instruments: a wall-clock timeline (20 ms stack sampler, phase marks, every Triton
  compile, per-step tokens / time / peak memory, nvidia-smi timeline), a CUDA memory snapshot
  of the step peak (`torch.cuda.memory._record_memory_history`), and torch.profiler kernel
  tables by category.
- `tools/analyze_phase2.py`: compact text views of those reports.
- `tools/run_variants.py`: several commits (git worktrees) against one base run in one session.
- `tools/probe_attention.py`: GQA attention variants on the GPU.

## 1. Deep profile (commit `93bebbf` = code of `07de768`, T4, seed 1, public rows)

### Where the wall time goes

| Phase (s from child start) | Base | Solution `07de768` |
|---|---|---|
| imports, CLI, data, tokenizer (until `from_pretrained`) | 12.1 | 12.2 |
| 4-bit model load | 2.3 | 2.3 |
| PEFT / prepare / trainer init | 3.5 | 3.4 |
| step 0 (compile, cuBLAS / CUDA module init) | 1.3 | **6.4** |
| steps 1–63 | 52.5 | 34.1 |
| save adapter | 0.2 | 0.2 |
| process start + exit outside the marks | 3.6 | 3.7 |
| **`soup train` wall** | **75.5** | **62.9** |

- ~22 s of every run is not training. `importlib.metadata.packages_distributions()` alone takes
  ~4.3 s (called at import by both transformers and trl, ~2.1 s each, scanning every package of the
  Kaggle image).
- Our step 0 is 5.1 s longer than base's: 9 Triton compiles (2.4 s measured inside
  `JITFunction._do_compile`) plus their launchers / module loads.

### Tokens: 42% of the work is padding

TRL's collator pads each batch to its longest row. Measured over the 64 steps: **52,890 real
tokens of 91,856 processed (57.6%)**; 33,608 tokens are supervised. The largest batch has
**1,427 real tokens** (vs 2,048 padded); 27 of 64 batches are padded to the full 512.

### GPU time per step (torch.profiler, steps 5–8)

| Category | Base ms/step | Solution ms/step |
|---|---|---|
| GEMM (cuBLAS, fp16 tensor cores) | 369.1 | **408.4** (73%) |
| element-wise | 255.1 | 21.7 |
| copies / casts | 177.6 | 15.1 |
| bnb NF4 dequant / our `nf4_dequant_kernel` | 34.8 | 30.9 |
| attention (cutlass mem-efficient fwd 17.4 + bwd 43.6) | (in other) | 61.0 |
| example SwiGLU | – | 27.7 |
| our RMSNorm / cast / CE / RoPE | – | 19.5 / 15.4 / 10.5 / 3.7 |
| optimizer | 1.0 | 1.0 |
| **total** | **927** | **562** |

The GEMMs run at ~27 TFLOPS (≈11 TFLOP per step on 1,815 padded tokens on average), close to
what a 70 W T4 sustains: the remaining speed has to come from doing less work (padding), not from
faster GEMMs. CPU side: ~1,800 kernel launches and ~24 host syncs per step; the GPU stays busy.

### Memory at the peak of a step (allocator trace, peak 6,114 MiB at step 3)

| Owner | MiB | What |
|---|---|---|
| `bnb.py` NF4Linear forward | 1,961 | gate / up outputs kept by SwiGLU for backward (2 x [2048, 8960] fp16 x 28) |
| `prepare_model_for_kbit_training` | 891 | tied embedding / lm_head upcast to fp32 |
| bitsandbytes `Params4bit` | 625 | NF4 weights + absmax |
| `Qwen2ForCausalLM` fast path | 594 | logits [2048, 151,936] fp16 (gradient written in place) |
| peft LoRA (`_project`) | 344 | fp16 lora_A inputs kept for the LoRA weight gradient |
| `repeat_kv` | 336 | K and V repeated to 12 heads, kept by SDPA |
| RMSNorm forward | 336 | fp32 mid-layer residual kept for the norm backward |
| decoder layer output | 336 | fp32 residual stream (next layer's norm input) |
| SDPA | 227 | q, output, log-sum-exp |
| RoPE | 168 | fp16 rotated q |
| dropout | 162 | LoRA dropout masks |
| cast slice / LoRA / Adam / misc | ~120 | |

Activations: ~22.6 fp16 [tokens, 1536] units per token and layer ≈ **68 KB per token per
layer**, 1.9 MB per token for the 28 layers. nvidia-smi peak = PyTorch reserved (6,278) + ~143
MiB context; reserved − allocated ≈ 150 MiB (fragmentation is small with expandable segments).

Base peak (13,373 MiB): fp32 projection outputs of bitsandbytes (3,920), SiLU (1,960),
fp32 CE copies (1,187), fp32 embedding (891), SDPA (731), dequant buffers (625), ...

### Triton kernels (registers / spills)

From the compiled kernels' metadata: no kernel spills; `cast_fp16_kernel` 128 registers,
`ce_fwd_kernel` 64, `ce_bwd_kernel` 42; all kernels compile in 0.06–0.25 s except the first
(1.3 s, Triton's own initialization).

## 2. Ranked opportunities (from the profile)

| # | Opportunity | VRAM | Speed | Complexity | Correctness risk | Rule risk |
|---|---|---|---|---|---|---|
| 1 | Remove padding inside the batch (packed decoder, per-row causal attention) | −25 to −30% of activations at the peak (1,427 vs 2,048 tokens) | −40% of GEMM / element-wise work | medium | low if the dropout masks stay the same | none (explicitly allowed) |
| 2 | Recompute layers in backward under an activation budget | up to −2.4 GB | +0–30% of the steps that exceed the budget | low (torch.utils.checkpoint, RNG preserved) | low | none (allowed, time counts) |
| 3 | Store the tied embedding in fp16 (its values are exactly fp16) | −467 MB | −15 ms/step cast | low | none if verified bit-exact at runtime | low |
| 4 | Fused chunked lm_head + CE, no logits tensor | −logits (594 MB at 2,048 tokens) | ±0; backward GEMM only on supervised rows (−37% of it) | medium | low (gradient formed with the scaler's scale, checked in backward) | none |
| 5 | Overlap Triton compiles with Soup's startup (background thread) | 0 | up to −5 s of wall | low | none | low |
| 6 | Keep K/V un-repeated for the attention backward | −195 MB at 1,427 tokens | +0.6 ms/layer (probe) | medium | low | none |
| 7 | LoRA branch saving a bitmask + fp16 input only | −1 to −2 units/token/layer (~110 MB) | ±0 | medium | low | none |
| 8 | Own varlen causal flash attention (Triton, GQA) | −K/V copies, no per-row loop | attention 61 → ~25 ms/step (estimate) | high | medium | none |
| 9 | Fuse NF4 dequant into the GEMM | −28 MB | −31 ms/step at best, but a Triton GEMM on sm75 risks being slower than cuBLAS | high | medium | none |
| 10 | Second `packages_distributions()` scan (trl import) | 0 | −2 s wall | low | none | medium (needs a stdlib memo) |

## 3. Experiments

All runs: `tools/run_variants.py` (one base run, then each commit with `--only solution`), GPU
tests (`pytest solution`) in each worktree, Kaggle T4, public rows, seed 1.

### Session 1 (base 75.1 s / 14,345 MiB / loop 53.16 s / eval 2.04962)

| Commit | Change | GPU tests | Wall s | Peak MiB | Loop s | Eval loss | Own share | Speed | Memory |
|---|---|---|---|---|---|---|---|---|---|
| `07de768` | previous best | – | 61.76 | 6,421 | 39.79 | 2.04964 | 19.3% | x1.216 | x2.234 |
| `d421540` | E11 packed decoder | 32 passed | 53.14 | 5,087 | 31.12 | 2.04965 | 21.2% | x1.413 | x2.820 |
| `6226a5e` | E11 + E12 fp16 embedding | 32 passed | 52.44 | 4,587 | 30.45 | 2.04968 | 18.1% | x1.432 | x3.127 |

- E11: median step 0.377 s (was 0.537 s); torch max allocated 4,719 MiB.
- E12: exactly −500 MiB of peak (the fp32 embedding becomes fp16, the per-step cast disappears:
  `cast_fp16_kernel` 968 → 3 ms); median step 0.362 s.

### Session 2 (base 78.0 s / 14,345 MiB / loop 54.69 s / eval 2.04965)

| Commit | Change | GPU tests | Wall s | Peak MiB | Loop s | Eval loss | Own share | Speed | Memory |
|---|---|---|---|---|---|---|---|---|---|
| `6226a5e` | E11 + E12 | 32 passed | 53.29 | 4,587 | 31.32 | 2.04966 | 17.2% | x1.464 | x3.127 |
| `d2c649d` | + E13 fused head + CE | 33 passed | 54.44 | 4,247 | 32.57 | 2.04969 | 17.3% | x1.433 | x3.378 |
| `2a9c3de` | + E14 recompute, budget 1100 | 34 passed | 57.59 | 3,483 | 35.39 | 2.04963 | 17.4% | x1.354 | x4.119 |
| `5fb0fe8` | + E16 background compile | **1 failed** | 53.85 | 3,523 | 30.42 | 2.04959 | 17.5% | x1.448 | x4.072 |

E16's failure: the warm-up thread drew `torch.randn` on CUDA, advancing the CUDA RNG that draws
the LoRA dropout masks (timing-dependent). Fixed in E16b (`0927915`): deterministic inputs.

### Session 3 (base 75.95 s / 14,345 MiB / loop 54.08 s / eval 2.04965), all 34 GPU tests passed

| Commit | ACT_BUDGET_MIB / HEAD_ROWS | Wall s | Peak MiB | Loop s | Eval loss | Own share | Speed | Memory | Median step |
|---|---|---|---|---|---|---|---|---|---|
| `0927915` | 1100 / 256 (E16b) | 53.79 | 3,523 | 30.70 | 2.04965 | 17.8% | x1.412 | x4.072 | 0.421 |
| `718248e` | 1600 / 256 | 51.73 | 3,549 | 28.43 | 2.04964 | 17.4% | x1.468 | x4.042 | 0.393 |
| `d757f72` | 1600 / 512 | 51.49 | 3,549 | 28.49 | 2.04969 | 17.5% | x1.475 | x4.042 | 0.389 |
| `40cb962` | no recompute / 512 | 50.73 | 4,327 | 27.55 | 2.04962 | 17.5% | x1.497 | x3.315 | 0.391 |

Below a 1,600 MiB budget the peak no longer follows the layer activations (3,523 at 1,100): the
extra recomputation only costs time. Candidate: `d757f72`.

### Official protocol on `d757f72` (budget 1600 / head 512, before E17)

`run_task.py --repeats 2`: base 76.78 / 81.11 s (median 78.94 s), ours 51.18 / 52.39 s (median
51.78 s); peak 14,345 → 3,549 MiB; eval loss 2.0497 → 2.04964 (−0.003 %); **speedup x1.524,
memory x4.042**; 64 steps 56.88 → 28.63 s. check_rules 1–9 PASS (own kernels 13.9 %, loss curve
first step ≤ 0.03 %, mean 0.01 %), 10 run separately: 79 passed; GPU tests 34 passed.

The memory snapshot of that commit put the allocator peak (3,110 MiB) at **setup**, not training:
`storage.compact_tied_embedding` compared `w16.float()` with the fp32 weight, a full 891 MiB fp32
copy next to the fp32 weight and its fp16 copy. E17 (`54bf977`) checks in 8,192-row blocks.

### Session 4 (E17; base 90.72 s / 14,345 MiB / loop 56.65 s / eval 2.04962 — a slow session)

| Commit | ACT_BUDGET_MIB | Wall s | Peak MiB | Loop s | Eval loss | Own share | Speed | Memory | Median step |
|---|---|---|---|---|---|---|---|---|---|
| `183112b` | none | 56.08 | 4,327 | 31.81 | 2.04964 | 15.6% | x1.618 | x3.315 | 0.447 |
| `e71874e` | 1600 | 57.03 | 3,309 | 32.72 | 2.04965 | 15.9% | x1.591 | x4.335 | 0.436 |
| `e3ece01` | 1100 | 58.88 | 2,903 | 34.40 | 2.04965 | 15.7% | x1.541 | x4.941 | 0.482 |
| `b1cc796` | 700 | 62.75 | 2,371 | 38.51 | 2.04962 | 15.5% | x1.446 | x6.050 | 0.530 |

GPU tests on E17: 34 passed. With the setup peak gone, the peak follows the activation budget.
Allocator peak of `e3ece01` (2,382 MiB traced) is in training, in the fused head's forward: NF4
weights 625, fp16 embedding 448, gate/up outputs of the kept layers 510, checkpoint inputs 174,
logits chunk 156, LoRA inputs 92, repeat_kv 87, norms 87, ...

Versions: A = `07de768` (validated baseline), B (best memory) = `b1cc796`, C (best combination)
= `e3ece01`.

### Official protocol on C = `e3ece01` (E17, budget 1100, head 512) — all 10 checks PASS

`run_task.py --repeats 2` (base, sol, sol, base; a slow Kaggle session): base 81.34 / 86.35 s
(median 83.84 s), ours 59.22 / 57.52 s (median 58.37 s); peak 14,345 → **2,903 MiB**; eval loss
2.04965 → 2.04965 (+0.000 %); **speedup x1.436, memory x4.941**; 64 steps 61.14 → 34.55 s.
`check_rules.py`: ALL 10 PASS — own kernels 12.4 % (lowest of 2 runs), loss curve first step ≤ 0.03 %
and mean 0.01 %, time x0.696 / memory x0.202 of the base, 79 Soup tests passed. GPU tests: 34 passed.

### Session 5 (base 77.98 s / 14,345 MiB / loop 55.32 s / eval 2.04964)

| Commit | Change | Wall s | Peak MiB | Eval loss | Speed | Memory | Median step |
|---|---|---|---|---|---|---|---|
| `e3ece01` | C (E17, 1100 / 512) | 58.43 | 2,903 | 2.04965 | x1.335 | x4.941 | 0.488 |
| `e10898b` | + E18 empty_cache after the embedding cast | 58.38 | 2,943 | 2.04966 | x1.336 | x4.874 | 0.491 |
| `56dfc33` | + E18, HEAD_ROWS 256 | 58.88 | 2,763 | 2.04965 | x1.324 | x5.192 | 0.501 |
| `82e0048` | + E18, budget 700 | 62.55 | 2,351 | 2.04966 | x1.247 | x6.102 | 0.536 |

E18 does not lower the peak (dropped). At budget 1100 the peak sits in the fused head: a 256-row
chunk takes 180 MiB off it for +0.45 s.

### Session 6 (base 78.53 s / 14,345 MiB / loop 55.61 s / eval 2.04965)

| Commit | Budget / HEAD_ROWS | Wall s | Peak MiB | Eval loss | Speed | Memory | Median step |
|---|---|---|---|---|---|---|---|
| `e3ece01` | C, 1100 / 512 | 59.24 | 2,903 | 2.04961 | x1.326 | x4.941 | 0.491 |
| `bba395e` | C2, 1100 / 256 | 59.59 | 2,743 | 2.04962 | x1.318 | x5.230 | 0.497 |
| `ef8cd85` | C3, 1100 / 128 | 59.67 | 2,723 | 2.04965 | x1.316 | x5.268 | 0.506 |
| `367177c` | B2, 700 / 256 | 62.50 | 2,371 | 2.04964 | x1.256 | x6.050 | 0.541 |

GPU tests on C2: 34 passed. Candidate C becomes C2 (`bba395e`).

### Official protocol on C2 = `bba395e` (E17, budget 1100, head 256) — all 10 checks PASS

`run_task.py --repeats 2` (base, sol, sol, base): base 83.3 / 86.09 s (median 84.69 s), ours
58.03 / 58.22 s (median 58.12 s); peak 14,345 → **2,743 MiB**; eval loss 2.04967 → 2.04966
(-0.000 %); **speedup x1.457, memory x5.230**; 64 steps 62.24 → 34.1 s.
`check_rules.py`: ALL 10 PASS — own kernels 12.5 % (lowest of 2 runs; 12.6 % / 12.5 %), loss curve
first step ≤ 0.03 % and mean 0.01 %, time x0.686 / memory x0.191 of the base, 79 Soup tests passed.
GPU tests: 34 passed.

Final versions: A = `07de768` (validated baseline, main `612bb32`); B (best memory) = `367177c`
(budget 700 / head 256, x6.05 in comparative runs, not run through the official protocol);
C (winner, best combination) = `bba395e` (official: x1.457 speed, x5.230 memory, all 10 checks).
