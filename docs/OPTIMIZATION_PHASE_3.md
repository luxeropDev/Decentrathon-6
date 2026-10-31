# Optimization phase 3

Branch `optimization-phase-3`, started from C2 `bba395e` (official: x1.457 speed, x5.230 memory,
all 10 checks). Every number below was measured on a Kaggle **Tesla T4** (GPU T4 x2 session,
harness on GPU 0) and read from the notebook output, unless the row says "estimate" or "CPU".
Within a table all runs come from one Kaggle session; ratios are against that session's base.

## Hypotheses (lead engineer, reviewed by the critical reviewer and the performance researcher)

| ID | Change | Bottleneck it targets | Reviewer verdict |
|---|---|---|---|
| H1 | `Offload` in `solution/patches/packed.py`: the activations of the lowest layers over `ACT_BUDGET_MIB` go to pinned host memory on a side stream after each layer's forward and come back one layer ahead in backward (saved_tensors_hooks). Replaces recompute on CUDA. | recompute (+3.2 s at budget 1100 in phase 2) and the activations at the peak | GO with conditions: PCIe ≥ ~10 GB/s, source kept alive until its copy is done, prefetch buffers on the compute stream's pool |
| H2a | `RowAttention`: per-row causal attention with the same memory-efficient kernels SDPA runs, saving un-repeated k / v (−5,120 B per token and layer) | repeat_kv copies kept by SDPA | GO |
| H2-dropout | keep-masks straight from `aten::native_dropout` on one ones tensor per step (the kernel nn.Dropout runs, same RNG draw) | fill + scaled output + compare per projection | (researcher #6) |
| H3 | `import trl` inside `apply()` reuses the `packages_distributions()` mapping transformers computed at its own import | ~2.1 s second scan of every installed package | GO with conditions (start-up only, documented; the captain decides on rule risk) |

Rejected before implementation: a single shared fp16 LoRA input for q and v (not exact: 1/0.95 is
not a power of two), bit-packed masks (~38 MiB at the peak), streaming the NF4 weights (high
risk), HEAD_ROWS below 256, CUBLAS_WORKSPACE_CONFIG (allocator-settings rule).

## Session P3-1 (T4, `optimization-phase-3` at `99983ec`)

### PCIe probe (`tools/probe_offload.py`)

- 57 MB block: D2H 13.05 GB/s, H2D 12.30 GB/s (pinned, side stream).
- 99 MB block: D2H 13.08 GB/s, H2D 12.33 GB/s.
- 200 GEMMs 826x1536x8960: 192.7 ms alone, 205.3 ms with 20 x 57 MB D2H on a side stream
  (+6.5% while the copies run).

### Tests

- `pytest solution` on the T4 (code `99983ec`): **1 failed, 39 passed**. The failure was
  `test_row_attention_matches_sdpa[lens2]` (rows 300, 1, 129, 512) asserting bitwise equal
  gradients: PyTorch's memory-efficient attention backward is not deterministic on long rows, so
  SDPA is not bitwise equal to itself there. Fixed in `11603bd` (forward bit for bit, gradients
  within SDPA's own run-to-run spread); the integration tests (all six variants, including
  `packed-offload-all`) passed on the GPU.
- `SOUP_APPLY_SOLUTION=1 pytest tests`: 79 passed.

### Variants (`tools/run_variants.py --base`, one run each; `tools/p3_table.py`)

Start-up = wall − training loop (imports, model load, trainer init, save, exit).

| Variant | Commit | Wall s | Start-up s | Loop s | Median step s | Peak MiB | torch alloc / reserved MiB | Eval loss | Own share | Speed | Memory |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | – | 88.45 | 33.83 | 54.62 | 0.8669 | 14,345 | 13,373 / 14,202 | 2.04967 | – | 1 | 1 |
| C2 | `bba395e` | 55.91 | 24.18 | 31.73 | 0.4308 | 2,743 | 2,339 / 2,600 | 2.04966 | 17.6% | x1.582 | x5.230 |
| P3, offload, budget 1100 | `d75276d` | 52.70 | 22.11 | 30.59 | 0.4016 | 2,829 | 2,514 / 2,662 | 2.04964 | 17.1% | x1.678 | x5.071 |
| P3, offload, budget 400 | `c5a37ca` | 54.32 | 22.55 | 31.77 | 0.4200 | 2,311 | 2,057 / 2,142 | 2.04964 | 16.9% | x1.628 | x6.207 |
| P3, offload, budget 0 | `0de440e` | 56.77 | 23.20 | 33.57 | 0.4333 | 2,297 | 2,057 / 2,126 | 2.04961 | 16.6% | x1.558 | x6.245 |
| P3, recompute, budget 1100 | `a332f77` | 53.30 | 21.97 | 31.33 | 0.4483 | 2,683 | 2,331 / 2,540 | 2.04967 | 17.0% | x1.659 | x5.347 |

Reading (one run each, so ±~1 s of noise):

- H3 works: start-up 24.18 s (C2) → 21.97–23.2 s in every P3 variant (≈ −2 s).
- P3 with recompute (H2 + H3, no offload) is better than C2 on both axes: −2.6 s, −60 MiB.
- Offload at budget 1100 is the fastest loop (30.59 s) but its peak is higher than C2's: what is
  in flight and prefetched comes on top of the 1,100 MiB kept.
- Offload at budget 400: C2's loop time at −432 MiB. Phase 2's recompute at budget 700 reached
  2,371 MiB at ≈ +3.5 s, so at this memory offload is the cheaper way.
- Budget 0 is slower (PCIe-bound) and gives no more memory: the allocator peak (2,057 MiB) is the
  same as at 400, so below ~400 the activations are no longer what sets the peak.

Raw outputs: `/kaggle/working/p3_raw/<commit>/` (result.json, metrics, logs), `p3_probe.log`,
`p3_pytest.log`, `p3_variants.log` in that Kaggle session.

## Session P3-1, round 2 (same Kaggle session; candidates rebuilt on `11603bd`, fixed test)

| Variant | Commit | Wall s | Start-up s | Loop s | Median step s | Peak MiB | torch alloc / reserved MiB | Eval loss | Own share | Speed | Memory |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | – | 77.37 | 22.78 | 54.59 | 0.8656 | 14,345 | 13,373 / 14,202 | 2.04968 | – | 1 | 1 |
| C2 | `bba395e` | 56.01 | 24.61 | 31.40 | 0.4361 | 2,743 | 2,339 / 2,600 | 2.04960 | 17.6% | x1.381 | x5.230 |
| P3, offload, budget 400 | `ae8cb0c` (`p3f-b400`) | 54.21 | 22.33 | 31.88 | 0.4110 | 2,311 | 2,057 / 2,142 | 2.04963 | 17.1% | x1.427 | x6.207 |
| P3, offload, budget 700 | `5f48221` (`p3f-b700`) | 53.41 | 22.16 | 31.25 | 0.4150 | 2,469 | 2,104 / 2,300 | 2.04966 | 16.8% | x1.449 | x5.810 |
| P3, recompute, budget 1100 | `a332f77` | 53.15 | 21.50 | 31.65 | 0.4409 | 2,683 | 2,331 / 2,540 | 2.04967 | 17.0% | x1.456 | x5.347 |

`pytest solution` on the T4 in the `ae8cb0c` worktree: **40 passed**. Base start-up in this round
(22.78 s) is far below round 1 (33.83 s): base wall times drift between runs of one session, which
is why only same-session ratios are compared.

Both rounds, C2 → P3 budget 400: 55.91 / 56.01 s → 54.32 / 54.21 s (−1.7 s), 2,743 → 2,311 MiB
(−432 MiB, identical in both rounds). Budget 700 trades 158 MiB for 0.8 s; under the scoring
formula the two are about even (1 s ≈ 100–200 MiB depending on the best team's ratios), and
ties go to memory, so the candidate for the official protocol is **`ae8cb0c` (budget 400)**, with
`5f48221` (budget 700) as the alternative.

## Official protocol on `ae8cb0c` (P3, offload, budget 400) — all 10 checks PASS

Same Kaggle session, fresh clone at `ae8cb0c`, `harness/run_task.py --repeats 2` (base, solution,
solution, base) then `harness/check_rules.py` and `harness/score.py`:

| | Base Soup | P3 b400 | Ratio |
|---|---|---|---|
| `soup train` median of 2 | 81.33 s (78.9 / 83.73; the first derived from the median) | **54.73 s** (≈54.1 / 55.36) | **x1.486** |
| Peak VRAM (nvidia-smi) | 14,345 MiB | **2,311 MiB** | **x6.207** |
| 64 steps | 58.32 s | 32.41 s | x1.80 |
| Eval loss | 2.04964 | 2.04963 | −0.000 % |
| Own kernels (check 4, lowest run) | | 13.9 % | ≥ 5 % |
| `check_rules.py` | | **ALL CHECKS PASSED** (79 Soup tests in check 10) | |

Against C2's official run (x1.457 / x5.230, another session): +2.0 % speed ratio and +18.7 %
memory ratio. The two official runs are in different sessions; the same-session comparisons are
the rounds above (−1.7 s, −432 MiB).

## Code review of `ae8cb0c` (independent reviewer agent): ACCEPT WITH FIXES, no blocker

- M1: the last two offloaded layers' GPU tensors stayed alive through the rest of the decoder
  forward (≈ 2 layers of activations, not in the budget). Fixed in P3.1 `d7e44d3`.
- M2: saved-tensor hooks bypass autograd's in-place version check; P3.1 checks the version
  counter of every offloaded tensor before its copy. The current graph has no in-place write to a
  saved tensor (reviewed), so `ae8cb0c`'s results are unaffected.
- Minor, fixed in P3.1: top offloaded layer loaded before prefetching the one below; explicit
  error on a second backward; the CPU test mode is a neutral `OFFLOAD_CPU` setting.
- Verified OK: stream ordering of both copy directions, RowAttention argument order / strides /
  GQA gradient sum, native_dropout equivalence and RNG offset, hook range, no-grad paths.

## Session P3-1, round 3: P3.1 (review fixes) against the official candidate

| Variant | Commit | Wall s | Start-up s | Loop s | Median step s | Peak MiB | torch alloc / reserved MiB | Eval loss | Own share | Speed | Memory |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | – | 76.67 | 23.23 | 53.44 | 0.8488 | 14,345 | 13,373 / 14,202 | 2.04966 | – | 1 | 1 |
| P3 b400 (official candidate) | `ae8cb0c` | 53.81 | 22.94 | 30.87 | 0.4027 | 2,311 | 2,057 / 2,142 | 2.04967 | 18.1% | x1.425 | x6.207 |
| P3.1 b400 | `415545f` | 55.51 | 23.25 | 32.26 | 0.4112 | 2,311 | 2,057 / 2,142 | 2.04967 | 17.5% | x1.381 | x6.207 |
| P3.1 b700 | `0c219a9` | 53.71 | 22.51 | 31.20 | 0.4123 | 2,327 | 2,057 / 2,158 | 2.04966 | 17.1% | x1.427 | x6.165 |

GPU tests in the `415545f` worktree: `pytest solution` 40 passed, Soup tests 79 passed.

- M1 works where the in-flight layers mattered: budget 700 went from 2,469 MiB (`5f48221`) to
  2,327 MiB at the same speed.
- At budget 400 it changes nothing in memory (the allocator peak stays at 2,057 MiB, so that floor
  is set elsewhere, not by the kept activations) and this one run was 1.7 s slower (the forced
  retire waits on the host for the last copies; one run, not confirmed).
- Decision: the officially verified `ae8cb0c` stays the candidate. P3.1's fixes are safety
  guards (version check, clean CPU switch); `0c219a9` (P3.1, budget 700) is an equal alternative
  that would need its own official run.

## Final candidate and where the raw results are

Final solution code: `ae8cb0cbeba6c84c6b255cdff966c97561bb309c` (branch `p3f-b400`). The P3.1 commits
(`d7e44d3`, `415545f`, `0c219a9`) are not in it.

The raw run folders of this Kaggle session (`/kaggle/working/p3_raw`, `p3r2_raw`, `p3r3_raw`,
`off_b400/runs`) were lost when the idle session ended before they were copied out. What remains:
the cell outputs saved in the draft of notebook `ryskeldyaslan/notebookca3dbffdac` (PCIe probe,
test summaries, the variant tables, the official `run_task.py` / `check_rules.py` / `score.py` /
`summarize.py` output) and the numbers transcribed above from that output.
