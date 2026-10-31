# Submission: <team name>

## Links
- Repository, final commit: _pending — the repository the hackathon platform created for the team
  is `BAITC-Hacks/hack-88c7b2ca-without-testing-function`; development happened in
  `luxeropDev/Decentrathon-6`. Final solution code: commit
  `ae8cb0cbeba6c84c6b255cdff966c97561bb309c` (`solution/` of the submission commit is identical to it)._
- Public Kaggle notebook, the saved version (`COMMIT` in it = `ae8cb0cbeba6c84c6b255cdff966c97561bb309c`;
  the same link is in README): _pending_
- Demo video (up to 3 minutes): _pending_
- Presentation: _pending_

## Team (up to 4 people)
| Name | Role | GitHub | Kaggle | Contact (captain) |
|---|---|---|---|---|
| | | | | |

## Our kernels
| Kernel (`@triton.jit` name) | File | What it replaces | Share of the training time (check 4) |
|---|---|---|---|
| `nf4_dequant_kernel` | `solution/kernels/nf4.py` | bitsandbytes absmax decode + NF4 decode to fp32 + fp16 cast | 2,499 ms |
| `rmsnorm_fwd_kernel` | `solution/kernels/rmsnorm.py` | residual add + Qwen2RMSNorm + per-consumer fp16 casts | 403 ms |
| `rmsnorm_bwd_kernel` | `solution/kernels/rmsnorm.py` | RMSNorm backward, consumer grads summed in fp32 | 381 ms |
| `ce_fwd_kernel` | `solution/kernels/cross_entropy.py` | fp32 upcast + CE, TRL entropy and accuracy, Soup per-row CE | 358 ms |
| `qk_rope_kernel` | `solution/kernels/rope.py` | LoRA add + RoPE in fp32 + fp16 cast of q, k (fwd / bwd) | 233 ms |
| `ce_bwd_kernel` | `solution/kernels/cross_entropy.py` | log-softmax / NLL backward + fp16 cast, in place | 136 ms |
| `cast_fp16_kernel` | `solution/kernels/cast.py` | fp32 → fp16 copies (final hidden rows, tied embedding once) | 6 ms |
| **all ours** (check 4, lowest of 2 runs) | | | **13.9 %** |

Times: official run of `ae8cb0c`, solution run 1 (14.1 %), GPU time of steps 3–64 measured by the
harness's CUDA events.

Ideas taken from other work, with links (we wrote the code ourselves): online softmax (Milakov &
Gimelshein 2018, https://arxiv.org/abs/1805.02867); chunked lm_head + CE without logits (Wijmans
et al. 2024, https://arxiv.org/abs/2411.09009); fused CE in Liger Kernel / Unsloth and activation
offloading in PyTorch `save_on_cpu` — ideas only; Triton tutorials (row-per-program norms).

## Results on Kaggle T4 (from `runs/result.json` and `runs/checks.json` of the official run)
| | Base Soup | Ours | Ratio |
|---|---|---|---|
| Time of `soup train`, s (median of 2) | 81.33 | 54.73 | speedup x1.486 |
| Peak GPU memory, MiB | 14,345 | 2,311 | base/ours x6.207 |
| Eval loss (public rows) | 2.04964 | 2.04963 | −0.000 % vs base |

- [x] All 10 checks of `harness/check_rules.py` passed (official run of `ae8cb0c`, Kaggle T4;
  own kernels 13.9 %, 79 Soup tests passed)
- [x] README.md rewritten for our solution: what we did, how to run it, results, limits

GPU tests `pytest solution` on the T4 for `ae8cb0c`: 40 passed.

## Presentation covers
Where base Soup spends time and memory (fp32 detours, logits copies, 43 % padding, start-up),
our kernels and patches (fp16 data flow, packed decoder, fused head + CE, activation offloading),
results against the base (speed, memory, quality), limits and next steps.

## Limitations
See README → Limits.
