# Submission: <team name>

## Links
- Repository: https://github.com/luxeropDev/Decentrathon-6 (private; must be opened to the jury
  by the deadline). Final commit: _pending_
- Public Kaggle notebook, saved version (`COMMIT` = the sha above; the same link is in README):
  https://www.kaggle.com/code/<you>/<notebook>?scriptVersionId=<version> — _pending_
- Demo video (up to 3 minutes): _pending_
- Presentation: _pending_

## Team (up to 4 people)
| Name | Role | GitHub | Kaggle | Contact (captain) |
|---|---|---|---|---|
| | | | | |

## Our kernels
| Kernel (`@triton.jit` name) | File | What it replaces | Share of the training time (check 4) |
|---|---|---|---|
| `nf4_dequant_kernel` | `solution/kernels/nf4.py` | bnb absmax + NF4 dequant to fp32 + fp16 cast | 2,055 ms |
| `cast_fp16_kernel` | `solution/kernels/cast.py` | autocast fp16 copy of the tied lm_head weight (in 8 slices) | 968 ms |
| `rmsnorm_bwd_kernel` | `solution/kernels/rmsnorm.py` | RMSNorm backward, fp32 sum of consumer grads | 559 ms |
| `rmsnorm_fwd_kernel` | `solution/kernels/rmsnorm.py` | residual add + Qwen2RMSNorm + per-consumer fp16 casts | 515 ms |
| `ce_bwd_kernel` | `solution/kernels/cross_entropy.py` | log-softmax/NLL backward + fp16 cast, in place | 344 ms |
| `qk_rope_kernel` | `solution/kernels/rope.py` | LoRA add + RoPE in fp32 + SDPA fp16 cast (fwd/bwd) | 223 ms |
| `ce_fwd_kernel` | `solution/kernels/cross_entropy.py` | fp32 upcast + CE, TRL entropy and accuracy, Soup per-row CE | 220 ms |
| **all ours** (check 4, lowest of 2 runs) | | | **14.7 %** |

Times: run 4 (`07de768`), solution_1, GPU time of steps 3–64 measured by the harness's CUDA
events; check 4 divides their sum by the wall time of those steps.

Ideas taken from other work (we wrote the code ourselves): online softmax (Milakov &
Gimelshein 2018); fused large-vocabulary cross-entropy (Liger Kernel, Unsloth — ideas only);
Triton tutorials (row-per-program normalization).

## Results on Kaggle T4 (from `runs/result.json` and `runs/checks.json` of the notebook above)
| | Base Soup | Ours | Ratio |
|---|---|---|---|
| Time of `soup train`, s (median of 2) | 76.25 | 62.62 | speedup x1.218 |
| Peak GPU memory, MiB (max of 2) | 14,345 | 6,421 | base/ours x2.234 |
| Eval loss (public rows) | 2.04968 | 2.04967 | −0.000 % vs base |

Run 4, commit `07de768` (final code; later commits change documentation only), `run_task.py --repeats 2` in Kaggle notebook
`ryskeldyaslan/notebookca3dbffdac` (draft session, not yet a saved public version).

- [x] All 10 checks of `harness/check_rules.py` passed (runs 1, 2, 3 and 4)
- [x] README.md rewritten for our solution: what we did, how to run it, results, limits

## Presentation covers
Which operations we sped up and why (fp32 detours around fp16 GEMMs, logits copies), how the
kernels work, results against the base (speed, memory, quality), limits and next steps.

## Limitations
See README → Limitations.
