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
| `nf4_dequant_kernel` | `solution/kernels/nf4.py` | bnb absmax + NF4 dequant to fp32 + fp16 cast | 2,052 ms = 5.1 % |
| `cast_fp16_kernel` | `solution/kernels/cast.py` | autocast fp16 copy of the tied lm_head weight (in 8 slices) | 971 ms = 2.4 % |
| `rmsnorm_bwd_kernel` | `solution/kernels/rmsnorm.py` | RMSNorm backward, fp32 sum of consumer grads | 559 ms = 1.4 % |
| `rmsnorm_fwd_kernel` | `solution/kernels/rmsnorm.py` | residual add + Qwen2RMSNorm + per-consumer fp16 casts | 514 ms = 1.3 % |
| `ce_bwd_kernel` | `solution/kernels/cross_entropy.py` | log-softmax/NLL backward + fp16 cast, in place | 344 ms = 0.9 % |
| `qk_rope_kernel` | `solution/kernels/rope.py` | LoRA add + RoPE in fp32 + SDPA fp16 cast (fwd/bwd) | 223 ms = 0.6 % |
| `ce_fwd_kernel` | `solution/kernels/cross_entropy.py` | fp32 upcast + CE, TRL entropy and accuracy, Soup per-row CE | 220 ms = 0.5 % |
| **all ours** (check 4, lowest of 2 runs) | | | **14.7 %** |

Times: run 3 (`9e89c05`), solution_1, steps 3–64 (40.5 s); percentages of that loop time.

Ideas taken from other work (we wrote the code ourselves): online softmax (Milakov &
Gimelshein 2018); fused large-vocabulary cross-entropy (Liger Kernel, Unsloth — ideas only);
Triton tutorials (row-per-program normalization).

## Results on Kaggle T4 (from `runs/result.json` and `runs/checks.json` of the notebook above)
| | Base Soup | Ours | Ratio |
|---|---|---|---|
| Time of `soup train`, s (median of 2) | 76.55 | 62.77 | speedup x1.220 |
| Peak GPU memory, MiB (max of 2) | 14,345 | 6,421 | base/ours x2.234 |
| Eval loss (public rows) | 2.04965 | 2.04965 | +0.000 % vs base |

Run 3, commit `9e89c05`, `run_task.py --repeats 2` in Kaggle notebook
`ryskeldyaslan/notebookca3dbffdac` (draft session, not yet a saved public version).

- [x] All 10 checks of `harness/check_rules.py` passed (runs 1, 2 and 3)
- [x] README.md rewritten for our solution: what we did, how to run it, results, limits

## Presentation covers
Which operations we sped up and why (fp32 detours around fp16 GEMMs, logits copies), how the
kernels work, results against the base (speed, memory, quality), limits and next steps.

## Limitations
See README → Limitations.
