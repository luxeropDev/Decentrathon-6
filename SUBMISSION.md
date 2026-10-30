# Submission: <team name>

## Links
- Repository, final commit: https://github.com/<you>/<repo>/commit/<sha> — _pending_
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
| `rmsnorm_fwd_kernel` | `solution/kernels/rmsnorm.py` | residual add + Qwen2RMSNorm + per-consumer fp16 casts | pending T4 |
| `rmsnorm_bwd_kernel` | `solution/kernels/rmsnorm.py` | RMSNorm backward, fp32 sum of consumer grads | pending T4 |
| `qk_rope_kernel` | `solution/kernels/rope.py` | LoRA add + RoPE in fp32 + SDPA fp16 cast (fwd/bwd) | pending T4 |
| `ce_fwd_kernel` | `solution/kernels/cross_entropy.py` | fp32 upcast + CE, TRL entropy, Soup per-row CE | pending T4 |
| `ce_bwd_kernel` | `solution/kernels/cross_entropy.py` | log-softmax/NLL backward + fp16 cast | pending T4 |
| `nf4_dequant_kernel` | `solution/kernels/nf4.py` | bnb absmax + NF4 dequant to fp32 + fp16 cast | pending T4 |
| `cast_fp16_kernel` | `solution/kernels/cast.py` | autocast fp16 copy of the tied lm_head weight | pending T4 |

Ideas taken from other work (we wrote the code ourselves): online softmax (Milakov &
Gimelshein 2018); fused large-vocabulary cross-entropy (Liger Kernel, Unsloth — ideas only);
Triton tutorials (row-per-program normalization).

## Results on Kaggle T4 (from `runs/result.json` and `runs/checks.json` of the notebook above)
| | Base Soup | Ours | Ratio |
|---|---|---|---|
| Time of `soup train`, s | pending | pending | speedup x |
| Peak GPU memory, MiB | pending | pending | base/ours x |
| Eval loss (public rows) | pending | pending | % vs base |

- [ ] All 10 checks of `harness/check_rules.py` passed (if not: which failed and why)
- [x] README.md rewritten for our solution: what we did, how to run it, results, limits

## Presentation covers
Which operations we sped up and why (fp32 detours around fp16 GEMMs, logits copies), how the
kernels work, results against the base (speed, memory, quality), limits and next steps.

## Limitations
See README → Limitations.
