# Final execution log

What was actually run, where, and with what result. Times in UTC.

## 2026-10-30: local verification (no GPU on this machine)

Environment: Linux, no CUDA device; Python 3.12.x venv with the pinned stack (torch 2.11.0+cpu,
triton 3.6.0, soup-cli 0.77.0, transformers 5.16.1, peft 0.20.0, trl 0.29.1,
bitsandbytes 0.50.2, accelerate 1.14.0). Triton kernels run in the interpreter
(`TRITON_INTERPRET=1`; the local interpreter needed a one-line numpy-2 fix in the venv, not in
the repo).

| Check | Result |
|---|---|
| `TRITON_INTERPRET=1 pytest solution -q` | 14 passed, 13 skipped (GPU-only: real shapes, bitsandbytes) |
| `SOUP_APPLY_SOLUTION=1 pytest tests -q` (Soup regression tests) | 79 passed |
| `check_rules.source_kernels` (static part of checks 2–3) | 7 own kernels, no lookalikes (max similarity 0.48), no banned imports |
| Patched libraries | transformers (Qwen2 classes), bitsandbytes (`matmul_4bit`), trl (`SFTTrainer.compute_loss`) — all named in the rules |

### Fixes in this round

- **Rule compliance:** the first version patched `accelerate.utils.operations.convert_to_fp32`
  (accelerate is not in the rules' list of patchable libraries). Replaced by Soup's own
  no-logits path (`soup_cli.utils.stream_loss_chunk`, #1693) driven from a patch of
  `trl.SFTTrainer.compute_loss`; the model's fast path returns no logits, so accelerate has
  nothing to convert. Commit `5c5e5d3`.
- The CE kernel now also returns the argmax (TRL's accuracy) and writes its gradient in place.
- Triton recompiles: unused outputs now get fp16 dummy pointers so every call site shares one
  compiled kernel; a bitsandbytes layer whose compute dtype became fp32 no longer disables
  the fast path.

## Git

| | |
|---|---|
| Local branch | `solution` (`5c5e5d3`, on top of the starter kit `c7c2fcd`) |
| Backup | `~/Desktop/decentrathon-solution-backup.bundle` (all refs before changing remotes) |
| Remotes | `origin` = team repo, `upstream` = starter kit |
| Push to the team repo | **blocked**: the repository is private and this machine has no GitHub credentials |

## Kaggle T4

**Not run yet.** The built-in browser is not signed in to Kaggle or GitHub, and no Chrome is
connected. No GPU number in this repository is measured.

## 2026-10-30: Kaggle access and the source repository

- Kaggle notebook `ryskeldyaslan/notebookca3dbffdac`: session on **GPU T4 x2**, `nvidia-smi`
  shows two Tesla T4; internet on.
- `BAITC-Hacks/hack-88c7b2ca-without-testing-function` (team repo, private): branch `solution`
  pushed at `4ab605c` over SSH; Kaggle could not clone it (first no secret, then a secret value
  that was not a token -> HTTP 401, then a valid token without access to the repo -> HTTP 404).
  Kaggle versions 1 and 2 "failed" for exactly this reason: the first cell stops with
  `SystemExit` when `git clone` fails. No code of the solution ran.
- Source of truth moved to `luxeropDev/Decentrathon-6` (private, default branch `main`, which was
  created at `4ab605c`). The Kaggle token sees its metadata (HTTP 200) but not its contents
  (`GET /commits/main` -> 403 "Resource not accessible by personal access token"): the token
  lacks the Contents: Read-only permission. **No GPU test or measurement has run yet.**

## 2026-10-30: T4 validation

The Kaggle token got Contents: Read-only for `luxeropDev/Decentrathon-6`; the notebook clones it
(`main`) and runs everything. Measured results: [RESULTS.md](RESULTS.md).

| Run | Commit | GPU tests | Soup tests | check_rules | Speedup | Memory ratio | Eval loss vs base |
|---|---|---|---|---|---|---|---|
| 1 | `cbbbb09` | 28 passed, 1 failed (test criterion) | 79 passed | 10/10 | x1.316 | x2.103 | −0.000 % |
| 2 | `2a1414d` | 29 passed | 79 passed | 10/10 | x1.216 | x2.103 | −0.001 % |
| 3 | `9e89c05` | 29 passed, 1 failed (test OOM in the test itself) | 79 passed | 10/10 | x1.220 | x2.234 | +0.000 % |
| 4 | `07de768` | **30 passed** | 79 passed | **10/10** | x1.218 | x2.234 | −0.000 % |

Fixes made from these runs: the RMSNorm fp16-gradient test criterion (run 1), the benchmark's
cross-entropy unpacking (run 1), the summary's kernel share counting the example (run 1), the
lm_head test's batch size (run 3). Optimizations measured: NF4 kernel per block (run 2: NF4 time
halved), lm_head in slices (run 3: −400 MiB peak).

The Kaggle editor reports "Failed to save draft" throughout (likely the notebook open in a
second window); the runs themselves were not affected.
