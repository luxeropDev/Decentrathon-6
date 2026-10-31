# Soup Kernel Challenge: faster, lighter Qwen2.5 LoRA training on a T4

**English** · [Русский](README.ru.md)

Decentrathon 6.0, the [Soup](https://github.com/MakazhanAlpamys/Soup) case. `soup train`
(soup-cli 0.77.0) fine-tunes Qwen2.5-1.5B-Instruct in 4-bit NF4 with LoRA on a Kaggle Tesla T4.
Our `solution/` package makes the **same** run 1.486x faster and cuts its peak GPU memory 6.2x
with our own Triton kernels, a decoder that skips padding, and activation offloading. The model,
data, batches, LoRA settings, optimizer and Soup's outputs stay exactly as they were.

| Metric (official harness, Kaggle T4) | Base Soup | Ours | Change |
|---|---:|---:|---:|
| `soup train` wall time, median of 2 runs | 81.33 s | **54.73 s** | **x1.486 faster** |
| Peak GPU memory (nvidia-smi) | 14,345 MiB | **2,311 MiB** | **x6.207 less** |
| Eval loss on the public held-out rows | 2.04964 | 2.04963 | unchanged (−0.000 %) |
| Our Triton kernels' share of training time | — | 13.9 % | rule: ≥ 5 % |
| `harness/check_rules.py` | — | **10 / 10 PASS** | |
| GPU tests `pytest solution` (T4) | — | 40 passed | |

Final solution code: commit `ae8cb0cbeba6c84c6b255cdff966c97561bb309c`. All numbers in this
README come from one official Kaggle run of that commit unless a row says otherwise.

## Contents

- [Quick start](#quick-start)
- [How it works](#how-it-works)
- [Architecture](#architecture)
- [Custom Triton kernels](#custom-triton-kernels)
- [Repository layout](#repository-layout)
- [Correctness](#correctness)
- [Results](#results)
- [Full reproduction on a GPU](#full-reproduction-on-a-gpu)
- [Troubleshooting](#troubleshooting)
- [Limits](#limits)
- [Submission materials](#submission-materials)
- [References and license](#references-and-license)

## Quick start

There are two levels. Level 1 checks the code without a GPU. Level 2 is the real benchmark and
needs an NVIDIA GPU (measured on a Tesla T4) plus downloads of the model and data.

**Level 1: check the code on a Linux machine without a GPU (about 5–10 minutes, mostly
`pip`).** Triton's interpreter runs our kernels on the CPU with small shapes.

```bash
git clone https://github.com/BAITC-Hacks/hack-88c7b2ca-without-testing-function.git soup-kernels
cd soup-kernels
python -m venv .venv && source .venv/bin/activate        # tested with Python 3.12
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install "soup-cli[train]==0.77.0" "transformers==5.16.1" "peft==0.20.0" "trl==0.29.1" \
    "accelerate==1.14.0" "triton==3.6.0" pytest
TRITON_INTERPRET=1 python -m pytest solution -q          # our kernels + patched training step
SOUP_APPLY_SOLUTION=1 python -m pytest tests -q         # Soup's 79 regression tests, patched
```

Success looks like `20 passed, 18 skipped` (the skipped tests need CUDA or bitsandbytes) and
`79 passed`. This proves the kernels and patches compute the same training step as the original
code. It measures nothing about speed.

**Level 2: the benchmark (Kaggle T4, about 30 minutes).** Open
[kaggle_notebook.ipynb](kaggle_notebook.ipynb) in Kaggle (**File → Import Notebook**), set
**Accelerator: GPU T4 x2** and **Internet: on**, press **Run All**. It clones the repository at
`COMMIT = ae8cb0c…`, installs the pinned packages, runs the GPU tests and the official harness
(base, ours, ours, base), then `check_rules.py`. Success: `ALL CHECKS PASSED` and a speedup /
memory table like the one above. If the repository is private, first add a Kaggle secret
`GITHUB_TOKEN` (fine-grained token, Contents: Read-only for this repository).

## How it works

Base Soup on a T4 wastes most of a step on four things. Each one has a fix in `solution/`:

| Where base Soup loses time / memory | What we do | Where |
|---|---|---|
| **fp32 detours.** The residual stream, norms and tied embedding stay fp32; bitsandbytes dequantizes NF4 to fp32; every fp16 GEMM is wrapped in fp32 copies that autograd keeps. | fp16 data flow through the decoder; fused kernels for norm, RoPE, NF4 dequant and cross-entropy keep every rounding point of base Soup. | `kernels/`, `patches/qwen2.py`, `patches/bnb.py` |
| **Padding.** TRL pads every batch to its longest row: 43 % of the processed tokens are padding (52,890 real of 91,856). | The decoder runs on the real tokens only (padding removed inside a batch, never across batches). Attention runs per row with a causal mask. Dropout masks are drawn on the padded shape with the same RNG calls, so each token gets the mask base Soup gives it. | `patches/packed.py` |
| **Logits.** The [tokens × 151,936] logits are copied in fp32 several times for the loss and TRL's metrics. | Chunked lm_head + cross-entropy without a logits tensor. One kernel pass yields loss, entropy, accuracy and Soup's per-row loss. | `kernels/cross_entropy.py`, `patches/metrics.py` |
| **Activations kept for backward.** About 68 KB per token and layer. | Activations of the lowest layers over a 400 MiB budget move to pinned host memory on a side CUDA stream and come back one layer ahead in backward (PCIe measured at 13 GB/s on the T4). Attention keeps k/v un-repeated. | `Offload`, `RowAttention` in `patches/packed.py` |

Smaller items:

- The frozen tied embedding is stored in fp16 only after a bit-exact check that every fp32 value
  is an fp16 value. Otherwise it stays fp32 ([storage.py](solution/patches/storage.py)).
- Triton kernels compile on a background thread while Soup imports. Inputs are deterministic,
  the RNG is not touched, and the time still counts ([warmup.py](solution/warmup.py)).
- `import trl` reuses the installed-packages mapping transformers already built in the same
  process, saving about 2 s of start-up ([metrics.py](solution/patches/metrics.py)).

The work went in three measured phases: phase 1 (`07de768`, fp16 data flow) x1.218 / x2.234;
phase 2 (`bba395e`, packing, fused head, recompute) x1.457 / x5.230; phase 3 (`ae8cb0c`,
offloading) x1.486 / x6.207. Each official result comes from its own Kaggle session.

## Architecture

```mermaid
flowchart TD
    H["harness/_train.py: soup train"] --> AP["solution.apply()"]
    AP --> WU["warmup.py: compile Triton kernels in a background thread"]
    AP --> PT["patches: trl, transformers, bitsandbytes"]
    PT --> CL["SFTTrainer.compute_loss (metrics.py)"]
    CL --> PK["packed_loss (packed.py): real tokens only"]
    PK --> EMB["tied embedding, fp16 storage (storage.py)"]
    EMB --> DL["28 decoder layers"]
    DL --> HEAD["FusedHeadCrossEntropy: chunked lm_head + CE"]
    HEAD --> MET["loss, entropy, accuracy, rewind rows for Soup"]

    subgraph LAYER["one decoder layer"]
        N1["rmsnorm_fwd / bwd kernels"] --> QKV["q, k, v: NF4Linear + LoRA on q, v"]
        QKV --> RP["qk_rope_kernel"]
        RP --> RA["RowAttention: memory-efficient attention, k/v un-repeated"]
        RA --> O["o_proj: NF4Linear"]
        O --> N2["rmsnorm kernels"]
        N2 --> MLP["gate, up, down: NF4Linear + kit SwiGLU"]
    end

    DL --- LAYER
    QKV -.-> NF4["nf4_dequant_kernel: NF4 to fp16"]
    MLP -.-> NF4
    DL <-.-> OFF["Offload: pinned host memory, side CUDA stream, prefetch 1 layer ahead"]
    HEAD -.-> CE["ce_fwd / ce_bwd kernels"]
    H --> EV["eval_adapter.py + check_rules.py: quality and 10 checks"]
```

## Custom Triton kernels

GPU time per kernel in the official run of `ae8cb0c` (solution run 1, steps 3–64, measured by
the harness with CUDA events):

| Kernel | File | Replaces | GPU time |
|---|---|---|---:|
| `nf4_dequant_kernel` | [kernels/nf4.py](solution/kernels/nf4.py) | bitsandbytes absmax decode + NF4 → fp32 + fp16 cast, in one pass | 2,499 ms |
| `rmsnorm_fwd_kernel` | [kernels/rmsnorm.py](solution/kernels/rmsnorm.py) | residual add + Qwen2RMSNorm + each consumer's fp16 cast | 403 ms |
| `rmsnorm_bwd_kernel` | same | ~10 autograd ops; consumer gradients summed in fp32 | 381 ms |
| `ce_fwd_kernel` | [kernels/cross_entropy.py](solution/kernels/cross_entropy.py) | fp32 upcast + CE, TRL entropy and accuracy, Soup per-row CE, in one online pass | 358 ms |
| `qk_rope_kernel` | [kernels/rope.py](solution/kernels/rope.py) | LoRA add + RoPE in fp32 + fp16 cast of q and k (forward and backward) | 233 ms |
| `ce_bwd_kernel` | same as CE | softmax − one-hot from fp16 logits and saved lse, in place | 136 ms |
| `cast_fp16_kernel` | [kernels/cast.py](solution/kernels/cast.py) | fp32 → fp16 copies (final hidden rows, tied embedding once) | 6 ms |
| **all ours (check 4)** | | | **14.1 % / 13.9 %** of the 2 runs |

The starter kit's example SwiGLU kernel still runs the MLP activation. It is not counted as ours.

## Repository layout

```text
solution/                 everything the jury copies
├── __init__.py           apply(): installs the patches, starts the warm-up thread
├── kernels/              our @triton.jit kernels (nf4, rmsnorm, rope, cross_entropy, cast)
├── patches/
│   ├── packed.py         decoder on real tokens, RowAttention, Offload, recompute fallback
│   ├── qwen2.py          Qwen2 forward / decoder layer / RMSNorm patches
│   ├── bnb.py            bitsandbytes.matmul_4bit -> NF4Linear (our dequant + cuBLAS)
│   ├── metrics.py        trl SFTTrainer.compute_loss on Soup's no-logits path
│   └── storage.py        bit-exact fp16 storage of the frozen tied embedding
├── warmup.py             background Triton compilation
├── swiglu.py             starter-kit example kernel (not counted as ours)
└── test_*.py             kernel, integration and phase-3 tests
harness/  tests/  task/  templates/   organizers' files, unchanged
tools/                    profiling and benchmarking scripts used for the docs
docs/                     measurement logs: BASELINE_PROFILE, OPTIMIZATION_PHASE_2, _3, RESULTS
kaggle_notebook.ipynb     the reproduction notebook (COMMIT = ae8cb0c…)
```

## Correctness

- **GPU, Kaggle T4, commit `ae8cb0c`: `pytest solution` 40 passed.** Every kernel is checked
  against PyTorch or bitsandbytes: NF4 and RoPE are bitwise equal, RMSNorm and CE are within fp16
  ulps. RowAttention's forward is bitwise equal and its gradients stay within SDPA's own
  run-to-run spread. Dropout masks are bitwise equal with the same RNG state afterwards.
  Offloading gives gradients bitwise equal to keeping the activations. A full training step
  through the patched trainer runs in 6 variants against the original transformers / peft /
  bitsandbytes step, comparing loss, LoRA gradients, entropy, accuracy, token counts and rewind
  rows.
- **Soup regression tests with our patches:** 79 passed (check 10 of the official run).
- **Quality:** eval loss 2.04963 vs 2.04964 for the base, i.e. unchanged. The loss curve is within
  0.03 % of the base at the first step and 0.01 % on average (check 6).

## Results

Official protocol in one Kaggle session (Tesla T4): `harness/run_task.py --repeats 2` (base,
ours, ours, base), then `harness/check_rules.py` and `harness/score.py`, commit `ae8cb0c`:

| | Base Soup | Ours | Ratio |
|---|---:|---:|---:|
| `soup train` wall time, run 1 / run 2 | 78.9 / 83.73 s | 54.1 / 55.36 s | |
| median | 81.33 s | **54.73 s** | **x1.486** |
| 64 training steps | 58.32 s | 32.41 s | x1.80 |
| Peak GPU memory (nvidia-smi, max of 2) | 14,345 MiB | **2,311 MiB** | **x6.207** |
| Eval loss | 2.04964 | 2.04963 | −0.000 % |
| Checks | | ALL 10 PASSED | |

- The run-1 times are derived from the printed medians, because the log tail showed only the
  second runs.
- Base Soup's own time varies between Kaggle sessions (76.7–88.5 s across our phase 3 sessions), so only ratios
  from one session are comparable.
- Same-session comparisons against the previous best (C2, `bba395e`) are in
  [docs/OPTIMIZATION_PHASE_3.md](docs/OPTIMIZATION_PHASE_3.md): −1.7 s and −432 MiB in two rounds.

## Full reproduction on a GPU

Linux with an NVIDIA GPU (measured on a Tesla T4, 16 GB, CUDA 12.8, torch 2.11). The first run
downloads Qwen2.5-1.5B-Instruct (~3 GB) and the dataset from Hugging Face.

```bash
pip install "soup-cli[train]==0.77.0" "transformers==5.16.1" "peft==0.20.0" "trl==0.29.1" \
    "bitsandbytes==0.50.2" "accelerate==1.14.0" pytest
python task/prepare_data.py              # writes data/train.jsonl and data/eval_public.jsonl
python -m pytest solution -q             # GPU tests: expect 40 passed
SOUP_APPLY_SOLUTION=1 python -m pytest tests -q
python harness/run_task.py --repeats 2   # base, ours, ours, base -> runs/result.json (~25 min)
python harness/check_rules.py            # expect ALL CHECKS PASSED
python harness/score.py runs/result.json
python tools/summarize.py                # per-kernel GPU time and launches
```

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| Many tests `skipped` | They need CUDA and bitsandbytes. Expected in Level 1. |
| `git clone` fails with 401 / 404 on Kaggle | The repository is private: add the `GITHUB_TOKEN` secret (Contents: Read-only). |
| Check 9 fails ("GPUs idle at start") | Another process uses the GPU. Restart the session and run nothing else alongside. |
| Hugging Face download errors or rate limits | Set `HF_TOKEN` (a Kaggle secret, or an environment variable locally). |
| Level 1 is slow | Triton's interpreter runs kernels on the CPU. The tests use small shapes; expect 1–3 minutes. |
| Different absolute times | Kaggle machines vary. Compare base and ours from the same session. |

## Limits

- **Public rows only.** Measured on the public rows; the jury's hidden rows and seed change
  batch lengths, and the number of offloaded layers follows each batch's real token count.
- **Offloading cost.** It uses pinned host RAM (up to ~2 GB on the longest batch) and PCIe
  bandwidth. On the T4 the copies hide behind compute.
- **Memory floor.** Below ~400 MiB of kept activations the peak stops falling: 2,057 MiB
  allocated is set by the weights, the fp16 embedding and the head.
- **Fast-path scope.** It covers this task: Qwen2, fp16 autocast, NF4 or plain frozen linears,
  one vanilla LoRA adapter on attention, right padding. Anything else runs the original code.
- **Private PyTorch operators.** RowAttention calls PyTorch's memory-efficient attention
  operators directly (torch 2.11). Like SDPA's, its backward is not bitwise deterministic on
  long rows.
- **Hooks.** Saved-tensor hooks bypass autograd's in-place version check for offloaded layers.
  No saved tensor is modified in place in this path (reviewed). `OFFLOAD == "test"` is used only
  by the CPU test of the offload wiring; on CUDA the path is identical.
- **Compile time counts.** Triton compilation is part of the measured wall time.

## Submission materials

- Repository checked by the platform:
  [BAITC-Hacks/hack-88c7b2ca-without-testing-function](https://github.com/BAITC-Hacks/hack-88c7b2ca-without-testing-function)
  (`main`). The full development history is on its `submission` branch.
- Final solution commit: `ae8cb0cbeba6c84c6b255cdff966c97561bb309c` (present in both branches).
- Public Kaggle notebook, demo video, presentation: see [SUBMISSION.md](SUBMISSION.md).
- Measurement logs: [docs/OPTIMIZATION_PHASE_3.md](docs/OPTIMIZATION_PHASE_3.md),
  [docs/OPTIMIZATION_PHASE_2.md](docs/OPTIMIZATION_PHASE_2.md), [docs/RESULTS.md](docs/RESULTS.md) (phase 1).

## References and license

- Online softmax: M. Milakov, N. Gimelshein, *Online normalizer calculation for softmax*, 2018.
- Chunked lm_head + CE without logits: E. Wijmans et al., *Cut Your Losses in Large-Vocabulary
  Language Models*, 2024. We took the idea only; our code uses cuBLAS GEMMs and our CE kernels.
- Fused CE (Liger Kernel, Unsloth) and activation offloading (PyTorch `save_on_cpu`) are the
  same kinds of idea. We did not use or copy their code.
- RMSNorm (Zhang & Sennrich 2019), RoPE (Su et al., RoFormer 2021), NF4 and double
  quantization (Dettmers et al., QLoRA 2023), Triton tutorials.

Apache-2.0, see `LICENSE` and `NOTICE`. The five files in `tests/` come from Soup v0.77.0
(Apache-2.0). Data: [AmanMussa/kazakh-instruction-v2](https://huggingface.co/datasets/AmanMussa/kazakh-instruction-v2),
a Kazakh translation of [Stanford Alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca)
(CC BY-NC 4.0). Model: [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) (Apache-2.0).
