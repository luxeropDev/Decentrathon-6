"""Deep profile of one `soup train` run (base or solution) on the T4, for phase 2 of the work.

    python tools/profile_phase2.py --side solution --mode timeline --out runs_prof
    python tools/profile_phase2.py --side both --mode all --out runs_prof

The run is the harness's own `harness/_train.py`, executed in a child process with the harness
environment (GPU 0, `expandable_segments:True`, offline, empty Triton cache) and nvidia-smi polled
from outside exactly as `run_task.py` does. This file only adds observation; it changes nothing the
run computes. Modes (one child process each, so the instruments do not disturb each other):

- timeline: wall-clock phases (process start, imports, model load, trainer init, every step, save,
  exit) from a 20 ms stack sampler and a few hooks; every Triton compile with its duration; every
  step's batch shape, real/padded/labelled token counts and PyTorch peak memory; the nvidia-smi
  memory timeline with the phase in which the peak happened; register/spill/shared-memory use of
  every compiled Triton kernel.
- memory: `torch.cuda.memory._record_memory_history` from the first CUDA allocation to the end of
  step PEAK_STEPS, then the live tensors at the moment of the peak, grouped by owner (the first
  frame in solution/, transformers, peft, bitsandbytes, trl, soup, torch.autograd ...), plus the
  snapshot pickle for https://pytorch.org/memory_viz.
- kernels: torch.profiler over a few steps: GPU time per kernel and per category (GEMM, NF4, our
  kernels, the example, attention, element-wise, reductions, optimizer, copies), GPU busy fraction,
  CUDA runtime calls on the CPU (launches, synchronizations, device-to-host copies).

Results: <out>/<side>_<mode>/{report.json, train.log, ...} and <out>/summary.md.
"""

import argparse
import json
import os
import runpy
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "harness"))

PEAK_STEPS = 8          # memory mode: steps recorded (the peak of a step repeats every step)
PROF_WAIT, PROF_WARMUP, PROF_ACTIVE = 4, 1, 4
SAMPLE_S = 0.02


# --------------------------------------------------------------------------------------------
# child side: runs inside the training process
# --------------------------------------------------------------------------------------------

class Sampler(threading.Thread):
    """Samples the main thread's Python stack every SAMPLE_S seconds (wall-clock attribution)."""

    def __init__(self, main_ident):
        super().__init__(daemon=True)
        self.main_ident, self.samples, self.stop = main_ident, [], False

    def run(self):
        while not self.stop:
            frame = sys._current_frames().get(self.main_ident)
            stack = []
            while frame is not None and len(stack) < 60:
                code = frame.f_code
                stack.append(f"{_short(code.co_filename)}:{code.co_name}")
                frame = frame.f_back
            self.samples.append((time.perf_counter(), stack[::-1]))
            time.sleep(SAMPLE_S)


def _short(path):
    for marker in ("site-packages/", "dist-packages/", str(REPO) + "/"):
        if marker in path:
            return path.split(marker, 1)[1]
    return path.rsplit("/", 1)[-1]


def _owner(frames):
    """Who allocated a block: the deepest frame of ours, else of a library we care about."""
    order = (("solution/", "solution"), ("bitsandbytes/", "bitsandbytes"), ("peft/", "peft"),
             ("trl/", "trl"), ("soup_cli/", "soup"), ("transformers/models/qwen2", "qwen2"),
             ("transformers/", "transformers"), ("accelerate/", "accelerate"),
             ("torch/optim", "optimizer"), ("torch/amp", "amp"),
             ("torch/autograd", "autograd"), ("torch/", "torch"))
    for needle, label in order:
        for f in reversed(frames):
            name = f.get("filename", "")
            if needle in name:
                return f"{label}:{_short(name)}:{f.get('name')}:{f.get('line')}"
    return "other"


def child_main(args):
    import torch  # noqa: F401 - imported first by _train.py as well

    report = {"side": args.side, "mode": args.mode, "t0": time.perf_counter(), "marks": [],
              "compiles": [], "steps": [], "kernels_meta": {}}
    marks = report["marks"]

    def mark(name):
        marks.append((name, round(time.perf_counter() - report["t0"], 3)))

    mark("child python ready")
    sampler = None
    if args.mode == "timeline":
        sampler = Sampler(threading.main_thread().ident)
        sampler.start()

    if args.mode == "memory":
        torch.cuda.memory._record_memory_history(max_entries=2_000_000, stacks="python")

    # Triton compiles (timeline): name, seconds; compiled-kernel resources are read at the end
    from triton.runtime import jit as triton_jit
    jit_functions = set()
    original_compile = triton_jit.JITFunction._do_compile

    def timed_compile(self, *a, **k):
        start = time.perf_counter()
        out = original_compile(self, *a, **k)
        report["compiles"].append({"kernel": getattr(self.fn, "__name__", "?"),
                                   "file": _short(self.fn.__code__.co_filename),
                                   "at_s": round(start - report["t0"], 3),
                                   "s": round(time.perf_counter() - start, 3)})
        jit_functions.add(self)
        return out

    triton_jit.JITFunction._do_compile = timed_compile

    import transformers

    original_init = transformers.Trainer.__init__
    original_save = transformers.Trainer.save_model
    state = {"step": 0, "prof": None}

    def training_step(original_training_step, model, inputs, *a, **k):
        ids, mask, labels = inputs.get("input_ids"), inputs.get("attention_mask"), inputs.get("labels")
        info = {"step": state["step"], "shape": list(ids.shape) if ids is not None else None}
        if mask is not None:
            info["real_tokens"] = int(mask.sum())
        if labels is not None:
            info["labelled_tokens"] = int((labels[:, 1:] != -100).sum())
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        info["alloc_before_mib"] = round(torch.cuda.memory_allocated() / 2**20, 1)
        start = time.perf_counter()
        out = original_training_step(model, inputs, *a, **k)
        torch.cuda.synchronize()
        info["fwd_bwd_s"] = round(time.perf_counter() - start, 4)
        info["peak_alloc_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        info["reserved_mib"] = round(torch.cuda.memory_reserved() / 2**20, 1)
        report["steps"].append(info)
        if state["step"] == 0:
            mark("step 0 fwd+bwd done")
        state["step"] += 1
        if args.mode == "memory" and state["step"] == PEAK_STEPS:
            path = Path(args.child_out) / "memory_snapshot.pickle"
            torch.cuda.memory._dump_snapshot(str(path))
            torch.cuda.memory._record_memory_history(enabled=None)
            mark("memory snapshot dumped")
        if state["prof"] is not None:
            state["prof"].step()
        return out

    def init(self, *a, **k):
        mark("trainer init begin")
        original_init(self, *a, **k)
        mark("trainer init end")
        bound = self.training_step  # the subclass's own (TRL / Soup may override it)
        self.training_step = lambda model, inputs, *a_, **k_: training_step(bound, model, inputs,
                                                                           *a_, **k_)
        stop_after = {"memory": PEAK_STEPS, "kernels": PROF_WAIT + PROF_WARMUP + PROF_ACTIVE + 1}
        if args.mode in stop_after:
            limit = stop_after[args.mode]

            class Stop(transformers.TrainerCallback):
                def on_step_end(self, a_, s_, control, **kw):
                    if s_.global_step >= limit:
                        control.should_training_stop = True

            self.add_callback(Stop())

    def save_model(self, *a, **k):
        mark("save_model begin")
        out = original_save(self, *a, **k)
        mark("save_model end")
        return out

    transformers.Trainer.__init__ = init
    transformers.Trainer.save_model = save_model

    original_train = transformers.Trainer.train

    def train(self, *a, **k):
        mark("trainer.train begin")
        if args.mode == "kernels":
            from torch.profiler import ProfilerActivity, profile, schedule
            state["prof"] = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                                    schedule=schedule(wait=PROF_WAIT, warmup=PROF_WARMUP,
                                                      active=PROF_ACTIVE, repeat=1),
                                    record_shapes=True)
            state["prof"].start()
        try:
            return original_train(self, *a, **k)
        finally:
            mark("trainer.train end")
            if state["prof"] is not None:
                state["prof"].stop()

    transformers.Trainer.train = train

    from_pretrained = transformers.modeling_utils.PreTrainedModel.from_pretrained.__func__

    def wrapped_from_pretrained(cls, *a, **k):
        mark(f"from_pretrained begin ({cls.__name__})")
        out = from_pretrained(cls, *a, **k)
        torch.cuda.synchronize()
        mark(f"from_pretrained end ({cls.__name__})")
        report["after_load_alloc_mib"] = round(torch.cuda.memory_allocated() / 2**20, 1)
        return out

    transformers.modeling_utils.PreTrainedModel.from_pretrained = classmethod(wrapped_from_pretrained)

    sys.argv = [str(REPO / "harness" / "_train.py"), "--config", args.config, "--metrics",
                str(Path(args.child_out) / "metrics.json")] + (["--solution"] if args.side == "solution" else [])
    code = 0
    try:
        runpy.run_path(str(REPO / "harness" / "_train.py"), run_name="__main__")
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    mark("harness main returned")

    if sampler is not None:
        sampler.stop = True
        sampler.join(timeout=1)
        report["sampler"] = summarize_samples(sampler.samples, report)
    for jit in jit_functions:
        name = getattr(jit.fn, "__name__", "?")
        for dev, cache in getattr(jit, "device_caches", {}).items():
            for kernel in cache[0].values():
                meta = getattr(kernel, "metadata", None)
                report["kernels_meta"].setdefault(name, []).append({
                    "n_regs": getattr(kernel, "n_regs", None),
                    "n_spills": getattr(kernel, "n_spills", None),
                    "shared": getattr(meta, "shared", None),
                    "num_warps": getattr(meta, "num_warps", None),
                    "num_stages": getattr(meta, "num_stages", None)})
    if args.mode == "kernels" and state["prof"] is not None:
        report["profiler"] = summarize_profiler(state["prof"])
    if args.mode == "memory":
        path = Path(args.child_out) / "memory_snapshot.pickle"
        if path.exists():
            report["memory"] = analyze_snapshot(path)
    report["exit_code"] = code
    report["t0"] = None
    with open(Path(args.child_out) / "child_report.json", "w") as handle:
        json.dump(report, handle, indent=1, default=str)
    sys.exit(code)


def summarize_samples(samples, report):
    """Wall time by phase (between marks) and the heaviest Python functions in each phase."""
    t0 = report["t0"]
    first_step = next((t for n, t in report["marks"] if n == "trainer.train begin"), None)
    end_train = next((t for n, t in report["marks"] if n == "trainer.train end"), None)
    phases = {"before training": Counter(), "training": Counter(), "after training": Counter()}
    for stamp, stack in samples:
        rel = stamp - t0
        phase = ("before training" if first_step is None or rel < first_step else
                 "after training" if end_train is not None and rel > end_train else "training")
        seen = set()
        for entry in stack:  # inclusive time of every function on the stack
            if entry not in seen:
                phases[phase][entry] += SAMPLE_S
                seen.add(entry)
    return {phase: [(fn, round(s, 2)) for fn, s in counter.most_common(45)]
            for phase, counter in phases.items()}


CATEGORIES = (
    ("nf4_dequant", ("nf4_dequant",)),
    ("own: rmsnorm", ("rmsnorm_",)),
    ("own: rope", ("qk_rope",)),
    ("own: cross-entropy", ("ce_fwd", "ce_bwd")),
    ("own: cast", ("cast_fp16",)),
    ("example swiglu", ("example_swiglu",)),
    ("gemm (cuBLAS)", ("gemm", "sgemm", "hgemm", "cutlass", "turing_", "volta_", "s1688", "h1688",
                       "s884", "h884", "xmma", "gemv", "splitkreduce", "cublas")),
    ("attention (SDPA)", ("fmha", "attention", "flash", "efficient")),
    ("optimizer", ("adam", "multi_tensor", "foreach")),
    ("bnb", ("kDequantize", "kQuantize", "bitsandbytes")),
    ("copy/cast", ("copy_", "Memcpy", "Memset", "to_copy", "cat", "index")),
    ("reduce", ("reduce", "sum", "norm")),
    ("elementwise", ("elementwise", "vectorized", "unrolled", "fill", "mul", "add", "where")),
)


def _category(name):
    low = name.lower()
    for label, needles in CATEGORIES:
        if any(n.lower() in low for n in needles):
            return label
    return "other"


def summarize_profiler(prof):
    from torch.autograd import DeviceType

    kernels, cpu_api = [], []
    for event in prof.key_averages():
        if event.device_type == DeviceType.CUDA:
            if getattr(event, "is_user_annotation", False) or event.key.startswith("ProfilerStep"):
                continue
            us = getattr(event, "self_device_time_total", None) or getattr(event, "self_cuda_time_total", 0)
            kernels.append({"name": event.key[:160], "us": round(float(us), 1), "count": int(event.count),
                            "category": _category(event.key)})
        elif event.key.startswith("cuda") or event.key.startswith("cu"):
            cpu_api.append({"name": event.key, "count": int(event.count),
                            "cpu_us": round(float(event.cpu_time_total), 1)})
    kernels.sort(key=lambda r: -r["us"])
    by_cat = defaultdict(float)
    for row in kernels:
        by_cat[row["category"]] += row["us"]
    total = sum(by_cat.values())
    # top-level torch ops by CPU time (where the Python-side step goes)
    ops = []
    for event in prof.key_averages():
        if event.device_type == DeviceType.CPU and not event.key.startswith("cuda"):
            ops.append({"name": event.key[:120], "count": int(event.count),
                        "cpu_self_us": round(float(event.self_cpu_time_total), 1)})
    ops.sort(key=lambda r: -r["cpu_self_us"])
    return {"active_steps": PROF_ACTIVE, "gpu_kernel_us_total": round(total, 1),
            "gpu_ms_per_step": round(total / PROF_ACTIVE / 1000, 2),
            "by_category_ms_per_step": {k: round(v / PROF_ACTIVE / 1000, 2)
                                        for k, v in sorted(by_cat.items(), key=lambda kv: -kv[1])},
            "kernels_top": kernels[:60],
            "cuda_api": sorted(cpu_api, key=lambda r: -r["cpu_us"])[:25],
            "cpu_ops_top": ops[:40]}


def analyze_snapshot(path):
    """Replay the allocator trace: the moment of the highest allocated total, and who owns the
    bytes alive then (grouped), plus the top single allocations."""
    import pickle

    with open(path, "rb") as handle:
        snap = pickle.load(handle)
    traces = snap.get("device_traces", [[]])[0]
    live, total, peak, peak_index = {}, 0, 0, -1
    # blocks alive before recording started are in segments; they appear as 'segment' events only
    for i, ev in enumerate(traces):
        action, addr, size = ev.get("action"), ev.get("addr"), ev.get("size", 0)
        if action == "alloc":
            live[addr] = ev
            total += size
            if total > peak:
                peak, peak_index = total, i
        elif action in ("free_requested", "free_completed") and addr in live:
            if action == "free_requested":
                total -= live.pop(addr).get("size", 0)
    # second pass to the peak index
    live = {}
    for ev in traces[:peak_index + 1]:
        action, addr = ev.get("action"), ev.get("addr")
        if action == "alloc":
            live[addr] = ev
        elif action == "free_requested":
            live.pop(addr, None)
    groups = defaultdict(lambda: [0, 0])
    singles = []
    for ev in live.values():
        frames = ev.get("frames", [])
        owner = _owner(frames)
        groups[owner][0] += ev.get("size", 0)
        groups[owner][1] += 1
        singles.append((ev.get("size", 0), owner))
    singles.sort(reverse=True)
    peak_frames = traces[peak_index].get("frames", []) if peak_index >= 0 else []
    return {"recorded_peak_mib": round(peak / 2**20, 1),
            "peak_event_index": peak_index, "events": len(traces),
            "peak_reached_in": _owner(peak_frames),
            "live_at_peak_by_owner_mib": [
                (owner, round(size / 2**20, 1), count)
                for owner, (size, count) in sorted(groups.items(), key=lambda kv: -kv[1][0])[:60]],
            "largest_blocks_at_peak": [(round(s / 2**20, 2), o) for s, o in singles[:40]],
            "segments_reserved_mib": round(sum(s.get("total_size", 0)
                                                for s in snap.get("segments", [])) / 2**20, 1)}


# --------------------------------------------------------------------------------------------
# parent side: runs one child per (side, mode) under the harness's nvidia-smi poller
# --------------------------------------------------------------------------------------------

class TimelinePoller:
    """nvidia-smi memory.used of GPU 0 and the sum over all GPUs, every 100 ms, with timestamps."""

    def __enter__(self):
        self.rows, self.t0 = [], time.perf_counter()
        self.proc = subprocess.Popen(["nvidia-smi", "--query-gpu=index,memory.used",
                                      "--format=csv,noheader,nounits", "-lms", "100"],
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        return self

    def _read(self):
        current = {}
        for line in self.proc.stdout:
            try:
                index, used = (int(p) for p in line.split(","))
            except ValueError:
                continue
            current[index] = used
            self.rows.append((round(time.perf_counter() - self.t0, 2), index, used,
                              sum(current.values())))

    def __exit__(self, *exc):
        self.proc.terminate()
        self.reader.join(timeout=2)


def run_child(side, mode, out_root, train_file, seed):
    from common import ENV, OFFLINE_ENV  # noqa: F401
    import run_task

    run_dir = out_root / f"{side}_{mode}"
    shutil.rmtree(run_dir, ignore_errors=True)
    run_dir.mkdir(parents=True)
    config = run_task.make_config(run_dir, train_file, seed)
    env = dict(OFFLINE_ENV, SOUP_DB_PATH=str(run_dir / "experiments.db"),
               TRITON_CACHE_DIR=str(run_dir / "triton_cache"),
               TORCHINDUCTOR_CACHE_DIR=str(run_dir / "inductor_cache"))
    cmd = [sys.executable, str(Path(__file__).resolve()), "--child", "--side", side, "--mode", mode,
           "--config", str(config), "--child-out", str(run_dir)]
    print(f"[profile] {side}/{mode} ...", flush=True)
    started = time.perf_counter()
    with TimelinePoller() as poll, open(run_dir / "train.log", "w") as log:
        proc = subprocess.run(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT,
                              timeout=1800, check=False)
        wall = time.perf_counter() - started
    report = json.loads((run_dir / "child_report.json").read_text()) \
        if (run_dir / "child_report.json").exists() else {}
    report.update({"exit_code_process": proc.returncode, "wall_s": round(wall, 2)})
    if poll.rows:
        peak = max(poll.rows, key=lambda r: r[3])
        report["nvsmi_peak_total_mib"], report["nvsmi_peak_at_s"] = peak[3], peak[0]
        report["nvsmi_idle_mib"] = poll.rows[0][3]
        g0 = [r for r in poll.rows if r[1] == 0]
        report["nvsmi_timeline_gpu0"] = [(t, u) for t, _, u, _ in g0[::5]]
    metrics = json.loads((run_dir / "metrics.json").read_text()) if (run_dir / "metrics.json").exists() else {}
    metrics.pop("step_s", None)
    report["harness_metrics"] = metrics
    (run_dir / "report.json").write_text(json.dumps(report, indent=1, default=str))
    print(f"[profile] {side}/{mode}: exit {proc.returncode}, {wall:.1f} s, "
          f"nvidia-smi peak {report.get('nvsmi_peak_total_mib')} MiB", flush=True)
    return report


def write_summary(out_root, reports):
    lines = ["# Phase-2 profile (generated by tools/profile_phase2.py)", ""]
    for (side, mode), rep in reports.items():
        lines += [f"## {side} / {mode}", "",
                  f"- process wall {rep.get('wall_s')} s, exit {rep.get('exit_code_process')}, "
                  f"nvidia-smi peak {rep.get('nvsmi_peak_total_mib')} MiB at {rep.get('nvsmi_peak_at_s')} s "
                  f"(idle {rep.get('nvsmi_idle_mib')} MiB)",
                  f"- harness: train_loop_s {rep['harness_metrics'].get('train_loop_s')}, "
                  f"median_step_s {rep['harness_metrics'].get('median_step_s')}, torch max allocated "
                  f"{rep['harness_metrics'].get('torch_max_allocated_mib')} MiB, reserved "
                  f"{rep['harness_metrics'].get('torch_max_reserved_mib')} MiB",
                  f"- marks: {rep.get('marks')}", ""]
        if rep.get("compiles"):
            total = sum(c["s"] for c in rep["compiles"])
            lines.append(f"- Triton compiles: {len(rep['compiles'])}, {total:.1f} s total: " +
                         ", ".join(f"{c['kernel']} {c['s']}s@{c['at_s']}" for c in rep["compiles"]))
        if rep.get("steps"):
            steps = rep["steps"]
            real = sum(s.get("real_tokens", 0) for s in steps)
            padded = sum(s["shape"][0] * s["shape"][1] for s in steps if s.get("shape"))
            lines.append(f"- tokens: real {real}, padded {padded} ({100 * real / max(padded, 1):.1f}% real), "
                         f"labelled {sum(s.get('labelled_tokens', 0) for s in steps)}; "
                         f"max step peak allocated {max(s['peak_alloc_mib'] for s in steps)} MiB "
                         f"(step {max(steps, key=lambda s: s['peak_alloc_mib'])['step']})")
        if rep.get("profiler"):
            p = rep["profiler"]
            lines.append(f"- GPU kernel time {p['gpu_ms_per_step']} ms/step: {p['by_category_ms_per_step']}")
        if rep.get("memory"):
            m = rep["memory"]
            lines.append(f"- allocator peak {m['recorded_peak_mib']} MiB, reached in {m['peak_reached_in']}")
            for owner, mib, count in m["live_at_peak_by_owner_mib"][:25]:
                lines.append(f"  - {mib:9.1f} MiB  {count:5d} blocks  {owner}")
        lines.append("")
    (out_root / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--side", default="solution", choices=("base", "solution", "both"))
    parser.add_argument("--mode", default="all", choices=("timeline", "memory", "kernels", "all"))
    parser.add_argument("--out", default=str(REPO / "runs_prof"))
    parser.add_argument("--train-file", default=str(REPO / "data" / "train.jsonl"))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--child", action="store_true")
    parser.add_argument("--config")
    parser.add_argument("--child-out")
    args = parser.parse_args()
    if args.child:
        return child_main(args)
    out_root = Path(args.out).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    sides = ("base", "solution") if args.side == "both" else (args.side,)
    modes = ("timeline", "memory", "kernels") if args.mode == "all" else (args.mode,)
    reports = {}
    for side in sides:
        for mode in modes:
            reports[(side, mode)] = run_child(side, mode, out_root, Path(args.train_file).resolve(),
                                              args.seed)
    write_summary(out_root, reports)


if __name__ == "__main__":
    main()
