"""Compact text views of the reports written by tools/profile_phase2.py (for reading on Kaggle).

    python tools/analyze_phase2.py runs_prof [section ...]

Sections: startup (wall-clock phases and the heaviest Python functions before/after training),
steps (per-step tokens, time and peak memory), kernels (top GPU kernels of the solution and base),
memory (live tensors at the allocator peak grouped by the deepest frame of ours or of a library,
re-read from the snapshot pickle), meta (Triton kernel registers / spills / shared memory).
"""

import json
import pickle
import sys
from collections import defaultdict
from pathlib import Path

LIBS = ("solution/", "transformers/models/", "transformers/integrations/", "peft/tuners/",
        "bitsandbytes/", "torch/nn/functional", "torch/optim/", "trl/", "soup_cli/",
        "transformers/", "peft/", "accelerate/")


def load(root, name):
    path = Path(root) / name / "report.json"
    return json.loads(path.read_text()) if path.exists() else None


def startup(root):
    for side in ("base", "solution"):
        rep = load(root, f"{side}_timeline")
        if not rep:
            continue
        print(f"== {side}: wall {rep['wall_s']} s; marks:")
        for name, t in rep["marks"]:
            print(f"   {t:7.2f}  {name}")
        sampler = rep.get("sampler", {})
        for phase in ("before training", "after training"):
            rows = sampler.get(phase, [])
            print(f"-- {phase} (inclusive s, 20 ms samples)")
            for fn, s in rows[:32]:
                if s >= 0.2:
                    print(f"   {s:6.2f}  {fn[-90:]}")


def steps(root):
    for side in ("base", "solution"):
        rep = load(root, f"{side}_timeline")
        if not rep:
            continue
        st = rep["steps"]
        print(f"== {side}: per step")
        print("   padded_len", [s["shape"][1] for s in st])
        print("   real", [s.get("real_tokens", 0) for s in st])
        print("   labelled", [s.get("labelled_tokens", 0) for s in st])
        print("   fwd_bwd_ms", [round(1000 * s["fwd_bwd_s"]) for s in st])
        print("   peak_alloc_mib", [round(s["peak_alloc_mib"]) for s in st])
        print("   alloc_before_mib", [round(s["alloc_before_mib"]) for s in st][:4])


def kernels(root):
    for side in ("solution", "base"):
        rep = load(root, f"{side}_kernels")
        if not rep or "profiler" not in rep:
            continue
        p = rep["profiler"]
        print(f"== {side}: {p['gpu_ms_per_step']} ms/step GPU; {p['by_category_ms_per_step']}")
        for k in p["kernels_top"][:28]:
            print(f"   {k['us'] / p['active_steps'] / 1000:7.2f} ms/step {k['count'] // p['active_steps']:5d}x "
                  f"{k['category'][:14]:14s} {k['name'][:70]}")
        print("   CUDA API (cpu):", [(a["name"], a["count"], round(a["cpu_us"] / 1000, 1))
                                     for a in p["cuda_api"][:8]])


def _label(frames):
    for f in frames:  # innermost first
        name = f.get("filename", "")
        for lib in LIBS:
            if lib in name:
                return f"{name.split(lib, 1)[1] if lib != 'solution/' else 'solution/' + name.split(lib, 1)[1]}:" \
                       f"{f.get('name')}:{f.get('line')}"
    return "other"


def memory(root):
    for side in ("base", "solution"):
        path = Path(root) / f"{side}_memory" / "memory_snapshot.pickle"
        if not path.exists():
            continue
        snap = pickle.loads(path.read_bytes())
        traces = snap["device_traces"][0]
        live, total, peak, peak_i = {}, 0, 0, -1
        for i, ev in enumerate(traces):
            if ev["action"] == "alloc":
                live[ev["addr"]] = ev
                total += ev["size"]
                if total > peak:
                    peak, peak_i = total, i
            elif ev["action"] == "free_requested" and ev["addr"] in live:
                total -= live.pop(ev["addr"])["size"]
        live = {}
        for ev in traces[:peak_i + 1]:
            if ev["action"] == "alloc":
                live[ev["addr"]] = ev
            elif ev["action"] == "free_requested":
                live.pop(ev["addr"], None)
        groups = defaultdict(lambda: [0, 0])
        for ev in live.values():
            g = groups[_label(ev.get("frames", []))]
            g[0] += ev["size"]
            g[1] += 1
        print(f"== {side}: allocator peak {peak / 2**20:.1f} MiB (traced allocations only), "
              f"peak at {_label(traces[peak_i].get('frames', []))}")
        for label, (size, count) in sorted(groups.items(), key=lambda kv: -kv[1][0])[:34]:
            if size >= 2**20:
                print(f"   {size / 2**20:8.1f} MiB {count:5d}  {label[-100:]}")


def meta(root):
    rep = load(root, "solution_timeline")
    if rep:
        for name, rows in sorted(rep.get("kernels_meta", {}).items()):
            print(f"   {name:28s} {rows}")


def main():
    root = sys.argv[1]
    sections = sys.argv[2:] or ["startup", "steps", "kernels", "memory", "meta"]
    for section in sections:
        print(f"\n######## {section}")
        globals()[section](root)


if __name__ == "__main__":
    main()
