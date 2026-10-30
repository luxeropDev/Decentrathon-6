"""Print the measured results of runs/result.json and runs/checks.json side by side, and each
solution run's own-kernel share of the training time (steps 3+, as check 4 computes it)."""

import json
from pathlib import Path

runs = Path(__file__).resolve().parents[1] / "runs"
result = json.loads((runs / "result.json").read_text())
summary = result["summary"]
base, sol, ratios = summary.get("base", {}), summary.get("solution", {}), summary.get("ratios", {})
print(f"{'':16s}{'base Soup':>14s}{'ours':>14s}")
for key, label in (("wall_s", "soup train, s"), ("gpu_peak_mib", "peak GPU, MiB"),
                   ("train_loop_s", "64 steps, s"), ("eval_loss", "eval loss")):
    print(f"{label:16s}{str(base.get(key)):>14s}{str(sol.get(key)):>14s}")
print(f"speedup x{ratios.get('speedup')}   memory ratio x{ratios.get('memory_ratio')}   "
      f"eval loss vs base {ratios.get('quality_delta_pct')} %")
for run in result["runs"].get("solution", []):
    m = run["metrics"]
    own = m.get("own_kernel_ms", {})
    counted = sum(ms for name, ms in own.items() if not name.startswith("example_"))
    share = counted / (1000 * m["timed_loop_s"]) if m.get("timed_loop_s") else 0
    print(f"{run['run']}: own kernels (without the example's) {100 * share:.1f}% of steps 3+; "
          f"ms per kernel {own}")
    print(f"  launches {m.get('triton_launches')}  torch reserved peak {m.get('torch_max_reserved_mib')} MiB")
checks = runs / "checks.json"
if checks.exists():
    for c in json.loads(checks.read_text())["checks"]:
        print(("PASS " if c["ok"] else "FAIL ") + c["check"] + " :: " + str(c["detail"]))
