"""Compact table of a run_variants.py output folder: wall, start-up (wall - training loop),
training loop, peak memory and quality of every run, plus one JSON with all of it.

    python tools/p3_table.py runs_var [names...]
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_variants import share  # noqa: E402


def main():
    out = Path(sys.argv[1])
    names = dict(arg.split("=", 1) for arg in sys.argv[2:])
    rows = {}
    for d in sorted(p for p in out.iterdir() if p.is_dir()):
        path = d / "result.json"
        if not path.exists():
            rows[d.name] = {"ok": False}
            continue
        res = json.loads(path.read_text())
        side_name = "base" if d.name == "base" else "solution"
        side = res["summary"].get(side_name, {})
        run = res["runs"][side_name][0]
        m = run.get("metrics", {})
        steps = m.get("step_s") or []
        rows[d.name] = {
            "ok": side.get("ok", False), "wall_s": side.get("wall_s"),
            "loop_s": side.get("train_loop_s"),
            "startup_s": round(side["wall_s"] - side["train_loop_s"], 2)
            if side.get("wall_s") and side.get("train_loop_s") else None,
            "step0_s": steps[0] if steps else None, "median_step_s": m.get("median_step_s"),
            "peak_mib": side.get("gpu_peak_mib"),
            "torch_alloc_mib": m.get("torch_max_allocated_mib"),
            "torch_reserved_mib": m.get("torch_max_reserved_mib"),
            "eval_loss": side.get("eval_loss"), "own_share": share(run) if d.name != "base" else None,
            "apply_s": m.get("apply_s"),
        }
    (out / "p3_summary.json").write_text(json.dumps(rows, indent=1))
    base = rows.get("base", {})
    print("variant|wall|start|loop|step0|med|peak|alloc|resv|eval|own%|xS|xM")
    for name, r in rows.items():
        if not r.get("ok"):
            print(f"{names.get(name, name)}|FAILED")
            continue
        xs = f"{base['wall_s'] / r['wall_s']:.3f}" if base.get("ok") else "-"
        xm = f"{base['peak_mib'] / r['peak_mib']:.3f}" if base.get("ok") else "-"
        own = f"{100 * r['own_share']:.1f}" if r["own_share"] is not None else "-"
        print(f"{names.get(name, name)}|{r['wall_s']}|{r['startup_s']}|{r['loop_s']}|"
              f"{r['step0_s']}|{r['median_step_s']}|{r['peak_mib']}|{r['torch_alloc_mib']}|"
              f"{r['torch_reserved_mib']}|{r['eval_loss']}|{own}|{xs}|{xm}")


if __name__ == "__main__":
    main()
