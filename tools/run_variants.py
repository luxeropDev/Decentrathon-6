"""Benchmark several commits of solution/ against one base run, in one Kaggle session.

    python tools/run_variants.py --refs 07de768 d421540 HEAD --out runs_var [--base] [--tests]

Each ref is checked out into its own git worktree; `harness/run_task.py --only solution` runs
there with the data of this checkout, and (with --base) `--only base` runs once here. The table
compares wall time, nvidia-smi peak, training-loop time, eval loss and the own-kernel share
(the same formula as check_rules.py check 4) of every variant against that base. For a
submission candidate use the full protocol instead: run_task.py --repeats 2 + check_rules.py.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def sh(cmd, cwd=REPO, check=True):
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=cwd, check=check)


def share(run):
    m = run.get("metrics", {})
    own = sum(v for k, v in m.get("own_kernel_ms", {}).items()
              if str(m.get("triton_files", {}).get(k, "")).startswith("solution/"))
    loop = m.get("timed_loop_s") or 0
    return own / (1000 * loop) if loop else None


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--refs", nargs="+", required=True)
    parser.add_argument("--out", default="runs_var")
    parser.add_argument("--base", action="store_true")
    parser.add_argument("--tests", action="store_true", help="pytest solution in each worktree")
    args = parser.parse_args()
    out = (REPO / args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    train, evalf = REPO / "data" / "train.jsonl", REPO / "data" / "eval_public.jsonl"
    rows = []
    if args.base:
        sh([sys.executable, "harness/run_task.py", "--only", "base", "--out", str(out / "base")])
    for ref in args.refs:
        sha = subprocess.run(["git", "rev-parse", "--short", ref], cwd=REPO, capture_output=True,
                             text=True, check=True).stdout.strip()
        wt = REPO.parent / f"wt_{sha}"
        if not wt.exists():
            sh(["git", "worktree", "add", "-f", "--detach", str(wt), sha])
        if args.tests:
            sh([sys.executable, "-m", "pytest", "solution", "-q", "-x", "-p", "no:cacheprovider"],
               cwd=wt, check=False)
        sh([sys.executable, "harness/run_task.py", "--only", "solution", "--out", str(out / sha),
            "--train-file", str(train), "--eval-file", str(evalf)], cwd=wt, check=False)
    base = None
    if (out / "base" / "result.json").exists():
        base = json.loads((out / "base" / "result.json").read_text())["summary"].get("base")
    for ref_dir in sorted(p for p in out.iterdir() if p.is_dir() and p.name != "base"):
        path = ref_dir / "result.json"
        if not path.exists():
            continue
        res = json.loads(path.read_text())
        side = res["summary"].get("solution", {})
        run = res["runs"]["solution"][0]
        rows.append((ref_dir.name, side, run))
    print("\n| variant | wall s | peak MiB | loop s | eval loss | own share | speed vs base | memory vs base |")
    print("|---|---|---|---|---|---|---|---|")
    if base:
        print(f"| base | {base.get('wall_s')} | {base.get('gpu_peak_mib')} | {base.get('train_loop_s')} "
              f"| {base.get('eval_loss')} | - | 1 | 1 |")
    for name, side, run in rows:
        if not side.get("ok"):
            print(f"| {name} | FAILED | | | | | | |")
            continue
        sp = f"{base['wall_s'] / side['wall_s']:.3f}" if base else "-"
        mem = f"{base['gpu_peak_mib'] / side['gpu_peak_mib']:.3f}" if base else "-"
        s = share(run)
        print(f"| {name} | {side['wall_s']} | {side['gpu_peak_mib']} | {side['train_loop_s']} | "
              f"{side['eval_loss']} | {100 * s:.1f}% | {sp} | {mem} |" if s is not None else "")
        m = run["metrics"]
        print(f"   {name}: torch max alloc {m.get('torch_max_allocated_mib')} MiB, reserved "
              f"{m.get('torch_max_reserved_mib')}, median step {m.get('median_step_s')}, first steps "
              f"{m.get('step_s', [])[:3]}, own ms {m.get('own_kernel_ms')}")


if __name__ == "__main__":
    main()
