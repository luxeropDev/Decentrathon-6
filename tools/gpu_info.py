"""The GPU and library versions of this machine -> runs/gpu_info.json (run in its own process, so
the notebook kernel never holds a CUDA context while the measured runs go)."""

import json
import platform
import subprocess
from importlib import metadata
from pathlib import Path

import torch
import triton

out = Path(__file__).resolve().parents[1] / "runs" / "gpu_info.json"
info = {"python": platform.python_version(), "torch": torch.__version__,
        "torch_cuda": torch.version.cuda, "triton": triton.__version__,
        "cuda_available": torch.cuda.is_available(), "devices": []}
for name in ("soup-cli", "transformers", "peft", "trl", "bitsandbytes", "accelerate"):
    try:
        info[name] = metadata.version(name)
    except metadata.PackageNotFoundError:
        info[name] = None
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    info["devices"].append({"index": i, "name": p.name, "capability": f"{p.major}.{p.minor}",
                            "total_mib": p.total_memory // 2**20,
                            "multiprocessors": p.multi_processor_count})
info["driver"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                capture_output=True, text=True).stdout.split()
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(info, indent=2))
print(json.dumps(info, indent=2))
assert info["devices"] and "T4" in info["devices"][0]["name"], "not a Tesla T4"
