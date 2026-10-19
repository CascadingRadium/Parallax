"""Exit 1 unless a CUDA GPU is usable from the vLLM environment (the image is built for CUDA 13.0 and needs one GPU).

    /opt/vllm-venv/bin/python gpu_check.py

Run by docker/build.sh after the build and by docker/entrypoint.sh on every container start.
"""

import sys

import torch


def fail(msg: str) -> None:
    print(f"gpu_check: FAILED: {msg}", file=sys.stderr)
    sys.exit(1)


if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
    fail("no CUDA GPU visible. Run the container with --gpus all (the host needs an NVIDIA driver for CUDA 13 "
         "and the NVIDIA Container Toolkit)")
if not (torch.version.cuda or "").startswith("13."):
    fail(f"torch is built for CUDA {torch.version.cuda}, expected 13.x")
try:
    torch.ones(1, device="cuda").add_(1)                           # a real kernel launch catches driver/runtime mismatches
    torch.cuda.synchronize()
except RuntimeError as e:
    fail(f"a CUDA kernel did not run: {e}")
p = torch.cuda.get_device_properties(0)
print(f"gpu_check: ok: {p.name}, {p.total_memory / 2**30:.1f} GiB, compute {p.major}.{p.minor}, CUDA {torch.version.cuda}")
