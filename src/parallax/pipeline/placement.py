"""Placement: how Docling and the LLM share the GPU, decided by how much VRAM it has.

    under 12 GB     not supported: the deployment fails at start
    12 up to 16 GB  swap: one of them has the whole GPU at a time (memory alternates; see GpuHandoff)
    16 GB or more   resident: both stay on the GPU, and only the compute alternates (the ledger-driven turns still apply)

The size is the card's marketing size: its total VRAM rounded to whole GiB, since a "12 GB" card reports 11.99 GiB.
In resident mode vLLM keeps the memory it has on a 12 GB card, so its share of a bigger card is smaller and Docling gets the rest.
"""

from __future__ import annotations

import dataclasses
import subprocess
from collections.abc import Callable
from dataclasses import dataclass

from parallax.config import Settings

MIN_VRAM_GB, RESIDENT_VRAM_GB = 12, 16
SWAP, RESIDENT = "swap", "resident"


class UnsupportedGpu(RuntimeError):
    pass


@dataclass(frozen=True)
class Placement:
    vram_gb: int

    @classmethod
    def of(cls, vram_gb: int) -> Placement:
        if vram_gb < MIN_VRAM_GB:
            raise UnsupportedGpu(f"the GPU has {vram_gb} GB VRAM: less than the {MIN_VRAM_GB} GB Parallax needs")
        return cls(vram_gb)

    @property
    def mode(self) -> str:
        return RESIDENT if self.vram_gb >= RESIDENT_VRAM_GB else SWAP

    @property
    def resident(self) -> bool:
        return self.mode == RESIDENT

    def settings(self, s: Settings) -> Settings:
        """`llm_gpu_memory` is always vLLM's share of a 12 GB card, the user's value included. In resident mode it is rescaled so
        vLLM takes the same GiB of a bigger one, and Docling the rest."""
        if not self.resident:
            return s
        share = int(s.llm_gpu_memory * MIN_VRAM_GB / self.vram_gb * 100 + 1e-9) / 100  # rounded down: never more than that
        return dataclasses.replace(s, llm_gpu_memory=share)


def _total_mib() -> int:
    """GPU 0's total memory in MiB, from nvidia-smi: asking CUDA would put a context on the GPU in this process."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits", "-i", "0"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        raise UnsupportedGpu(f"no NVIDIA GPU found: nvidia-smi did not run ({type(e).__name__})") from None
    if out.returncode != 0 or not out.stdout.strip():
        raise UnsupportedGpu(f"no NVIDIA GPU found: {out.stderr.strip() or 'nvidia-smi lists none'}")
    return int(float(out.stdout.strip().splitlines()[0]))


def detect_placement(total_mib: Callable[[], int] = _total_mib) -> Placement:
    """Raises UnsupportedGpu when there is no GPU or it has under 12 GB."""
    return Placement.of(round(total_mib() / 1024))
