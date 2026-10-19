"""Placement: what the GPU's VRAM decides. No GPU needed; the size is passed in."""

import subprocess

import pytest

from parallax.config import Settings
from parallax.pipeline import Placement, UnsupportedGpu, detect_placement
from parallax.pipeline import placement as placement_module


@pytest.mark.parametrize("mib, gb, mode", [
    (12282, 12, "swap"),        # RTX 4070 Ti: a "12 GB" card reports 11.99 GiB and must count as 12
    (12288, 12, "swap"),        # RTX 3060 12 GB
    (15360, 15, "swap"),        # a 15 GB T4
    (16376, 16, "resident"),    # a 16 GB card reports 15.99 GiB and must count as 16
    (24564, 24, "resident"),
])
def test_the_cards_size_picks_the_mode(mib, gb, mode):
    p = detect_placement(lambda: mib)
    assert p.vram_gb == gb and p.mode == mode and p.resident == (mode == "resident")


@pytest.mark.parametrize("mib", [4096, 8188, 11264])
def test_under_12_gb_is_refused_with_the_reason(mib):
    with pytest.raises(UnsupportedGpu, match="less than the 12 GB"):
        detect_placement(lambda: mib)


def test_no_gpu_is_refused(monkeypatch):
    def missing(*a, **k):
        raise FileNotFoundError("nvidia-smi")
    monkeypatch.setattr(subprocess, "run", missing)
    with pytest.raises(UnsupportedGpu, match="no NVIDIA GPU"):
        detect_placement()
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 9, "", "No devices were found"))
    with pytest.raises(UnsupportedGpu, match="No devices were found"):
        placement_module._total_mib()


def test_vllm_keeps_the_memory_it_has_on_a_12_gb_card_when_both_stay_resident():
    s = Settings()
    assert Placement.of(12).settings(s).llm_gpu_memory == s.llm_gpu_memory == 0.88
    assert Placement.of(15).settings(s).llm_gpu_memory == 0.88                  # swap: vLLM has the whole GPU for its turn
    assert Placement.of(16).settings(s).llm_gpu_memory == 0.66                  # 0.88 of 12 GB, as a share of 16 GB
    assert Placement.of(24).settings(s).llm_gpu_memory == 0.44
    assert Placement.of(48).settings(s).llm_gpu_memory == 0.22
