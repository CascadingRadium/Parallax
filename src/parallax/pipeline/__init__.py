"""The event-driven pipeline: CPU feeders and pumps fill staging areas, GPU workers drain them one at a time."""

from parallax.pipeline.gpu import Gpu
from parallax.pipeline.handoff import GpuBusy, GpuHandoff
from parallax.pipeline.pipeline import Pipeline, Submission
from parallax.pipeline.placement import Placement, UnsupportedGpu, detect_placement
from parallax.pipeline.staging import Staging
from parallax.pipeline.worker import GpuWorker

__all__ = [
    "Gpu",
    "GpuBusy",
    "GpuHandoff",
    "GpuWorker",
    "Pipeline",
    "Placement",
    "Staging",
    "Submission",
    "UnsupportedGpu",
    "detect_placement",
]
