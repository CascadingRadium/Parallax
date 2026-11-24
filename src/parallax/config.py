from __future__ import annotations

import functools
import os
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import get_type_hints


@dataclass(frozen=True)
class Config:
    cross_encoder_endpoint: str
    cross_encoder_max_tokens: int
    cross_encoder_model: str
    cross_encoder_scores: str
    docling_endpoint: str
    encoder_dim: int
    encoder_endpoint: str
    encoder_max_tokens: int
    encoder_model: str
    graph_refresh_seconds: float
    index_dir: str
    input_dir: str
    llm_endpoint: str
    llm_model: str
    walk_depth: int
    walk_threshold: float
    walk_width: int

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> Config:
        hints = get_type_hints(cls)
        values = {}
        for field in fields(cls):
            raw = env.get(field.name.upper())
            if not raw:
                raise KeyError(f"environment variable {field.name.upper()} is required")
            values[field.name] = hints[field.name](raw)
        return cls(**values)


@functools.cache
def load() -> Config:
    return Config.from_env()


def __getattr__(name: str) -> Config:
    if name == "config":
        return load()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
