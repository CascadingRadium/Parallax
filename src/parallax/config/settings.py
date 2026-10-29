from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    # data dir
    parallax_dir: Path = Path("/opt/parallax")

    # ports
    api_port: int = 8000
    llm_port: int = 8001
    docling_port: int = 8002

    # models
    llm: str = "cyankiwi/Qwen3.5-4B-AWQ-4bit"
    encoder: str = "BAAI/bge-large-en-v1.5"
    docling_layout: str = "docling-project/docling-layout-heron"
    docling_table: str = "docling-project/docling-models"
    docling_ocr: str = "rapidocr"

    # LLM
    llm_max_tokens_per_request: int = 32 * 1024
    llm_max_parallel_requests: int = 32
    llm_gpu_memory_fraction: float = 0.60

    @property
    def data_dir(self) -> Path:
        return self.parallax_dir / "data"

    @property
    def log_dir(self) -> Path:
        return self.parallax_dir / "logs"

    @property
    def index_dir(self) -> Path:
        return self.parallax_dir / "index"

    @property
    def docling_dir(self) -> Path:
        return self.index_dir / "docling"

    @property
    def bm25_dir(self) -> Path:
        return self.index_dir / "bm25"

    @property
    def kg_dir(self) -> Path:
        return self.index_dir / "kg"
