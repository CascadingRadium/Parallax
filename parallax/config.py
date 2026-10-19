"""Settings for every Parallax module: paths, model ids, service endpoints.

One frozen `Settings` object is built once (`Settings.from_env()`) and passed down;
no other module reads environment variables for its own configuration.
Any field can be overridden with a `PARALLAX_<FIELD>` environment variable.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Literal

Quant = Literal["nf4", "int8", "none"]
QUANTS = ("nf4", "int8", "none")

ENV_PREFIX = "PARALLAX_"
REPO_ROOT = Path(__file__).resolve().parent.parent


def _default_docling_venv() -> Path:
    """`.venvs/docling` in a source checkout (where pyproject.toml sits next to the package); otherwise under the home folder,
    since a wheel install has no repository to put it in."""
    if (REPO_ROOT / "pyproject.toml").exists():
        return REPO_ROOT / ".venvs" / "docling"
    return Path.home() / ".parallax" / "venvs" / "docling"


@dataclass(frozen=True)
class Settings:
    # Storage
    data_dir: Path = Path.home() / "parallax_data"   # your PDFs: <data_dir>/pdfs (never modified); LightRAG's own files: <data_dir>/index

    # Language / vision model (Qwen3.5-9B is already in the local HF cache)
    llm_id: str = "Qwen/Qwen3.5-9B"
    llm_revision: str | None = None                  # None: the commit pinned in models/pins.json (if this repo is pinned)
    llm_quant: Quant = "nf4"                         # 12 GB GPU: bf16 weights (~18 GB) do not fit
    llm_max_new_tokens: int = 2048

    # Embeddings (English-only, small enough to share the GPU with the LLM)
    embed_id: str = "BAAI/bge-small-en-v1.5"
    embed_revision: str | None = None                # None: the pinned commit, as for the LLM
    embed_device: str = "cuda"

    # Docling (LightRAG's native parser talks to a local docling-serve over HTTP)
    docling_host: str = "127.0.0.1"
    docling_port: int = 5001
    docling_venv: Path = field(default_factory=_default_docling_venv)   # docling-serve lives in its own environment
    docling_ocr: bool = True                         # LightRAG's recommended default; OCR runs on every page
    docling_device: str = "cpu"                      # "cpu" keeps ~2 GB of VRAM free for the VLM; "cuda" is ~10x faster per page
    docling_threads: int = field(default_factory=lambda: os.cpu_count() or 1)   # CPU threads for Docling: all of them
    docling_timeout: int = 7200                      # seconds LightRAG waits for Docling to parse one PDF (its default is 20 minutes)
    docling_workers: int = 1                         # parallel Docling conversions; one, since each already uses every thread
    docling_startup_timeout: int = 300               # seconds to wait for /health (the first start downloads models)

    # LightRAG
    vlm_enabled: bool = True                         # let LightRAG describe images/tables/equations with the VLM
    process_options: str = "ite"                     # LightRAG per-document flags: i=images t=tables e=equations
    llm_max_async: int = 1                           # one GPU, one generation at a time
    context_tokens: int = 8000                       # token budget for the retrieval output placed in the RAG prompt
    llm_timeout: int = 900                           # seconds per LLM call, queue wait included (LightRAG's default is 240)

    @property
    def pdf_dir(self) -> Path:
        return self.data_dir / "pdfs"

    @property
    def index_dir(self) -> Path:
        """Everything LightRAG owns at runtime; safe to delete to rebuild from the original PDFs."""
        return self.data_dir / "index"

    @property
    def docling_dir(self) -> Path:
        """LightRAG's input folder. The ingestor copies each PDF here; after parsing, LightRAG archives the copy in
        `__parsed__/` with its Docling bundle and sidecar blocks (page positions, tables, drawings)."""
        return self.index_dir / "docling"

    @property
    def features_dir(self) -> Path:
        """The Docling wrapper's database: the PDF name -> feature ids mapping, the features, and Docling's raw bundles."""
        return self.index_dir / "features"

    @property
    def bm25_dir(self) -> Path:
        """The two BM25 indexes (entities, relations), rebuilt from the KG's vector stores after each index build."""
        return self.index_dir / "bm25"

    @property
    def kg_dir(self) -> Path:
        """LightRAG's working_dir: knowledge graph, vector stores, chunk and document-status stores."""
        return self.index_dir / "kg"

    @property
    def docling_endpoint(self) -> str:
        return f"http://{self.docling_host}:{self.docling_port}"

    def __post_init__(self):
        if self.llm_quant not in QUANTS:                 # a typo here would silently load the 18 GB bf16 model
            raise ValueError(f"llm_quant must be one of {QUANTS}, not {self.llm_quant!r}")

    @classmethod
    def from_env(cls, **overrides) -> "Settings":
        """Defaults, then PARALLAX_* environment variables, then explicit keyword overrides."""
        values = {}
        for f in fields(cls):
            var = ENV_PREFIX + f.name.upper()
            raw = os.environ.get(var)
            if raw is not None:
                try:
                    values[f.name] = _coerce(f.type, raw)
                except ValueError as e:
                    raise ValueError(f"{var}={raw!r}: {e}") from None
        return cls(**{**values, **overrides})


_TRUE, _FALSE = {"1", "true", "yes", "on"}, {"0", "false", "no", "off"}


def _coerce(annotation, raw: str):
    """Convert an environment string to the field's type (annotations are strings under `from __future__`)."""
    name = annotation if isinstance(annotation, str) else getattr(annotation, "__name__", str(annotation))
    if name == "Path":
        return Path(raw).expanduser()
    if name == "int":
        try:
            return int(raw)
        except ValueError:
            raise ValueError("expected an integer") from None
    if name == "bool":
        word = raw.strip().lower()
        if word not in _TRUE | _FALSE:
            raise ValueError("expected true or false")
        return word in _TRUE
    return raw
