"""Settings for every Parallax module: paths, model ids, service endpoints.

One frozen `Settings` object is built once (`Settings.from_env()`) and passed down;
no other module reads environment variables for its own configuration.
Any field can be overridden with a `PARALLAX_<FIELD>` environment variable.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path

ENV_PREFIX = "PARALLAX_"
REPO_ROOT = Path(__file__).resolve().parents[3]                # src/parallax/config/settings.py -> the checkout


def _default_venv(name: str) -> Path:
    """`.venvs/<name>` in a source checkout (where pyproject.toml sits next to the package); otherwise under the home folder,
    since a wheel install has no repository to put it in."""
    if (REPO_ROOT / "pyproject.toml").exists():
        return REPO_ROOT / ".venvs" / name
    return Path.home() / ".parallax" / "venvs" / name


def _default_docling_venv() -> Path:
    return _default_venv("docling")


def _default_vllm_venv() -> Path:
    return _default_venv("vllm")


@dataclass(frozen=True)
class Settings:
    # Storage
    data_dir: Path = Path.home() / "parallax_data"   # your PDFs: <data_dir>/pdfs (never modified); LightRAG's own files: <data_dir>/index

    # HTTP API (parallax serve / python -m parallax.main)
    api_host: str = "127.0.0.1"                      # the Docker image sets 0.0.0.0
    api_port: int = 8000

    # Language / vision model: Qwen3.5-9B, 4-bit AWQ, served by vLLM in its own process (OpenAI-compatible API)
    llm_id: str = "cyankiwi/Qwen3.5-9B-AWQ-4bit"
    llm_revision: str | None = None                  # None: the commit pinned in requirements/pins.json (if this repo is pinned)
    llm_host: str = "127.0.0.1"
    llm_port: int = 8100
    llm_served_name: str = "qwen"                    # the model name the server answers to
    llm_max_new_tokens: int = 2048                   # hard cap on every reply: a caller may ask for fewer tokens, never more
    # vLLM server limits. Its KV cache is reserved once at startup, so these bound GPU memory: a request that does not fit
    # waits in the server's queue instead of running out of memory.
    llm_max_seqs: int = 8                            # requests decoded together in one batch (8: ~400 tok/s on a 4070 Ti)
    llm_max_model_len: int = 32768                   # prompt + reply tokens per request (LightRAG's query budget is 30k)
    llm_max_batched_tokens: int = 4096               # tokens per forward pass: long prompts are prefilled in chunks this size
    llm_gpu_memory: float = 0.88                     # share of the GPU vLLM may take: 10.55 GiB, the most the RTX 4070 Ti under WSL
                                                     # can give (CUDA offers 10.78 of 11.99 GiB); a native Linux card can take 0.92
    llm_max_images: int = 2                          # images per request
    llm_max_pixels: int = 1_003_520                  # per image (~1k visual tokens); larger images are scaled down
    vllm_venv: Path = field(default_factory=_default_vllm_venv)         # vLLM lives in its own environment (its own torch)
    llm_startup_timeout: int = 900                   # seconds to wait for /health (a first start downloads and compiles)

    # Embeddings (English-only). On the CPU: the GPU belongs to vLLM or docling-serve, one at a time, with all of it
    embed_id: str = "BAAI/bge-small-en-v1.5"
    embed_revision: str | None = None                # None: the pinned commit, as for the LLM
    embed_device: str = "cpu"

    # Docling (LightRAG's native parser talks to a local docling-serve over HTTP)
    docling_host: str = "127.0.0.1"
    docling_port: int = 5001
    docling_venv: Path = field(default_factory=_default_docling_venv)   # docling-serve lives in its own environment
    docling_ocr: bool = True                         # LightRAG's recommended default; OCR runs on every page
    docling_timeout: int = 7200                      # seconds LightRAG waits for Docling to parse one PDF (its default is 20 minutes)
    docling_workers: int = 1                         # parallel Docling conversions; one, since each already uses the whole GPU
    docling_startup_timeout: int = 300               # seconds to wait for /health (the first start downloads models)

    # LightRAG
    vlm_enabled: bool = True                         # let LightRAG describe images/tables/equations with the VLM
    process_options: str = "ite"                     # LightRAG per-document flags: i=images t=tables e=equations
    llm_max_async: int = 8                           # concurrent LLM calls; matches llm_max_seqs (more would only queue)
    max_parallel_docs: int = 2                       # PDFs LightRAG processes at once, so a small PDF does not leave LLM slots idle
    ingest_batch: int = 10                           # PDFs per pipeline batch, for Docling and for LightRAG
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

    @property
    def llm_endpoint(self) -> str:
        return f"http://{self.llm_host}:{self.llm_port}"

    def __post_init__(self):
        for name in ("llm_max_new_tokens", "llm_max_seqs", "llm_max_model_len", "llm_max_batched_tokens", "llm_max_async",
                     "max_parallel_docs", "ingest_batch"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        if not 0 < self.llm_gpu_memory < 1:
            raise ValueError("llm_gpu_memory must be between 0 and 1")
        if self.llm_max_new_tokens >= self.llm_max_model_len:
            raise ValueError(f"llm_max_new_tokens ({self.llm_max_new_tokens}) leaves no room for the prompt in "
                             f"llm_max_model_len ({self.llm_max_model_len})")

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
    if name.startswith("float"):
        try:
            return float(raw)
        except ValueError:
            raise ValueError("expected a number") from None
    if name == "bool":
        word = raw.strip().lower()
        if word not in _TRUE | _FALSE:
            raise ValueError("expected true or false")
        return word in _TRUE
    return raw
