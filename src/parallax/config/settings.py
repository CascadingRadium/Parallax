"""Settings for every Parallax module: paths, model ids, service endpoints.

One frozen `Settings` object is built once (`Settings.from_env()`) and passed down;
no other module reads environment variables for its own configuration.
Any field can be overridden with a `PARALLAX_<FIELD>` environment variable.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field, fields
from pathlib import Path

ENV_PREFIX = "PARALLAX_"
OTHER_ENV = {"PARALLAX_REQUIRE_GPU"}  # read by docker/entrypoint.sh, not a setting

log = logging.getLogger(__name__)
REPO_ROOT = Path(__file__).resolve().parents[3]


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
    data_dir: Path = Path.home() / "parallax_data"  # your PDFs: <data_dir>/pdfs (never modified); LightRAG's own files: <data_dir>/index

    api_host: str = "127.0.0.1"  # the Docker image sets 0.0.0.0
    api_port: int = 8000

    llm_id: str = "cyankiwi/Qwen3.5-9B-AWQ-4bit"
    llm_revision: str | None = None  # None: the commit pinned in requirements/pins.json (if this repo is pinned)
    llm_host: str = "127.0.0.1"
    llm_port: int = 8100
    llm_served_name: str = "qwen"
    llm_max_new_tokens: int = 4096  # hard cap on every reply: a caller may ask for fewer tokens, never more
    llm_max_seqs: int = 8
    llm_max_model_len: int = 32768  # prompt + reply tokens per request (LightRAG's query budget is 30k)
    llm_max_batched_tokens: int = 4096
    # share of a 12 GB card (0.88 = 10.55 GiB, the most an RTX 4070 Ti under WSL can give); rescaled to the same GiB on 16 GB or more
    llm_gpu_memory: float = 0.88
    llm_max_images: int = 2
    llm_max_pixels: int = 1_003_520
    vllm_venv: Path = field(default_factory=_default_vllm_venv)
    llm_startup_timeout: int = 900

    embed_id: str = "BAAI/bge-large-en-v1.5"
    embed_revision: str | None = None  # None: the pinned commit, as for the LLM

    docling_host: str = "127.0.0.1"
    docling_port: int = 5001
    docling_venv: Path = field(default_factory=_default_docling_venv)
    docling_ocr: bool = True
    docling_timeout: int = 7200  # seconds LightRAG waits for Docling to parse one PDF (its default is 20 minutes)
    docling_startup_timeout: int = 300

    vlm_enabled: bool = True
    process_options: str = "ite"  # LightRAG per-document flags: i=images t=tables e=equations
    max_parallel_docs: int = 2
    ingest_batch: int = 10
    context_tokens: int = 8000
    llm_timeout: int = 900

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
        for name in (
            "llm_max_new_tokens",
            "llm_max_seqs",
            "llm_max_model_len",
            "llm_max_batched_tokens",
            "max_parallel_docs",
            "ingest_batch",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        if not 0 < self.llm_gpu_memory < 1:
            raise ValueError("llm_gpu_memory must be between 0 and 1")
        if self.llm_max_new_tokens >= self.llm_max_model_len:
            raise ValueError(
                f"llm_max_new_tokens ({self.llm_max_new_tokens}) leaves no room for the prompt in "
                f"llm_max_model_len ({self.llm_max_model_len})"
            )

    @classmethod
    def from_env(cls, **overrides) -> Settings:
        """Defaults, then PARALLAX_* environment variables, then explicit keyword overrides."""
        values, known = {}, {ENV_PREFIX + f.name.upper() for f in fields(cls)} | OTHER_ENV
        for var in sorted(v for v in os.environ if v.startswith(ENV_PREFIX) and v not in known):
            log.warning("%s is not a Parallax setting; ignored", var)  # a typo, or a setting that was removed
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
