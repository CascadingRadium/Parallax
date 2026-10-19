"""Embedder: a local sentence-transformers model, exposed to LightRAG as an `EmbeddingFunc`.

Runs on the device in `Settings.embed_device` (the GPU by default; "cpu" works too).
BGE models embed search queries with an instruction prefix and documents without one; LightRAG tells the
function which it is embedding (`context="query"` / `"document"`).
"""

from __future__ import annotations

import asyncio
import threading

import numpy as np
from sentence_transformers import SentenceTransformer

from lightrag.utils import EmbeddingFunc

from parallax.config import Settings
from parallax.models.pins import revision_of

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.model: SentenceTransformer | None = None
        self._lock = threading.Lock()          # LightRAG runs several embedding workers; the tokenizer cannot be shared by threads

    def load(self, device: str | None = None) -> "Embedder":
        s = self.settings
        self.model = SentenceTransformer(s.embed_id, device=device or s.embed_device, revision=s.embed_revision or revision_of(s.embed_id))
        return self

    def to(self, device: str) -> None:
        """Move the model between the GPU and the CPU (it is small), so the GPU can be handed to another worker."""
        assert self.model is not None, "call load() first"
        with self._lock:                                       # not in the middle of an encode
            self.model.to(device)

    @property
    def dim(self) -> int:
        assert self.model is not None, "call load() first"
        return self.model.get_embedding_dimension()

    @property
    def max_tokens(self) -> int:
        assert self.model is not None, "call load() first"
        return self.model.max_seq_length

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        """Unit-length float32 vectors, one row per text (an empty list gives an empty (0, dim) array)."""
        assert self.model is not None, "call load() first"
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        prefix = BGE_QUERY_PREFIX if is_query and "bge" in self.settings.embed_id.lower() else ""
        with self._lock:
            return self.model.encode([prefix + t for t in texts], normalize_embeddings=True, convert_to_numpy=True,
                                    show_progress_bar=False).astype(np.float32)

    def lightrag_func(self) -> EmbeddingFunc:
        async def embed(texts: list[str], context: str = "document", **kwargs) -> np.ndarray:
            return await asyncio.to_thread(self.encode, list(texts), context == "query")
        return EmbeddingFunc(embedding_dim=self.dim, func=embed, max_token_size=self.max_tokens,
                             model_name=self.settings.embed_id, supports_asymmetric=True)

    def __repr__(self) -> str:
        return f"Embedder({self.settings.embed_id}, {self.settings.embed_device}, {'loaded' if self.model else 'not loaded'})"
