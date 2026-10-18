"""RagEngine: bootstraps every component and hands back a ready LightRAG.

start(): docling-serve up -> Qwen and the embedder loaded -> LightRAG built with the Docling parse engine and
the VLM role -> storages initialised. stop() undoes it in reverse. Use it as `async with RagEngine(settings)`.
"""

from __future__ import annotations

import asyncio
import gc
import os

import torch

from lightrag import LightRAG
from lightrag.llm_roles import RoleLLMConfig

from parallax.config import Settings
from parallax.models.embedder import Embedder
from parallax.models.qwen import QwenVLM
from parallax.parsing.docling_service import DoclingService


class RagEngine:
    def __init__(self, settings: Settings | None = None, parse: bool = True):
        """`parse=False`: docling-serve is not started. That is right for query-only sessions, and for a build whose PDFs all
        have a valid cached Docling bundle (see parsing/features.py); a PDF without one cannot be ingested."""
        self.settings = settings or Settings.from_env()
        self.parse = parse
        self.docling = DoclingService(self.settings)
        self.qwen = QwenVLM(self.settings)
        self.embedder = Embedder(self.settings)
        self.rag: LightRAG | None = None

    async def start(self) -> "RagEngine":
        s = self.settings
        for d in (s.pdf_dir, s.docling_dir, s.kg_dir):
            d.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")   # less fragmentation on a shared 12 GB GPU
        try:
            os.environ.update(self.docling.lightrag_env())          # LightRAG checks cached Docling bundles against these
            if self.parse:
                await asyncio.to_thread(self.docling.start)
            os.environ["INPUT_DIR"] = str(s.docling_dir)       # where LightRAG looks for the PDFs it parses
            await asyncio.to_thread(self.qwen.load)
            await asyncio.to_thread(self.embedder.load)
            self.rag = self._build_rag()
            await self.rag.initialize_storages()
        except BaseException:
            await self.stop()
            raise
        return self

    def _build_rag(self) -> LightRAG:
        s, llm = self.settings, self.qwen.lightrag_func()
        return LightRAG(
            working_dir=str(s.kg_dir),
            llm_model_func=llm,                               # extract, keyword and query roles
            llm_model_name=s.llm_id,
            role_llm_configs={"vlm": RoleLLMConfig(func=llm, max_async=s.llm_max_async)},
            vlm_process_enable=s.vlm_enabled,
            llm_model_max_async=s.llm_max_async,
            default_llm_timeout=s.llm_timeout,
            embedding_func=self.embedder.lightrag_func(),
            tokenizer=self.qwen.tokenizer,
            max_parallel_insert=1,                            # one GPU: documents are processed one at a time
            max_parallel_parse_docling=1,
            max_parallel_analyze=1,
        )

    async def stop(self) -> None:
        """Undo start() in reverse. Every step runs even if an earlier one raises, so a failed storage flush cannot leave
        docling-serve running or the model on the GPU."""
        rag, self.rag = self.rag, None
        try:
            if rag is not None:
                await rag.finalize_storages()
        finally:
            try:
                self.qwen.unload()
                self.embedder.model = None
            finally:
                try:
                    await asyncio.to_thread(self.docling.stop)
                finally:
                    gc.collect()                              # worker threads drop their last tensors only after the
                    torch.cuda.empty_cache()                  # storages are closed, so release the cache last

    async def __aenter__(self) -> "RagEngine":
        return await self.start()

    async def __aexit__(self, *exc) -> None:
        await self.stop()

    def __repr__(self) -> str:
        return f"RagEngine({'running' if self.rag else 'stopped'}, {self.qwen}, {self.docling})"
