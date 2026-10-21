"""RagEngine: bootstraps every component and hands back a ready LightRAG.

start(): docling-serve up -> the embedder loaded -> LightRAG built with the Docling parse engine, the LLM client for
every role (Qwen on the vLLM server) and the VLM role -> storages initialised. stop() undoes it in reverse.
Use it as `async with RagEngine(settings)`. The vLLM server is a separate process: the engine starts it (`serve_llm=True`), or
leaves it to the pipeline, which runs it only during the LightRAG worker's GPU turn (`serve_llm=False`).
"""

from __future__ import annotations

import asyncio
import gc
import os

from lightrag import LightRAG
from lightrag.llm_roles import RoleLLMConfig

from parallax.config import Settings
from parallax.models.embedder import Embedder
from parallax.models.llm import LlmClient
from parallax.models.vllm_service import VllmService
from parallax.parsing.docling_service import DoclingService
from parallax.rag import prompts
from parallax.rag.normalize import extraction_func


class RagEngine:
    def __init__(self, settings: Settings | None = None, parse: bool = True, serve_llm: bool = True):
        """`parse=False`: docling-serve is not started. That is right for query-only sessions, and for a build whose PDFs all
        have a valid cached Docling bundle (see parsing/features.py); a PDF without one cannot be ingested.
        `serve_llm=False`: the vLLM server is not started here (the pipeline starts it for the LightRAG worker's turn)."""
        self.settings = settings or Settings.from_env()
        self.parse = parse
        self.serve_llm = serve_llm
        self.docling = DoclingService(self.settings)
        self.vllm = VllmService(self.settings)
        self.llm = LlmClient(self.settings)
        self.embedder = Embedder(self.settings)
        self.rag: LightRAG | None = None

    async def start(self) -> RagEngine:
        s = self.settings
        for d in (s.pdf_dir, s.docling_dir, s.kg_dir):
            d.mkdir(parents=True, exist_ok=True)
        try:
            os.environ.update(self.docling.lightrag_env())  # LightRAG checks cached Docling bundles against these
            if self.parse:
                await asyncio.to_thread(self.docling.start)
            os.environ["INPUT_DIR"] = str(s.docling_dir)  # where LightRAG looks for the PDFs it parses
            os.environ["PROMPT_DIR"] = str(prompts.PROMPT_DIR)  # where it looks for our entity-extraction profile
            if self.serve_llm:
                await asyncio.to_thread(self.vllm.start)
            await asyncio.to_thread(self.embedder.load)
            self.rag = self._build_rag()
            await self.rag.initialize_storages()
        except BaseException:
            await self.stop()
            raise
        return self

    def _build_rag(self) -> LightRAG:
        s, llm = self.settings, self.llm.lightrag_func()
        return LightRAG(
            working_dir=str(s.kg_dir),
            llm_model_func=llm,  # extract, keyword and query roles
            llm_model_name=s.llm_id,
            role_llm_configs={
                # the reply is cleaned (row limits, repeated pairs) before LightRAG parses it
                "extract": RoleLLMConfig(func=extraction_func(llm), max_async=s.llm_max_seqs),
                "vlm": RoleLLMConfig(func=llm, max_async=s.llm_max_seqs),
            },
            vlm_process_enable=s.vlm_enabled,
            llm_model_max_async=s.llm_max_seqs,
            default_llm_timeout=s.llm_timeout,
            addon_params=prompts.addon_params(),
            embedding_func=self.embedder.lightrag_func(),
            tokenizer=self.llm.tokenizer,
            max_parallel_insert=s.max_parallel_docs,
            max_parallel_parse_docling=1,  # a cache hit: the bundle comes from the feature DB
            max_parallel_analyze=s.max_parallel_docs,
        )

    async def stop(self) -> None:
        """Undo start() in reverse. Every step runs even if an earlier one raises, so a failed storage flush cannot leave
        docling-serve or the vLLM server running."""
        rag, self.rag = self.rag, None
        try:
            if rag is not None:
                await rag.finalize_storages()
        finally:
            try:
                await self.llm.close()
                self.embedder.model = None
            finally:
                try:
                    await asyncio.to_thread(self.vllm.stop)
                finally:
                    try:
                        await asyncio.to_thread(self.docling.stop)
                    finally:
                        gc.collect()

    async def __aenter__(self) -> RagEngine:
        return await self.start()

    async def __aexit__(self, *exc) -> None:
        await self.stop()

    def __repr__(self) -> str:
        return f"RagEngine({'running' if self.rag else 'stopped'}, {self.llm}, {self.vllm}, {self.docling})"
