from __future__ import annotations

import asyncio
import logging
import shutil
import tempfile
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from lightrag import LightRAG
from lightrag.kg.shared_storage import finalize_share_data
from lightrag.llm.openai import openai_complete_if_cache, openai_embed
from lightrag.parser.routing import resolve_chunk_options
from lightrag.utils import EmbeddingFunc
from pydantic import BaseModel, PositiveInt

from parallax.backup import CORPUS_DIR, INDEX_DIR, backup_name, read_chunks, unpack_backup, write_backup
from parallax.cleanup import merge_split_entities
from parallax.config import config
from parallax.corpus import Corpus
from parallax.generate import generate
from parallax.layout import CHUNK_SEPARATOR, chunk_text, dump_layout, read_layout_tar
from parallax.retrieve import retrieve
from parallax.walk.graph import LiveGraph
from parallax.walk.judge import Judge

log = logging.getLogger(__name__)


class Question(BaseModel):
    question: str
    mode: Literal["mix", "naive", "hybrid", "walk"] = "mix"
    top_k: PositiveInt | None = None


def create_app() -> FastAPI:
    endpoints = [config.llm_endpoint, config.docling_endpoint, config.encoder_endpoint]
    corpus = Corpus(config.input_dir)
    pending = asyncio.Event()
    settled = asyncio.Event()
    llm = partial(
        openai_complete_if_cache,
        config.llm_model,
        base_url=f"{config.llm_endpoint}/v1",
        api_key="EMPTY",
        temperature=0,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )

    def build_rag() -> LightRAG:
        return LightRAG(
            working_dir=config.index_dir,
            llm_model_name=config.llm_model,
            addon_params={"entity_type_prompt_file": "parallax.yml"},
            llm_model_func=llm,
            embedding_func=EmbeddingFunc(
                embedding_dim=config.encoder_dim,
                max_token_size=config.encoder_max_tokens,
                model_name=config.encoder_model,
                func=partial(openai_embed.func, model=config.encoder_model, base_url=f"{config.encoder_endpoint}/v1", api_key="EMPTY"),
            ),
        )

    rag = build_rag()

    def storages() -> list:
        return [
            rag.llm_response_cache,
            rag.text_chunks,
            rag.full_docs,
            rag.full_entities,
            rag.full_relations,
            rag.entity_chunks,
            rag.relation_chunks,
            rag.entities_vdb,
            rag.relationships_vdb,
            rag.chunks_vdb,
            rag.chunk_entity_relation_graph,
            rag.doc_status,
        ]

    judge = Judge(config.cross_encoder_endpoint, config.cross_encoder_model, config.cross_encoder_scores)
    graph = LiveGraph(
        lambda: rag.chunk_entity_relation_graph,
        lambda: rag.doc_status.get_status_counts(),
        config.graph_refresh_seconds,
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await rag.initialize_storages()
        await graph.refresh()

        async def ingest_worker() -> None:
            while True:
                try:
                    await rag.apipeline_process_enqueue_documents()
                    await merge_split_entities(rag)
                    graph.changed()
                except Exception:
                    log.exception("ingest failed")
                if not pending.is_set():
                    settled.set()
                await pending.wait()
                pending.clear()

        ingesting = asyncio.create_task(ingest_worker())
        watching = asyncio.create_task(graph.watch())
        yield
        watching.cancel()
        ingesting.cancel()
        await judge.close()
        await rag.finalize_storages()

    app = FastAPI(
        title="Parallax",
        description="Chat with your PDFs: text, tables, charts and images. Every answer cited to the page.",
        lifespan=lifespan,
    )

    @app.get("/health")
    async def health() -> None:
        try:
            async with httpx.AsyncClient(timeout=3, trust_env=False) as client:
                replies = await asyncio.gather(*(client.get(f"{url}/health") for url in endpoints))
        except httpx.HTTPError:
            raise HTTPException(503) from None
        if any(reply.status_code != 200 for reply in replies):
            raise HTTPException(503)

    @app.post("/ingest", status_code=201)
    async def add(request: Request, file: UploadFile, layout: UploadFile | None = None) -> None:
        if len((await request.form()).multi_items()) != (1 if layout is None else 2):
            raise HTTPException(400, "send one PDF and at most one layout tar per call")
        if not file.filename:
            raise HTTPException(400, "file has no name")
        pdf = await file.read()
        if not file.filename.lower().endswith(".pdf") or not pdf.startswith(b"%PDF-"):
            raise HTTPException(415, "file is not a PDF")
        if await rag.doc_status.get_doc_by_file_basename(file.filename):
            raise HTTPException(409)
        if layout is None:
            corpus.add(file.filename, pdf)
            await rag.apipeline_enqueue_documents(
                [""],
                file_paths=[file.filename],
                docs_format="pending_parse",
                parse_engine="docling",
                process_options="Pite",
            )
        else:
            try:
                rows, images = read_layout_tar(layout.file)
            except ValueError as error:
                raise HTTPException(400, f"invalid layout tar: {error}") from None
            corpus.add_layout(file.filename, dump_layout(rows), images)
            corpus.add(file.filename, pdf)
            addon_params = rag.addon_params  # pyright: ignore[reportAttributeAccessIssue]
            options = resolve_chunk_options(addon_params, split_by_character=CHUNK_SEPARATOR, split_by_character_only=True)
            options["fixed_token"]["chunk_token_size"] = config.encoder_max_tokens
            text = CHUNK_SEPARATOR.join(chunk_text(row) for row in rows)
            await rag.apipeline_enqueue_documents(text, file_paths=[file.filename], chunk_options=options)
        settled.clear()
        pending.set()

    @app.post("/clear", status_code=204)
    async def clear() -> None:
        if (await metrics())["ingesting"] > 0:
            raise HTTPException(409, "ingest in progress")
        await asyncio.gather(*(storage.drop() for storage in storages()))
        corpus.clear()
        await graph.refresh()

    @app.post("/backup")
    async def backup() -> StreamingResponse:
        if (await metrics())["ingesting"] > 0:
            raise HTTPException(409, "ingest in progress")
        await asyncio.gather(*(storage.index_done_callback() for storage in storages()))
        file = tempfile.TemporaryFile(dir=corpus.root.parent)
        try:
            write_backup(file, corpus.root, Path(rag.working_dir))
        except OSError as error:
            file.close()
            raise HTTPException(500, f"backup failed: {error}") from None
        size = file.tell()
        file.seek(0)
        headers = {"Content-Disposition": f'attachment; filename="{backup_name()}"', "Content-Length": str(size)}
        return StreamingResponse(read_chunks(file), media_type="application/x-tar", headers=headers)

    @app.post("/restore", status_code=204)
    async def restore(file: UploadFile) -> None:
        nonlocal rag
        if any((await metrics()).values()):
            raise HTTPException(409, "index is not empty, call /clear first")
        with tempfile.TemporaryDirectory(dir=corpus.root.parent) as folder:
            try:
                unpack_backup(file.file, Path(folder))
            except ValueError as error:
                raise HTTPException(400, f"invalid backup: {error}") from None
            await rag.finalize_storages()
            finalize_share_data()
            try:
                shutil.copytree(Path(folder) / CORPUS_DIR, corpus.root, dirs_exist_ok=True)
                shutil.copytree(Path(folder) / INDEX_DIR, rag.working_dir, dirs_exist_ok=True)
            finally:
                rag = build_rag()
                await rag.initialize_storages()
                await graph.refresh()

    @app.get("/metrics")
    async def metrics() -> dict[str, int]:
        counts = await rag.doc_status.get_status_counts()
        if not settled.is_set():
            return {"searchable": 0, "failed": 0, "ingesting": max(sum(counts.values()), 1)}
        searchable, failed = counts.get("processed", 0), counts.get("failed", 0)
        return {"searchable": searchable, "failed": failed, "ingesting": sum(counts.values()) - searchable - failed}

    @app.post("/retrieve")
    async def search(body: Question) -> dict:
        return await retrieve(body.question, rag, corpus, graph.current, judge, body.mode, body.top_k)

    @app.post("/chat")
    async def chat(body: Question) -> dict:
        retrieval = await retrieve(body.question, rag, corpus, graph.current, judge, body.mode, body.top_k)
        return await generate(body.question, retrieval, llm)

    return app
