from __future__ import annotations

import asyncio
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from lightrag.kg.shared_storage import finalize_share_data
from lightrag.parser.routing import resolve_chunk_options
from pydantic import BaseModel, PositiveInt

from parallax.backup import CORPUS_DIR, INDEX_DIR, backup_name, read_chunks, unpack_backup, write_backup
from parallax.config import config
from parallax.corpus import Corpus
from parallax.generate import generate
from parallax.graph import LiveGraph
from parallax.ingest import IngestQueue
from parallax.layout import CHUNK_SEPARATOR, chunk_text, dump_layout, read_layout_tar
from parallax.rag import build_rag, language_model, storages
from parallax.retrieve import Mode, Retriever
from parallax.walker.client import WalkerClient


class Question(BaseModel):
    question: str
    mode: Mode = "mix"
    top_k: PositiveInt


def create_app() -> FastAPI:
    endpoints = [config.llm_endpoint, config.docling_endpoint, config.encoder_endpoint, config.walker_endpoint]
    corpus = Corpus(config.input_dir)
    queue = IngestQueue()
    llm = language_model(config)
    rag = build_rag(config, llm)
    walker = WalkerClient(config.walker_endpoint)
    retriever = Retriever(corpus, walker)
    graph = LiveGraph(lambda: rag.chunk_entity_relation_graph, lambda: rag.doc_status.get_status_counts(), config.graph_refresh_seconds)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await rag.initialize_storages()
        await graph.refresh()
        ingesting = asyncio.create_task(queue.run(lambda: rag, graph))
        watching = asyncio.create_task(graph.watch())
        yield
        watching.cancel()
        ingesting.cancel()
        await asyncio.gather(watching, ingesting, return_exceptions=True)
        await walker.close()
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
            options = resolve_chunk_options(rag.addon_params, split_by_character=CHUNK_SEPARATOR, split_by_character_only=True)
            options["fixed_token"]["chunk_token_size"] = config.encoder_max_tokens
            text = CHUNK_SEPARATOR.join(chunk_text(row) for row in rows)
            await rag.apipeline_enqueue_documents(text, file_paths=[file.filename], chunk_options=options)
        queue.submit()

    @app.post("/clear", status_code=204)
    async def clear() -> None:
        if (await metrics())["ingesting"] > 0:
            raise HTTPException(409, "ingest in progress")
        await asyncio.gather(*(storage.drop() for storage in storages(rag)))
        corpus.clear()
        await graph.refresh()

    @app.post("/backup")
    async def backup() -> StreamingResponse:
        if (await metrics())["ingesting"] > 0:
            raise HTTPException(409, "ingest in progress")
        await asyncio.gather(*(storage.index_done_callback() for storage in storages(rag)))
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
                rag = build_rag(config, llm)
                await rag.initialize_storages()
                await graph.refresh()

    @app.get("/metrics")
    async def metrics() -> dict[str, int]:
        return queue.metrics(await rag.doc_status.get_status_counts())

    @app.post("/retrieve")
    async def search(body: Question) -> dict:
        return await retriever.retrieve(body.question, rag, graph.current, body.mode, body.top_k)

    @app.post("/chat")
    async def chat(body: Question) -> dict:
        retrieval = await retriever.retrieve(body.question, rag, graph.current, body.mode, body.top_k)
        return await generate(body.question, retrieval, llm)

    return app
