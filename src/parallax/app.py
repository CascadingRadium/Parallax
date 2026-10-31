from __future__ import annotations

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from functools import partial

import httpx
from fastapi import FastAPI, HTTPException, Request, UploadFile
from lightrag import LightRAG, QueryParam
from lightrag.llm.openai import openai_complete_if_cache, openai_embed
from lightrag.parser.routing import resolve_chunk_options
from lightrag.utils import EmbeddingFunc
from pydantic import BaseModel

from parallax.corpus import Corpus
from parallax.generate import SYSTEM, generator_prompt
from parallax.layout import CHUNK_SEPARATOR, chunk_text, dump_layout, read_layout_tar
from parallax.normalize import extraction_func
from parallax.provenance import build_chunk

log = logging.getLogger(__name__)


class Question(BaseModel):
    question: str


def create_app() -> FastAPI:
    endpoints = [os.environ[var] for var in ("LLM_ENDPOINT", "DOCLING_ENDPOINT", "ENCODER_ENDPOINT")]
    corpus = Corpus(os.environ["INPUT_DIR"])
    pending = asyncio.Event()
    llm_model, encoder_model, llm_max_tokens = os.environ["LLM_MODEL"], os.environ["ENCODER_MODEL"], os.environ["LLM_MAX_TOKENS"]
    encoder_max_tokens = int(os.environ["ENCODER_MAX_TOKENS"])
    llm = partial(
        openai_complete_if_cache,
        llm_model,
        base_url=f"{os.environ['LLM_ENDPOINT']}/v1",
        api_key="EMPTY",
        temperature=0,
        max_tokens=int(llm_max_tokens),
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    rag = LightRAG(
        working_dir=os.environ["INDEX_DIR"],
        llm_model_name=llm_model,
        addon_params={"entity_type_prompt_file": "parallax.yml"},
        llm_model_func=llm,
        role_llm_configs={"extract": {"func": extraction_func(llm)}},
        embedding_func=EmbeddingFunc(
            embedding_dim=int(os.environ["ENCODER_DIM"]),
            max_token_size=encoder_max_tokens,
            model_name=encoder_model,
            func=partial(openai_embed.func, model=encoder_model, base_url=f"{os.environ['ENCODER_ENDPOINT']}/v1", api_key="EMPTY"),
        ),
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await rag.initialize_storages()

        async def ingest_worker() -> None:
            while True:
                try:
                    await rag.apipeline_process_enqueue_documents()
                except Exception:
                    log.exception("ingest failed")
                await pending.wait()
                pending.clear()

        ingesting = asyncio.create_task(ingest_worker())
        yield
        ingesting.cancel()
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
            options["fixed_token"]["chunk_token_size"] = encoder_max_tokens
            text = CHUNK_SEPARATOR.join(chunk_text(row) for row in rows)
            await rag.apipeline_enqueue_documents(text, file_paths=[file.filename], chunk_options=options)
        pending.set()

    @app.post("/clear", status_code=204)
    async def clear() -> None:
        if (await metrics())["ingesting"] > 0:
            raise HTTPException(409, "ingest in progress")
        storages = [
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
        await asyncio.gather(*(storage.drop() for storage in storages))
        corpus.clear()

    @app.get("/metrics")
    async def metrics() -> dict[str, int]:
        counts = await rag.doc_status.get_status_counts()
        searchable, failed = counts.get("processed", 0), counts.get("failed", 0)
        return {"searchable": searchable, "failed": failed, "ingesting": sum(counts.values()) - searchable - failed}

    async def search(question: str) -> dict:
        result = await rag.aquery_data(question, QueryParam(mode="mix", enable_rerank=False))
        if result.get("status") == "failure":
            raise HTTPException(500, result.get("message"))
        return result["data"]

    @app.post("/retrieve")
    async def retrieve(body: Question) -> list[dict]:
        data = await search(body.question)

        documents: dict[str, list[dict]] = {}
        for hit in data["chunks"]:
            name = hit["file_path"]
            if name not in documents:
                documents[name] = []
            documents[name].append(await build_chunk(hit, rag, corpus))

        return [{"name": name, "chunks": chunks} for name, chunks in documents.items()]

    @app.post("/chat")
    async def chat(body: Question) -> dict:
        data = await search(body.question)

        prompt, sources = await generator_prompt(body.question, data, rag, corpus)
        answer = await llm(prompt, system_prompt=SYSTEM)
        return {"answer": answer, "sources": sources}

    return app
