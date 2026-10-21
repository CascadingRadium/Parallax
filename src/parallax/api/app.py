"""The HTTP API (FastAPI): upload PDFs, they ingest themselves, ask questions.

    GET  /health        200 while the LLM server answers and the ingest pipeline runs; 503 otherwise (restart the container)
    POST /ingest        upload a PDF; it is queued for ingest at once                                201
    GET  /ingest        the index state, documents per state, and every document with its state (queued ... searchable, or failed)
    GET  /metrics       the documents still being ingested, each with its stage, time in the pipeline and chunk count
    POST /search        answer + the pages it came from, over the searchable PDFs     409 until one is searchable, 503 while parsing
    POST /retrieve      retrieval only: entities, relations, chunks with pages        409 until one is searchable, 503 while parsing
    POST /rag           the answer and the full retrieval it was made from            409 until one is searchable, 503 while parsing

The service (LightRAG, the embedder, the vLLM server, the ingest pipeline) starts with the app and stops with it.
Run:  python -m parallax.main   (or: parallax serve)
"""

from __future__ import annotations

import asyncio
import base64
import dataclasses
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile

from parallax.api.schemas import (
    ChunkOut,
    DocumentMetricsOut,
    DocumentOut,
    EntityOut,
    EvidenceOut,
    ImageOut,
    IndexOut,
    MetricsOut,
    NotReadyOut,
    RagIn,
    RagOut,
    RelationOut,
    RetrieveIn,
    RetrieveOut,
    SearchIn,
    SearchOut,
    TableOut,
)
from parallax.api.service import GpuBusy, NothingSearchable, ParallaxService, PdfExists, PdfStatus
from parallax.config import Settings
from parallax.rag.retriever import Retrieval

EXCERPT_CHARS = 200
QUESTION_ERRORS = {
    409: {"model": NotReadyOut},
    503: {"description": "the LLM is not on the GPU: a PDF is being parsed, or the LLM is starting"},
}


def create_app(settings: Settings | None = None, service: ParallaxService | None = None) -> FastAPI:
    service = service or ParallaxService(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await service.start()
        app.state.service = service
        try:
            yield
        finally:
            await service.stop()

    app = FastAPI(
        title="Parallax",
        description="HTTP API of Parallax: upload PDFs, they ingest themselves, ask questions grounded in the pages.",
        lifespan=lifespan,
    )

    def pdf_out(p: PdfStatus) -> DocumentOut:
        return DocumentOut(name=p.name, size_bytes=p.size_bytes, state=p.state, searchable=p.searchable, error=p.error)

    def not_ready(e: NothingSearchable) -> HTTPException:
        return HTTPException(409, detail={"state": e.state, "message": str(e)})

    def gpu_busy(e: GpuBusy) -> HTTPException:
        return HTTPException(503, detail=str(e))

    @app.get("/health")
    async def health() -> dict:
        """Liveness for the Docker healthcheck: the vLLM server answers (unless Docling has the GPU) and the pump and both
        workers are running."""
        if not await asyncio.to_thread(lambda: service.alive):
            raise HTTPException(503, "the LLM server or the ingest pipeline is down")
        return {"status": "ok"}

    @app.post("/ingest", response_model=DocumentOut, status_code=201)
    async def add_pdf(file: UploadFile = File(...)) -> DocumentOut:
        try:
            name = service.add_pdf(file.filename or "", await file.read())
        except ValueError as e:
            raise HTTPException(422, str(e)) from None
        except PdfExists as e:
            raise HTTPException(409, f"{e} is already in the corpus") from None
        return pdf_out(service.pdf_status(name))

    @app.get("/ingest", response_model=IndexOut)
    async def ingest_status() -> IndexOut:
        s = service.status()
        return IndexOut(state=s.state, counts=s.counts, documents=[pdf_out(p) for p in s.pdfs])

    @app.get("/metrics", response_model=MetricsOut)
    async def metrics() -> MetricsOut:
        """The documents still being ingested, each with the stage it is in, how long it has been in the pipeline and its chunk count."""
        return MetricsOut(documents=[DocumentMetricsOut(**dataclasses.asdict(m)) for m in await service.metrics()])

    @app.post("/search", response_model=SearchOut, responses=QUESTION_ERRORS)
    async def search(body: SearchIn) -> SearchOut:
        """The answer and the evidence it came from (PDF, pages, an excerpt of each chunk)."""
        try:
            retrieval, generation = await service.answer(body.question, body.mode)
        except NothingSearchable as e:
            raise not_ready(e) from None
        except GpuBusy as e:
            raise gpu_busy(e) from None
        return SearchOut(
            answer=generation.answer,
            entities=[e.name for e in retrieval.entities],
            relations=[(x.src, x.tgt) for x in retrieval.relations],
            evidence=[
                EvidenceOut(
                    document=c.evidence.document,
                    pages=list(c.evidence.pages),
                    chunk_id=c.chunk_id,
                    kind=c.evidence.kind,
                    excerpt=" ".join(c.text.split())[:EXCERPT_CHARS],
                )
                for c in retrieval.chunks
            ],
        )

    def chunk_out(c, include_images: bool) -> ChunkOut:
        """A retrieved chunk with its actual content (table rows, image) from the sidecar, and its PDF and pages."""
        content = service.provenance.content_of_chunk(c.chunk_id)
        out = ChunkOut(chunk_id=c.chunk_id, document=c.evidence.document, pages=list(c.evidence.pages), kind=c.evidence.kind, text=c.text)
        if content is not None:
            out.tables = [TableOut(rows=[list(r) for r in t.rows], caption=t.caption, footnotes=list(t.footnotes)) for t in content.tables]
            out.images = [
                ImageOut(mime=i.mime, caption=i.caption, data_base64=base64.b64encode(i.read()).decode("ascii") if include_images else None)
                for i in content.images
            ]
        return out

    def retrieve_out(r: Retrieval, include_images: bool) -> RetrieveOut:
        return RetrieveOut(
            question=r.question,
            entities=[EntityOut(name=e.name, type=e.type, description=e.description) for e in r.entities],
            relations=[RelationOut(src=x.src, tgt=x.tgt, description=x.description, keywords=x.keywords) for x in r.relations],
            chunks=[chunk_out(c, include_images) for c in r.chunks],
        )

    @app.post("/retrieve", response_model=RetrieveOut, responses=QUESTION_ERRORS)
    async def retrieve(body: RetrieveIn) -> RetrieveOut:
        """Retrieval only: entities, relations and chunks (with PDF pages). Nothing is generated."""
        try:
            return retrieve_out(await service.retrieve(body.question, body.mode), body.include_images)
        except NothingSearchable as e:
            raise not_ready(e) from None
        except GpuBusy as e:
            raise gpu_busy(e) from None

    @app.post("/rag", response_model=RagOut, responses=QUESTION_ERRORS)
    async def rag(body: RagIn) -> RagOut:
        """Retrieval, then the LLM answers from a prompt made of the retrieval output and the question."""
        try:
            retrieval, generation = await service.answer(body.question, body.mode)
        except NothingSearchable as e:
            raise not_ready(e) from None
        except GpuBusy as e:
            raise gpu_busy(e) from None
        return RagOut(
            answer=generation.answer,
            retrieval=retrieve_out(retrieval, body.include_images),
            prompt=generation.prompt if body.return_prompt else None,
        )

    return app
