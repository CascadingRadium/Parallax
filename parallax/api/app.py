"""The HTTP API (FastAPI): add a PDF, build the index, search.

    GET  /health        liveness (models loaded, docling-serve up)
    POST /pdfs          upload a PDF into the corpus                       201
    GET  /pdfs          the corpus, with each PDF's index status
    POST /index/build   run docling -> LightRAG chunks -> KG over every PDF in the corpus, in the background   202
    GET  /index         the index state and per-PDF status (poll this while building)
    POST /search        LightRAG's own retrieval + generation (its prompt); evidence with pages     409 unless built or partial
    POST /retrieve      retrieval only: entities, relations, chunks with pages (no generation)      409 until built
    POST /rag           retrieval, then the LLM answers from the retrieval output + the question       409 until built

The embedder, LightRAG and docling-serve start with the server and stop with it; the LLM is the vLLM server (its own process).
Run:  python -m parallax.api   (or: uvicorn "parallax.api.app:create_app" --factory)
"""

from __future__ import annotations

import base64
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile

from parallax.api.schemas import (ChunkOut, EntityOut, EvidenceOut, ImageOut, IndexOut, NotReadyOut, PdfOut, RagIn, RagOut,
                                  RelationOut, RetrieveIn, RetrieveOut, SearchIn, SearchOut, TableOut)
from parallax.api.service import IndexNotReady, IndexStatus, ParallaxService, PdfExists
from parallax.config import Settings
from parallax.rag.retriever import Retrieval

EXCERPT_CHARS = 200


def create_app(settings: Settings | None = None) -> FastAPI:
    service = ParallaxService(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await service.start()
        app.state.service = service
        try:
            yield
        finally:
            await service.stop()

    app = FastAPI(title="Parallax", lifespan=lifespan)

    def index_out(s: IndexStatus) -> IndexOut:
        return IndexOut(state=s.state, error=s.error,
                        pdfs=[PdfOut(name=p.name, size_bytes=p.size_bytes, status=p.status, indexed=p.indexed) for p in s.pdfs])

    @app.get("/health")
    async def health() -> dict:
        """Liveness for load balancers and the Docker healthcheck: the models are loaded and docling-serve answers."""
        if not service.engine.docling.is_healthy():
            raise HTTPException(503, "docling-serve is not responding")
        return {"status": "ok"}

    @app.post("/pdfs", response_model=PdfOut, status_code=201)
    async def add_pdf(file: UploadFile = File(...)) -> PdfOut:
        try:
            name = service.add_pdf(file.filename or "", await file.read())
        except ValueError as e:
            raise HTTPException(422, str(e))
        except PdfExists as e:
            raise HTTPException(409, f"{e} is already in the corpus")
        except IndexNotReady:
            raise HTTPException(409, "a build is running; add PDFs after it finishes")
        pdf = next(p for p in (await service.status()).pdfs if p.name == name)
        return PdfOut(name=pdf.name, size_bytes=pdf.size_bytes, status=pdf.status, indexed=pdf.indexed)

    @app.get("/pdfs", response_model=list[PdfOut])
    async def list_pdfs() -> list[PdfOut]:
        return index_out(await service.status()).pdfs

    @app.post("/index/build", response_model=IndexOut, status_code=202)
    async def build_index() -> IndexOut:
        if not service.corpus.names():
            raise HTTPException(409, "the corpus is empty; add a PDF first")
        return index_out(await service.build_index())

    @app.get("/index", response_model=IndexOut)
    async def index_status() -> IndexOut:
        return index_out(await service.status())

    @app.post("/search", response_model=SearchOut, responses={409: {"model": NotReadyOut}})
    async def search(body: SearchIn) -> SearchOut:
        try:
            answer = await service.search(body.question, body.mode)
        except IndexNotReady as e:
            raise HTTPException(409, detail={"state": e.state, "message": str(e)})
        prov = service.provenance()
        return SearchOut(
            answer=answer.text, entities=answer.entities, relations=answer.relations,
            evidence=[EvidenceOut(document=e.document, pages=list(e.pages), chunk_id=e.chunk_id, kind=e.kind,
                                  excerpt=" ".join((prov.chunk(e.chunk_id).text if prov.chunk(e.chunk_id) else "").split())[:EXCERPT_CHARS])
                      for e in answer.evidence])

    def chunk_out(c, include_images: bool) -> ChunkOut:
        """A retrieved chunk with its actual content (table rows, image) from the sidecar, and its PDF and pages."""
        content = service.provenance().content_of_chunk(c.chunk_id)
        out = ChunkOut(chunk_id=c.chunk_id, document=c.evidence.document, pages=list(c.evidence.pages),
                       kind=c.evidence.kind, text=c.text)
        if content is not None:
            out.tables = [TableOut(rows=[list(r) for r in t.rows], caption=t.caption, footnotes=list(t.footnotes))
                          for t in content.tables]
            out.images = [ImageOut(mime=i.mime, caption=i.caption,
                                   data_base64=base64.b64encode(i.read()).decode("ascii") if include_images else None)
                          for i in content.images]
        return out

    def retrieve_out(r: Retrieval, include_images: bool) -> RetrieveOut:
        return RetrieveOut(
            question=r.question,
            entities=[EntityOut(name=e.name, type=e.type, description=e.description) for e in r.entities],
            relations=[RelationOut(src=x.src, tgt=x.tgt, description=x.description, keywords=x.keywords) for x in r.relations],
            chunks=[chunk_out(c, include_images) for c in r.chunks])

    @app.post("/retrieve", response_model=RetrieveOut, responses={409: {"model": NotReadyOut}})
    async def retrieve(body: RetrieveIn) -> RetrieveOut:
        """Retrieval only: entities, relations and chunks (with PDF pages). Nothing is generated."""
        try:
            return retrieve_out(await service.retrieve(body.question, body.mode), body.include_images)
        except IndexNotReady as e:
            raise HTTPException(409, detail={"state": e.state, "message": str(e)})

    @app.post("/rag", response_model=RagOut, responses={409: {"model": NotReadyOut}})
    async def rag(body: RagIn) -> RagOut:
        """Retrieval, then the LLM answers from a prompt made of the retrieval output and the question."""
        try:
            retrieval, generation = await service.rag(body.question, body.mode)
        except IndexNotReady as e:
            raise HTTPException(409, detail={"state": e.state, "message": str(e)})
        return RagOut(answer=generation.answer, retrieval=retrieve_out(retrieval, body.include_images),
                      prompt=generation.prompt if body.return_prompt else None)

    return app
