"""ParallaxService: the backend behind the HTTP API, as plain async Python (the HTTP layer is a thin wrapper).

    add_pdf(name, data)   put a PDF in the corpus and queue it for ingest; it becomes searchable on its own
    status()              every PDF's state, and the index as a whole
    search(question)      answer from the searchable PDFs, with the pages used
    retrieve(question)    the same retrieval, without the answer

While the service runs, the ingest pipeline runs with it (see parallax/pipeline): Docling parses on the GPU, then LightRAG
extracts the knowledge graph with the vLLM server. Turns are greedy: a worker keeps the GPU until its staging area is empty.
How the two servers share the card depends on its VRAM (see pipeline/placement.py): under 12 GB the service does not start;
with 12 to 16 GB a GpuHandoff gives the GPU to one server at a time, vLLM by default, docling-serve for Docling's turns, and a
question that arrives during a Docling turn is rejected (GpuBusy); with 16 GB or more both stay on the GPU, only their
compute alternates, and no question is rejected. To make fewer swaps, Docling takes the GPU only for a PDF it must really
parse, and in swap mode waits SWAP_SETTLE seconds after an upload so that uploads close together share one turn. A PDF moves through

    queued -> parsing -> parsed -> ingesting -> searchable        (or failed, with the reason)

and is searchable only once all of it is in: its chunks and graph in LightRAG's stores, its features recorded in the KG
ledger, the BM25 indexes rebuilt and the provenance tables reloaded. Retrieval may also reach a PDF that is half-way through
LightRAG, since LightRAG has no document filter; anything from such a PDF is dropped from the results.

On start, the PDFs already in the ledger are searchable, every corpus PDF without features is queued, and the pipeline picks up
parsed PDFs that never made it into the graph, so a restart continues where the last run stopped.
"""

from __future__ import annotations

import asyncio
import dataclasses
import time
from dataclasses import dataclass, field
from pathlib import Path

from parallax.config import Settings
from parallax.corpus import Corpus, pdf_name
from parallax.parsing.features import DoclingFeatures
from parallax.pipeline import Gpu, GpuBusy, GpuHandoff, Pipeline, Placement, detect_placement  # noqa: F401  (GpuBusy is re-exported to api.app)
from parallax.pipeline.handoff import DOCLING
from parallax.rag.bm25 import Bm25Indexes
from parallax.rag.engine import RagEngine
from parallax.rag.generator import Generation, Generator
from parallax.rag.ingest import Ingestor
from parallax.rag.provenance import Provenance
from parallax.rag.retriever import LightRagRetriever, Retrieval

QUEUED, PARSING, PARSED, INGESTING, SEARCHABLE, FAILED = "queued", "parsing", "parsed", "ingesting", "searchable", "failed"
EMPTY, READY = "empty", "ready"
# LightRAG's per-document status -> the stage the API reports
INDEXING_STAGES = {
    None: "content_loading",
    "pending": "content_loading",
    "parsing": "content_loading",
    "analyzing": "content_analysis",
    "preprocessed": "content_analysis",
    "processing": "chunk_processing",
    "processed": "finalizing",
}
SWAP_SETTLE = 30.0  # seconds; each swap restarts vLLM, which takes minutes


class NothingSearchable(Exception):
    def __init__(self, state: str):
        super().__init__(f"no PDF is searchable yet (index: {state})")
        self.state = state


class PdfExists(Exception):
    pass


@dataclass
class PdfStatus:
    name: str
    size_bytes: int
    state: str
    error: str = ""

    @property
    def searchable(self) -> bool:
        return self.state == SEARCHABLE


@dataclass
class DocMetrics:
    name: str
    stage: str
    size_bytes: int
    elapsed_seconds: float
    chunks_total: int | None = None


@dataclass
class IndexStatus:
    state: str
    pdfs: list[PdfStatus] = field(default_factory=list)

    @property
    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for p in self.pdfs:
            out[p.state] = out.get(p.state, 0) + 1
        return out


class ParallaxService:
    def __init__(
        self,
        settings: Settings | None = None,
        ingest: bool = True,
        engine: RagEngine | None = None,
        features: DoclingFeatures | None = None,
        ingestor: Ingestor | None = None,
        poll: float = 1.0,
        placement: Placement | None = None,
        settle: float | None = None,
    ):
        """`ingest=False`: questions only, no pipeline (`parallax chat`). `placement`: default is read from the GPU, and raises
        UnsupportedGpu without one or under 12 GB. `settle`: the Docling worker's wait before its turn (default: SWAP_SETTLE
        when the servers swap, 0 when both stay on the GPU). `engine`, `features`, `ingestor`: for tests."""
        self.placement = placement or detect_placement()
        settings = settings or Settings.from_env()
        self.settings = self.placement.settings(settings) if ingest else settings  # a question-only session needs no Docling: vLLM alone
        self.corpus = Corpus(self.settings.pdf_dir)
        self.ingest = ingest
        self.engine = engine or RagEngine(self.settings, parse=False, serve_llm=False)
        self.handoff = GpuHandoff.of(self.engine, self.placement.resident and ingest)
        self.features = features or DoclingFeatures(self.settings, service=self.engine.docling, attach=self.handoff.to_docling)
        self.ingestor = ingestor or Ingestor(self.engine)
        self.ledger = self.ingestor.ledger
        if settle is None:
            settle = 0.0 if self.handoff.resident else SWAP_SETTLE
        self.pipeline = Pipeline(
            self.corpus,
            self.features,
            self.ingestor,
            gpu=Gpu(),
            docling_detach=self.handoff.to_llm,
            attach=self.handoff.to_llm,
            docling_batch=self.settings.ingest_batch,
            rag_batch=self.settings.ingest_batch,
            poll=poll,
            docling_settle=settle,
            on_ingested=self._promote,
        )
        self.searchable: set[str] = set()
        self._accepted_at: dict[str, float] = {}  # name -> time.monotonic() when it entered the pipeline
        self._provenance: Provenance | None = None

    async def start(self) -> ParallaxService:
        await self.engine.start()
        try:
            todo = [n for n in self.corpus.names() if not self.features.store.has(n)] if self.ingest else []
            if not todo or self.handoff.resident:  # swapping with PDFs to parse, Docling would stop vLLM at
                await self.handoff.to_llm()  # once: the end of its turn brings vLLM up instead
            ingested = [n for n in self.ledger.pdfs() if n in self.corpus]
            if ingested:  # a crash between the ledger and BM25 must not leave BM25 stale
                await asyncio.to_thread(Bm25Indexes.build, self.settings.kg_dir, self.settings.bm25_dir)
            self._provenance = await asyncio.to_thread(Provenance.from_settings, self.settings)
            self.searchable = set(ingested)
            if self.ingest:
                await self.pipeline.start()
                self._accepted_at.update({n: time.monotonic() for n in todo})
                self.pipeline.submit(todo)
        except BaseException:
            await self.stop()
            raise
        return self

    async def stop(self) -> None:
        self.handoff.close()
        try:
            await self.pipeline.stop()
        finally:
            await self.engine.stop()

    @property
    def alive(self) -> bool:
        """vLLM answers unless Docling has the GPU, and when ingesting, the pipeline's tasks all run. docling-serve is not probed:
        a busy parse can be slow to answer, and a dead Docling turn shows up as a dead worker."""
        llm_up = self.handoff.owner == DOCLING or self.engine.vllm.is_healthy()
        return llm_up and (not self.ingest or self.pipeline.alive)

    def add_pdf(self, filename: str, data: bytes) -> str:
        """Store a PDF in the corpus and queue it for ingest; returns its stored name. Raises ValueError if it is not a PDF
        and PdfExists if a PDF with that name is already there."""
        name = pdf_name(Path(filename).name)
        if name in self.corpus:
            raise PdfExists(name)
        name = self.corpus.add_bytes(name, data)
        if self.ingest:
            self._accepted_at[name] = time.monotonic()
            self.pipeline.submit([name])
        return name

    def pdf_status(self, name: str) -> PdfStatus:
        size = self.corpus.path(name).stat().st_size
        if name in self.searchable:
            return PdfStatus(name, size, SEARCHABLE)
        state = self.pipeline.state_of(name) or QUEUED
        return PdfStatus(name, size, state, self.pipeline.failed.get(name, "") if state == FAILED else "")

    def status(self) -> IndexStatus:
        pdfs = [self.pdf_status(n) for n in self.corpus.names()]
        if not pdfs:
            return IndexStatus(EMPTY)
        busy = any(p.state not in (SEARCHABLE, FAILED) for p in pdfs)
        return IndexStatus("ingesting" if busy else READY, pdfs)

    async def metrics(self) -> list[DocMetrics]:
        """Each PDF still in the pipeline (not searchable, not failed), with the stage it is in and how long it has been there."""
        out = []
        now = time.monotonic()
        for name in self.corpus.names():
            stage = None if name in self.searchable else self.pipeline.stage_of(name)
            if stage is None:
                continue
            chunks = None
            if stage == "indexing":
                status, chunks = await self.ingestor.progress(name)
                stage = INDEXING_STAGES.get(status, "content_loading")
            since = self._accepted_at.setdefault(name, now)  # a PDF left half-done by an earlier run: timed from first sight
            out.append(DocMetrics(name, stage, self.corpus.path(name).stat().st_size, round(now - since, 1), chunks))
        return out

    async def _promote(self, names: list[str]) -> None:
        """Called by the pipeline after a LightRAG batch (ledger written, BM25 rebuilt) and before its next one: reload the
        provenance tables, then let questions reach these PDFs."""
        self._provenance = await asyncio.to_thread(Provenance.from_settings, self.settings)
        self.searchable.update(n for n in names if n in self.corpus)

    @property
    def provenance(self) -> Provenance:
        assert self._provenance is not None, "start the service first"
        return self._provenance

    async def retrieve(self, question: str, mode: str = "mix") -> Retrieval:
        """Entities, relations and chunks with their PDF pages, from searchable PDFs only. No generation."""
        self._require_searchable()
        async with self.handoff.llm():  # LightRAG asks the LLM for the question's keywords
            return await self._retrieve(question, mode)

    async def answer(self, question: str, mode: str = "mix") -> tuple[Retrieval, Generation]:
        """Retrieval, then the LLM answers from the retrieval output and the question, in one hold on vLLM."""
        self._require_searchable()
        generator = Generator(self.engine.llm, self.settings.context_tokens, self.settings.llm_max_new_tokens)
        async with self.handoff.llm():
            retrieval = await self._retrieve(question, mode)
            return retrieval, await generator.generate(retrieval)

    def _require_searchable(self) -> None:
        if not self.searchable:
            raise NothingSearchable(self.status().state)

    async def _retrieve(self, question: str, mode: str) -> Retrieval:
        prov, allowed = self.provenance, set(self.searchable)  # one snapshot: _promote may replace both during the await
        r = await LightRagRetriever(self.engine, prov, mode).retrieve(question)

        def reachable(chunk_ids: list[str]) -> bool:
            return any(prov.document_of_chunk(c) in allowed for c in chunk_ids)

        return dataclasses.replace(
            r,
            chunks=[c for c in r.chunks if c.evidence.document in allowed],
            entities=[e for e in r.entities if reachable(prov.chunks_of_entity(e.name))],
            relations=[x for x in r.relations if reachable(prov.chunks_of_relation(x.src, x.tgt))],
        )
