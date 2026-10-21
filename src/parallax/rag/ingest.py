"""Ingestor: the LightRAG wrapper. Features in the feature DB -> the knowledge graph, once per feature.

It reads from the Docling wrapper's `FeatureStore` and never asks Docling for anything. For each PDF it asks the guard file
(`KgLedger`, keyed by feature id): are all of this PDF's feature ids already ingested? Then it is skipped. Otherwise the PDF's
Docling bundle is handed to LightRAG (placed where its Docling engine finds a valid cached parse, so it does not call
docling-serve), LightRAG describes images and tables with the VLM, chunks, extracts entities and relations and merges them
into the graph, and on success the PDF's feature ids are recorded in the ledger. LightRAG moves each PDF it processes into its
own folder, so the corpus is never touched: the PDF is copied there first. Afterwards the BM25 indexes are rebuilt if the graph changed.
"""

from __future__ import annotations

import asyncio
import shutil
from dataclasses import dataclass, field

from lightrag.constants import PARSED_DIR_NAME
from lightrag.parser.external.docling import is_bundle_valid

from parallax.corpus import Corpus
from parallax.parsing.feature_store import FeatureStore
from parallax.rag.bm25 import Bm25Indexes
from parallax.rag.engine import RagEngine
from parallax.rag.ledger import KgLedger

PROCESSED, FAILED, NO_FEATURES = "processed", "failed", "no_features"


@dataclass
class DocResult:
    name: str
    status: str  # a LightRAG status ("processed", "failed", ...), "no_features", or "missing"
    chunks: int = 0
    error: str = ""
    skipped: bool = False  # already in the graph before this run (every feature id is in the ledger)


@dataclass
class IngestReport:
    results: list[DocResult] = field(default_factory=list)
    bm25: tuple[int, int] | None = None

    @property
    def processed(self) -> list[DocResult]:
        return [r for r in self.results if r.status == PROCESSED and not r.skipped]

    @property
    def skipped(self) -> list[DocResult]:
        return [r for r in self.results if r.skipped]

    @property
    def failed(self) -> list[DocResult]:
        return [r for r in self.results if r.status != PROCESSED]

    def __repr__(self) -> str:
        return f"IngestReport({len(self.processed)} processed, {len(self.skipped)} skipped, {len(self.failed)} failed)"


class Ingestor:
    def __init__(self, engine: RagEngine, store: FeatureStore | None = None, ledger: KgLedger | None = None):
        self.engine = engine
        s = engine.settings
        self.store = store or FeatureStore(s.features_dir)
        self.ledger = ledger or KgLedger(s.kg_dir)

    async def ingest(self, corpus: Corpus, names: list[str] | None = None) -> IngestReport:
        """Ingest the PDFs in `names` (default: every PDF in the feature DB) that are not in the graph yet."""
        rag, settings = self._rag(), self.engine.settings
        report = IngestReport()
        todo: list[str] = []
        state: dict[str, str | None] = {}
        for n in names if names is not None else self.store.pdfs():
            if not self.store.has(n):
                report.results.append(DocResult(n, NO_FEATURES, error="no features in the feature DB: parse it first"))
                continue
            state[n] = ((await self._status(n)) or {}).get("status")
            if not self.ledger.pending(self.store.ids(n)) and state[n] == PROCESSED:
                report.results.append(DocResult(n, PROCESSED, skipped=True))
            elif n not in corpus:
                report.results.append(DocResult(n, FAILED, error="the PDF is not in the corpus"))
            else:
                todo.append(n)
        for n in todo:
            self._stage(n, corpus)
        new = [n for n in todo if state[n] is None]
        if new:
            await rag.apipeline_enqueue_documents(
                [""] * len(new),
                file_paths=new,
                docs_format="pending_parse",
                parse_engine="docling",
                process_options=settings.process_options,
            )
        if todo:  # new, failed, or half-done after an interruption: all resumed
            await rag.apipeline_process_enqueue_documents()
        finished = False
        for n in todo:
            doc = await self._status(n)
            status = doc["status"] if doc else "missing"
            if status == PROCESSED:
                self.ledger.record(n, self.store.ids(n))
                finished = True
            report.results.append(
                DocResult(n, status, chunks=int((doc or {}).get("chunks_count") or 0), error=(doc or {}).get("error_msg") or "")
            )
        if finished or not Bm25Indexes.from_settings(settings).exists():  # the graph changed (or BM25 was never built)
            report.bm25 = await asyncio.to_thread(Bm25Indexes.build, settings.kg_dir, settings.bm25_dir)
        return report

    async def statuses(self, corpus: Corpus) -> dict[str, str | None]:
        """LightRAG's status for each PDF in the corpus ("processed", "failed", "parsing", ...), or None if it has none."""
        return {n: (d or {}).get("status") for n in corpus.names() for d in [await self._status(n)]}

    async def progress(self, name: str) -> tuple[str | None, int | None]:
        """LightRAG's status for one PDF ("parsing", "analyzing", "processing", ...) and its chunk count, None where unknown."""
        doc = await self._status(name)
        if not doc:
            return None, None
        return doc["status"], doc.get("chunks_count") or None

    def _stage(self, name: str, corpus: Corpus) -> None:
        """Put what LightRAG needs where it looks: the PDF's Docling bundle (so its parse is a cache hit) and the PDF itself."""
        docling_dir = self.engine.settings.docling_dir
        target = docling_dir / PARSED_DIR_NAME / f"{name}.docling_raw"
        if not is_bundle_valid(target, corpus.path(name)):
            shutil.rmtree(target, ignore_errors=True)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(self.store.bundle_dir(name), target)  # a copy: LightRAG wipes a bundle it finds invalid
        if not (docling_dir / name).exists() and not (docling_dir / PARSED_DIR_NAME / name).exists():
            shutil.copy2(corpus.path(name), docling_dir / name)

    async def _status(self, name: str) -> dict | None:
        """The LightRAG record for a PDF filename, with `status` as a plain string, or None if LightRAG has none."""
        doc = await self._rag().doc_status.get_doc_by_file_path(name)
        if not doc:
            return None
        return {**doc, "status": getattr(doc["status"], "value", doc["status"])}

    def _rag(self):
        assert self.engine.rag is not None, "start the engine first"
        return self.engine.rag
