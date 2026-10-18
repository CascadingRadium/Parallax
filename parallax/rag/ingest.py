"""Ingestor: runs a Corpus of PDFs through LightRAG's Docling + VLM pipeline into the knowledge graph.

Per PDF, LightRAG parses with Docling, describes images with the VLM role, chunks, extracts entities and
relations with the extract role, and merges them into the graph. This module only decides which PDFs still need
that and reports what happened. LightRAG moves each PDF it parses into its own folder (`Settings.docling_dir`),
so the Corpus is never touched: each PDF is copied there first. When the graph changed, the last step rebuilds the
BM25 indexes over its entities and relations. LightRAG rejects a second file with the same name,
so PDFs it already holds are skipped, and PDFs whose earlier attempt failed are retried.
"""

from __future__ import annotations

import asyncio
import shutil
from dataclasses import dataclass, field

from parallax.corpus import Corpus
from parallax.rag.bm25 import Bm25Indexes
from parallax.rag.engine import RagEngine

PROCESSED, FAILED, DUPLICATE = "processed", "failed", "duplicate"


@dataclass
class DocResult:
    name: str
    status: str                      # a LightRAG status ("processed", "failed", ...), or "missing" if it never registered
    chunks: int = 0
    error: str = ""
    skipped: bool = False            # already in the graph before this run


@dataclass
class IngestReport:
    results: list[DocResult] = field(default_factory=list)
    bm25: tuple[int, int] | None = None      # (entities, relations) indexed, if the BM25 indexes were rebuilt in this run

    @property
    def processed(self) -> list[DocResult]:
        return [r for r in self.results if r.status == PROCESSED and not r.skipped]

    @property
    def skipped(self) -> list[DocResult]:
        return [r for r in self.results if r.skipped]

    @property
    def failed(self) -> list[DocResult]:
        return [r for r in self.results if r.status not in (PROCESSED, DUPLICATE)]

    def __repr__(self) -> str:
        return (f"IngestReport({len(self.processed)} processed, {len(self.skipped)} skipped, "
                f"{len(self.failed)} failed)")


class Ingestor:
    def __init__(self, engine: RagEngine):
        self.engine = engine

    async def ingest(self, corpus: Corpus) -> IngestReport:
        rag, settings = self._rag(), self.engine.settings
        names = corpus.unique_names()                      # an identical copy of a PDF is the same document: skipped
        before = {n: await self._status(n) for n in names}
        state = {n: (d or {}).get("status") for n, d in before.items()}
        new = [n for n in names if before[n] is None]
        for n in new + [n for n in names if state[n] == FAILED]:
            if not (settings.docling_dir / n).exists():
                shutil.copy2(corpus.path(n), settings.docling_dir / n)
        if new:
            await rag.apipeline_enqueue_documents(
                [""] * len(new), file_paths=new, docs_format="pending_parse", parse_engine="docling",
                process_options=settings.process_options)
        if any(state[n] != PROCESSED for n in names):   # new, failed, or left half-done by an interrupted run: all resumed here
            await rag.apipeline_process_enqueue_documents()
        after = {n: await self._status(n) for n in names}
        report = IngestReport()
        finished = any(state[n] != PROCESSED and (after[n] or {}).get("status") == PROCESSED for n in names)
        if finished or not Bm25Indexes.from_settings(settings).exists():   # the graph changed (or BM25 was never built)
            report.bm25 = await asyncio.to_thread(Bm25Indexes.build, settings.kg_dir, settings.bm25_dir)
        for n in names:
            doc = after[n]
            report.results.append(DocResult(
                name=n, status=doc["status"] if doc else "missing", chunks=int((doc or {}).get("chunks_count") or 0),
                error=(doc or {}).get("error_msg") or "", skipped=state[n] == PROCESSED))
        for n, original in corpus.aliases().items():
            if n in corpus.names():
                report.results.append(DocResult(n, DUPLICATE, error=f"same content as {original}", skipped=True))
        return report

    async def statuses(self, corpus: Corpus) -> dict[str, str | None]:
        """LightRAG's status for each PDF in the corpus ("processed", "failed", "parsing", ...), or None if it has none.
        An identical copy of another PDF reports its original's status, since it is indexed through it."""
        return {n: (d or {}).get("status") for n in corpus.names() for d in [await self._status(corpus.canonical(n))]}

    async def _status(self, name: str) -> dict | None:
        """The LightRAG record for a PDF filename, with `status` as a plain string, or None if LightRAG has none."""
        doc = await self._rag().doc_status.get_doc_by_file_path(name)
        if not doc:
            return None
        return {**doc, "status": getattr(doc["status"], "value", doc["status"])}

    def _rag(self):
        assert self.engine.rag is not None, "start the engine first"
        return self.engine.rag
