"""Pipeline: PDF names in, a knowledge graph out, two GPU workers taking turns on one GPU.

    submit(names)                 the endpoint: CPU feeder validates names and stages them for Docling
    Docling worker (GPU)          drains its staging area into the feature DB (store A), then releases the GPU
    pump (CPU)                    watches store A; features not yet in the KG ledger are staged for LightRAG
    LightRAG worker (GPU)         drains its staging area into the knowledge graph, then releases the GPU

The CPU parts only move names between staging areas. The feature DB and the ledger are the source of truth, so a crash loses no
state: the pump re-derives "parsed but not ingested" from them on the next start.

By default both workers share one GPU lock. The API server gives Docling its own lock instead (Docling runs on the CPU there,
next to a vLLM server that stays up), so parsing and ingesting run side by side.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from parallax.corpus import Corpus
from parallax.parsing.docling_service import DoclingService
from parallax.parsing.features import DoclingFeatures
from parallax.parsing.feature_store import FeatureStore
from parallax.pipeline.gpu import Gpu
from parallax.pipeline.staging import Staging
from parallax.pipeline.worker import GpuWorker
from parallax.rag.ingest import PROCESSED, Ingestor
from parallax.rag.ledger import KgLedger


@dataclass
class Submission:
    accepted: list[str] = field(default_factory=list)
    rejected: dict[str, str] = field(default_factory=dict)       # name -> why


class Pipeline:
    def __init__(self, corpus: Corpus, features: DoclingFeatures, ingestor: Ingestor, gpu: Gpu | None = None,
                 service: DoclingService | None = None, attach: Callable[[], Awaitable[None]] | None = None,
                 detach: Callable[[], Awaitable[None]] | None = None, docling_batch: int = 10, rag_batch: int = 10, poll: float = 1.0,
                 on_event: Callable[[str], None] = lambda line: None, docling_gpu: Gpu | None = None,
                 on_ingested: Callable[[list[str]], Awaitable[None]] | None = None):
        """The lock covers the GPU's memory, not just its compute: each worker brings its models onto the GPU when it takes
        the lock and takes them off when it lets go.
        `service`: docling-serve, started when the Docling worker takes the GPU and stopped when it lets go.
        `attach` / `detach`: bring LightRAG's GPU process up / take it down, around its turn.
        `docling_gpu`: the Docling worker's lock, if it is not the shared GPU (Docling on the CPU).
        `on_ingested`: awaited after each LightRAG batch with the PDFs now fully in the KG (ledger written, BM25 rebuilt),
        before the worker starts its next batch, so nothing writes the KG files while it runs."""
        self.corpus, self.features, self.ingestor = corpus, features, ingestor
        self.store: FeatureStore = features.store
        self.ledger: KgLedger = ingestor.ledger
        self.gpu = gpu or Gpu.instance()
        self.poll, self.on_event, self.on_ingested = poll, on_event, on_ingested
        self.docling_staging, self.rag_staging = Staging(), Staging()
        self.failed: dict[str, str] = {}                           # name -> error; not retried in this run
        self._changed = asyncio.Event()                            # the feature DB changed: the pump should look
        self.docling = GpuWorker("docling", docling_gpu or self.gpu, self.docling_staging, self._parse, docling_batch,
                                 open=self._open_service if service else None, close=self._close_service if service else None,
                                 on_error=self._error)
        self.lightrag = GpuWorker("lightrag", self.gpu, self.rag_staging, self._ingest, rag_batch,
                                  open=self._timed("lightrag takes the GPU: starting its GPU process", attach),
                                  close=self._timed("lightrag releases the GPU: stopping its GPU process", detach),
                                  on_error=self._error)
        self._service = service
        self._tasks: list[asyncio.Task] = []

    # -- CPU: the endpoint and the pump ------------------------------------------------------------------------

    def submit(self, names: list[str]) -> Submission:
        """The Docling end of the pipeline. Names with features already stored, not in the corpus, or already queued are rejected."""
        out = Submission()
        for name in names:
            if name not in self.corpus:
                out.rejected[name] = "not in the corpus"
            elif self.store.has(name):
                out.rejected[name] = "features already stored"
                self._changed.set()                                # parsed earlier but maybe never ingested: let the pump see it
            elif name in self.docling_staging:
                out.rejected[name] = "already queued"
            else:
                self.failed.pop(name, None)
                self.docling_staging.put(name)
                out.accepted.append(name)
        return out

    def scan(self) -> list[str]:
        """The pump's one step: stage every PDF in the feature DB whose features are not all in the KG ledger. Returns what it staged."""
        staged = []
        for name in self.store.pdfs():
            if name in self.failed or name in self.rag_staging or not self.ledger.pending(self.store.ids(name)):
                continue
            if self.rag_staging.put(name):
                staged.append(name)
        if staged:
            self.on_event(f"staged for LightRAG: {len(staged)} PDFs")
        return staged

    async def _pump(self) -> None:
        while True:
            self.scan()
            try:
                await asyncio.wait_for(self._changed.wait(), self.poll)
            except asyncio.TimeoutError:
                pass
            self._changed.clear()

    # -- GPU: the two jobs -------------------------------------------------------------------------------------

    async def _parse(self, batch: list[str]) -> None:
        self.on_event(f"docling: {len(batch)} PDFs")
        report = await self.features.parse(self.corpus, batch, on_progress=self.on_event)
        self.failed.update(report.failed)
        self._changed.set()                                         # wake the pump

    async def _ingest(self, batch: list[str]) -> None:
        self.on_event(f"lightrag: {len(batch)} PDFs")
        report = await self.ingestor.ingest(self.corpus, batch)
        for r in report.results:
            if r.status != PROCESSED:
                self.failed[r.name] = f"{r.status}: {r.error}" if r.error else r.status
        if report.bm25:
            self.on_event(f"bm25 rebuilt: {report.bm25[0]} entities, {report.bm25[1]} relations")
        done = [r.name for r in report.results if r.status == PROCESSED]
        if done and self.on_ingested:
            await self.on_ingested(done)

    def _error(self, batch: list[str], e: Exception) -> None:
        for name in batch:
            self.failed[name] = f"{type(e).__name__}: {e}"
        self.on_event(f"batch failed: {type(e).__name__}: {e}")

    async def _open_service(self) -> None:
        self.on_event("docling takes the GPU: starting docling-serve")
        t = time.monotonic()
        await asyncio.to_thread(self._service.start)
        self.on_event(f"docling-serve up in {time.monotonic() - t:.0f}s")

    async def _close_service(self) -> None:
        await asyncio.to_thread(self._service.stop)
        self.on_event("docling released the GPU (docling-serve stopped)")

    def _timed(self, label: str, hook: Callable[[], Awaitable[None]] | None) -> Callable[[], Awaitable[None]] | None:
        if hook is None:
            return None

        async def run() -> None:
            self.on_event(label)
            t = time.monotonic()
            await hook()
            self.on_event(f"{label.split(':')[0]}: done in {time.monotonic() - t:.0f}s")
        return run

    # -- lifecycle ---------------------------------------------------------------------------------------------

    async def start(self) -> "Pipeline":
        self._tasks = [asyncio.create_task(c, name=n) for n, c in
                       (("pump", self._pump()), ("docling", self.docling.run()), ("lightrag", self.lightrag.run()))]
        return self

    async def stop(self) -> None:
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks = []

    async def __aenter__(self) -> "Pipeline":
        return await self.start()

    async def __aexit__(self, *exc) -> None:
        await self.stop()

    def state_of(self, name: str) -> str | None:
        """Where a PDF is in the pipeline: failed, parsing, ingesting, parsed (waiting for LightRAG), or None (not here, or done)."""
        if name in self.failed:
            return "failed"
        if name in self.docling_staging:
            return "parsing"
        if name in self.rag_staging:
            return "ingesting"
        if self.store.has(name) and self.ledger.pending(self.store.ids(name)):
            return "parsed"
        return None

    @property
    def alive(self) -> bool:
        """The pump and both workers are running (they only stop when cancelled or crashed)."""
        return bool(self._tasks) and not any(t.done() for t in self._tasks)

    @property
    def idle(self) -> bool:
        return not (self.docling_staging.busy or self.rag_staging.busy or self.scan())

    async def drain(self, interval: float = 0.05) -> None:
        """Wait until every submitted PDF has gone through both workers (or failed)."""
        while not self.idle:
            dead = [t for t in self._tasks if t.done()]
            if dead:
                raise RuntimeError(f"pipeline task {dead[0].get_name()} died") from dead[0].exception()
            await asyncio.sleep(interval)
