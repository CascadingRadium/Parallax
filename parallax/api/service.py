"""ParallaxService: the three operations behind the API, as plain async Python (the HTTP layer is a thin wrapper).

    add_pdf(name, data)   put a PDF in the corpus
    build_index()         start the whole pipeline over every PDF in the corpus, in the background
    search(question)      answer a question from the index; refused until the index is built

The index state is derived from LightRAG's own per-document status, so it survives restarts:
    empty      no PDFs in the corpus
    not_built  some PDF has not been indexed yet (never built, or added since the last build)
    building   a build is running
    failed     nothing is indexed and the last build left a PDF unprocessed; building again retries it
    partial    some PDFs are indexed, others not yet (a batched build in progress, or PDFs added since): search is allowed,
               over the indexed PDFs
    built      every PDF in the corpus is indexed: search is allowed
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path

from parallax.config import Settings
from parallax.parsing.feature_store import FeatureStore
from parallax.parsing.features import DoclingFeatures
from parallax.corpus import Corpus, pdf_name
from parallax.rag.chat import Answer, Chat
from parallax.rag.engine import RagEngine
from parallax.rag.generator import Generation, Generator
from parallax.rag.ingest import PROCESSED, Ingestor
from parallax.rag.ledger import KgLedger
from parallax.rag.provenance import Provenance
from parallax.rag.retriever import LightRagRetriever, Retrieval

EMPTY, NOT_BUILT, BUILDING, FAILED, PARTIAL, BUILT = "empty", "not_built", "building", "failed", "partial", "built"
SEARCHABLE = (BUILT, PARTIAL)


def index_state(statuses: dict[str, str | None], building: bool = False, error: str = "") -> str:
    """The index state from LightRAG's status for each PDF in the corpus (None = never submitted)."""
    if building:
        return BUILDING
    if not statuses:
        return EMPTY
    done = sum(s == PROCESSED for s in statuses.values())
    if done == len(statuses):
        return BUILT
    if done:
        return PARTIAL
    if error or "failed" in statuses.values():
        return FAILED
    return NOT_BUILT


class IndexNotReady(Exception):
    def __init__(self, state: str):
        self.state = state
        super().__init__(f"the index is {state}; search needs a built (or partial) index")


class PdfExists(Exception):
    pass


@dataclass
class PdfStatus:
    name: str
    size_bytes: int
    status: str | None                      # LightRAG's status for it, None if never submitted

    @property
    def indexed(self) -> bool:
        return self.status == PROCESSED


@dataclass
class IndexStatus:
    state: str
    pdfs: list[PdfStatus] = field(default_factory=list)
    error: str = ""
    batch: tuple[int, int] | None = None      # (batches done, batches in this build) while a batched build runs


class ParallaxService:
    def __init__(self, settings: Settings | None = None, parse: bool = True):
        self.settings = settings or Settings.from_env()
        self.corpus = Corpus(self.settings.pdf_dir)
        self.engine = RagEngine(self.settings, parse=parse)
        self.store = FeatureStore(self.settings.features_dir)               # the Docling wrapper's feature DB
        self.ledger = KgLedger(self.settings.kg_dir)                        # the LightRAG wrapper's guard file
        self.features = DoclingFeatures(self.settings, service=self.engine.docling)
        self._build: asyncio.Task | None = None
        self._batch: tuple[int, int] | None = None
        self._error = ""
        self._provenance: Provenance | None = None
        self._provenance_lock = asyncio.Lock()

    async def start(self) -> "ParallaxService":
        await self.engine.start()
        return self

    async def stop(self) -> None:
        if self._build and not self._build.done():
            self._build.cancel()
            await asyncio.gather(self._build, return_exceptions=True)
        await self.engine.stop()

    # -- add a pdf --------------------------------------------------------------------------------------------

    def add_pdf(self, filename: str, data: bytes) -> str:
        """Store a PDF in the corpus and return its stored name. Raises ValueError if it is not a PDF, PdfExists if
        a PDF with that name is already there, and refuses while a build is running."""
        if self._building():
            raise IndexNotReady(BUILDING)
        name = pdf_name(Path(filename).name)                         # a bare name ending in .pdf; ValueError otherwise
        if name in self.corpus:
            raise PdfExists(name)
        return self.corpus.add_bytes(name, data)

    # -- build the index --------------------------------------------------------------------------------------

    async def build_index(self, names: list[str] | None = None, batch_size: int | None = None,
                          max_batches: int | None = None) -> IndexStatus:
        """Start the pipeline in the background and return at once; poll `status()` for progress. A build already running
        is left alone.

        names        only these PDFs (default: every PDF in the corpus); already-indexed ones are skipped
        batch_size   index this many PDFs per pass, so each pass is flushed to disk before the next starts
        max_batches  stop after this many batches (run again to continue where it stopped)
        """
        unknown = [n for n in names or [] if n not in self.corpus]
        if unknown:
            raise ValueError(f"not in the corpus: {', '.join(unknown[:5])}" + (f" and {len(unknown) - 5} more" if len(unknown) > 5 else ""))
        if not self._building():
            self._error = ""
            self._batch = None
            self._build = asyncio.create_task(self._run_build(names, batch_size, max_batches))
            await asyncio.sleep(0)                                  # let the task mark itself started
        return await self.status()

    async def _run_build(self, names: list[str] | None, batch_size: int | None, max_batches: int | None) -> None:
        try:
            ingestor = Ingestor(self.engine, self.store, self.ledger)
            wanted = [n for n in (names if names is not None else self.corpus.names()) if n in self.corpus]
            statuses = await ingestor.statuses(self.corpus.subset(wanted))
            todo = [n for n in wanted if statuses.get(n) != PROCESSED]
            size = batch_size or len(todo) or 1
            batches = [todo[i:i + size] for i in range(0, len(todo), size)][:max_batches]
            failures = []
            for i, batch in enumerate(batches):
                self._batch = (i, len(batches))
                missing = self.features.missing(self.corpus, batch)             # the Docling wrapper rejects names it already has
                if missing and not self.engine.parse:                           # report them, and still ingest the rest of the batch
                    failures += [f"{n}: no features and docling-serve is not running (run `parallax parse`)" for n in missing]
                elif missing:
                    failures += [f"{n}: {e}" for n, e in (await self.features.parse(self.corpus, missing)).failed.items()]
                ready = [n for n in batch if self.store.has(n)]
                if ready:
                    report = await ingestor.ingest(self.corpus.subset(ready), ready)
                    failures += [f"{r.name}: {r.status} {r.error}".strip() for r in report.failed]
                self._provenance = None                              # the stores changed: re-read them on the next search
            self._batch = (len(batches), len(batches)) if batches else None
            self._error = "; ".join(failures)
        except Exception as e:                                       # the state turns "failed" and carries the reason
            self._error = f"{type(e).__name__}: {e}"
        finally:
            self._provenance = None

    # -- status -----------------------------------------------------------------------------------------------

    async def status(self) -> IndexStatus:
        statuses = await Ingestor(self.engine, self.store, self.ledger).statuses(self.corpus)
        pdfs = [PdfStatus(n, self.corpus.path(n).stat().st_size, statuses[n]) for n in self.corpus.names()]
        return IndexStatus(index_state(statuses, self._building(), self._error), pdfs, self._error, self._batch)

    # -- search -----------------------------------------------------------------------------------------------

    async def search(self, question: str, mode: str = "mix") -> Answer:
        """Answer from the index. Raises IndexNotReady unless the index is built or partial."""
        await self._require_built()
        return await Chat(self.engine, await self._load_provenance(), mode=mode).ask(question)

    async def retrieve(self, question: str, mode: str = "mix") -> Retrieval:
        """Retrieval only: entities, relations and chunks with their PDF pages. No generation. Needs a built or partial index."""
        await self._require_built()
        return await LightRagRetriever(self.engine, await self._load_provenance(), mode).retrieve(question)

    async def rag(self, question: str, mode: str = "mix") -> tuple[Retrieval, Generation]:
        """Retrieval, then the LLM answers from the retrieval output and the question. Needs a built or partial index."""
        retrieval = await self.retrieve(question, mode)
        generator = Generator(self.engine.llm, self.settings.context_tokens, self.settings.llm_max_new_tokens)
        return retrieval, await generator.generate(retrieval)

    async def _require_built(self) -> None:
        state = (await self.status()).state
        if state not in SEARCHABLE:
            raise IndexNotReady(state)

    async def _load_provenance(self) -> Provenance:
        """Read the index files off the event loop (they can be hundreds of MB), once, however many searches ask at the same time."""
        async with self._provenance_lock:
            if self._provenance is None:
                self._provenance = await asyncio.to_thread(Provenance.from_settings, self.settings)
            return self._provenance

    def provenance(self) -> Provenance:
        """The provenance API over the current index (re-read after each build)."""
        if self._provenance is None:
            self._provenance = Provenance.from_settings(self.settings)
        return self._provenance

    def _building(self) -> bool:
        return self._build is not None and not self._build.done()
