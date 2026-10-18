"""ParallaxService: the three operations behind the API, as plain async Python (the HTTP layer is a thin wrapper).

    add_pdf(name, data)   put a PDF in the corpus
    build_index()         start the whole pipeline over every PDF in the corpus, in the background
    search(question)      answer a question from the index; refused until the index is built

The index state is derived from LightRAG's own per-document status, so it survives restarts:
    empty      no PDFs in the corpus
    not_built  some PDF has not been indexed yet (never built, or added since the last build)
    building   a build is running
    failed     the last build left a PDF unprocessed; building again retries it
    built      every PDF in the corpus is indexed: search is allowed
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path

from parallax.config import Settings
from parallax.corpus import Corpus
from parallax.rag.chat import Answer, Chat
from parallax.rag.engine import RagEngine
from parallax.rag.generator import Generation, Generator
from parallax.rag.ingest import PROCESSED, Ingestor
from parallax.rag.provenance import Provenance
from parallax.rag.retriever import LightRagRetriever, Retrieval

EMPTY, NOT_BUILT, BUILDING, FAILED, BUILT = "empty", "not_built", "building", "failed", "built"


def index_state(statuses: dict[str, str | None], building: bool = False, error: str = "") -> str:
    """The index state from LightRAG's status for each PDF in the corpus (None = never submitted)."""
    if building:
        return BUILDING
    if not statuses:
        return EMPTY
    if all(s == PROCESSED for s in statuses.values()):
        return BUILT
    if error or "failed" in statuses.values():
        return FAILED
    return NOT_BUILT


class IndexNotReady(Exception):
    def __init__(self, state: str):
        self.state = state
        super().__init__(f"the index is {state}; search needs a built index")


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


class ParallaxService:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or Settings.from_env()
        self.corpus = Corpus(self.settings.pdf_dir)
        self.engine = RagEngine(self.settings)
        self._build: asyncio.Task | None = None
        self._error = ""
        self._provenance: Provenance | None = None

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
        name = Path(filename).stem + ".pdf"
        if name in self.corpus:
            raise PdfExists(name)
        return self.corpus.add_bytes(name, data)

    # -- build the index --------------------------------------------------------------------------------------

    async def build_index(self) -> IndexStatus:
        """Start the pipeline over every PDF in the corpus and return at once; poll `status()` for progress.
        A build already running is left alone."""
        if not self._building():
            self._error = ""
            self._build = asyncio.create_task(self._run_build())
            await asyncio.sleep(0)                                  # let the task mark itself started
        return await self.status()

    async def _run_build(self) -> None:
        try:
            report = await Ingestor(self.engine).ingest(self.corpus)
            if report.failed:
                self._error = "; ".join(f"{r.name}: {r.status} {r.error}".strip() for r in report.failed)
        except Exception as e:                                       # the state turns "failed" and carries the reason
            self._error = f"{type(e).__name__}: {e}"
        finally:
            self._provenance = None                                  # the stores changed: re-read them on the next search

    # -- status -----------------------------------------------------------------------------------------------

    async def status(self) -> IndexStatus:
        statuses = await Ingestor(self.engine).statuses(self.corpus)
        pdfs = [PdfStatus(n, self.corpus.path(n).stat().st_size, statuses[n]) for n in self.corpus.names()]
        return IndexStatus(index_state(statuses, self._building(), self._error), pdfs, self._error)

    # -- search -----------------------------------------------------------------------------------------------

    async def search(self, question: str, mode: str = "mix") -> Answer:
        """Answer from the index. Raises IndexNotReady unless the index is built."""
        state = (await self.status()).state
        if state != BUILT:
            raise IndexNotReady(state)
        if self._provenance is None:
            self._provenance = Provenance.from_settings(self.settings)
        return await Chat(self.engine, self._provenance, mode=mode).ask(question)

    async def retrieve(self, question: str, mode: str = "mix") -> Retrieval:
        """Retrieval only: entities, relations and chunks with their PDF pages. No generation. Needs a built index."""
        await self._require_built()
        return await LightRagRetriever(self.engine, self.provenance(), mode).retrieve(question)

    async def rag(self, question: str, mode: str = "mix") -> tuple[Retrieval, Generation]:
        """Retrieval, then Qwen answers from the retrieval output and the question. Needs a built index."""
        retrieval = await self.retrieve(question, mode)
        generator = Generator(self.engine.qwen, self.settings.context_tokens, self.settings.llm_max_new_tokens)
        return retrieval, await generator.generate(retrieval)

    async def _require_built(self) -> None:
        state = (await self.status()).state
        if state != BUILT:
            raise IndexNotReady(state)

    def provenance(self) -> Provenance:
        """The provenance API over the current index (re-read after each build)."""
        if self._provenance is None:
            self._provenance = Provenance.from_settings(self.settings)
        return self._provenance

    def _building(self) -> bool:
        return self._build is not None and not self._build.done()
