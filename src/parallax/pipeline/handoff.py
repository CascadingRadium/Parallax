"""GpuHandoff: which process has the GPU, the vLLM server or docling-serve. Never both: whoever has it has all of it.

    to_docling()   wait for the questions in flight, stop vLLM, start docling-serve        (Docling has a PDF to parse)
    to_llm()       stop docling-serve, start vLLM                                          (the Docling turn ends; the LightRAG turn)
    llm()          a question's hold on vLLM; raises GpuBusy at once if vLLM is not the one with the GPU

The Docling worker keeps the GPU until its staging area is empty. Questions are rejected while it does, never queued.
Questions in flight get `drain_timeout` seconds to finish before vLLM is stopped under them; one that loses vLLM that way
raises GpuBusy too, so the caller can retry it.

`owner` is None only before the first switch or after vLLM failed to start: nothing usable is on the GPU then.

`resident=True` (a GPU with room for both): the first to_llm / to_docling starts vLLM and docling-serve and they stay up, so
nothing is swapped and no question is rejected. The workers still alternate on the pipeline's GPU lock, which is compute only.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager

LLM, DOCLING, BOTH = "llm", "docling", "both"
DRAIN_TIMEOUT = 120.0  # seconds the questions in flight may hold up a Docling turn

log = logging.getLogger(__name__)


class GpuBusy(Exception):
    """The LLM is not on the GPU: Docling has it, or vLLM is (re)starting."""

    def __init__(self):
        super().__init__("the LLM is not on the GPU right now (a PDF is being parsed, or the LLM is starting); try again shortly")


class GpuHandoff:
    def __init__(
        self,
        start_llm: Callable[[], Awaitable[None]],
        stop_llm: Callable[[], Awaitable[None]],
        start_docling: Callable[[], Awaitable[None]],
        stop_docling: Callable[[], Awaitable[None]],
        resident: bool = False,
        drain_timeout: float = DRAIN_TIMEOUT,
    ):
        self.resident, self.drain_timeout = resident, drain_timeout
        self._start_llm, self._stop_llm = start_llm, stop_llm
        self._start_docling, self._stop_docling = start_docling, stop_docling
        self.owner: str | None = None  # llm | docling | both (resident) | None (nothing usable on the GPU)
        self._llm_ready = False
        self._in_flight = 0
        self._no_questions = asyncio.Event()
        self._no_questions.set()
        self._switch = asyncio.Lock()
        self.closed = False

    @classmethod
    def of(cls, engine, resident: bool) -> GpuHandoff:
        """Over an engine's vLLM and docling-serve servers (blocking start / stop, run in a thread)."""
        return cls(
            lambda: asyncio.to_thread(engine.vllm.start),
            lambda: asyncio.to_thread(engine.vllm.stop),
            lambda: asyncio.to_thread(engine.docling.start),
            lambda: asyncio.to_thread(engine.docling.stop),
            resident,
        )

    async def _both(self) -> None:
        if self.owner != BOTH:
            await self._start_llm()  # vLLM first: it checks the GPU's free memory when it starts
            await self._start_docling()
            self.owner = BOTH
        self._llm_ready = True

    async def to_llm(self) -> None:
        async with self._switch:
            if self.closed:
                return
            if self.resident:
                return await self._both()
            if self.owner == LLM:
                self._llm_ready = True  # a to_docling cancelled while it waited for questions left this False
                return
            if self.owner == DOCLING:
                await self._stop_docling()  # owner stays DOCLING until this works, so a failed stop is retried
            try:
                await self._start_llm()
            except BaseException:
                self.owner = None  # Docling is gone and vLLM did not come up: the health check sees it
                raise
            self.owner = LLM
            self._llm_ready = True

    async def to_docling(self) -> None:
        async with self._switch:
            if self.closed:
                return
            if self.resident:
                return await self._both()
            if self.owner == DOCLING:
                return
            self._llm_ready = False  # new questions are rejected from here on
            try:
                await asyncio.wait_for(self._no_questions.wait(), self.drain_timeout)
            except TimeoutError:
                log.warning("%d questions still running after %.0fs; stopping vLLM under them", self._in_flight, self.drain_timeout)
            had_llm, self.owner = self.owner == LLM, DOCLING  # claimed first: to_llm tears down whatever is half-done
            if had_llm:
                await self._stop_llm()
            await self._start_docling()

    @asynccontextmanager
    async def llm(self):
        if not self._llm_ready:
            raise GpuBusy()
        self._in_flight += 1
        self._no_questions.clear()
        try:
            yield
        except Exception as e:
            if not self._llm_ready:  # Docling took the GPU while this question ran
                raise GpuBusy() from e
            raise
        finally:
            self._in_flight -= 1
            if not self._in_flight:
                self._no_questions.set()

    def close(self) -> None:
        """No more switching (shutdown): a worker's turn ending must not bring vLLM back up."""
        self.closed = True
