from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable

from lightrag import LightRAG

from parallax.cleanup import merge_split_entities
from parallax.live import LiveIndex

log = logging.getLogger(__name__)


class IngestQueue:
    def __init__(self) -> None:
        self.pending = asyncio.Event()
        self.settled = asyncio.Event()

    def submit(self) -> None:
        self.settled.clear()
        self.pending.set()

    async def run(self, rag: Callable[[], LightRAG], live: LiveIndex) -> None:
        while True:
            try:
                await rag().apipeline_process_enqueue_documents()
                await merge_split_entities(rag())
                await live.refresh()
            except Exception:
                log.exception("ingest failed")
            if not self.pending.is_set():
                self.settled.set()
            await self.pending.wait()
            self.pending.clear()

    def metrics(self, counts: dict[str, int]) -> dict[str, int]:
        if not self.settled.is_set():
            return {"searchable": 0, "failed": 0, "ingesting": max(sum(counts.values()), 1)}
        searchable, failed = counts.get("processed", 0), counts.get("failed", 0)
        return {"searchable": searchable, "failed": failed, "ingesting": sum(counts.values()) - searchable - failed}
