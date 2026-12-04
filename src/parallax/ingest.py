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
        delay = 0.1
        processed = False
        while True:
            try:
                if not processed:
                    self.pending.clear()
                    await rag().apipeline_process_enqueue_documents()
                    await merge_split_entities(rag())
                    processed = True
                await live.refresh()
            except Exception:
                log.exception("ingest failed")
                await asyncio.sleep(delay)
                delay = min(delay * 2, 5.0)
                continue
            delay = 0.1
            processed = False
            if not self.pending.is_set():
                self.settled.set()
            await self.pending.wait()

    def metrics(self, counts: dict[str, int], published: dict[str, int]) -> dict[str, int]:
        searchable = min(counts.get("processed", 0), published.get("processed", 0))
        failed = counts.get("failed", 0)
        ingesting = max(sum(counts.values()) - searchable - failed, int(not self.settled.is_set()))
        return {"searchable": searchable, "failed": failed, "ingesting": ingesting}
