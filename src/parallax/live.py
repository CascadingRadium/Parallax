from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from pathlib import Path

import httpx
from lightrag import LightRAG

from parallax.corpus import Corpus
from parallax.graph import Graph
from parallax.prepared import FOLDER, Prepared
from parallax.walker.client import WalkerClient

log = logging.getLogger(__name__)


class LiveIndex:
    def __init__(self, rag: Callable[[], LightRAG], corpus: Corpus, walker: WalkerClient, interval: float) -> None:
        self.rag = rag
        self.corpus = corpus
        self.walker = walker
        self.interval = interval
        self.current = Prepared.empty()
        self.stamp: dict | None = None
        self.lock = asyncio.Lock()

    def folder(self) -> Path:
        return Path(self.rag().working_dir) / FOLDER

    async def fingerprint(self) -> dict:
        return await self.rag().doc_status.get_status_counts()

    async def refresh(self) -> None:
        async with self.lock:
            stamp = await self.fingerprint()
            rag = self.rag()
            graph = await Graph.from_storage(rag.chunk_entity_relation_graph)
            self.current = await Prepared.open(rag, self.corpus, graph)
            self.stamp = stamp
        await self.publish()

    async def publish(self) -> None:
        try:
            await self.walker.publish(self.current.version, self.current.payload)
        except httpx.HTTPError:
            log.warning("walker unreachable, the graph goes with the first walk instead")

    async def tick(self) -> bool:
        if await self.fingerprint() == self.stamp:
            return False
        await self.refresh()
        return True

    async def watch(self, mutations: asyncio.Lock | None = None, ready: Callable[[], bool] = lambda: True) -> None:
        lock = mutations if mutations is not None else asyncio.Lock()
        while True:
            await asyncio.sleep(self.interval)
            try:
                async with lock:
                    if ready():
                        await self.tick()
            except Exception:
                log.exception("index refresh failed")
