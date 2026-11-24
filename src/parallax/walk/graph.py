from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable

from lightrag.base import BaseGraphStorage

from parallax.walk.items import Entity, Item, Relation

log = logging.getLogger(__name__)


class Graph:
    def __init__(self, nodes: list[dict], edges: list[dict]) -> None:
        self.data: dict[Item, dict] = {}
        self.relations: dict[Entity, dict[Relation, None]] = {}
        for node in nodes:
            entity = Entity(node["id"])
            self.data[entity] = node
            self.relations[entity] = {}
        for edge in edges:
            relation = Relation(edge["source"], edge["target"])
            self.data[relation] = edge
            if relation.src != relation.tgt:
                for end in (Entity(relation.src), Entity(relation.tgt)):
                    self.relations.setdefault(end, {})[relation] = None

    @classmethod
    async def from_storage(cls, graph: BaseGraphStorage) -> Graph:
        return cls(await graph.get_all_nodes(), await graph.get_all_edges())

    def __contains__(self, item: Item) -> bool:
        return item in self.data

    def text(self, item: Item) -> str:
        return item.text(self.data[item])

    def chunks(self, item: Item) -> list[str]:
        return item.chunks(self.data[item])

    def neighbours(self, item: Item) -> list[Item]:
        if isinstance(item, Entity):
            return list(self.relations.get(item, {}))
        if isinstance(item, Relation):
            ends = dict.fromkeys((Entity(item.src), Entity(item.tgt)))
            return [end for end in ends if end in self.data]
        return []


class LiveGraph:
    def __init__(
        self,
        source: Callable[[], BaseGraphStorage],
        probe: Callable[[], Awaitable[object]],
        interval: float,
    ) -> None:
        self.source = source
        self.probe = probe
        self.interval = interval
        self.current = Graph([], [])
        self.generation = 0
        self.stamp: tuple | None = None
        self.lock = asyncio.Lock()

    def changed(self) -> None:
        self.generation += 1

    async def fingerprint(self) -> tuple:
        return (self.generation, await self.probe())

    async def refresh(self) -> None:
        async with self.lock:
            stamp = await self.fingerprint()
            self.current = await Graph.from_storage(self.source())
            self.stamp = stamp

    async def tick(self) -> bool:
        if await self.fingerprint() == self.stamp:
            return False
        await self.refresh()
        return True

    async def watch(self) -> None:
        while True:
            await asyncio.sleep(self.interval)
            try:
                await self.tick()
            except Exception:
                log.exception("graph refresh failed")
