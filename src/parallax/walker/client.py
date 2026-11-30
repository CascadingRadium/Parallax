from __future__ import annotations

import httpx

from parallax.graph import Graph
from parallax.items import Entity, Item

TIMEOUT = 600


class WalkerClient:
    def __init__(self, endpoint: str, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.client = httpx.AsyncClient(base_url=endpoint, timeout=TIMEOUT, trust_env=False, transport=transport)

    async def walk(self, question: str, graph: Graph, payload: dict, seeds: list[Entity]) -> list[tuple[Item, float]]:
        if not seeds:
            return []
        reply = await self.client.post("/walk", json={"question": question, "seeds": [seed.name for seed in seeds], "graph": payload})
        reply.raise_for_status()
        walked = []
        for row in reply.json()["walked"]:
            item = graph.entity(row["entity"]) if "entity" in row else graph.relation(*row["relation"])
            if item is not None:
                walked.append((item, row["p"]))
        return walked

    async def close(self) -> None:
        await self.client.aclose()
