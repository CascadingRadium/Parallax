from __future__ import annotations

from typing import TYPE_CHECKING

import httpx

from parallax.items import Entity, Item

if TYPE_CHECKING:
    from parallax.prepared import Prepared

TIMEOUT = 600


class WalkerClient:
    def __init__(self, endpoint: str, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.client = httpx.AsyncClient(base_url=endpoint, timeout=TIMEOUT, trust_env=False, transport=transport)

    async def publish(self, version: str, payload: dict) -> None:
        (await self.client.put(f"/graphs/{version}", json=payload)).raise_for_status()

    async def walk(self, question: str, prepared: Prepared, seeds: list[Entity]) -> list[tuple[Item, float]]:
        if not seeds:
            return []
        body = {"question": question, "seeds": [seed.name for seed in seeds], "graph": prepared.version}
        reply = await self.client.post("/walk", json=body)
        if reply.status_code == 404:
            await self.publish(prepared.version, prepared.payload)
            reply = await self.client.post("/walk", json=body)
        reply.raise_for_status()
        walked = []
        for row in reply.json()["walked"]:
            item = prepared.graph.entity(row["entity"]) if "entity" in row else prepared.graph.relation(*row["relation"])
            if item is not None:
                walked.append((item, row["p"]))
        return walked

    async def close(self) -> None:
        await self.client.aclose()
