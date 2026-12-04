from __future__ import annotations

from typing import TYPE_CHECKING

import httpx

from parallax.items import Entity, Item
from parallax.ranking import Events

if TYPE_CHECKING:
    from parallax.prepared import Prepared

TIMEOUT = 600


class WalkerClient:
    def __init__(self, endpoint: str, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.client = httpx.AsyncClient(base_url=endpoint, timeout=TIMEOUT, trust_env=False, transport=transport)

    async def publish(self, version: str, payload: dict) -> None:
        (await self.client.put(f"/graphs/{version}", json=payload)).raise_for_status()

    async def walk(self, question: str, prepared: Prepared, seeds: list[Entity]) -> tuple[list[tuple[Item, float]], Events]:
        if not seeds:
            return [], []
        body = {"question": question, "seeds": [seed.name for seed in seeds], "graph": prepared.version}
        reply = await self.client.post("/walk", json=body)
        if reply.status_code == 404:
            await self.publish(prepared.version, prepared.payload)
            reply = await self.client.post("/walk", json=body)
        reply.raise_for_status()
        events = []
        probability: dict[Item, float] = {}
        for event in reply.json()["events"]:
            items = [item for key in event["items"] if (item := resolve(prepared, key)) is not None]
            if items:
                events.append((items, event["p"]))
            for item in items:
                probability[item] = max(probability.get(item, 0.0), event["p"])
        return list(probability.items()), events

    async def close(self) -> None:
        await self.client.aclose()


def resolve(prepared: Prepared, key: dict) -> Item | None:
    return prepared.graph.entity(key["entity"]) if "entity" in key else prepared.graph.relation(*key["relation"])
