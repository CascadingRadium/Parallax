from __future__ import annotations

from lightrag.base import BaseVectorStorage

from parallax.graph import Graph
from parallax.items import Entity
from parallax.lexical import Lexical

DEPTH = 100
CONSTANT = 61
MISSING = 999


class SeedSearch:
    def __init__(self, graph: Graph) -> None:
        self.graph = graph
        self.entities = list(graph.entities.values())
        self.lexical = Lexical([entity.text() for entity in self.entities])

    async def search(self, vdb: BaseVectorStorage, question: str, vector: list[float], count: int) -> list[Entity]:
        if not self.entities:
            return []
        dense: dict[Entity, int] = {}
        for hit in await vdb.query(question, top_k=DEPTH, query_embedding=vector):
            entity = self.graph.entity(hit["entity_name"])
            if entity is not None:
                dense.setdefault(entity, len(dense))
        lexical = {self.entities[index]: rank for index, rank in self.lexical.ranks(question, DEPTH).items()}
        score = {
            entity: sum(1 / (CONSTANT + ranks[entity]) for ranks in (dense, lexical) if entity in ranks)
            for entity in dense.keys() | lexical.keys()
        }
        order = sorted(score, key=lambda entity: (-score[entity], dense.get(entity, MISSING), lexical.get(entity, MISSING)))
        return order[:count]
