from __future__ import annotations

import json
from pathlib import Path

from lightrag.base import BaseVectorStorage

from parallax.graph import Graph
from parallax.items import Entity
from parallax.lexical import Lexical

DEPTH = 100
CONSTANT = 61
MISSING = 999


class SeedSearch:
    def __init__(self, graph: Graph, entities: list[Entity], lexical: Lexical) -> None:
        self.graph = graph
        self.entities = entities
        self.lexical = lexical

    @classmethod
    def build(cls, graph: Graph) -> SeedSearch:
        entities = list(graph.entities.values())
        return cls(graph, entities, Lexical([entity.text() for entity in entities]))

    @classmethod
    def load(cls, folder: Path, graph: Graph) -> SeedSearch:
        names = json.loads((folder / "entity_names.json").read_text())
        return cls(graph, [graph.entities[name] for name in names], Lexical.load(folder / "entity_bm25", len(names)))

    def save(self, folder: Path) -> None:
        (folder / "entity_names.json").write_text(json.dumps([entity.name for entity in self.entities]))
        self.lexical.save(folder / "entity_bm25")

    async def search(self, vdb: BaseVectorStorage, question: str, vector: list[float] | None, count: int) -> list[Entity]:
        if not self.entities:
            return []
        dense: dict[Entity, int] = {}
        hits = [] if vector is None else await vdb.query(question, top_k=DEPTH, query_embedding=vector)
        for hit in hits:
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
