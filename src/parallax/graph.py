from __future__ import annotations

from lightrag.base import BaseGraphStorage
from lightrag.constants import GRAPH_FIELD_SEP

from parallax.items import Entity, Hop, Item, Relation


class Graph:
    def __init__(self, nodes: list[dict], edges: list[dict]) -> None:
        self.entities: dict[str, Entity] = {}
        self.relations: dict[tuple[str, str], Relation] = {}
        self.links: dict[Entity, dict[Relation, None]] = {}
        self.hop_lists: dict[Entity, list[Hop]] = {}
        for node in nodes:
            name = node["id"]
            description = describe(node.get("description") or "")
            chunks = unmerge(node.get("source_id") or "")
            entity = Entity(name, description, chunks)
            self.entities[entity.name] = entity
            self.links[entity] = {}
        for edge in edges:
            name = edge.get("keywords") or ""
            description = describe(edge.get("description") or "")
            chunks = unmerge(edge.get("source_id") or "")
            src, tgt = self.entities.get(edge["source"]), self.entities.get(edge["target"])
            if src is None or tgt is None:
                continue
            relation = Relation(name, description, chunks, src, tgt)
            self.relations[relation.key] = relation
            if src != tgt:
                self.links[src][relation] = None
                self.links[tgt][relation] = None

    @classmethod
    async def from_storage(cls, graph: BaseGraphStorage) -> Graph:
        return cls(await graph.get_all_nodes(), await graph.get_all_edges())

    @classmethod
    def from_payload(cls, payload: dict) -> Graph:
        nodes = [{"id": entity["name"], "description": entity["description"]} for entity in payload["entities"]]
        edges = [
            {"source": relation["src"], "target": relation["tgt"], "keywords": relation["name"], "description": relation["description"]}
            for relation in payload["relations"]
        ]
        return cls(nodes, edges)

    def payload(self) -> dict:
        return {
            "entities": [{"name": entity.name, "description": entity.description} for entity in self.entities.values()],
            "relations": [
                {"name": relation.name, "description": relation.description, "src": relation.src.name, "tgt": relation.tgt.name}
                for relation in self.relations.values()
            ],
        }

    def entity(self, name: str) -> Entity | None:
        return self.entities.get(name)

    def relation(self, src: str, tgt: str) -> Relation | None:
        src, tgt = sorted((src, tgt))
        return self.relations.get((src, tgt))

    def neighbours(self, item: Item) -> list[Item]:
        if isinstance(item, Entity):
            return list(self.links.get(item, {}))
        if isinstance(item, Relation):
            return list(dict.fromkeys((item.src, item.tgt)))
        return []

    def hops(self, entity: Entity) -> list[Hop]:
        if entity not in self.hop_lists:
            links = self.links.get(entity, {})
            self.hop_lists[entity] = [Hop(relation, relation.tgt if relation.src == entity else relation.src) for relation in links]
        return self.hop_lists[entity]


def unmerge(value: str) -> list[str]:
    parts = (part.strip() for part in value.split(GRAPH_FIELD_SEP))
    return list(dict.fromkeys(part for part in parts if part))


def describe(description: str) -> str:
    return " ".join(unmerge(description))
