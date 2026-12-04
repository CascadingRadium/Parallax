from __future__ import annotations

import torch

from parallax.graph import Graph
from parallax.items import Entity, Hop, Item
from parallax.ranking import Events
from parallax.walker.model import CrossWalker

WIDTH = 3


class BeamWalk:
    def __init__(self, model: CrossWalker, graph: Graph, question: str, width: int = WIDTH) -> None:
        self.model = model
        self.graph = graph
        self.question = question
        self.width = width
        self.cache: dict[Entity | Hop, torch.Tensor] = {}
        self.events: Events = []

    def vectors(self, keys: list[Entity | Hop]) -> torch.Tensor:
        missing = [key for key in dict.fromkeys(keys) if key not in self.cache]
        if missing:
            self.cache.update(zip(missing, self.model.encode(self.question, [key.text() for key in missing]), strict=True))
        return torch.stack([self.cache[key] for key in keys])

    def moves(self, at: Entity, visited: frozenset[Item]) -> list[Hop]:
        return [hop for hop in self.graph.hops(at) if hop.entity not in visited and hop.relation not in visited]

    def walk(self, seed: Entity, p: float) -> tuple[list[Item], dict[Item, float]]:
        eoe, h0 = self.model.eoe(), self.model.start()
        walked: list[Item] = [seed]
        probability: dict[Item, float] = {seed: p}
        self.events.append(([seed], p))
        live = [(1.0, self.model.step(h0, self.vectors([seed])[0]), seed, frozenset({seed}))]
        while live:
            candidates = []
            for score, h, at, visited in live:
                hops = self.moves(at, visited)
                if not hops:
                    continue
                w = self.vectors(hops)
                z = self.model.logits(h, w)
                if float(self.model.logits(h, eoe[None])[0]) >= float(z.max()):
                    continue
                pz = torch.sigmoid(z).tolist()
                candidates += [(score * pz[j], h, w[j], hops[j], visited, pz[j]) for j in range(len(hops))]
            candidates.sort(key=lambda candidate: -candidate[0])
            live = []
            for score, h, wj, hop, visited, pj in candidates[: self.width]:
                for item in (hop.relation, hop.entity):
                    probability[item] = max(probability.get(item, 0.0), pj)
                walked += [hop.relation, hop.entity]
                self.events.append(([hop.relation, hop.entity], pj))
                live.append((score, self.model.step(h, wj), hop.entity, visited | {hop.relation, hop.entity}))
        return walked, probability

    @torch.no_grad()
    def run(self, seeds: list[Entity]) -> tuple[list[Item], dict[Item, float]]:
        if not seeds:
            return [], {}
        chances = torch.sigmoid(self.model.logits(self.model.start(), self.vectors(seeds))).tolist()
        walked: list[Item] = []
        probability: dict[Item, float] = {}
        for seed, chance in zip(seeds, chances, strict=True):
            items, reached = self.walk(seed, chance)
            walked += items
            for item, p in reached.items():
                probability[item] = max(probability.get(item, 0.0), p)
        return list(dict.fromkeys(walked)), probability
