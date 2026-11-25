from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from parallax.graph import Graph
from parallax.items import Entity, Item, Relation
from parallax.judge import Judge
from parallax.pool import Pool


@dataclass(frozen=True)
class Beam:
    path: tuple[Item, ...]
    answer: str
    score: float
    pool: Pool = field(compare=False)
    done: bool = False

    @property
    def tip(self) -> Item:
        return self.path[-1]

    @property
    def items(self) -> frozenset[Item]:
        return frozenset(self.path)

    def extend(self, items: tuple[Item, ...], answer: str, score: float) -> Beam:
        pool = self.pool.copy()
        for item in items:
            pool.vote(item, sigmoid(score))
        return Beam((*self.path, *items), answer, score, pool)

    def children(self, graph: Graph, limit: int) -> list[Candidate]:
        return [Candidate.of(self, step) for step in steps(graph, self.path, limit)]

    def finish(self) -> Beam:
        return replace(self, done=True)


@dataclass
class Candidate:
    parent: Beam | None
    items: tuple[Item, ...]
    answer: str
    score: float = 0.0
    gain: float = 0.0

    @property
    def item(self) -> Item:
        return self.items[-1]

    @classmethod
    def of(cls, parent: Beam | None, items: tuple[Item, ...]) -> Candidate:
        text = step_text(items)
        return cls(parent, items, text if parent is None else extend(parent.answer, text))

    def rate(self, score: float) -> None:
        self.score = score
        self.gain = relevance(score, None if self.parent is None else self.parent.score)

    @property
    def beam(self) -> Beam:
        if self.parent is None:
            pool = Pool()
            for item in self.items:
                pool.vote(item, sigmoid(self.score))
            return Beam(self.items, self.answer, self.score, pool)
        return self.parent.extend(self.items, self.answer, self.score)


class BeamWalk:
    def __init__(self, graph: Graph, judge: Judge, width: int, depth: int, threshold: float) -> None:
        self.graph = graph
        self.judge = judge
        self.width = width
        self.depth = depth
        self.threshold = threshold

    async def walk(self, question: str, seeds: list[Item]) -> list[Beam]:
        candidates = [Candidate.of(None, (item,)) for item in seeds]
        beams: list[Beam] = []
        for _ in range(2 * self.depth + 1):
            advanced = best(await self.filter(question, candidates))
            parents = {candidate.parent for candidate in advanced}
            finished = [beam.finish() for beam in beams if beam not in parents]
            beams = self.top([candidate.beam for candidate in advanced] + finished)
            if all(beam.done for beam in beams):
                break
            candidates = [child for beam in beams if not beam.done for child in beam.children(self.graph, 2 * self.depth + 1)]
        return beams

    async def filter(self, question: str, candidates: list[Candidate]) -> list[Candidate]:
        if not candidates:
            return []
        scores = await self.judge.scores(question, [candidate.answer for candidate in candidates])
        for candidate, score in zip(candidates, scores, strict=True):
            candidate.rate(score)
        return [candidate for candidate in candidates if candidate.parent is None or candidate.gain >= self.threshold]

    def top(self, beams: list[Beam]) -> list[Beam]:
        unique: dict[frozenset[Item], Beam] = {}
        for beam in sorted(beams, key=lambda beam: beam.score, reverse=True):
            unique.setdefault(beam.items, beam)
        return list(unique.values())[: self.width]


def best(candidates: list[Candidate]) -> list[Candidate]:
    chosen: dict[Beam | Item, Candidate] = {}
    for candidate in sorted(candidates, key=lambda candidate: candidate.score, reverse=True):
        chosen.setdefault(candidate.parent or candidate.item, candidate)
    return list(chosen.values())


def sigmoid(z: float) -> float:
    if z >= 0:
        return 1 / (1 + math.exp(-z))
    e = math.exp(z)
    return e / (1 + e)


def relevance(z_prime: float, z: float | None) -> float:
    gain = 1.0 if z is None else -math.expm1(z - z_prime)
    return sigmoid(z_prime) * gain


def extend(answer: str, addition: str) -> str:
    return f"{answer} {addition}"


def step_text(items: tuple[Item, ...]) -> str:
    return " ".join(item.text() for item in items)


def steps(graph: Graph, path: tuple[Item, ...] | list[Item], limit: int) -> list[tuple[Item, ...]]:
    tip, seen = path[-1], set(path)
    if isinstance(tip, Relation):
        moves = [(entity,) for entity in graph.neighbours(tip) if entity not in seen]
    elif isinstance(tip, Entity):
        moves = []
        for relation in graph.neighbours(tip):
            far = relation.tgt if relation.src == tip else relation.src
            if relation not in seen and far not in seen:
                moves.append((relation, far))
    else:
        moves = []
    return [move for move in moves if len(path) + len(move) <= limit]
