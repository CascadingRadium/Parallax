from __future__ import annotations

import heapq
from collections import defaultdict


class ChunkPool:
    def __init__(self) -> None:
        self.weights: defaultdict[str, float] = defaultdict(float)

    def vote(self, chunk_ids: list[str], relevance: float) -> None:
        chunks = list(dict.fromkeys(chunk_ids))
        if not chunks:
            return
        score = relevance / len(chunks)
        for chunk_id in chunks:
            self.weights[chunk_id] += score

    def copy(self) -> ChunkPool:
        pool = ChunkPool()
        pool.weights.update(self.weights)
        return pool

    def merge(self, other: ChunkPool) -> None:
        for chunk_id, weight in other.weights.items():
            self.weights[chunk_id] += weight

    def weight(self, chunk_id: str) -> float:
        return self.weights.get(chunk_id, 0.0)

    def top(self, k: int) -> list[str]:
        return heapq.nlargest(k, self.weights, key=lambda chunk_id: self.weights[chunk_id])

    def __len__(self) -> int:
        return len(self.weights)
