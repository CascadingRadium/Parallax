from __future__ import annotations

import heapq
from collections import defaultdict

from parallax.walk.items import Item


class Pool:
    def __init__(self) -> None:
        self.votes: defaultdict[str, dict[Item, float]] = defaultdict(dict)

    def vote(self, item: Item, score: float) -> None:
        if not item.chunks:
            return
        share = score / len(item.chunks)
        for chunk_id in item.chunks:
            self.votes[chunk_id][item] = max(self.votes[chunk_id].get(item, 0.0), share)

    def copy(self) -> Pool:
        pool = Pool()
        for chunk_id, items in self.votes.items():
            pool.votes[chunk_id] = dict(items)
        return pool

    def merge(self, other: Pool) -> None:
        for chunk_id, items in other.votes.items():
            for item, share in items.items():
                self.votes[chunk_id][item] = max(self.votes[chunk_id].get(item, 0.0), share)

    def weight(self, chunk_id: str) -> float:
        return sum(self.votes.get(chunk_id, {}).values())

    def top(self, k: int) -> list[str]:
        return heapq.nlargest(k, self.votes, key=self.weight)

    def __len__(self) -> int:
        return len(self.votes)
