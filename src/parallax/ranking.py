from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable

import numpy as np

from parallax.chunks import ChunkIndex
from parallax.items import Item

CONSTANT = 60


def rrf(pool: list[str], keys: list[Callable[[str], object]], limit: int | None = None) -> list[str]:
    ranks = [{chunk: rank for rank, chunk in enumerate(sorted(pool, key=key))} for key in keys]
    return sorted(pool, key=lambda chunk: -sum(1 / (CONSTANT + rank[chunk]) for rank in ranks))[:limit]


def rank(walked: list[tuple[Item, float]], index: ChunkIndex, vector: np.ndarray, question: str, limit: int) -> list[str]:
    weight: dict[str, float] = defaultdict(float)
    for item, probability in walked:
        for chunk in item.chunks:
            if chunk in index.vectors:
                weight[chunk] += probability / len(item.chunks)
    cosine = {chunk: float(index.vectors[chunk] @ vector) for chunk in weight}
    lexical = index.bm25(question)
    keys = [
        lambda chunk: -cosine[chunk],
        lambda chunk: (-round(weight[chunk], 9), -cosine[chunk]),
        lambda chunk: (-lexical.get(chunk, 0.0), -cosine[chunk]),
    ]
    return rrf(list(weight), keys, limit)
