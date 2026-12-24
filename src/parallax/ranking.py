from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence

import numpy as np

from parallax.chunks import ChunkIndex
from parallax.items import Item

CONSTANT = 60
Events = list[tuple[list[Item], float]]


def rrf(
    pool: list[str],
    keys: list[Callable[[str], object]],
    limit: int | None = None,
    *,
    dense_order: Sequence[str] = (),
) -> list[str]:
    ranks = [{chunk: rank for rank, chunk in enumerate(dense_order)}]
    ranks.extend({chunk: rank for rank, chunk in enumerate(sorted(pool, key=key))} for key in keys)
    return sorted(pool, key=lambda chunk: -sum(1 / (CONSTANT + rank[chunk]) for rank in ranks if chunk in rank))[:limit]


def omega(events: Events, index: ChunkIndex) -> dict[str, float]:
    weight: dict[str, float] = defaultdict(float)
    for items, probability in events:
        chunks = list(dict.fromkeys(chunk for item in items for chunk in item.chunks))
        for chunk in chunks:
            if chunk in index.vectors:
                weight[chunk] += probability / len(chunks)
    return weight


def rank(events: Events, index: ChunkIndex, vector: np.ndarray | None, question: str, limit: int) -> list[str]:
    weight = omega(events, index)
    cosine = {}
    if vector is not None:
        for chunk in weight:
            embedding = index.vectors[chunk]
            if embedding.any() and np.isfinite(embedding).all():
                cosine[chunk] = float(embedding @ vector)
    lexical = index.bm25(question)
    keys = [
        lambda chunk: (-round(weight[chunk], 9), -cosine.get(chunk, 0.0)),
        lambda chunk: (-lexical.get(chunk, 0.0), -cosine.get(chunk, 0.0)),
    ]
    return rrf(list(weight), keys, limit, dense_order=sorted(cosine, key=lambda chunk: -cosine[chunk]))
