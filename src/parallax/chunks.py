from __future__ import annotations

import numpy as np
from lightrag import LightRAG

from parallax.graph import Graph
from parallax.lexical import Lexical


class ChunkIndex:
    def __init__(self, vectors: dict[str, np.ndarray], records: dict[str, dict]) -> None:
        self.vectors = vectors
        self.records = records
        self.ids = list(records)
        self.lexical = Lexical([records[chunk]["content"] for chunk in self.ids])

    @classmethod
    async def load(cls, rag: LightRAG, graph: Graph) -> ChunkIndex:
        cited = {chunk for item in [*graph.entities.values(), *graph.relations.values()] for chunk in item.chunks}
        storage = await rag.chunks_vdb.client_storage
        matrix = np.asarray(storage["matrix"], dtype=np.float32)
        vectors = {}
        if len(matrix):
            matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
            vectors = {row["__id__"]: vector for row, vector in zip(storage["data"], matrix, strict=True) if row["__id__"] in cited}
        ids = list(vectors)
        records = {chunk: record for chunk, record in zip(ids, await rag.text_chunks.get_by_ids(ids), strict=True) if record}
        return cls({chunk: vectors[chunk] for chunk in records}, records)

    def bm25(self, question: str) -> dict[str, float]:
        return {self.ids[index]: score for index, score in self.lexical.scores(question).items()}
