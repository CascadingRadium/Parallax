from __future__ import annotations

from typing import Literal

import numpy as np
from fastapi import HTTPException
from lightrag import LightRAG, QueryParam

from parallax.chunks import ChunkIndex
from parallax.corpus import Corpus
from parallax.graph import Graph
from parallax.items import Entity, Relation
from parallax.provenance import build_chunk
from parallax.ranking import rank
from parallax.seeds import SeedSearch
from parallax.walker.client import WalkerClient

Mode = Literal["mix", "naive", "hybrid", "walk"]
WALK_SEEDS = 3


class WalkIndex:
    def __init__(self, graph: Graph, chunks: ChunkIndex) -> None:
        self.graph = graph
        self.chunks = chunks
        self.seeds = SeedSearch(graph)
        self.payload = graph.payload()


class Retriever:
    def __init__(self, corpus: Corpus, walker: WalkerClient) -> None:
        self.corpus = corpus
        self.walker = walker
        self.index: WalkIndex | None = None

    async def retrieve(self, question: str, rag: LightRAG, graph: Graph, mode: Mode, top_k: int) -> dict:
        if mode == "walk":
            return await self.walk(question, rag, graph, top_k)
        result = await rag.aquery_data(question, QueryParam(mode=mode, enable_rerank=False, chunk_top_k=top_k))
        if result.get("status") == "failure":
            raise HTTPException(500, result.get("message"))
        data = result["data"]
        keywords = result.get("metadata", {}).get("keywords", {})
        documents = await self.documents(data["chunks"], rag)
        return {"documents": documents, "entities": data["entities"], "relationships": data["relationships"], "keywords": keywords}

    async def walk(self, question: str, rag: LightRAG, graph: Graph, top_k: int) -> dict:
        index = await self.index_for(rag, graph)
        raw = np.asarray((await rag.embedding_func([question]))[0], dtype=np.float32)
        vector = raw / np.linalg.norm(raw)
        seeds = await index.seeds.search(rag.entities_vdb, question, vector.tolist(), WALK_SEEDS)
        walked = await self.walker.walk(question, graph, index.payload, seeds)
        top = rank(walked, index.chunks, vector, question, top_k)
        hits = [{"chunk_id": chunk, **index.chunks.records[chunk]} for chunk in top]
        return {
            "documents": await self.documents(hits, rag),
            "entities": [entity_row(item) for item, _ in walked if isinstance(item, Entity)],
            "relationships": [relation_row(item) for item, _ in walked if isinstance(item, Relation)],
            "walk": {"seeds": [seed.name for seed in seeds], "items": [{"item": str(item), "p": p} for item, p in walked]},
        }

    async def index_for(self, rag: LightRAG, graph: Graph) -> WalkIndex:
        if self.index is None or self.index.graph is not graph:
            self.index = WalkIndex(graph, await ChunkIndex.load(rag, graph))
        return self.index

    async def documents(self, hits: list[dict], rag: LightRAG) -> list[dict]:
        grouped: dict[str, list[dict]] = {}
        for hit in hits:
            grouped.setdefault(hit["file_path"], []).append(await build_chunk(hit, rag, self.corpus))
        return [{"name": name, "chunks": chunks} for name, chunks in grouped.items()]


def entity_row(entity: Entity) -> dict:
    return {"entity_name": entity.name, "description": entity.description}


def relation_row(relation: Relation) -> dict:
    return {"src_id": relation.src.name, "tgt_id": relation.tgt.name, "keywords": relation.name, "description": relation.description}
