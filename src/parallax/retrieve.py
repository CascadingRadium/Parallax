from __future__ import annotations

from typing import Literal

import numpy as np
from fastapi import HTTPException
from lightrag import LightRAG, QueryParam

from parallax.chunks import normalize
from parallax.corpus import Corpus
from parallax.items import Entity, Relation
from parallax.prepared import Prepared
from parallax.provenance import Provenance, render
from parallax.ranking import rank
from parallax.walker.client import WalkerClient

Mode = Literal["mix", "naive", "walk", "bm25"]
WALK_SEEDS = 3


class Retriever:
    def __init__(self, corpus: Corpus, walker: WalkerClient) -> None:
        self.corpus = corpus
        self.walker = walker

    async def retrieve(self, question: str, rag: LightRAG, prepared: Prepared, mode: Mode, top_k: int) -> dict:
        if mode == "walk":
            return await self.walk(question, rag, prepared, top_k)
        if mode == "bm25":
            return await self.bm25(question, rag, prepared, top_k)
        result = await rag.aquery_data(question, QueryParam(mode=mode, enable_rerank=False, chunk_top_k=top_k))
        if result.get("status") == "failure":
            raise HTTPException(500, result.get("message"))
        data = result["data"]
        keywords = result.get("metadata", {}).get("keywords", {})
        documents = await self.documents(data["chunks"], rag, prepared)
        return {"documents": documents, "entities": data["entities"], "relationships": data["relationships"], "keywords": keywords}

    async def walk(self, question: str, rag: LightRAG, prepared: Prepared, top_k: int) -> dict:
        raw = np.asarray((await rag.embedding_func([question]))[0], dtype=np.float32)
        normalized = normalize(raw)
        vector = normalized if normalized.any() else None
        seeds = await prepared.seeds.search(rag.entities_vdb, question, vector.tolist() if vector is not None else None, WALK_SEEDS)
        walked, events = await self.walker.walk(question, prepared, seeds)
        top = rank(events, prepared.chunks, vector, question, top_k)
        return {
            "documents": await self.documents([{"chunk_id": chunk} for chunk in top], rag, prepared),
            "entities": [entity_row(item) for item, _ in walked if isinstance(item, Entity)],
            "relationships": [relation_row(item) for item, _ in walked if isinstance(item, Relation)],
            "walk": {"seeds": [seed.name for seed in seeds], "items": [{"item": str(item), "p": p} for item, p in walked]},
        }

    async def bm25(self, question: str, rag: LightRAG, prepared: Prepared, top_k: int) -> dict:
        hits = [{"chunk_id": prepared.corpus_ids[index]} for index in prepared.corpus.top(question, top_k)]
        return {"documents": await self.documents(hits, rag, prepared), "entities": [], "relationships": []}

    async def documents(self, hits: list[dict], rag: LightRAG, prepared: Prepared) -> list[dict]:
        grouped: dict[str, list[dict]] = {}
        for hit in hits:
            view = prepared.views.get(hit["chunk_id"]) or await self.view(hit["chunk_id"], rag)
            grouped.setdefault(view["file_path"], []).append(render(view, hit.get("content", view["text"]), self.corpus))
        return [{"name": name, "chunks": chunks} for name, chunks in grouped.items()]

    async def view(self, chunk: str, rag: LightRAG) -> dict:
        return Provenance(self.corpus).view(chunk, await rag.text_chunks.get_by_id(chunk))


def entity_row(entity: Entity) -> dict:
    return {"entity_name": entity.name, "description": entity.description}


def relation_row(relation: Relation) -> dict:
    return {"src_id": relation.src.name, "tgt_id": relation.tgt.name, "keywords": relation.name, "description": relation.description}
