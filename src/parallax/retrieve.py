from __future__ import annotations

from typing import Literal

from fastapi import HTTPException
from lightrag import LightRAG, QueryParam
from lightrag.operate import get_keywords_from_query

from parallax.config import config
from parallax.corpus import Corpus
from parallax.provenance import build_chunk
from parallax.walk.beam import BeamWalk
from parallax.walk.graph import Graph
from parallax.walk.items import Entity, Relation
from parallax.walk.judge import Judge
from parallax.walk.pool import ChunkPool

Mode = Literal["mix", "naive", "hybrid", "walk"]


async def retrieve(
    question: str,
    rag: LightRAG,
    corpus: Corpus,
    graph: Graph,
    judge: Judge,
    mode: Mode,
    top_k: int,
) -> dict:
    if mode == "walk":
        return await walk_retrieve(question, rag, corpus, graph, judge, top_k)
    param = QueryParam(mode=mode, enable_rerank=False, chunk_top_k=top_k)
    result = await rag.aquery_data(question, param)
    if result.get("status") == "failure":
        raise HTTPException(500, result.get("message"))
    data = result["data"]
    documents = await group_chunks(data["chunks"], rag, corpus)
    return {"documents": documents, "entities": data["entities"], "relationships": data["relationships"]}


async def group_chunks(hits: list[dict], rag: LightRAG, corpus: Corpus) -> list[dict]:
    doc_chunks: dict[str, list[dict]] = {}
    for hit in hits:
        name = hit["file_path"]
        if name not in doc_chunks:
            doc_chunks[name] = []
        doc_chunks[name].append(await build_chunk(hit, rag, corpus))
    return [{"name": name, "chunks": chunks} for name, chunks in doc_chunks.items()]
