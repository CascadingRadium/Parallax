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


async def walk_retrieve(question: str, rag: LightRAG, corpus: Corpus, graph: Graph, judge: Judge, top_k: int) -> dict:
    param = QueryParam(mode="hybrid", enable_rerank=False)
    hl_keywords, ll_keywords = await get_keywords_from_query(question, param, rag._build_global_config(), rag.llm_response_cache)
    if not hl_keywords and not ll_keywords:
        ll_keywords = [question]
    entities = []
    if ll_keywords:
        entities = [hit["entity_name"] for hit in await rag.entities_vdb.query(", ".join(ll_keywords), top_k=param.top_k)]
    relations = []
    if hl_keywords:
        relations = [(hit["src_id"], hit["tgt_id"]) for hit in await rag.relationships_vdb.query(", ".join(hl_keywords), top_k=param.top_k)]

    pool = ChunkPool()
    walk = BeamWalk(graph, judge, config.walk_width, config.walk_depth, config.walk_threshold)
    result = await walk.walk(question, entities, relations, pool)
    chunk_ids = pool.top(top_k)
    records = await rag.text_chunks.get_by_ids(chunk_ids)
    hits = [
        {"chunk_id": chunk_id, "content": record["content"], "file_path": record["file_path"]}
        for chunk_id, record in zip(chunk_ids, records, strict=True)
        if record is not None
    ]
    used = [entry.item for entry in result.used]
    paths = [
        {"items": [item.as_list() for item in entry.path], "score": entry.score, "relevance": entry.relevance} for entry in result.used
    ]
    return {
        "documents": await group_chunks(hits, rag, corpus),
        "entities": [{"entity_name": item.name} for item in used if isinstance(item, Entity)],
        "relationships": [{"src_id": item.src, "tgt_id": item.tgt} for item in used if isinstance(item, Relation)],
        "walk": {
            "seeds": len(entities) + len(relations),
            "scored": result.scored,
            "rounds": result.rounds,
            "candidates": result.candidates,
            "pool": len(pool),
            "paths": paths,
        },
    }
