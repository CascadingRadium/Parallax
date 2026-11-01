from __future__ import annotations

from fastapi import HTTPException
from lightrag import LightRAG, QueryParam

from parallax.corpus import Corpus
from parallax.provenance import build_chunk


async def retrieve(
    question: str,
    rag: LightRAG,
    corpus: Corpus,
    mode: str = "mix",
    chunk_top_k: int | None = None,
    graph_top_k: int | None = None,
) -> dict:
    param = QueryParam(mode=mode, enable_rerank=False)
    if chunk_top_k is not None:
        param.chunk_top_k = chunk_top_k
    if graph_top_k is not None and mode in ("hybrid", "mix"):
        param.top_k = graph_top_k
    result = await rag.aquery_data(question, param)
    if result.get("status") == "failure":
        raise HTTPException(500, result.get("message"))
    data = result["data"]

    doc_chunks: dict[str, list[dict]] = {}
    for hit in data["chunks"]:
        name = hit["file_path"]
        if name not in doc_chunks:
            doc_chunks[name] = []
        doc_chunks[name].append(await build_chunk(hit, rag, corpus))

    documents = [{"name": name, "chunks": chunks} for name, chunks in doc_chunks.items()]
    return {"documents": documents, "entities": data["entities"], "relationships": data["relationships"]}
