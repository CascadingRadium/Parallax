from __future__ import annotations

from fastapi import HTTPException
from lightrag import LightRAG, QueryParam

from parallax.corpus import Corpus
from parallax.provenance import build_chunk


async def retrieve(question: str, rag: LightRAG, corpus: Corpus) -> dict:
    result = await rag.aquery_data(question, QueryParam(mode="mix", enable_rerank=False))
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
