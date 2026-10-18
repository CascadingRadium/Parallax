"""Retriever: question -> retrieval output (entities, relations, chunks with their PDF pages). No generation.

`Retrieval` is the contract between retrieval and generation: anything that produces one (LightRAG's mix search
today, a multi-hop beam search later) can be answered from by the same `Generator`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from lightrag import QueryParam

from parallax.rag.engine import RagEngine
from parallax.rag.provenance import Evidence, Provenance


@dataclass(frozen=True)
class RetrievedEntity:
    name: str
    type: str = ""
    description: str = ""


@dataclass(frozen=True)
class RetrievedRelation:
    src: str
    tgt: str
    description: str = ""
    keywords: str = ""


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    text: str                       # the chunk text; for a table or image, the model's description of it
    evidence: Evidence              # the PDF, its pages and the chunk kind


@dataclass
class Retrieval:
    question: str
    entities: list[RetrievedEntity] = field(default_factory=list)
    relations: list[RetrievedRelation] = field(default_factory=list)
    chunks: list[RetrievedChunk] = field(default_factory=list)


class LightRagRetriever:
    """LightRAG's own retrieval (entities, relations and chunks by vector and graph search), without its generation."""

    def __init__(self, engine: RagEngine, provenance: Provenance, mode: str = "mix"):
        self.engine = engine
        self.provenance = provenance
        self.mode = mode

    async def retrieve(self, question: str, mode: str | None = None) -> Retrieval:
        rag = self.engine.rag
        assert rag is not None, "start the engine first"
        result = await rag.aquery_data(question, QueryParam(mode=mode or self.mode, enable_rerank=False))
        if result.get("status") == "failure":
            raise RuntimeError(f"retrieval failed: {result.get('message') or 'unknown error'}")
        data = result.get("data") or {}
        chunks = []
        for c in data.get("chunks") or []:
            evidence = self.provenance.evidence_of_chunk(c["chunk_id"]) or Evidence(c.get("file_path", ""), (), c["chunk_id"])
            chunks.append(RetrievedChunk(c["chunk_id"], c.get("content", ""), evidence))
        return Retrieval(
            question,
            [RetrievedEntity(e["entity_name"], e.get("entity_type", ""), e.get("description", "")) for e in data.get("entities") or []],
            [RetrievedRelation(r["src_id"], r["tgt_id"], r.get("description", ""), r.get("keywords", ""))
             for r in data.get("relationships") or []],
            chunks)
