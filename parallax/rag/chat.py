"""Chat: asks the knowledge graph questions and returns the answer with the evidence behind it.

Retrieval and generation are LightRAG's (`mix` mode: graph + vector search, answered by the LLM). Every chunk LightRAG put
in the model's context is joined to its PDF pages through `Provenance`, and the entities and relations it used are returned
by name, so each can be looked up further with the Provenance API.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from lightrag import QueryParam

from parallax.rag.engine import RagEngine
from parallax.rag.provenance import Evidence, Provenance, Relation


@dataclass
class Answer:
    text: str
    evidence: list[Evidence] = field(default_factory=list)       # one per chunk in the model's context, with its pdf pages
    entities: list[str] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)

    def format(self) -> str:
        if not self.evidence:
            return self.text
        return self.text + "\n\nSources:\n" + "\n".join(f"  - {e}" for e in self.evidence)


class Chat:
    def __init__(self, engine: RagEngine, provenance: Provenance | None = None, mode: str = "mix", history_turns: int = 4):
        self.engine = engine
        self.provenance = provenance or Provenance.from_settings(engine.settings)
        self.mode = mode
        self.history_turns = history_turns                  # question/answer pairs sent back to the model
        self.history: list[dict] = []

    async def ask(self, question: str) -> Answer:
        rag = self.engine.rag
        assert rag is not None, "start the engine first"
        param = QueryParam(mode=self.mode, enable_rerank=False, conversation_history=self.history[-2 * self.history_turns:])
        result = await rag.aquery_llm(question, param)
        if result.get("status") == "failure":
            raise RuntimeError(f"query failed: {result.get('message') or 'unknown error'}")
        text = (result.get("llm_response") or {}).get("content") or result.get("message") or ""
        data = result.get("data") or {}
        join = self.provenance.join_chunks([c["chunk_id"] for c in data.get("chunks") or []])
        self.history += [{"role": "user", "content": question}, {"role": "assistant", "content": text}]
        return Answer(text, sorted(join.evidence, key=lambda e: (e.document, e.pages, e.kind)),
                      [e["entity_name"] for e in data.get("entities") or []],
                      [(r["src_id"], r["tgt_id"]) for r in data.get("relationships") or []])

    def reset(self) -> None:
        self.history = []
