"""Generator: a Retrieval and a question -> prompt -> Qwen -> answer.

The prompt is built here, not by LightRAG: the retrieval output (graph facts, then the numbered source chunks with
their PDF pages) followed by the question. The same Qwen model that indexes and retrieves does the generating.
"""

from __future__ import annotations

from dataclasses import dataclass

from parallax.models.qwen import QwenVLM
from parallax.rag.retriever import Retrieval

SYSTEM = (
    "You answer questions about a collection of PDF documents using only the context provided. "
    "The context has graph facts (entities and relations) and numbered source passages. "
    "If the context does not contain the answer, say that it does not. "
    "Cite the passages you use as [n], where n is the passage number."
)


@dataclass
class Generation:
    answer: str
    prompt: str


class Generator:
    def __init__(self, qwen: QwenVLM, context_tokens: int = 8000, max_new_tokens: int | None = None):
        self.qwen = qwen
        self.context_tokens = context_tokens
        self.max_new_tokens = max_new_tokens

    async def generate(self, retrieval: Retrieval) -> Generation:
        prompt = self.build_prompt(retrieval)
        answer = await self.qwen.agenerate(prompt, system=SYSTEM, max_new_tokens=self.max_new_tokens)
        return Generation(answer, prompt)

    def build_prompt(self, retrieval: Retrieval) -> str:
        """The question after the context. Over the token budget, relations are dropped first, then entities,
        then the last passages."""
        entities = [f"- {e.name}" + (f" ({e.type})" if e.type else "") + f": {e.description}" for e in retrieval.entities]
        relations = [f"- {r.src} -- {r.tgt}: {r.description}" for r in retrieval.relations]
        passages = [f"[{i}] {c.evidence}\n{c.text}" for i, c in enumerate(retrieval.chunks, 1)]
        question = f"Question: {retrieval.question}\nAnswer:"
        while self._tokens(self._render(entities, relations, passages, question)) > self.context_tokens:
            if relations:
                relations.pop()
            elif entities:
                entities.pop()
            elif len(passages) > 1:
                passages.pop()
            else:
                break
        return self._render(entities, relations, passages, question)

    @staticmethod
    def _render(entities: list[str], relations: list[str], passages: list[str], question: str) -> str:
        parts = []
        if entities:
            parts.append("Entities:\n" + "\n".join(entities))
        if relations:
            parts.append("Relations:\n" + "\n".join(relations))
        if passages:
            parts.append("Source passages:\n" + "\n\n".join(passages))
        return "\n\n".join(parts + [question])

    def _tokens(self, text: str) -> int:
        return len(self.qwen.tokenizer.encode(text))
