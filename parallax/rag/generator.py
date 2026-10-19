"""Generator: a Retrieval and a question -> prompt -> the LLM (Qwen on vLLM) -> answer.

The prompt is built here, not by LightRAG: the retrieval output (graph facts, then the numbered source chunks with
their PDF pages) followed by the question. The same model that indexes and retrieves does the generating.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from lightrag.constants import GRAPH_FIELD_SEP

from parallax.models.llm import LlmClient
from parallax.rag.retriever import Retrieval

SYSTEM = (
    "You answer questions about a collection of PDF documents using only the context provided. "
    "The context has graph facts (entities and relations) and numbered source passages. "
    "If the context does not contain the answer, say that it does not. "
    "Cite the passages you use as [n], where n is the passage number."
)


_PLACEHOLDER = re.compile(r"<(drawing|table|equation)\b[^>]*>(?:\s*</\1>)?", re.I)


def clean(text: str) -> str:
    """LightRAG's context markup made readable: merged descriptions are joined with `<SEP>`, and tables, drawings and
    equations appear in chunk text as `<drawing id=... path=...>` tags that mean nothing to the model."""
    text = _PLACEHOLDER.sub(lambda m: f"[{m.group(1).lower()}]", text)
    return text.replace(GRAPH_FIELD_SEP, "; ")


@dataclass
class Generation:
    answer: str
    prompt: str


class Generator:
    def __init__(self, llm: LlmClient, context_tokens: int = 8000, max_new_tokens: int | None = None):
        self.llm = llm
        self.context_tokens = context_tokens
        self.max_new_tokens = max_new_tokens

    async def generate(self, retrieval: Retrieval) -> Generation:
        prompt = self.build_prompt(retrieval)
        answer = await self.llm.agenerate(prompt, system=SYSTEM, max_new_tokens=self.max_new_tokens)
        return Generation(answer, prompt)

    def build_prompt(self, retrieval: Retrieval) -> str:
        """The question after the context. Over the token budget, relations are dropped first, then entities,
        then the last passages."""
        entities = [clean(f"- {e.name}" + (f" ({e.type})" if e.type else "") + f": {e.description}") for e in retrieval.entities]
        relations = [clean(f"- {r.src} -- {r.tgt}: {r.description}") for r in retrieval.relations]
        passages = [f"[{i}] {c.evidence}\n{clean(c.text)}" for i, c in enumerate(retrieval.chunks, 1)]
        question = f"Question: {retrieval.question}\nAnswer:"
        cost = lambda items: [self._tokens(x) + 1 for x in items]            # +1 for the newline that joins items
        sizes = {"e": cost(entities), "r": cost(relations), "p": cost(passages)}
        total = self._tokens(self._render([], [], [], question) + "Entities:\nRelations:\nSource passages:\n") + sum(map(sum, sizes.values()))
        while total > self.context_tokens:                                   # one pass: no re-tokenizing the whole prompt
            if relations:
                relations.pop()
                total -= sizes["r"].pop()
            elif entities:
                entities.pop()
                total -= sizes["e"].pop()
            elif len(passages) > 1:
                passages.pop()
                total -= sizes["p"].pop()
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
        return len(self.llm.tokenizer.encode(text))
