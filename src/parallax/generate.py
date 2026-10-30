from __future__ import annotations

import re

from lightrag import LightRAG
from lightrag.constants import GRAPH_FIELD_SEP

from parallax.corpus import Corpus
from parallax.provenance import build_chunk

SYSTEM = (
    "You answer questions about a collection of PDF documents using only the context provided. "
    "The context has graph facts (entities and relations) and numbered source passages. "
    "If the context does not contain the answer, say that it does not. "
    "Cite the passages you use as [n], where n is the passage number."
)

TAG = re.compile(r"<(drawing|table|equation)\b[^>]*>(?:\s*</\1>)?", re.I)


def clean(text: str) -> str:
    text = TAG.sub(r"[\1]", text)
    return text.replace(GRAPH_FIELD_SEP, "; ")


async def generator_prompt(question: str, data: dict, rag: LightRAG, corpus: Corpus) -> tuple[str, list[dict]]:
    parts = []

    entities = []
    for entity in data["entities"]:
        entities.append(clean(f"- {entity['entity_name']}: {entity.get('description', '')}"))
    if entities:
        parts.append("Entities:\n" + "\n".join(entities))

    relations = []
    for relation in data["relationships"]:
        relations.append(clean(f"- {relation['src_id']} -- {relation['tgt_id']}: {relation.get('description', '')}"))
    if relations:
        parts.append("Relations:\n" + "\n".join(relations))

    sources = []
    passages = []
    for number, hit in enumerate(data["chunks"], 1):
        chunk = await build_chunk(hit, rag, corpus)
        pages = sorted({box["page"] for box in chunk["coordinates"]})
        sources.append({"name": hit["file_path"], "chunk_id": hit["chunk_id"], "pages": pages, "text": hit["content"]})
        passages.append(f"[{number}] {hit['file_path']}, page {', '.join(str(page) for page in pages)}\n{clean(hit['content'])}")
    if passages:
        parts.append("Source passages:\n" + "\n\n".join(passages))

    parts.append(f"Question: {question}\nAnswer:")
    return "\n\n".join(parts), sources
