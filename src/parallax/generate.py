from __future__ import annotations

import json
import re
from collections.abc import Awaitable, Callable

from lightrag.constants import GRAPH_FIELD_SEP

SYSTEM = (
    "You answer questions about a collection of PDF documents using only the context provided. "
    "The context has graph facts (entities and relations) and numbered source passages. "
    "A passage may list tables and equations as JSON, and images labelled Image k, which are attached in that order. "
    "If the context does not contain the answer, say that it does not. "
    "Cite the passages you use as [n], where n is the passage number."
)

TAG = re.compile(r"<(drawing|table|equation)\b[^>]*>(?:\s*</\1>)?", re.I)


def clean(text: str) -> str:
    text = TAG.sub(r"[\1]", text)
    return text.replace(GRAPH_FIELD_SEP, "; ")


def generator_prompt(question: str, retrieval: dict) -> tuple[str, list[str], list[dict]]:
    parts = []

    entities = []
    for entity in retrieval["entities"]:
        entities.append(clean(f"- {entity['entity_name']}: {entity.get('description', '')}"))
    if entities:
        parts.append("Entities:\n" + "\n".join(entities))

    relations = []
    for relation in retrieval["relationships"]:
        relations.append(clean(f"- {relation['src_id']} -- {relation['tgt_id']}: {relation.get('description', '')}"))
    if relations:
        parts.append("Relations:\n" + "\n".join(relations))

    sources = []
    passages = []
    images = []
    for document in retrieval["documents"]:
        name = document["name"]
        for chunk in document["chunks"]:
            pages = sorted({box["page"] for box in chunk["coordinates"]})
            sources.append({"name": name, "chunk_id": chunk["chunk_id"], "pages": pages, "text": chunk["text"]})
            passage = [f"[{len(sources)}] {name}, page {', '.join(str(page) for page in pages)}", clean(chunk["text"])]
            for table in chunk["tables"]:
                passage.append(f"Table: {json.dumps(table, ensure_ascii=False)}")
            for equation in chunk["equations"]:
                passage.append(f"Equation: {json.dumps(equation, ensure_ascii=False)}")
            for image in chunk["images"]:
                images.append(image["image"])
                passage.append(f"Image {len(images)}: {image['caption']}")
            passages.append("\n".join(passage))
    if passages:
        parts.append("Source passages:\n" + "\n\n".join(passages))

    parts.append(f"Question: {question}\nAnswer:")
    return "\n\n".join(parts), images, sources


async def generate(question: str, retrieval: dict, llm: Callable[..., Awaitable[str]]) -> dict:
    prompt, images, sources = generator_prompt(question, retrieval)
    answer = await llm(prompt, system_prompt=SYSTEM, image_inputs=images)
    return {"answer": answer, "sources": sources}
