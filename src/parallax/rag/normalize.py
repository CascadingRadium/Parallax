"""Cleans up the model's entity-extraction replies before LightRAG parses them.

LightRAG states two limits in its extraction prompt (at most 100 rows and 40 entity rows per reply) and asks for each pair of entities
once, but never checks either. A small model sometimes ignores both and writes a runaway list. `normalize_extraction` enforces them:
it keeps the first rows within the limits and drops a pair that is repeated. It changes nothing else: field counts and mis-prefixed rows
are left to LightRAG, which repairs or drops them. A reply with nothing to fix is returned untouched, byte for byte.

`extraction_func` wraps the LLM function LightRAG uses for its `extract` role. That role also makes other calls (such as summarising
descriptions), so a reply with no extraction rows passes through as it is.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from lightrag.constants import DEFAULT_MAX_EXTRACTION_ENTITIES, DEFAULT_MAX_EXTRACTION_RECORDS
from lightrag.prompt import PROMPTS

TUPLE_DELIMITER = PROMPTS["DEFAULT_TUPLE_DELIMITER"]
COMPLETION_DELIMITER = PROMPTS["DEFAULT_COMPLETION_DELIMITER"]


def _key(name: str) -> str:
    return " ".join(name.split()).casefold()


def _kind(fields: list[str]) -> str | None:
    """ "entity" (4 fields), "relation" (5 fields, whichever prefix it has: LightRAG reads an `entity` row with 5 fields as a relation),
    or None for anything else."""
    head = fields[0].strip()
    if head == "entity" and len(fields) == 4:
        return "entity"
    if head in ("entity", "relation") and len(fields) == 5:
        return "relation"
    return None


def normalize_extraction(
    text: str,
    max_entities: int = DEFAULT_MAX_EXTRACTION_ENTITIES,
    max_rows: int = DEFAULT_MAX_EXTRACTION_RECORDS,
    tuple_delimiter: str = TUPLE_DELIMITER,
    completion_delimiter: str = COMPLETION_DELIMITER,
) -> str:
    """The reply with rows past `max_entities` entity rows or `max_rows` rows dropped, the relations that touch a dropped entity dropped,
    and each repeated pair of entities kept once. The completion marker is added if rows were dropped and it is missing."""
    kept: list[str] = []
    dropped = False
    entities = rows = 0
    dropped_entities: set[str] = set()
    pairs: set[frozenset[str]] = set()
    for line in text.split("\n"):
        fields = line.split(tuple_delimiter)
        kind = _kind(fields) if fields[0].strip() in ("entity", "relation") else None
        if kind is None:
            kept.append(line)
            continue
        if rows >= max_rows:
            dropped = True
            continue
        if kind == "entity":
            if entities >= max_entities:
                dropped_entities.add(_key(fields[1]))
                dropped = True
                continue
            entities += 1
        else:
            source, target = _key(fields[1]), _key(fields[2])
            pair = frozenset((source, target))
            if source in dropped_entities or target in dropped_entities or pair in pairs:
                dropped = True
                continue
            pairs.add(pair)
        rows += 1
        kept.append(line)
    if not dropped:
        return text
    out = "\n".join(kept).rstrip("\n")
    return out if completion_delimiter in out else f"{out}\n{completion_delimiter}"


def extraction_func(llm_func: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
    """`llm_func` for LightRAG's `extract` role: the same call, with the reply normalized."""

    async def func(*args: Any, **kwargs: Any) -> Any:
        reply = await llm_func(*args, **kwargs)
        return normalize_extraction(reply) if isinstance(reply, str) else reply  # a stream passes through

    return func
