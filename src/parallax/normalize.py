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
    head = fields[0].strip()
    if head == "entity" and len(fields) == 4:
        return "entity"
    if head in ("entity", "relation") and len(fields) == 5:
        return "relation"
    return None


def _normalize_extraction(
    text: str,
    max_entities: int = DEFAULT_MAX_EXTRACTION_ENTITIES,
    max_rows: int = DEFAULT_MAX_EXTRACTION_RECORDS,
    tuple_delimiter: str = TUPLE_DELIMITER,
    completion_delimiter: str = COMPLETION_DELIMITER,
) -> str:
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
    async def func(*args: Any, **kwargs: Any) -> Any:
        reply = await llm_func(*args, **kwargs)
        return _normalize_extraction(reply) if isinstance(reply, str) else reply

    return func
