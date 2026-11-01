from __future__ import annotations

import re
import unicodedata
from collections import defaultdict

from lightrag import LightRAG
from nltk.stem import WordNetLemmatizer

SEPARATORS = re.compile(r"[\s\-_/.,'’]+")
PERCENT = re.compile(r"(\d)\s*percent\b")
MIN_PLURAL_LENGTH = 4
LEMMATIZER = WordNetLemmatizer()


def folded_name(name: str) -> str:
    text = " ".join(unicodedata.normalize("NFKC", name).casefold().split())
    return PERCENT.sub(r"\1%", text)


def group_key(name: str) -> str:
    head, space, last = folded_name(name).rpartition(" ")
    if len(last) >= MIN_PLURAL_LENGTH:
        last = LEMMATIZER.lemmatize(last)
    text = f"{head}{space}{last}"
    return SEPARATORS.sub(" ", text).strip() or text


def plan_merges(names: list[str]) -> list[tuple[list[str], str]]:
    groups = defaultdict(list)
    for name in sorted(names):
        groups[group_key(name)].append(name)

    merges = []
    for group in groups.values():
        if len(group) > 1 or PERCENT.search(group[0].casefold()):
            merges.append((group, min(map(folded_name, group), key=lambda name: (len(name), name))))
    return merges


async def merge_split_entities(rag: LightRAG) -> None:
    for sources, target in plan_merges(await rag.chunk_entity_relation_graph.get_all_labels()):
        await rag.amerge_entities(sources, target)
