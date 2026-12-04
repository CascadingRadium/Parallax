"""Experimental evidence chunks over Feature records; not wired into LightRAG ingestion.

Both strategies accept Features and return EvidenceChunks. Budgets count words,
not model tokens. Visuals remain atomic and text has no overlap.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from parallax.parsing.feature_store import Feature


@dataclass(frozen=True)
class EvidenceChunk:
    id: str
    document: str
    kind: str
    text: str
    source_ids: tuple[str, ...]
    pages: tuple[int, ...]
    positions: tuple[tuple[int, tuple[float, ...]], ...]
    section: tuple[str, ...]
    image: str = ""
    rows: tuple[tuple[str, ...], ...] | None = None
    context_ids: tuple[str, ...] = ()
    context: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def split_text(text: str, max_words: int) -> list[str]:
    """Prefer paragraph/sentence boundaries; retain every whitespace-delimited word."""
    if max_words < 1:
        raise ValueError("max_words must be positive")
    out, pending = [], []
    for sentence in re.split(r"(?<=[.!?])\s+|\n\s*\n", text.strip()):
        words = sentence.split()
        if pending and len(pending) + len(words) > max_words:
            out.append(" ".join(pending))
            pending = []
        while len(words) > max_words:
            out.append(" ".join(words[:max_words]))
            words = words[max_words:]
        pending.extend(words)
    if pending:
        out.append(" ".join(pending))
    return out


def chunk_features(features: list[Feature], *, target_words: int = 300, max_words: int = 500) -> list[EvidenceChunk]:
    """Original preview strategy: group text within the same page set and section."""
    return _chunk_features(features, target_words=target_words, max_words=max_words, preserve_boundaries=True)


def chunk_features_integrity(features: list[Feature], *, target_words: int = 800, max_words: int = 1200) -> list[EvidenceChunk]:
    """Alternative: keep visuals whole and allow larger text across pages/sections.

    Same input/output contract as chunk_features; swap the function at the caller.
    Table superscript recovery is separate preprocessing, not part of either chunker.
    """
    return _chunk_features(features, target_words=target_words, max_words=max_words, preserve_boundaries=False)


def _chunk_features(features: list[Feature], *, target_words: int, max_words: int, preserve_boundaries: bool) -> list[EvidenceChunk]:
    """Keep target evidence separate from explicitly referring text used as context.

    Figure/table context is limited to one matching text feature on the same page
    and in the same section. It is not incorporated into the target's source IDs.
    Large tables are intentionally atomic in this preview, even over budget.
    """
    if not 0 < target_words <= max_words:
        raise ValueError("require 0 < target_words <= max_words")
    out: list[EvidenceChunk] = []
    group: list[Feature] = []
    texts: list[str] = []

    def section(f):
        return (*f.parents, f.heading) if f.heading else f.parents

    def emit(items, parts):
        f = items[0]
        sections = [section(x) for x in items]
        common_section = []
        for level in zip(*sections, strict=False):
            if len(set(level)) != 1:
                break
            common_section.append(level[0])
        context_items = []
        if f.type in ("image", "table"):
            label = re.match(r"(Figure|Table)\s+(\d+)\b", f.text, re.I)
            if label:
                reference = re.compile(rf"\b{label[1]}\s+{label[2]}\b", re.I)
                context_items = [
                    x
                    for x in features
                    if x.type == "text" and x.pdf == f.pdf and x.pages == f.pages and section(x) == section(f) and reference.search(x.text)
                ][:1]
        context = "\n\n".join(" ".join(x.text.split()[:150]) for x in context_items)
        out.append(
            EvidenceChunk(
                id=f"{f.pdf}:chunk:{len(out) + 1:06d}",
                document=f.pdf,
                kind=f.type,
                text="\n\n".join(parts),
                source_ids=tuple(dict.fromkeys(x.id for x in items)),
                pages=tuple(sorted({p for x in items for p in x.pages})),
                positions=tuple(dict.fromkeys(p for x in items for p in x.positions)),
                section=tuple(common_section),
                image=f.image,
                rows=f.rows,
                context_ids=tuple(x.id for x in context_items),
                context=context,
            )
        )

    def flush():
        if group:
            emit(group, texts)
            group.clear()
            texts.clear()

    for feature in features:
        if feature.type != "text":
            flush()
            emit([feature], [feature.text or feature.latex])
            continue
        for part in split_text(feature.text, max_words):
            size = sum(len(t.split()) for t in texts)
            if group and (
                group[0].pdf != feature.pdf
                or (preserve_boundaries and (group[0].pages, section(group[0])) != (feature.pages, section(feature)))
                or size >= target_words
                or size + len(part.split()) > max_words
            ):
                flush()
            group.append(feature)
            texts.append(part)
    flush()
    return out
