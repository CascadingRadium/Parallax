"""QA: questions with their gold answers and gold evidence pages, as jsonl.

Gold evidence is the same `Evidence` type the provenance join produces (a PDF and a page, no chunk id),
so "did retrieval reach the gold pages?" is a set comparison.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterator

from parallax.rag.provenance import Evidence, PageRef


@dataclass
class QA:
    id: str
    question: str
    answers: list[str] = field(default_factory=list)          # acceptable answers; empty when hidden
    evidence: list[Evidence] = field(default_factory=list)    # gold (pdf, page) locations; empty when hidden
    meta: dict = field(default_factory=dict)                  # anything dataset-specific (category, domain, ...)

    @property
    def answer(self) -> str | None:
        return self.answers[0] if self.answers else None

    @property
    def documents(self) -> set[str]:
        return {e.document for e in self.evidence}

    @property
    def gold_pages(self) -> set[PageRef]:
        return set().union(*(e.page_refs for e in self.evidence)) if self.evidence else set()

    @property
    def hop_type(self) -> str:
        """single / cross-page / cross-document, derived from the gold pages."""
        pages = self.gold_pages
        if not pages:
            return "unknown"
        if len(self.documents) > 1:
            return "cross-document"
        return "cross-page" if len(pages) > 1 else "single"


def _evidence(e: dict) -> Evidence:
    """Gold evidence in either stored format: {"document", "pages": [...]} or the older {"document", "page": n}."""
    pages = tuple(e["pages"]) if "pages" in e else (int(e["page"]),)
    return Evidence(e["document"], pages, e.get("chunk_id", ""), e.get("kind", ""))


class QASet:
    def __init__(self, qas: list[QA] | None = None, name: str = ""):
        self.qas = qas or []
        self.name = name

    def save(self, path: str | Path) -> None:
        Path(path).write_text("".join(json.dumps(asdict(q)) + "\n" for q in self.qas))

    @classmethod
    def load(cls, path: str | Path, name: str = "") -> "QASet":
        qas = []
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            d["evidence"] = [_evidence(e) for e in d["evidence"]]
            qas.append(QA(**d))
        return cls(qas, name)

    def sample(self, n: int, seed: int = 0, available: set[str] | None = None) -> "QASet":
        """n random questions that have gold evidence (and, if `available` is given, whose gold PDFs are all in it).
        The same seed gives the same sample, so a batch can be reproduced."""
        pool = [q for q in self.qas if q.evidence and (available is None or q.documents <= available)]
        return QASet(random.Random(seed).sample(pool, min(n, len(pool))), self.name)

    def canonicalized(self, canonical: Callable[[str], str]) -> "QASet":
        """The same questions with gold documents renamed through `canonical` (Corpus.canonical), so a gold page in an
        identical copy of a PDF is matched against the copy that was actually indexed."""
        out = []
        for q in self.qas:
            evidence = list(dict.fromkeys(Evidence(canonical(e.document), e.pages, e.chunk_id, e.kind) for e in q.evidence))
            out.append(QA(q.id, q.question, q.answers, evidence, q.meta))
        return QASet(out, self.name)

    def filter(self, pred: Callable[[QA], bool]) -> "QASet":
        return QASet([q for q in self.qas if pred(q)], self.name)

    def by_hop_type(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for q in self.qas:
            out[q.hop_type] = out.get(q.hop_type, 0) + 1
        return out

    def documents(self) -> set[str]:
        return set().union(*(q.documents for q in self.qas)) if self.qas else set()

    def __getitem__(self, i):
        return self.qas[i]

    def __len__(self) -> int:
        return len(self.qas)

    def __iter__(self) -> Iterator[QA]:
        return iter(self.qas)

    def __repr__(self) -> str:
        return f"QASet({self.name!r}, {len(self)} QA)"
