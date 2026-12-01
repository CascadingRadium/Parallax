from __future__ import annotations

from pathlib import Path

import bm25s


class Lexical:
    def __init__(self, texts: list[str]) -> None:
        self.size = len(texts)
        self.retriever = bm25s.BM25()
        if texts:
            self.retriever.index(bm25s.tokenize(texts, stopwords="en", show_progress=False), show_progress=False)

    @classmethod
    def load(cls, folder: Path, size: int) -> Lexical:
        lexical = cls([])
        lexical.size = size
        if size:
            lexical.retriever = bm25s.BM25.load(str(folder), show_progress=False)
        return lexical

    def save(self, folder: Path) -> None:
        if self.size:
            self.retriever.save(str(folder), show_progress=False)

    def ranks(self, query: str, limit: int) -> dict[int, int]:
        if not self.size:
            return {}
        tokens = bm25s.tokenize([query], stopwords="en", return_ids=False, show_progress=False)
        found, scores = self.retriever.retrieve(tokens, k=min(limit, self.size), show_progress=False)
        return {int(index): rank for rank, (index, score) in enumerate(zip(found[0], scores[0], strict=True)) if score > 0}

    def top(self, query: str, limit: int) -> list[int]:
        if not self.size:
            return []
        tokens = bm25s.tokenize([query], stopwords="en", show_progress=False)
        found, scores = self.retriever.retrieve(tokens, k=min(limit, self.size), show_progress=False)
        return [int(index) for index, score in zip(found[0], scores[0], strict=True) if score > 0]

    def scores(self, query: str) -> dict[int, float]:
        if not self.size:
            return {}
        tokens = bm25s.tokenize([query], stopwords="en", show_progress=False)
        found, scores = self.retriever.retrieve(tokens, k=self.size, show_progress=False)
        return {int(index): float(score) for index, score in zip(found[0], scores[0], strict=True)}
