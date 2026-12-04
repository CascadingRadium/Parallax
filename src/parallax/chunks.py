from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from parallax.lexical import Lexical


def normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True)
    valid = np.isfinite(norms) & (norms > 0)
    return np.divide(matrix, norms, out=np.zeros_like(matrix, dtype=norms.dtype), where=valid)


class ChunkIndex:
    def __init__(self, ids: list[str], matrix: np.ndarray, lexical: Lexical) -> None:
        self.ids = ids
        self.matrix = matrix
        self.lexical = lexical
        self.vectors = dict(zip(ids, matrix, strict=True))

    @classmethod
    def build(cls, ids: list[str], matrix: np.ndarray, texts: list[str]) -> ChunkIndex:
        if len(matrix):
            matrix = normalize(matrix)
        return cls(ids, matrix, Lexical(texts))

    @classmethod
    def load(cls, folder: Path) -> ChunkIndex:
        ids = json.loads((folder / "chunk_ids.json").read_text())
        return cls(ids, np.load(folder / "chunk_vectors.npy"), Lexical.load(folder / "chunk_bm25", len(ids)))

    def save(self, folder: Path) -> None:
        (folder / "chunk_ids.json").write_text(json.dumps(self.ids))
        np.save(folder / "chunk_vectors.npy", self.matrix)
        self.lexical.save(folder / "chunk_bm25")

    def bm25(self, question: str) -> dict[str, float]:
        return {self.ids[index]: score for index, score in self.lexical.scores(question).items()}
