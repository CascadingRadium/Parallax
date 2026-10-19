"""BM25 over the knowledge graph: one index over the entities and one over the relations.

Each row has the id LightRAG gives it in its vector stores (`ent-<md5 of the name>`, `rel-<md5 of the sorted pair>`) and
the same text it embeds (an entity: name and description; a relation: keywords, both endpoints and description). A hit in
BM25, in the vector store and in the graph is therefore the same object, and an id leads straight into `Provenance`.

The indexes are built from LightRAG's `vdb_entities.json` / `vdb_relationships.json`, saved under `Settings.bm25_dir`, and
are rebuilt by the ingest pipeline after every index build. BM25 is lexical: it finds exact words (names, numbers, codes)
that an embedding can blur. LightRAG's own query does not use it; our retrievers do.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import bm25s
import Stemmer

from parallax.config import Settings

_STEMMER = Stemmer.Stemmer("english")


@dataclass(frozen=True)
class EntityHit:
    id: str
    name: str
    score: float


@dataclass(frozen=True)
class RelationHit:
    id: str
    src: str
    tgt: str
    score: float


class _Index:
    """One BM25 index over rows (a dict with an `id` plus whatever else), persisted in a folder."""

    def __init__(self, folder: Path):
        self.folder = folder
        self._bm25: bm25s.BM25 | None = None
        self._rows: list[dict] | None = None
        self._stamp: int | None = None               # rows.json modification time: a rebuild replaces the files under us

    @staticmethod
    def build(folder: Path, rows: list[dict], texts: list[str]) -> int:
        ids = [r["id"] for r in rows]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate ids in {folder.name}: BM25 rows need unique ids")
        tmp = folder.with_name(folder.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        tokens = bm25s.tokenize(texts, stopwords="en", stemmer=_STEMMER, show_progress=False) if texts else None
        if tokens is not None and any(tokens.ids):
            index = bm25s.BM25()
            index.index(tokens, show_progress=False)
            index.save(tmp)
        (tmp / "rows.json").write_text(json.dumps(rows))
        shutil.rmtree(folder, ignore_errors=True)
        tmp.rename(folder)                                          # swap in whole: a search never sees a half-written index
        return len(rows)

    def search(self, query: str, k: int) -> list[tuple[dict, float]]:
        rows_file = self.folder / "rows.json"
        if not rows_file.exists() or k < 1:
            return []
        stamp = rows_file.stat().st_mtime_ns
        if self._rows is None or stamp != self._stamp:
            self._rows = json.loads(rows_file.read_text())
            self._bm25 = bm25s.BM25.load(self.folder) if (self.folder / "params.index.json").exists() else None
            self._stamp = stamp
        if not self._rows or self._bm25 is None:
            return []
        q = bm25s.tokenize(query, stopwords="en", stemmer=_STEMMER, show_progress=False)
        if not any(q.ids):
            return []
        docs, scores = self._bm25.retrieve(q, k=min(k, len(self._rows)), show_progress=False)
        return [(self._rows[int(d)], float(s)) for d, s in zip(docs[0], scores[0]) if s > 0]


class Bm25Indexes:
    def __init__(self, bm25_dir: str | Path):
        self.dir = Path(bm25_dir)
        self._entities = _Index(self.dir / "entities")
        self._relations = _Index(self.dir / "relations")

    @classmethod
    def from_settings(cls, settings: Settings) -> "Bm25Indexes":
        return cls(settings.bm25_dir)

    @staticmethod
    def build(kg_dir: str | Path, bm25_dir: str | Path) -> tuple[int, int]:
        """(Re)build both indexes from the KG's vector stores. Returns (entities, relations) indexed."""
        kg, out = Path(kg_dir), Path(bm25_dir)
        out.mkdir(parents=True, exist_ok=True)
        ents = _rows(kg / "vdb_entities.json")
        rels = _rows(kg / "vdb_relationships.json")
        n_e = _Index.build(out / "entities", [{"id": r["__id__"], "name": r.get("entity_name", "")} for r in ents],
                           [r.get("content", "") for r in ents])
        n_r = _Index.build(out / "relations", [{"id": r["__id__"], "src": r.get("src_id", ""), "tgt": r.get("tgt_id", "")} for r in rels],
                           [r.get("content", "") for r in rels])
        return n_e, n_r

    def exists(self) -> bool:
        return (self.dir / "entities" / "rows.json").exists() and (self.dir / "relations" / "rows.json").exists()

    def search_entities(self, query: str, k: int = 10) -> list[EntityHit]:
        return [EntityHit(r["id"], r["name"], s) for r, s in self._entities.search(query, k)]

    def search_relations(self, query: str, k: int = 10) -> list[RelationHit]:
        return [RelationHit(r["id"], r["src"], r["tgt"], s) for r, s in self._relations.search(query, k)]

    def __repr__(self) -> str:
        return f"Bm25Indexes({self.dir}, {'built' if self.exists() else 'not built'})"


def _rows(path: Path) -> list[dict]:
    return json.loads(path.read_text()).get("data", []) if path.exists() else []
