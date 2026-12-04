from __future__ import annotations

import hashlib
import json
import logging
import shutil
from pathlib import Path

import numpy as np
from lightrag import LightRAG

from parallax.chunks import ChunkIndex
from parallax.corpus import Corpus
from parallax.graph import Graph
from parallax.lexical import Lexical
from parallax.provenance import Provenance
from parallax.seeds import SeedSearch

FOLDER = "parallax"
FORMAT = 3
VIEW_ERRORS = (OSError, KeyError, IndexError, ValueError)

log = logging.getLogger(__name__)


class Prepared:
    def __init__(self, graph: Graph, chunks: ChunkIndex, seeds: SeedSearch, views: dict[str, dict], corpus: Lexical, stamp: dict) -> None:
        self.graph = graph
        self.chunks = chunks
        self.seeds = seeds
        self.views = views
        self.corpus = corpus
        self.corpus_ids = list(views)
        self.stamp = stamp
        self.payload = graph.payload()
        self.version = stamp["version"]

    @classmethod
    def empty(cls) -> Prepared:
        graph = Graph([], [])
        stamp = {"format": FORMAT, "version": version_of(graph.payload()), "chunks": []}
        return cls(graph, ChunkIndex([], np.zeros((0, 0), dtype=np.float32), Lexical([])), SeedSearch.build(graph), {}, Lexical([]), stamp)

    @classmethod
    async def open(cls, rag: LightRAG, corpus: Corpus, graph: Graph) -> Prepared:
        folder = Path(rag.working_dir) / FOLDER
        storage = await rag.chunks_vdb.client_storage
        ids = [row["__id__"] for row in storage["data"]]
        matrix = np.array(storage["matrix"], dtype=np.float32)
        stamp = {"format": FORMAT, "version": version_of(graph.payload()), "chunks": sorted(ids)}
        manifest = folder / "manifest.json"
        try:
            if manifest.is_file() and json.loads(manifest.read_text()) == stamp:
                return cls.load(folder, graph, stamp)
        except (OSError, EOFError, ValueError, KeyError, TypeError):
            log.warning("rebuilding unreadable prepared index at %s", folder, exc_info=True)
        prepared = await cls.build(rag, corpus, graph, ids, matrix, stamp)
        prepared.save(folder)
        return prepared

    @classmethod
    async def build(cls, rag: LightRAG, corpus: Corpus, graph: Graph, ids: list[str], matrix: np.ndarray, stamp: dict) -> Prepared:
        records = await rag.text_chunks.get_by_ids(ids)
        provenance = Provenance(corpus)
        views = {}
        for chunk, record in zip(ids, records, strict=True):
            if record:
                try:
                    views[chunk] = provenance.view(chunk, record)
                except VIEW_ERRORS:
                    log.warning("no precomputed view for chunk %s", chunk, exc_info=True)
        cited = {chunk for item in [*graph.entities.values(), *graph.relations.values()] for chunk in item.chunks}
        keep = [index for index, (chunk, record) in enumerate(zip(ids, records, strict=True)) if chunk in cited and record]
        chunks = ChunkIndex.build([ids[index] for index in keep], matrix[keep], [records[index]["content"] for index in keep])
        corpus = Lexical([view["text"] for view in views.values()])
        return cls(graph, chunks, SeedSearch.build(graph), views, corpus, stamp)

    @classmethod
    def load(cls, folder: Path, graph: Graph, stamp: dict) -> Prepared:
        views = json.loads((folder / "views.json").read_text())
        corpus = Lexical.load(folder / "corpus_bm25", len(views))
        return cls(graph, ChunkIndex.load(folder), SeedSearch.load(folder, graph), views, corpus, stamp)

    def save(self, folder: Path) -> None:
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        (folder / "graph.json").write_text(json.dumps(self.payload, ensure_ascii=False))
        (folder / "views.json").write_text(json.dumps(self.views, ensure_ascii=False))
        self.chunks.save(folder)
        self.seeds.save(folder)
        self.corpus.save(folder / "corpus_bm25")
        (folder / "manifest.json").write_text(json.dumps(self.stamp))


def version_of(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()
