from __future__ import annotations

import asyncio
import io
import json
import tarfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from lightrag.constants import GRAPH_FIELD_SEP as SEP
from torch import nn

import parallax.app as app_module
import parallax.config as config_module
import parallax.rag as rag_module
import parallax.walker.model as model_module
import parallax.walker.service as service_module
from parallax.backup import backup_name, read_chunks, unpack_backup, write_backup
from parallax.chunks import ChunkIndex
from parallax.cleanup import folded_name, group_key, merge_split_entities, plan_merges
from parallax.config import Config
from parallax.corpus import Corpus
from parallax.generate import clean, generate, generator_prompt
from parallax.graph import Graph, describe, unmerge
from parallax.ingest import IngestQueue
from parallax.items import Entity, Hop, Relation
from parallax.layout import IMAGES_DIR, chunk_text, dump_layout, parse_layout, read_layout_tar
from parallax.lexical import Lexical
from parallax.live import LiveIndex
from parallax.prepared import FOLDER, Prepared
from parallax.provenance import Provenance, read_sidecar, render
from parallax.ranking import omega, rank, rrf
from parallax.retrieve import Retriever
from parallax.seeds import SeedSearch
from parallax.walker.beam import BeamWalk
from parallax.walker.client import WalkerClient
from parallax.walker.model import CrossWalker

from . import ENV, SCRATCH

NODES = [
    {"id": "apple", "description": f"a red fruit{SEP}grows on trees", "source_id": f"c1{SEP}c2"},
    {"id": "banana", "description": "a yellow fruit", "source_id": "c2"},
    {"id": "cherry", "description": None, "source_id": None},
    {"id": "date"},
]
EDGES = [
    {"source": "banana", "target": "apple", "keywords": "fruit", "description": "both fruit", "source_id": "c3"},
    {"source": "banana", "target": "cherry", "keywords": "colour", "description": "different colours", "source_id": f"c3{SEP}c4"},
    {"source": "apple", "target": "date", "keywords": "sweet", "description": "both sweet"},
    {"source": "apple", "target": "apple", "keywords": "self", "description": "loop"},
    {"source": "apple", "target": "missing", "keywords": "x", "description": "dangling"},
]


def region(layout: int, kind: str = "text", **fields) -> dict:
    row = {"layout": layout, "page_idx": 0, "bbox": [0.0, 0.0, 1.0, 1.0], "page_size": [10.0, 10.0], "img_path": "", "type": kind}
    if kind in ("text", "equation"):
        row["text"] = fields.pop("text", f"row {layout}")
    if kind == "equation":
        row["text_format"] = "latex"
    return row | fields


def jsonl(rows: list[dict]) -> bytes:
    return b"".join(json.dumps(row).encode() + b"\n" for row in rows)


def tar_bytes(entries: list[tuple[str, bytes | None]], symlink: str | None = None) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:") as tar:
        for name, data in entries:
            info = tarfile.TarInfo(name)
            if data is None:
                info.type = tarfile.DIRTYPE
                tar.addfile(info)
            else:
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        if symlink:
            info = tarfile.TarInfo(symlink)
            info.type = tarfile.SYMTYPE
            info.linkname = "target"
            tar.addfile(info)
    return buffer.getvalue()


class Store:
    def __init__(self) -> None:
        self.dropped = 0
        self.flushed = 0

    async def drop(self) -> None:
        self.dropped += 1

    async def index_done_callback(self) -> None:
        self.flushed += 1


class FakeKG(Store):
    def __init__(self, nodes=(), edges=(), labels=()) -> None:
        super().__init__()
        self.nodes, self.edges, self.labels = list(nodes), list(edges), list(labels)

    async def get_all_nodes(self) -> list[dict]:
        return list(self.nodes)

    async def get_all_edges(self) -> list[dict]:
        return list(self.edges)

    async def get_all_labels(self) -> list[str]:
        return list(self.labels)


class FakeStatus(Store):
    def __init__(self) -> None:
        super().__init__()
        self.counts: dict[str, int] = {}
        self.names: set[str] = set()

    async def get_status_counts(self) -> dict[str, int]:
        return dict(self.counts)

    async def get_doc_by_file_basename(self, name: str) -> bool:
        return name in self.names


class FakeChunks(Store):
    def __init__(self, records: dict | None = None) -> None:
        super().__init__()
        self.records = records or {}

    async def get_by_id(self, chunk: str) -> dict | None:
        return self.records.get(chunk)

    async def get_by_ids(self, chunks: list[str]) -> list[dict | None]:
        return [self.records.get(chunk) for chunk in chunks]


class FakeVDB(Store):
    def __init__(self, hits=(), storage: dict | None = None) -> None:
        super().__init__()
        self.hits = list(hits)
        self.storage = storage or {"data": [], "matrix": np.zeros((0, 2), dtype=np.float32)}
        self.queries: list[tuple] = []

    async def query(self, question: str, top_k: int, query_embedding=None) -> list[dict]:
        self.queries.append((question, top_k, query_embedding))
        return list(self.hits)

    @property
    def client_storage(self):
        async def get() -> dict:
            return self.storage

        return get()


class FakeRAG:
    instances: list[FakeRAG] = []

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs
        self.working_dir = kwargs.get("working_dir", str(SCRATCH / "index"))
        self.addon_params: dict = {}
        self.llm_response_cache = Store()
        self.text_chunks = FakeChunks()
        self.full_docs = Store()
        self.full_entities = Store()
        self.full_relations = Store()
        self.entity_chunks = Store()
        self.relation_chunks = Store()
        self.entities_vdb = FakeVDB()
        self.relationships_vdb = FakeVDB()
        self.chunks_vdb = FakeVDB()
        self.chunk_entity_relation_graph = FakeKG(NODES, EDGES)
        self.doc_status = FakeStatus()
        self.gate = threading.Event()
        self.gate.set()
        self.fail = False
        self.processed = 0
        self.enqueued: list[tuple] = []
        self.merged: list[tuple] = []
        self.result: dict = {"data": {"chunks": [], "entities": [], "relationships": []}, "metadata": {"keywords": {"low_level": ["k"]}}}
        FakeRAG.instances.append(self)

    async def initialize_storages(self) -> None:
        return None

    async def finalize_storages(self) -> None:
        return None

    async def apipeline_process_enqueue_documents(self) -> None:
        while not self.gate.is_set():
            await asyncio.sleep(0.001)
        self.processed += 1
        if self.fail:
            self.fail = False
            raise RuntimeError("ingest broke")

    async def apipeline_enqueue_documents(self, text, **kwargs) -> None:
        self.enqueued.append((text, kwargs))

    async def aquery_data(self, question, param) -> dict:
        return self.result

    async def amerge_entities(self, sources, target) -> None:
        self.merged.append((sources, target))

    async def embedding_func(self, texts: list[str]) -> np.ndarray:
        return np.array([[3.0, 4.0]] * len(texts), dtype=np.float32)


class FakeEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=4)
        self.weight = nn.Parameter(torch.ones(1))

    def forward(self, input_ids: torch.Tensor) -> SimpleNamespace:
        n = input_ids.shape[0]
        return SimpleNamespace(last_hidden_state=torch.arange(n * 8, dtype=torch.float32).reshape(n, 2, 4) * self.weight)


class FakeBatch(dict):
    def to(self, device) -> FakeBatch:
        return FakeBatch({key: value.to(device) for key, value in self.items()})


class FakeTokenizer:
    def __call__(self, questions, texts, **kwargs) -> FakeBatch:
        return FakeBatch({"input_ids": torch.zeros(len(texts), 2, dtype=torch.long)})


class ScoreModel:
    def __init__(self, scores: dict[str, float]) -> None:
        self.scores = scores
        self.encoded: list[list[str]] = []

    def encode(self, question: str, texts: list[str]) -> torch.Tensor:
        self.encoded.append(list(texts))
        return torch.tensor([[self.scores.get(text, -1.0)] for text in texts])

    def start(self) -> torch.Tensor:
        return torch.tensor([1.0])

    def step(self, h: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return h

    def logits(self, h: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return w @ h

    def eoe(self) -> torch.Tensor:
        return torch.tensor([0.0])


@pytest.fixture
def graph() -> Graph:
    return Graph(NODES, EDGES)


def test_items(graph):
    apple, banana = graph.entity("apple"), graph.entity("banana")
    relation = graph.relation("apple", "banana")
    assert apple.text() == "apple: a red fruit grows on trees" and str(apple) == "apple" and repr(apple) == "Entity('apple')"
    assert apple == Entity("apple", "", []) and apple != "apple" and hash(apple) == hash(Entity("apple", "", []))
    assert relation.text() == "apple -- banana (fruit): both fruit" and repr(relation) == "Relation('apple', 'banana')"
    assert relation.key == ("apple", "banana") and relation == Relation("x", "", [], banana, apple) and relation != apple
    hop = Hop(relation, banana)
    assert hop.text() == f"{relation.text()} {banana.text()}" and hop == Hop(relation, banana) and hop != relation
    assert hash(hop) == hash(Hop(relation, banana))


def test_graph(graph):
    assert list(graph.entities) == ["apple", "banana", "cherry", "date"]
    assert graph.entity("apple").chunks == ["c1", "c2"] and graph.entity("cherry").description == ""
    assert list(graph.relations) == [("apple", "banana"), ("banana", "cherry"), ("apple", "date"), ("apple", "apple")]
    apple = graph.entity("apple")
    assert graph.neighbours(apple) == [graph.relation("banana", "apple"), graph.relation("apple", "date")]
    assert graph.neighbours(graph.relation("apple", "banana")) == [apple, graph.entity("banana")]
    assert graph.neighbours(Hop(graph.relation("apple", "banana"), apple)) == []
    assert graph.relation("x", "y") is None and graph.entity("x") is None
    assert [hop.entity.name for hop in graph.hops(apple)] == ["banana", "date"] and graph.hops(Entity("x", "", [])) == []
    copy = Graph.from_payload(graph.payload())
    assert [entity.text() for entity in copy.entities.values()] == [entity.text() for entity in graph.entities.values()]
    assert [relation.text() for relation in copy.relations.values()] == [relation.text() for relation in graph.relations.values()]
    assert [hop.text() for hop in copy.hops(copy.entity("banana"))] == [hop.text() for hop in graph.hops(graph.entity("banana"))]
    assert unmerge(f" a {SEP}b{SEP}a{SEP} ") == ["a", "b"] and describe(f"x{SEP}y") == "x y"


async def test_graph_from_storage():
    loaded = await Graph.from_storage(FakeKG(NODES, EDGES))
    assert list(loaded.entities) == ["apple", "banana", "cherry", "date"]


async def test_live_index(tmp_path):
    rag = FakeRAG(working_dir=str(tmp_path / "index"))
    rag.chunk_entity_relation_graph.nodes = NODES[:1]
    rag.chunk_entity_relation_graph.edges = []
    rag.doc_status.counts = {"processed": 1}
    uploads = []

    def handler(request: httpx.Request) -> httpx.Response:
        uploads.append(request.url.path)
        return httpx.Response(204 if len(uploads) == 1 else 500)

    live = LiveIndex(lambda: rag, Corpus(tmp_path / "corpus"), WalkerClient("http://walker", httpx.MockTransport(handler)), 0)
    assert live.current.graph.entities == {} and live.folder() == tmp_path / "index" / FOLDER
    await live.refresh()
    assert list(live.current.graph.entities) == ["apple"] and uploads == [f"/graphs/{live.current.version}"]
    assert (live.folder() / "manifest.json").is_file()
    assert await live.tick() is False
    rag.chunk_entity_relation_graph.nodes = NODES
    rag.chunk_entity_relation_graph.edges = EDGES
    rag.doc_status.counts = {"processed": 2}
    assert await live.tick() is True and len(live.current.graph.entities) == 4 and len(uploads) == 2

    calls = []

    async def tick() -> bool:
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("refresh broke")
        if len(calls) == 2:
            return True
        raise asyncio.CancelledError

    live.tick = tick
    with pytest.raises(asyncio.CancelledError):
        await live.watch()
    assert len(calls) == 3


def test_config(monkeypatch):
    config = Config.from_env(ENV)
    assert config.encoder_dim == 2 and config.graph_refresh_seconds == 0.01 and config.walker_endpoint == "http://walker"
    with pytest.raises(KeyError, match="WALKER_ENDPOINT"):
        Config.from_env({**ENV, "WALKER_ENDPOINT": ""})
    config_module.load.cache_clear()
    assert config_module.config == config
    with pytest.raises(AttributeError):
        config_module.__getattr__("missing")


def test_corpus(tmp_path):
    corpus = Corpus(tmp_path / "corpus")
    corpus.add("a.pdf", b"%PDF")
    corpus.add_layout("a.pdf", b"{}\n", {f"{IMAGES_DIR}/x.png": b"png"})
    assert (corpus.root / "a.pdf").read_bytes() == b"%PDF"
    assert (corpus.layout_dir("a.pdf") / IMAGES_DIR / "x.png").read_bytes() == b"png"
    assert corpus.sidecar_dir("a.pdf").name == "a.pdf.parsed"
    corpus.clear()
    assert list(corpus.root.iterdir()) == []


def test_backup(tmp_path):
    assert backup_name().startswith("parallax-") and backup_name().endswith(".tar")
    (tmp_path / "corpus").mkdir()
    (tmp_path / "corpus" / "a.pdf").write_bytes(b"pdf")
    (tmp_path / "index").mkdir()
    buffer = io.BytesIO()
    write_backup(buffer, tmp_path / "corpus", tmp_path / "index")
    buffer.seek(0)
    assert b"".join(read_chunks(io.BytesIO(buffer.getvalue()))) == buffer.getvalue()
    unpack_backup(buffer, tmp_path / "out")
    assert (tmp_path / "out" / "data" / "a.pdf").read_bytes() == b"pdf"
    with pytest.raises(ValueError, match="not a tar"):
        unpack_backup(io.BytesIO(b"junk" * 200), tmp_path / "junk")
    (tmp_path / "bad").mkdir()
    with pytest.raises(ValueError, match="expected exactly"):
        unpack_backup(io.BytesIO(tar_bytes([("data", None)])), tmp_path / "bad")


def test_layout():
    rows = [
        region(0),
        region(1, "table", ocr_text=" cells ", table_caption="cap", table_footnote="note"),
        region(2, "image", img_path=f"{IMAGES_DIR}/a.png", img_caption="figure"),
        region(3, "equation", text="x=1"),
        region(4, text="  "),
        region(5, "image", img_path=f"{IMAGES_DIR}/b.png"),
    ]
    parsed = parse_layout(io.BytesIO(jsonl(rows)))
    assert [chunk_text(row) for row in parsed] == ["row 0", "cells cap note", "figure", "x=1", "", ""]
    assert parse_layout(io.BytesIO(dump_layout(parsed))) == parsed
    with pytest.raises(ValueError, match="no layout rows"):
        parse_layout(io.BytesIO(b""))
    images = [(IMAGES_DIR, None), (f"{IMAGES_DIR}/a.png", b"a"), (f"{IMAGES_DIR}/b.png", b"b")]
    kept, files = read_layout_tar(io.BytesIO(tar_bytes([(".", None), ("rows.jsonl", jsonl(rows)), *images])))
    assert [row.layout for row in kept] == [0, 1, 2, 3] and files == {f"{IMAGES_DIR}/a.png": b"a"}
    cases = {
        "unexpected folder": tar_bytes([("other", None)]),
        "is not a regular file": tar_bytes([], symlink="link"),
        "more than one jsonl": tar_bytes([("a.jsonl", jsonl(rows[:1])), ("b.jsonl", jsonl(rows[:1]))]),
        "unexpected entry": tar_bytes([("notes.txt", b"x")]),
        "not a tar file": b"junk" * 200,
        "no jsonl file": tar_bytes([(IMAGES_DIR, None)]),
        "images missing": tar_bytes([("rows.jsonl", jsonl(rows))]),
        "no row has any text": tar_bytes([("rows.jsonl", jsonl([region(0, text="")]))]),
    }
    for message, data in cases.items():
        with pytest.raises(ValueError, match=message):
            read_layout_tar(io.BytesIO(data))


async def test_cleanup():
    assert folded_name("  Ten  PERCENT ") == "ten percent" and folded_name("10 percent") == "10%"
    assert group_key("Red Apples") == "red apple" and group_key("ox") == "ox"
    assert plan_merges(["Apples", "apple", "pear", "5 percent"]) == [(["5 percent"], "5%"), (["Apples", "apple"], "apple")]
    rag = FakeRAG()
    rag.chunk_entity_relation_graph.labels = ["Pears", "pear"]
    await merge_split_entities(rag)
    assert rag.merged == [(["Pears", "pear"], "pear")]


async def test_generate():
    retrieval = {
        "entities": [{"entity_name": "apple", "description": f"red{SEP}fruit"}, {"entity_name": "pear"}],
        "relationships": [{"src_id": "a", "tgt_id": "b", "description": "<table id=1></table> rel"}, {"src_id": "c", "tgt_id": "d"}],
        "documents": [
            {
                "name": "a.pdf",
                "chunks": [
                    {
                        "chunk_id": "c1",
                        "text": "<drawing x>",
                        "coordinates": [{"page": 2}, {"page": 1}],
                        "tables": [{"content": "t"}],
                        "equations": [{"latex": "x"}],
                        "images": [{"image": "b64", "caption": "cap"}],
                    }
                ],
            }
        ],
    }
    prompt, images, sources = generator_prompt("why?", retrieval)
    assert "Entities:\n- apple: red; fruit\n- pear: " in prompt and "[table] rel" in prompt and "[1] a.pdf, page 1, 2\n[drawing]" in prompt
    assert images == ["b64"] and sources == [{"name": "a.pdf", "chunk_id": "c1", "pages": [1, 2], "text": "<drawing x>"}]
    assert generator_prompt("q", {"entities": [], "relationships": [], "documents": []}) == ("Question: q\nAnswer:", [], [])
    assert clean(f"a{SEP}b") == "a; b"

    async def llm(prompt, system_prompt, image_inputs) -> str:
        return f"{len(image_inputs)} image"

    assert await generate("why?", retrieval, llm) == {"answer": "1 image", "sources": sources}


def write_sidecar(folder: Path) -> None:
    folder.mkdir(parents=True)
    blocks = [
        "",
        json.dumps({"type": "meta"}),
        json.dumps({"type": "meta", "bbox_attributes": {"origin": "LEFTBOTTOM"}}),
        json.dumps({"type": "content", "blockid": "b1", "positions": [{"type": "bbox", "anchor": 3, "range": [1, 2, 3, 4]}]}),
        json.dumps(
            {"type": "content", "blockid": "b2", "positions": [{"type": "bbox", "anchor": 1, "range": [0, 0, 1, 1], "origin": "LEFTTOP"}]}
        ),
        json.dumps({"type": "content", "blockid": "b3", "positions": [{"type": "paraid", "anchor": 1}]}),
        json.dumps({"type": "other"}),
    ]
    (folder / "doc.blocks.jsonl").write_text("\n".join(blocks))
    tables = {
        "t1": {"id": "t1", "blockid": "b2", "format": "json", "content": "[1, 2]", "caption": "tab", "footnotes": ["f"]},
        "t2": {"id": "t2", "content": "plain"},
    }
    (folder / "doc.tables.json").write_text(json.dumps({"tables": tables}))
    (folder / "pic.png").write_bytes(b"png")
    drawings = [{"id": "d1", "blockid": "b1", "path": "pic.png", "caption": "pic"}, {"id": "d2"}]
    (folder / "doc.drawings.json").write_text(json.dumps({"drawings": drawings}))
    (folder / "doc.equations.json").write_text(json.dumps({"equations": {"e1": {"id": "e1", "content": "E=mc^2", "caption": "eq"}}}))


async def test_provenance(tmp_path):
    corpus = Corpus(tmp_path / "corpus")
    write_sidecar(corpus.sidecar_dir("doc.pdf"))
    sidecar = read_sidecar(corpus.sidecar_dir("doc.pdf"))
    assert sidecar["positions"]["b1"] == [(3, [1, 2, 3, 4], "LEFTBOTTOM")] and sidecar["positions"]["b3"] == []
    assert "file" in sidecar["drawings"]["d1"] and "file" not in sidecar["drawings"]["d2"]
    refs = [
        {"type": t, "id": i}
        for t, i in [("block", "b1"), ("table", "t1"), ("table", "t2"), ("equation", "e1"), ("drawing", "d1"), ("list", "x")]
    ]
    provenance = Provenance(corpus)
    view = provenance.view("c1", {"content": "text", "file_path": "doc.pdf", "sidecar": {"refs": refs}})
    assert provenance.view("c2", {"content": "", "file_path": "doc.pdf", "sidecar": {"refs": []}})["tables"] == []
    assert view["images"] == [{"file": "__parsed__/doc.pdf.parsed/pic.png", "caption": "pic"}] and view["file_path"] == "doc.pdf"
    chunk = render(json.loads(json.dumps(view)), "text", corpus)
    assert chunk["tables"] == [
        {"content": [1, 2], "caption": "tab", "footnotes": ["f"]},
        {"content": "plain", "caption": "", "footnotes": []},
    ]
    assert chunk["equations"] == [{"latex": "E=mc^2", "caption": "eq"}] and chunk["images"] == [{"image": "cG5n", "caption": "pic"}]
    assert [box["type"] for box in chunk["coordinates"]] == ["block", "table", "drawing"] and "file_path" not in chunk
    assert provenance.relative("") == ""

    rows = [
        region(0),
        region(1, "table", ocr_text="cells", table_footnote="note"),
        region(2, "table"),
        region(3, "equation", text="x=1", caption="eq"),
        region(4, "equation", text="y=2"),
        region(5, "image", img_path=f"{IMAGES_DIR}/a.png", img_caption="fig"),
        region(6, "image", img_path=f"{IMAGES_DIR}/missing.png"),
        region(7, "image", img_path=f"{IMAGES_DIR}/c.png"),
    ]
    rows[1].update(page_idx=2, bbox=[1.0, 2.0, 8.0, 9.0])
    corpus.add_layout("lay.pdf", jsonl(rows), {f"{IMAGES_DIR}/a.png": b"a", f"{IMAGES_DIR}/c.png": b"c"})
    views = [provenance.view(f"r{i}", {"content": "t", "file_path": "lay.pdf", "chunk_order_index": i}) for i in range(len(rows))]
    built = [render(view, "shown", corpus) for view in views]
    assert len(provenance.layouts) == 1 and [chunk["layout"] for chunk in built] == list(range(len(rows)))
    assert built[0]["coordinates"] == [{"page": 1, "type": "block", "bbox": [0.0, 0.0, 1.0, 1.0], "origin": "LEFTTOP"}]
    assert built[0]["text"] == "shown" and views[0]["text"] == "t"
    assert built[1]["coordinates"] == [{"page": 3, "type": "table", "bbox": [1.0, 2.0, 8.0, 9.0], "origin": "LEFTTOP"}]
    assert built[1]["tables"] == [{"content": "cells", "caption": "", "footnotes": ["note"]}]
    assert built[2]["tables"] == [{"content": "", "caption": "", "footnotes": []}]
    assert built[3]["equations"] == [{"latex": "x=1", "caption": "eq"}] and built[4]["equations"] == [{"latex": "y=2", "caption": ""}]
    assert built[5]["images"] == [{"image": "YQ==", "caption": "fig"}] and built[6]["images"] == []
    assert built[7]["images"] == [{"image": "Yw==", "caption": ""}] and built[5]["coordinates"][0]["type"] == "drawing"


def test_lexical(tmp_path):
    empty = Lexical([])
    assert empty.ranks("apple", 10) == {} and empty.scores("apple") == {}
    empty.save(tmp_path / "empty")
    assert not (tmp_path / "empty").exists() and Lexical.load(tmp_path / "empty", 0).scores("apple") == {}
    lexical = Lexical(["apple pie", "banana bread", "apple apple tart"])
    assert lexical.ranks("apple", 10) == {2: 0, 0: 1}
    assert lexical.top("apple", 10) == [2, 0] and lexical.top("apple", 1) == [2] and empty.top("apple", 5) == []
    scores = lexical.scores("apple")
    assert set(scores) == {0, 1, 2} and scores[1] == 0.0 and scores[2] > scores[0] > 0
    lexical.save(tmp_path / "bm25")
    loaded = Lexical.load(tmp_path / "bm25", 3)
    assert loaded.ranks("apple", 10) == lexical.ranks("apple", 10) and loaded.scores("apple tart") == lexical.scores("apple tart")


async def test_seeds(graph, tmp_path):
    vdb = FakeVDB([{"entity_name": "cherry"}, {"entity_name": "ghost"}, {"entity_name": "banana"}, {"entity_name": "cherry"}])
    search = SeedSearch.build(graph)
    seeds = await search.search(vdb, "red fruit apple", [1.0, 0.0], 3)
    assert [seed.name for seed in seeds] == ["banana", "cherry", "apple"]
    assert vdb.queries == [("red fruit apple", 100, [1.0, 0.0])]
    lexical = await search.search(vdb, "red fruit apple", None, 3)
    assert lexical[0].name == "apple" and len(vdb.queries) == 1
    assert await SeedSearch.build(Graph([], [])).search(vdb, "q", [1.0], 3) == []
    search.save(tmp_path)
    loaded = SeedSearch.load(tmp_path, Graph(NODES, EDGES))
    assert [seed.name for seed in await loaded.search(vdb, "red fruit apple", [1.0, 0.0], 3)] == ["banana", "cherry", "apple"]


def test_chunk_index(tmp_path):
    index = ChunkIndex.build(["c1", "c2"], np.array([[3.0, 4.0], [1.0, 0.0]], dtype=np.float32), ["apple pie", "banana"])
    assert index.ids == ["c1", "c2"] and np.allclose(index.vectors["c1"], [0.6, 0.8])
    assert set(index.bm25("apple")) == {"c1", "c2"}
    index.save(tmp_path)
    loaded = ChunkIndex.load(tmp_path)
    assert loaded.ids == index.ids and np.array_equal(loaded.matrix, index.matrix) and loaded.bm25("apple") == index.bm25("apple")
    empty = ChunkIndex.build([], np.zeros((0, 2), dtype=np.float32), [])
    assert empty.vectors == {} and empty.bm25("apple") == {}
    invalid = ChunkIndex.build(["zero", "nan"], np.array([[0.0, 0.0], [np.nan, 1.0]]), ["apple", "banana"])
    np.testing.assert_array_equal(invalid.matrix, np.zeros((2, 2)))
    assert invalid.bm25("apple")["zero"] > 0


async def test_prepared(tmp_path, graph, monkeypatch):
    corpus = Corpus(tmp_path / "corpus")
    corpus.add_layout("a.pdf", jsonl([region(0), region(1), region(2)]), {})
    rag = FakeRAG(working_dir=str(tmp_path / "index"))
    rag.chunks_vdb.storage = {
        "data": [{"__id__": "c1"}, {"__id__": "c2"}, {"__id__": "c9"}, {"__id__": "c4"}, {"__id__": "c3"}],
        "matrix": np.array([[3.0, 4.0], [1.0, 0.0], [0.0, 1.0], [0.0, 2.0], [2.0, 0.0]], dtype=np.float32),
    }
    rag.text_chunks.records = {
        "c1": {"content": "apple pie", "file_path": "a.pdf", "chunk_order_index": 0},
        "c2": {"content": "banana", "file_path": "a.pdf", "chunk_order_index": 1},
        "c9": {"content": "uncited", "file_path": "a.pdf", "chunk_order_index": 2},
        "c3": {"content": "broken", "file_path": "a.pdf", "chunk_order_index": 99},
    }
    built = await Prepared.open(rag, corpus, graph)
    folder = tmp_path / "index" / FOLDER
    assert built.chunks.ids == ["c1", "c2", "c3"] and set(built.views) == {"c1", "c2", "c9"}
    assert json.loads((folder / "graph.json").read_text()) == graph.payload()
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest == {"format": 3, "version": built.version, "chunks": ["c1", "c2", "c3", "c4", "c9"]}
    assert built.corpus_ids == ["c1", "c2", "c9"] and [built.corpus_ids[i] for i in built.corpus.top("uncited banana", 5)] == ["c9", "c2"]

    monkeypatch.setattr(Prepared, "build", None)
    loaded = await Prepared.open(rag, corpus, graph)
    assert loaded.views == built.views and loaded.chunks.ids == built.chunks.ids and loaded.version == built.version
    assert loaded.corpus_ids == built.corpus_ids and loaded.corpus.top("uncited banana", 5) == built.corpus.top("uncited banana", 5)
    assert np.array_equal(loaded.chunks.matrix, built.chunks.matrix) and loaded.chunks.bm25("apple") == built.chunks.bm25("apple")
    assert [entity.name for entity in loaded.seeds.entities] == [entity.name for entity in built.seeds.entities]
    monkeypatch.undo()

    for filename in ("manifest.json", "chunk_vectors.npy", "views.json"):
        damaged = folder / filename
        if filename == "chunk_vectors.npy":
            damaged.unlink()
        else:
            damaged.write_text("{")
        recovered = await Prepared.open(rag, corpus, graph)
        assert json.loads((folder / "manifest.json").read_text()) == manifest
        assert recovered.views == built.views and recovered.version == built.version
        np.testing.assert_array_equal(recovered.chunks.matrix, built.chunks.matrix)
        assert recovered.corpus.top("uncited banana", 5) == built.corpus.top("uncited banana", 5)
        with monkeypatch.context() as cache_only:
            cache_only.setattr(Prepared, "build", None)
            assert (await Prepared.open(rag, corpus, graph)).views == built.views

    other = Graph(NODES[:2], EDGES[:1])
    rebuilt = await Prepared.open(rag, corpus, other)
    assert rebuilt.version != built.version and list(rebuilt.graph.entities) == ["apple", "banana"]
    assert json.loads((folder / "manifest.json").read_text())["version"] == rebuilt.version
    empty = Prepared.empty()
    assert empty.chunks.ids == [] and empty.views == {} and empty.graph.entities == {}


def test_ranking(graph):
    assert rrf(["a", "b", "c"], [lambda c: c, lambda c: c], 2) == ["a", "b"]
    index = ChunkIndex.build(["c1", "c2", "c3"], np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]]), ["apple", "banana", "cherry"])
    apple, banana, cherry = graph.entity("apple"), graph.entity("banana"), graph.entity("cherry")
    ab, bc = graph.relation("apple", "banana"), graph.relation("banana", "cherry")
    events = [([apple], 0.9), ([ab, banana], 0.6), ([bc, cherry], 0.5), ([ab, banana], 0.4), ([graph.entity("date")], 1.0)]
    assert omega(events, index) == pytest.approx({"c1": 0.45, "c2": 0.45 + 0.3 + 0.2, "c3": 0.3 + 0.25 + 0.2})
    top = rank(events, index, np.array([1.0, 0.0]), "apple", 10)
    assert top[0] == "c1" and set(top) == {"c1", "c2", "c3"}
    assert rank([], index, np.array([1.0, 0.0]), "apple", 10) == []
    index.vectors["c1"] = np.zeros(2)
    assert set(rank(events, index, np.array([1.0, 0.0]), "apple", 10)) == {"c1", "c2", "c3"}


def walker_transport(events: list[dict], seen: list | None = None, missing: int = 0) -> httpx.MockTransport:
    state = {"missing": missing}

    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append((request.method, request.url.path, json.loads(request.content)))
        if request.method == "PUT":
            return httpx.Response(204)
        if state["missing"]:
            state["missing"] -= 1
            return httpx.Response(404)
        return httpx.Response(200, json={"events": events})

    return httpx.MockTransport(handler)


async def test_walker_client(graph):
    seen: list = []
    events = [
        {"items": [{"entity": "apple"}], "p": 0.9},
        {"items": [{"relation": ["apple", "banana"]}, {"entity": "ghost"}], "p": 0.8},
        {"items": [{"entity": "ghost"}], "p": 0.1},
        {"items": [{"relation": ["apple", "banana"]}], "p": 0.5},
    ]
    client = WalkerClient("http://walker", walker_transport(events, seen, missing=1))
    stamp = {"version": "v1", "chunks": []}
    prepared = Prepared(graph, ChunkIndex.build([], np.zeros((0, 2)), []), SeedSearch.build(graph), {}, Lexical([]), stamp)
    walked, found = await client.walk("q", prepared, [graph.entity("apple")])
    assert walked == [(graph.entity("apple"), 0.9), (graph.relation("apple", "banana"), 0.8)]
    ab = [graph.relation("apple", "banana")]
    assert found == [([graph.entity("apple")], 0.9), (ab, 0.8), (ab, 0.5)]
    assert [(method, path) for method, path, _ in seen] == [("POST", "/walk"), ("PUT", "/graphs/v1"), ("POST", "/walk")]
    assert seen[0][2] == {"question": "q", "seeds": ["apple"], "graph": "v1"} and seen[1][2] == graph.payload()
    assert await client.walk("q", prepared, []) == ([], [])
    await client.publish("v2", {"entities": [], "relations": []})
    assert seen[-1][:2] == ("PUT", "/graphs/v2")
    await client.close()


async def test_retriever_stock(tmp_path):
    corpus = Corpus(tmp_path / "corpus")
    corpus.add_layout("a.pdf", jsonl([region(0), region(1)]), {})
    rag = FakeRAG()
    rag.text_chunks.records = {"x": {"chunk_order_index": 1, "content": "stored", "file_path": "a.pdf"}}
    hits = [{"chunk_id": "x", "content": "t", "file_path": "a.pdf"}, {"chunk_id": "y", "content": "u", "file_path": "a.pdf"}]
    rag.result = {"data": {"chunks": hits, "entities": [1], "relationships": [2]}}
    retriever = Retriever(corpus, WalkerClient("http://walker", walker_transport([])))
    prepared = Prepared.empty()
    view = {"chunk_id": "y", "file_path": "a.pdf", "text": "u", "tables": [], "images": [], "equations": [], "coordinates": []}
    prepared.views = {"y": view}
    result = await retriever.retrieve("q", rag, prepared, "mix", 5)
    chunks = result["documents"][0]["chunks"]
    assert chunks[0]["layout"] == 1 and chunks[0]["text"] == "t" and chunks[1]["chunk_id"] == "y"
    assert result["keywords"] == {} and result["entities"] == [1]
    rag.result = {"status": "failure", "message": "nothing"}
    with pytest.raises(app_module.HTTPException):
        await retriever.retrieve("q", rag, prepared, "naive", 5)
    prepared.corpus_ids, prepared.corpus = ["y"], Lexical(["u apple"])
    lexical = await retriever.retrieve("apple", rag, prepared, "bm25", 5)
    assert lexical == {"documents": [{"name": "a.pdf", "chunks": [render(view, "u", corpus)]}], "entities": [], "relationships": []}
    assert (await retriever.retrieve("pear", rag, prepared, "bm25", 5))["documents"] == []


async def test_retriever_walk(tmp_path, graph):
    corpus = Corpus(tmp_path / "corpus")
    corpus.add_layout("a.pdf", jsonl([region(0), region(1), region(2)]), {})
    rag = FakeRAG(working_dir=str(tmp_path / "index"))
    rag.entities_vdb.hits = [{"entity_name": "apple"}]
    rag.chunks_vdb.storage = {"data": [{"__id__": "c1"}, {"__id__": "c3"}], "matrix": np.array([[3.0, 4.0], [1.0, 0.0]], dtype=np.float32)}
    rag.text_chunks.records = {
        "c1": {"content": "apple", "file_path": "a.pdf", "chunk_order_index": 1},
        "c3": {"content": "fruit", "file_path": "a.pdf", "chunk_order_index": 2},
    }
    prepared = await Prepared.open(rag, corpus, graph)
    events = [{"items": [{"entity": "apple"}], "p": 0.9}, {"items": [{"relation": ["apple", "banana"]}, {"entity": "banana"}], "p": 0.7}]
    retriever = Retriever(corpus, WalkerClient("http://walker", walker_transport(events)))
    result = await retriever.retrieve("apple fruit", rag, prepared, "walk", 1)
    assert [chunk["chunk_id"] for chunk in result["documents"][0]["chunks"]] == ["c1"]
    assert result["documents"][0]["chunks"][0]["text"] == "apple" and result["documents"][0]["name"] == "a.pdf"
    assert result["entities"] == [
        {"entity_name": "apple", "description": "a red fruit grows on trees"},
        {"entity_name": "banana", "description": "a yellow fruit"},
    ]
    assert result["relationships"] == [{"src_id": "apple", "tgt_id": "banana", "keywords": "fruit", "description": "both fruit"}]
    assert result["walk"]["seeds"] == ["apple", "banana"] and result["walk"]["items"][1] == {"item": "apple -- banana", "p": 0.7}
    assert np.allclose(rag.entities_vdb.queries[0][2], [0.6, 0.8])

    async def invalid_embedding(texts):
        return [[np.nan, 0.0]]

    rag.embedding_func = invalid_embedding
    fallback = await retriever.retrieve("apple fruit", rag, prepared, "walk", 1)
    assert fallback["documents"][0]["chunks"][0]["chunk_id"] == "c1"
    assert len(rag.entities_vdb.queries) == 1


def test_model(monkeypatch):
    monkeypatch.setattr(model_module.AutoTokenizer, "from_pretrained", lambda name: FakeTokenizer())
    monkeypatch.setattr(model_module.AutoModel, "from_pretrained", lambda name: FakeEncoder())
    torch.manual_seed(0)
    model = CrossWalker()
    vectors = model.encode("q", [f"t{i}" for i in range(17)])
    assert vectors.shape == (17, 4) and torch.equal(vectors[16], torch.tensor([0.0, 1.0, 2.0, 3.0]))
    h = model.start()
    assert torch.isclose(h.norm(), torch.tensor(1.0))
    h2 = model.step(h, vectors[0])
    assert h2.shape == (4,) and model.logits(h2, vectors[:3]).shape == (3,) and model.eoe().shape == (4,)
    assert set(model.state_dict()) >= {"s", "g", "rw.weight", "rw.bias", "eos", "norm.weight", "norm.bias", "bias", "enc.weight"}


def test_beam(graph):
    apple, banana, date = graph.entity("apple"), graph.entity("banana"), graph.entity("date")
    ab, bc = graph.relation("apple", "banana"), graph.relation("banana", "cherry")
    scores = {apple.text(): 2.0, date.text(): -2.0, Hop(ab, banana).text(): 3.0, Hop(bc, graph.entity("cherry")).text(): -3.0}
    model = ScoreModel(scores)
    events = BeamWalk(model, graph, "q").run([apple, date])
    assert [items for items, _ in events] == [[apple], [ab, banana], [graph.relation("apple", "date"), date], [date]]
    expected = [torch.sigmoid(torch.tensor(value)).item() for value in (2.0, 3.0, -1.0, -2.0)]
    assert [p for _, p in events] == pytest.approx(expected)
    assert model.encoded[0] == [apple.text(), date.text()]
    assert BeamWalk(model, graph, "q").run([]) == []
    narrow = BeamWalk(ScoreModel({Hop(ab, banana).text(): 1.0, Hop(graph.relation("apple", "date"), date).text(): 2.0}), graph, "q", 1)
    assert [items for items, _ in narrow.run([apple])] == [[apple], [graph.relation("apple", "date"), date]]


def test_service(monkeypatch, graph, tmp_path):
    monkeypatch.setenv("WALKER_REPO", "user/walker")
    monkeypatch.setenv("WALKER_FILE", "walker.pt")
    monkeypatch.setenv("WALKER_REVISION", "abc")
    downloads = []
    monkeypatch.setattr(service_module, "hf_hub_download", lambda *args, **kwargs: downloads.append((args, kwargs)) or "walker.pt")
    monkeypatch.setattr(service_module, "GRAPHS", 2)
    apple, banana = graph.entity("apple"), graph.entity("banana")
    scores = {apple.text(): 1.0, Hop(graph.relation("apple", "banana"), banana).text(): 2.0}
    monkeypatch.setattr(service_module, "load_model", lambda checkpoint, device: ScoreModel(scores) if checkpoint == "walker.pt" else None)
    with TestClient(service_module.create_app()) as client:
        assert client.get("/health").status_code == 200
        request = {"question": "q", "seeds": ["apple", "ghost"], "graph": "v1"}
        assert client.post("/walk", json=request).status_code == 404
        assert client.put("/graphs/v1", json=graph.payload()).status_code == 204
        reply = client.post("/walk", json=request).json()
        assert list(reply) == ["events"]
        hop = [{"relation": ["apple", "banana"]}, {"entity": "banana"}]
        side = [{"relation": ["apple", "date"]}, {"entity": "date"}]
        assert [event["items"] for event in reply["events"]] == [[{"entity": "apple"}], hop, side]
        assert reply["events"][0]["p"] == pytest.approx(torch.sigmoid(torch.tensor(1.0)).item())
        broken = {"entities": [{"name": "apple"}], "relations": []}
        assert client.put("/graphs/v9", json=broken).status_code == 422
        assert client.put("/graphs/v2", json=graph.payload()).status_code == 204
        assert client.put("/graphs/v3", json=graph.payload()).status_code == 204
        assert client.post("/walk", json=request).status_code == 404
        assert client.post("/walk", json=request | {"graph": "v3"}).status_code == 200
    assert downloads == [(("user/walker", "walker.pt"), {"revision": "abc"})]


def test_load_model(monkeypatch, tmp_path):
    class Tiny(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer = nn.Linear(2, 2)

    saved = Tiny()
    torch.save(saved.state_dict(), tmp_path / "walker.pt")
    monkeypatch.setattr(service_module, "CrossWalker", Tiny)
    model = service_module.load_model(str(tmp_path / "walker.pt"), "cpu")
    assert not model.training and torch.equal(model.layer.weight, saved.layer.weight)


@pytest.fixture
def server(tmp_path, monkeypatch):
    env = {**ENV, "INPUT_DIR": str(tmp_path / "data"), "INDEX_DIR": str(tmp_path / "index")}
    monkeypatch.setattr(app_module, "config", Config.from_env(env))
    monkeypatch.setattr(rag_module, "LightRAG", FakeRAG)
    monkeypatch.setattr(app_module, "finalize_share_data", lambda: None)
    status = {"code": 200}
    real = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        if status["code"] == 0:
            raise httpx.ConnectError("down")
        return httpx.Response(status["code"])

    monkeypatch.setattr(httpx, "AsyncClient", lambda transport=None, **kwargs: real(transport=httpx.MockTransport(handler), **kwargs))

    async def llm(model, prompt, **kwargs) -> str:
        return "answer"

    monkeypatch.setattr(rag_module, "openai_complete_if_cache", llm)
    FakeRAG.instances.clear()
    return SimpleNamespace(status=status, tmp=tmp_path, async_client=real)


def settle(client: TestClient) -> None:
    deadline = time.time() + 5
    while client.get("/metrics").json()["ingesting"] and time.time() < deadline:
        time.sleep(0.01)


def test_app_health_and_metrics(server):
    app = app_module.create_app()
    rag = FakeRAG.instances[0]
    rag.gate.clear()
    rag.fail = True
    with TestClient(app) as client:
        assert client.get("/metrics").json() == {"searchable": 0, "failed": 0, "ingesting": 1}
        assert client.post("/ingest", files={"file": ("x.pdf", b"%PDF-1", "application/pdf")}).status_code == 201
        rag.doc_status.counts = {"processed": 2, "failed": 1}
        assert client.get("/metrics").json() == {"searchable": 0, "failed": 1, "ingesting": 2}
        rag.gate.set()
        settle(client)
        assert rag.processed == 2
        rag.doc_status.counts = {"processed": 2, "failed": 1, "pending": 1}
        assert client.get("/metrics").json() == {"searchable": 2, "failed": 1, "ingesting": 1}
        assert client.get("/health").status_code == 200
        server.status["code"] = 500
        assert client.get("/health").status_code == 503
        server.status["code"] = 0
        assert client.get("/health").status_code == 503


def test_app_ingest(server):
    app = app_module.create_app()
    rag = FakeRAG.instances[0]
    pdf = ("a.pdf", b"%PDF-1.7", "application/pdf")
    rows = jsonl([region(0, text="hello"), region(1, text="world")])
    with TestClient(app) as client:
        settle(client)
        assert client.post("/ingest", files={"file": pdf, "extra": ("x", b"x")}).status_code == 400
        assert client.post("/ingest", files={"file": ("", b"%PDF-1", "application/pdf")}).status_code in (400, 422)
        assert client.post("/ingest", files={"file": ("a.txt", b"%PDF-1", "text/plain")}).status_code == 415
        assert client.post("/ingest", files={"file": ("nested/a.pdf", b"%PDF-1", "application/pdf")}).status_code == 400
        assert client.post("/ingest", files={"file": ("b.pdf", b"nope", "application/pdf")}).status_code == 415
        rag.doc_status.names = {"dup.pdf"}
        assert client.post("/ingest", files={"file": ("dup.pdf", b"%PDF-1", "application/pdf")}).status_code == 409
        assert client.post("/ingest", files={"file": pdf}).status_code == 201
        settle(client)
        assert rag.enqueued[0][1]["docs_format"] == "pending_parse" and (server.tmp / "data" / "a.pdf").exists()
        bad = {"file": ("c.pdf", b"%PDF-1", "application/pdf"), "layout": ("l.tar", b"junk" * 200, "application/x-tar")}
        assert client.post("/ingest", files=bad).status_code == 400
        good = {
            "file": ("d.pdf", b"%PDF-1", "application/pdf"),
            "layout": ("l.tar", tar_bytes([("rows.jsonl", rows)]), "application/x-tar"),
        }
        assert client.post("/ingest", files=good).status_code == 201
        settle(client)
        text, options = rag.enqueued[1]
        assert text == f"hello{app_module.CHUNK_SEPARATOR}world" and options["chunk_options"]["fixed_token"]["chunk_token_size"] == 512
        assert rag.processed >= 3


def test_ingest_enqueue_failure_rolls_back(server, monkeypatch):
    app = app_module.create_app()
    rag = FakeRAG.instances[0]
    original = rag.apipeline_enqueue_documents

    async def fail(*args, **kwargs):
        raise RuntimeError("enqueue failed")

    async def fail_after_recording(*args, **kwargs):
        rag.doc_status.names.add("partial.pdf")
        raise RuntimeError("enqueue partially committed")

    with TestClient(app, raise_server_exceptions=False) as client:
        settle(client)
        monkeypatch.setattr(rag, "apipeline_enqueue_documents", fail)
        files = {
            "file": ("retry.pdf", b"%PDF-1.7", "application/pdf"),
            "layout": ("layout.tar", tar_bytes([("rows.jsonl", jsonl([region(0)]))]), "application/x-tar"),
        }
        assert client.post("/ingest", files=files).status_code == 500
        assert list((server.tmp / "data").iterdir()) == []
        prior = Corpus(server.tmp / "data")
        prior.add("retry.pdf", b"%PDF-old")
        prior.add_layout("retry.pdf", b"old layout", {})
        assert client.post("/ingest", files=files).status_code == 500
        assert (prior.root / "retry.pdf").read_bytes() == b"%PDF-old"
        assert (prior.layout_dir("retry.pdf") / "layout.jsonl").read_bytes() == b"old layout"
        monkeypatch.setattr(rag, "apipeline_enqueue_documents", original)
        assert client.post("/ingest", files=files).status_code == 201
        monkeypatch.setattr(rag, "apipeline_enqueue_documents", fail_after_recording)
        partial = {"file": ("partial.pdf", b"%PDF-1.7", "application/pdf")}
        assert client.post("/ingest", files=partial).status_code == 500
        assert (prior.root / "partial.pdf").read_bytes() == b"%PDF-1.7"
        assert client.post("/ingest", files=partial).status_code == 409


async def test_ingest_readiness_waits_for_refresh(tmp_path):
    queue = IngestQueue()
    rag = FakeRAG(working_dir=str(tmp_path))
    attempted = asyncio.Event()
    retrying = asyncio.Event()
    recovered = asyncio.Event()
    published = {"processed": 1}
    counts = {"processed": 2}

    async def refresh():
        if not attempted.is_set():
            attempted.set()
            raise OSError("refresh failed")
        retrying.set()
        await recovered.wait()
        published.update(counts)

    worker = asyncio.create_task(queue.run(lambda: rag, SimpleNamespace(refresh=refresh)))
    try:
        await asyncio.wait_for(attempted.wait(), timeout=2)
        assert queue.metrics(counts, published) == {"searchable": 1, "failed": 0, "ingesting": 1}
        queue.submit()
        await asyncio.wait_for(retrying.wait(), timeout=2)
        assert rag.processed == 1
        recovered.set()
        await asyncio.wait_for(queue.settled.wait(), timeout=2)
        assert queue.metrics(counts, published) == {"searchable": 2, "failed": 0, "ingesting": 0}
        assert rag.processed == 2
    finally:
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)


def test_app_empty_filename(server, monkeypatch):
    app = app_module.create_app()
    route = next(route for route in app.routes if getattr(route, "path", "") == "/ingest")

    class Upload:
        filename = ""

    class Form:
        def multi_items(self) -> list:
            return [("file", Upload())]

    class Request:
        async def form(self) -> Form:
            return Form()

    with pytest.raises(app_module.HTTPException) as error:
        asyncio.run(route.endpoint(Request(), Upload(), None))
    assert error.value.status_code == 400


def test_app_clear_backup_restore(server, monkeypatch):
    app = app_module.create_app()
    rag = FakeRAG.instances[0]
    with TestClient(app) as client:
        settle(client)
        (server.tmp / "data" / "old.pdf").write_bytes(b"x")
        rag.doc_status.counts = {"pending": 1}
        assert client.post("/clear").status_code == 409
        assert client.post("/backup").status_code == 409
        assert client.post("/restore", files={"file": ("b.tar", b"x")}).status_code == 409
        rag.doc_status.counts = {}
        stale = server.tmp / "index" / FOLDER / "stale.json"
        stale.write_text("{}")
        assert client.post("/clear").status_code == 204
        assert rag.text_chunks.dropped == 1 and not (server.tmp / "data" / "old.pdf").exists() and not stale.exists()
        assert json.loads((server.tmp / "index" / FOLDER / "manifest.json").read_text())["chunks"] == []
        (server.tmp / "data" / "keep.pdf").write_bytes(b"pdf")
        (server.tmp / "index").mkdir(exist_ok=True)
        reply = client.post("/backup")
        assert reply.status_code == 200 and reply.headers["content-type"] == "application/x-tar" and rag.text_chunks.flushed == 1
        backup = reply.content
        with tarfile.open(fileobj=io.BytesIO(backup)) as tar:
            assert f"index/{FOLDER}/manifest.json" in tar.getnames()
        monkeypatch.setattr(app_module, "write_backup", lambda *args: (_ for _ in ()).throw(OSError("disk full")))
        assert client.post("/backup").status_code == 500
        assert client.post("/restore", files={"file": ("b.tar", b"junk" * 200)}).status_code == 400
        assert client.post("/restore", files={"file": ("b.tar", backup)}).status_code == 204
        assert len(FakeRAG.instances) == 2 and (server.tmp / "data" / "keep.pdf").read_bytes() == b"pdf"


async def test_backup_serializes_upload(server, monkeypatch):
    app = app_module.create_app()
    rag = FakeRAG.instances[0]
    flushing = asyncio.Event()
    release = asyncio.Event()

    async def flush():
        flushing.set()
        await release.wait()

    monkeypatch.setattr(rag.text_chunks, "index_done_callback", flush)
    async with app.router.lifespan_context(app):
        async with server.async_client(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            while (await client.get("/metrics")).json()["ingesting"]:
                await asyncio.sleep(0)
            backup = asyncio.create_task(client.post("/backup"))
            await asyncio.wait_for(flushing.wait(), timeout=2)
            upload = asyncio.create_task(client.post("/ingest", files={"file": ("new.pdf", b"%PDF-1", "application/pdf")}))
            try:
                await asyncio.wait_for(asyncio.shield(upload), timeout=0.05)
                pytest.fail("upload completed before backup finished")
            except TimeoutError:
                assert not (server.tmp / "data" / "new.pdf").exists()
            finally:
                release.set()
            backup_response, upload_response = await asyncio.wait_for(asyncio.gather(backup, upload), timeout=2)
            assert backup_response.status_code == 200 and upload_response.status_code == 201
            with tarfile.open(fileobj=io.BytesIO(backup_response.content)) as archive:
                assert "data/new.pdf" not in archive.getnames()


def test_app_retrieve_and_chat(server):
    app = app_module.create_app()
    with TestClient(app) as client:
        settle(client)
        assert FakeRAG.instances[0].kwargs["enable_llm_cache"] is False
        reply = client.post("/retrieve", json={"question": "q", "mode": "mix", "top_k": 3})
        assert reply.json() == {"documents": [], "entities": [], "relationships": [], "keywords": {"low_level": ["k"]}}
        assert client.post("/chat", json={"question": "q", "mode": "naive", "top_k": 3}).json() == {"answer": "answer", "sources": []}
        assert client.post("/retrieve", json={"question": "q", "mode": "hybrid", "top_k": 3}).status_code == 422
        assert client.post("/retrieve", json={"question": "q", "mode": "bad", "top_k": 3}).status_code == 422
