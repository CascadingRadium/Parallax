"""Shared fakes and a fake LightRAG index for the unit tests. Nothing here needs a GPU, a model, the network or docling-serve."""

from __future__ import annotations

import json
import struct
import zlib

import pymupdf

SEP = "<SEP>"


def pdf_bytes(text: str = "hello", pages: int = 1) -> bytes:
    """A small but real PDF."""
    doc = pymupdf.open()
    for i in range(pages):
        doc.new_page().insert_text((72, 72), f"{text} (page {i + 1})")
    return doc.tobytes()


def png_bytes(width: int = 2, height: int = 2) -> bytes:
    """A valid PNG without needing PIL."""
    raw = b"".join(b"\x00" + b"\xff\x00\x00" * width for _ in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


A_TEXT, A_TABLE, A_IMAGE = "doc-aaa-chunk-000", "doc-aaa-mm-table-000", "doc-aaa-mm-drawing-000"
B_TEXT, NOSIDE = "doc-bbb-chunk-000", "doc-ccc-chunk-000"


def build_fake_index(settings) -> dict:
    """Write what LightRAG + the Docling adapter leave on disk for three PDFs: acme.pdf (text over pages 1-2, a table on
    page 1, an image on page 2), beta.pdf (text on page 1) and nosidecar.pdf (chunks but no sidecar files)."""
    kg, parsed = settings.kg_dir, settings.docling_dir / "__parsed__"
    kg.mkdir(parents=True, exist_ok=True)

    def write(name: str, data) -> None:
        (kg / name).write_text(json.dumps(data))

    write(
        "kv_store_text_chunks.json",
        {
            A_TEXT: {
                "content": "## Report\nAcme Corp is led by CEO Dana Whitfield.",
                "tokens": 262,
                "chunk_order_index": 0,
                "file_path": "acme.pdf",
                "sidecar": {"type": "block", "id": "b1", "refs": [{"type": "block", "id": "b1"}, {"type": "block", "id": "b2"}]},
            },
            A_TABLE: {
                "content": "[Table Name]revenue\nA table of revenue by region.",
                "tokens": 20,
                "chunk_order_index": 1,
                "file_path": "acme.pdf",
                "sidecar": {"type": "table", "id": "tb-1", "refs": [{"type": "table", "id": "tb-1"}]},
            },
            A_IMAGE: {
                "content": "[Image Name]chart\nA bar chart.",
                "tokens": 15,
                "chunk_order_index": 2,
                "file_path": "acme.pdf",
                "sidecar": {"type": "drawing", "id": "im-1", "refs": [{"type": "drawing", "id": "im-1"}]},
            },
            B_TEXT: {
                "content": "Beta Labs builds sensors.",
                "tokens": 8,
                "chunk_order_index": 0,
                "file_path": "beta.pdf",
                "sidecar": {"type": "block", "id": "c1", "refs": [{"type": "block", "id": "c1"}]},
            },
            NOSIDE: {"content": "No sidecar here.", "tokens": 4, "chunk_order_index": 0, "file_path": "nosidecar.pdf", "sidecar": None},
        },
    )
    write(
        "kv_store_entity_chunks.json",
        {
            n: {"chunk_ids": c, "count": len(c)}
            for n, c in {
                "East": [A_TEXT, A_TABLE, A_IMAGE],
                "Acme Corp": [A_TEXT, A_TABLE],
                "Dana Whitfield": [A_TEXT],
                "Beta Labs": [B_TEXT],
                "Ghost": ["doc-zzz-chunk-000"],
            }.items()
        },
    )
    write(
        "kv_store_relation_chunks.json",
        {
            f"Acme Corp{SEP}Dana Whitfield": {"chunk_ids": [A_TEXT]},
            f"Acme Corp{SEP}East": {"chunk_ids": [A_TABLE]},
            "broken-key-without-separator": {"chunk_ids": [A_TEXT]},
        },
    )
    write(
        "vdb_entities.json",
        {
            "embedding_dim": 3,
            "matrix": "",
            "data": [
                {"__id__": "ent-1", "entity_name": "East", "content": "East\nA sales region reporting 15 million."},
                {"__id__": "ent-2", "entity_name": "Acme Corp", "content": "Acme Corp\nA company led by Dana Whitfield."},
                {"__id__": "ent-3", "entity_name": "Beta Labs", "content": "Beta Labs\nBuilds sensors."},
            ],
        },
    )
    write(
        "vdb_relationships.json",
        {
            "embedding_dim": 3,
            "matrix": "",
            "data": [
                {
                    "__id__": "rel-1",
                    "src_id": "Acme Corp",
                    "tgt_id": "Dana Whitfield",
                    "content": "leads,CEO\tAcme Corp\nDana Whitfield\nDana Whitfield is the CEO.",
                },
                {
                    "__id__": "rel-2",
                    "src_id": "Acme Corp",
                    "tgt_id": "East",
                    "content": "region\tAcme Corp\nEast\nEast is a region of Acme.",
                },
            ],
        },
    )

    folder = parsed / "acme.pdf.parsed"
    (folder / "acme.blocks.assets").mkdir(parents=True)
    (folder / "acme.blocks.assets" / "img.png").write_bytes(png_bytes())
    meta = {"type": "meta", "bbox_attributes": {"origin": "LEFTBOTTOM"}}
    b1 = {
        "type": "content",
        "blockid": "b1",
        "positions": [
            {"type": "bbox", "anchor": "1", "range": [10.0, 20.0, 30.0, 40.0]},
            {"type": "bbox", "anchor": "1", "range": [11, 21, 31, 41], "origin": "LEFTTOP"},
        ],
    }
    b2 = {
        "type": "content",
        "blockid": "b2",
        "positions": [{"type": "bbox", "anchor": "2", "range": [1, 2, 3, 4]}, {"type": "other", "anchor": "9"}],
    }
    (folder / "acme.blocks.jsonl").write_text("\n".join([json.dumps(meta), "", json.dumps(b1), json.dumps(b2)]) + "\n")
    (folder / "acme.tables.json").write_text(
        json.dumps(
            {
                "version": "1",
                "tables": {
                    "tb-1": {
                        "id": "tb-1",
                        "blockid": "b1",
                        "format": "json",
                        "content": json.dumps([["Region", "Q3"], ["East", "15"]]),
                        "caption": "Revenue",
                        "footnotes": ["in USD"],
                    }
                },
            }
        )
    )
    (folder / "acme.drawings.json").write_text(
        json.dumps(
            {
                "version": "1",
                "drawings": {
                    "im-1": {"id": "im-1", "blockid": "b2", "format": "png", "path": "acme.blocks.assets/img.png", "caption": "a chart"}
                },
            }
        )
    )
    folder_b = parsed / "beta.pdf.parsed"
    folder_b.mkdir(parents=True)
    (folder_b / "beta.blocks.jsonl").write_text(
        json.dumps({"type": "content", "blockid": "c1", "positions": [{"type": "bbox", "anchor": "1", "range": [0, 0, 1, 1]}]}) + "\n"
    )
    return {"kg": kg, "parsed": parsed, "A_TEXT": A_TEXT, "A_TABLE": A_TABLE, "A_IMAGE": A_IMAGE, "B_TEXT": B_TEXT, "NOSIDE": NOSIDE}


class FakeTokenizer:
    """One token per whitespace-separated word."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(range(len(text.split())))

    def decode(self, tokens) -> str:
        return " ".join("w" for _ in tokens)


class FakeLlm:
    def __init__(self, reply: str = "the answer"):
        self.reply = reply
        self.calls: list[dict] = []
        self.tokenizer = FakeTokenizer()
        self.closed = False

    async def agenerate(self, prompt: str, **kw) -> str:
        self.calls.append({"prompt": prompt, **kw})
        return self.reply

    async def close(self):
        self.closed = True

    def lightrag_func(self):
        return "llm-func"


class FakeDocStatus:
    def __init__(self):
        self.docs: dict[str, dict] = {}

    async def get_doc_by_file_path(self, name: str):
        doc = self.docs.get(name)
        return dict(doc) if doc else None


class FakeRag:
    """Just enough of LightRAG: a document-status store, an enqueue/process pair, and canned query results."""

    def __init__(self):
        self.doc_status = FakeDocStatus()
        self.enqueued: list[dict] = []
        self.process_calls = 0
        self.fail: set[str] = set()
        self.finalized = False
        self.queries: list[tuple[str, object]] = []
        self.data_result: dict = {"status": "success", "data": {}}
        self.llm_result: dict = {"status": "success", "data": {}, "llm_response": {"content": "an answer"}}

    async def apipeline_enqueue_documents(self, inputs, file_paths=None, docs_format=None, parse_engine=None, process_options=None, **kw):
        self.enqueued.append(
            {
                "inputs": list(inputs),
                "file_paths": list(file_paths),
                "docs_format": docs_format,
                "parse_engine": parse_engine,
                "process_options": process_options,
            }
        )
        for n in file_paths:
            self.doc_status.docs[n] = {"status": "pending", "chunks_count": None, "error_msg": None, "file_path": n}
        return "track-1"

    async def apipeline_process_enqueue_documents(self):
        self.process_calls += 1
        for n, d in self.doc_status.docs.items():
            if d["status"] != "processed":
                if n in self.fail:
                    d.update(status="failed", error_msg="boom")
                else:
                    d.update(status="processed", chunks_count=3, error_msg=None)

    async def aquery_data(self, question, param):
        self.queries.append((question, param))
        return self.data_result

    async def aquery_llm(self, question, param):
        self.queries.append((question, param))
        return self.llm_result

    async def initialize_storages(self):
        pass

    async def finalize_storages(self):
        self.finalized = True


class FakeServer:
    """vLLM or docling-serve: start, stop, health."""

    def __init__(self):
        self.healthy = True
        self.running = False

    def start(self):
        self.running = True

    def stop(self):
        self.running = False

    def is_healthy(self) -> bool:
        return self.healthy


class FakeEngine:
    def __init__(self, settings, rag=None, llm=None):
        self.settings = settings
        self.rag = rag
        self.llm = llm or FakeLlm()
        self.vllm, self.docling = FakeServer(), FakeServer()
        self.started = self.stopped = False

    async def start(self):
        self.started = True
        return self

    async def stop(self):
        self.stopped = True
