"""Provenance: every hop between the knowledge graph and the PDF pages it came from, one public method per hop.

    entity ──┐                                                    ┌─ page ─┐
             ├─► chunk id ─► chunk ─► sidecar ref ─► block ───────┤        ├─► pdf
    relation ┘                                                    └─ bbox ─┘
        1          2          3          4            5                 6

Every hop has a forward and a reverse method, all returning plain values (ids, names, small dataclasses):

    graph  <-> chunk ids   chunks_of_entity / chunks_of_relation      entities_of_chunk / relations_of_chunk
    chunk id <-> chunk     chunk / document_of_chunk / refs_of_chunk  chunks_of_document
    chunk <-> block        blocks_of_chunk                            (block ids are in `Chunk.refs` / `trace_*`)
    block/chunk <-> where  locations_of_block / locations_of_chunk / pages_of_chunk    chunks_of_page
    chunk -> its content   content_of_chunk: the real table rows, image files and text, with pdf and pages

and composites built from them: evidence_of_*, entities_of_page, join, join_chunks, trace_*.
A lookup of something unknown returns an empty list or None; nothing raises.

It reads LightRAG's flat files directly (`kv_store_*.json` in the kg dir, the Docling sidecar in the docling dir), so
it needs no models and no GPU. Those files are LightRAG's on-disk format: a LightRAG upgrade could change them.
The complete chunk lists are in `kv_store_entity_chunks` / `kv_store_relation_chunks`; the copy on the graph is capped.
"""

from __future__ import annotations

import json
import mimetypes
from dataclasses import dataclass, field
from pathlib import Path

from lightrag.constants import GRAPH_FIELD_SEP

from parallax.config import Settings
from parallax.rag.citations import KINDS, PageIndex

PageRef = tuple[str, int]                      # (PDF filename, 1-based page)
Relation = tuple[str, str]                     # two entity names; relations are undirected
Item = str | Relation                          # an entity name or a relation


# -- the small types ------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class SidecarRef:
    """A pointer from a chunk into the Docling sidecar: a text `block`, a `table`, a `drawing` or an `equation`."""
    type: str
    id: str


@dataclass(frozen=True)
class Chunk:
    id: str
    document: str                               # the PDF filename
    kind: str                                   # "text", "table", "image" or "equation"
    text: str                                   # the chunk text; for tables and images, the model's description
    tokens: int
    order: int                                  # position among the document's chunks
    refs: tuple[SidecarRef, ...]


@dataclass(frozen=True)
class Location:
    """One place on a page. `bbox` is [x0, y0, x1, y1] in PDF points; `origin` says where (0, 0) is (e.g. LEFTBOTTOM)."""
    document: str
    page: int
    bbox: tuple[float, ...]
    origin: str = ""


@dataclass(frozen=True)
class Evidence:
    """Where something came from: one PDF, one or more pages. `chunk_id` is empty for gold evidence from a dataset."""
    document: str
    pages: tuple[int, ...]
    chunk_id: str = ""
    kind: str = ""

    @property
    def page_refs(self) -> frozenset[PageRef]:
        return frozenset((self.document, p) for p in self.pages)

    def __str__(self) -> str:
        return f"{self.document} p.{', '.join(map(str, self.pages)) or '?'}" + (f" ({self.kind})" if self.kind else "")


@dataclass(frozen=True)
class TableContent:
    """A table as parsed from the PDF. `rows` is empty when the sidecar did not store it as JSON; `raw` is always the original."""
    rows: tuple[tuple[str, ...], ...]
    caption: str = ""
    footnotes: tuple[str, ...] = ()
    raw: str = ""


@dataclass(frozen=True)
class ImageContent:
    """An image cropped from the PDF: the file on disk and its type."""
    path: Path
    mime: str
    caption: str = ""

    def read(self) -> bytes:
        return self.path.read_bytes()


@dataclass(frozen=True)
class ChunkContent:
    """A chunk with its actual content: `text` (for a table or image chunk, the model's description of it), the real
    table rows, the real image files, and where it is in which PDF."""
    chunk_id: str
    document: str
    pages: tuple[int, ...]
    kind: str
    text: str
    tables: tuple[TableContent, ...] = ()
    images: tuple[ImageContent, ...] = ()


@dataclass(frozen=True)
class Link:
    """One row of a join: this item -> this chunk -> this evidence."""
    item: Item
    chunk_id: str
    evidence: Evidence


@dataclass
class Join:
    links: list[Link] = field(default_factory=list)
    unknown_items: list[Item] = field(default_factory=list)      # asked for, not in the graph
    unresolved_chunks: list[str] = field(default_factory=list)   # chunk ids with no chunk record

    @property
    def chunk_ids(self) -> list[str]:
        return list(dict.fromkeys(link.chunk_id for link in self.links))

    @property
    def evidence(self) -> list[Evidence]:
        """One Evidence per distinct chunk."""
        return list({link.chunk_id: link.evidence for link in self.links}.values())

    @property
    def pages(self) -> set[PageRef]:
        return set().union(*(e.page_refs for e in self.evidence)) if self.links else set()

    def by_item(self) -> dict[Item, list[Evidence]]:
        out: dict[Item, list[Evidence]] = {}
        for link in self.links:
            out.setdefault(link.item, []).append(link.evidence)
        return out


@dataclass(frozen=True)
class Trace:
    """Every hop for one entity or relation, ready to print."""
    item: Item
    steps: tuple[tuple[Chunk, tuple[str, ...], tuple[Location, ...]], ...]   # (chunk, block ids, locations)

    def __str__(self) -> str:
        head = self.item if isinstance(self.item, str) else f"{self.item[0]} -- {self.item[1]}"
        lines = [f"{head}" + ("" if self.steps else "   (no chunks)")]
        for chunk, blocks, locs in self.steps:
            pages = sorted({loc.page for loc in locs})
            lines.append(f"  -> chunk {chunk.id}  [{chunk.kind}, {chunk.document}]")
            lines.append(f"       refs   {[f'{r.type}:{r.id}' for r in chunk.refs]}")
            lines.append(f"       blocks {list(blocks)}")
            lines.append(f"       pages  {pages}   locations {len(locs)}")
        return "\n".join(lines)


def page_recall(retrieved: set[PageRef], gold: set[PageRef]) -> float:
    """Share of the gold (pdf, page) pairs that were retrieved; 1.0 if there is no gold."""
    return len(retrieved & gold) / len(gold) if gold else 1.0


# -- the API --------------------------------------------------------------------------------------------------

class Provenance:
    def __init__(self, kg_dir: str | Path, docling_dir: str | Path):
        self.kg_dir = Path(kg_dir)
        self.sidecar = PageIndex(docling_dir)
        self._entity_chunks: dict[str, list[str]] = {
            name: rec.get("chunk_ids", []) for name, rec in self._read("kv_store_entity_chunks.json").items()}
        self._relation_chunks: dict[Relation, list[str]] = {}
        for key, rec in self._read("kv_store_relation_chunks.json").items():
            ends = key.split(GRAPH_FIELD_SEP, 1)
            if len(ends) == 2:                                          # a key that is not "A<SEP>B" is not a relation
                self._relation_chunks[self._key(*ends)] = rec.get("chunk_ids", [])
        self._records: dict[str, dict] = self._read("kv_store_text_chunks.json")
        self._chunks: dict[str, Chunk | None] = {}
        self._reverse: tuple[dict[str, list[str]], dict[str, list[Relation]]] | None = None
        self._by_document: dict[str, list[str]] | None = None
        self._by_page: dict[PageRef, list[str]] | None = None

    @classmethod
    def from_settings(cls, settings: Settings) -> "Provenance":
        return cls(settings.kg_dir, settings.docling_dir)

    # ---- hop 1: graph <-> chunk ids ----------------------------------------------------------------------

    def entities(self) -> list[str]:
        return sorted(self._entity_chunks)

    def relations(self) -> list[Relation]:
        return sorted(self._relation_chunks)

    def chunks_of_entity(self, name: str) -> list[str]:
        return list(self._entity_chunks.get(name, []))

    def chunks_of_relation(self, a: str, b: str) -> list[str]:
        return list(self._relation_chunks.get(self._key(a, b), []))

    def entities_of_chunk(self, chunk_id: str) -> list[str]:
        return list(self._reverse_index()[0].get(chunk_id, []))

    def relations_of_chunk(self, chunk_id: str) -> list[Relation]:
        return list(self._reverse_index()[1].get(chunk_id, []))

    # ---- hop 2: chunk id <-> chunk -----------------------------------------------------------------------

    def chunk(self, chunk_id: str) -> Chunk | None:
        if chunk_id not in self._chunks:
            rec = self._records.get(chunk_id)
            self._chunks[chunk_id] = None if rec is None else self._build_chunk(chunk_id, rec)
        return self._chunks[chunk_id]

    def document_of_chunk(self, chunk_id: str) -> str | None:
        c = self.chunk(chunk_id)
        return c.document if c else None

    def chunks_of_document(self, document: str) -> list[str]:
        if self._by_document is None:
            self._by_document = {}
            for cid in sorted(self._records, key=lambda i: (self._records[i].get("file_path", ""),
                                                            self._records[i].get("chunk_order_index", 0))):
                self._by_document.setdefault(self._records[cid].get("file_path", ""), []).append(cid)
        return list(self._by_document.get(document, []))

    # ---- hop 3: chunk <-> sidecar refs <-> blocks --------------------------------------------------------

    def refs_of_chunk(self, chunk_id: str) -> list[SidecarRef]:
        c = self.chunk(chunk_id)
        return list(c.refs) if c else []

    def blocks_of_chunk(self, chunk_id: str) -> list[str]:
        """The text blocks behind a chunk: its block refs, plus the block that holds each table or drawing it points at."""
        c = self.chunk(chunk_id)
        if c is None:
            return []
        found = [b for r in c.refs for b in self.sidecar.blocks_of_ref(c.document, r.type, r.id)]
        return list(dict.fromkeys(found))

    # ---- hops 4-5: block / chunk <-> where on the page ---------------------------------------------------

    def locations_of_block(self, document: str, block_id: str) -> list[Location]:
        return [Location(document, page, bbox, origin)
                for page, bbox, origin in self.sidecar.positions_of_block(document, block_id)]

    def locations_of_chunk(self, chunk_id: str) -> list[Location]:
        """Every page position of the chunk's blocks. A table or image chunk gets its block's positions, which can
        include neighbouring paragraphs on the same page."""
        c = self.chunk(chunk_id)
        return [] if c is None else [loc for b in self.blocks_of_chunk(chunk_id) for loc in self.locations_of_block(c.document, b)]

    def pages_of_chunk(self, chunk_id: str) -> tuple[int, ...]:
        return tuple(sorted({loc.page for loc in self.locations_of_chunk(chunk_id)}))

    def chunks_of_page(self, document: str, page: int) -> list[str]:
        if self._by_page is None:
            self._by_page = {}
            for cid in self._records:
                c = self.chunk(cid)
                for p in self.pages_of_chunk(cid) if c else ():
                    self._by_page.setdefault((c.document, p), []).append(cid)
        return list(self._by_page.get((document, page), []))

    # ---- hop 6: chunk -> its actual content ---------------------------------------------------------------

    def content_of_chunk(self, chunk_id: str) -> ChunkContent | None:
        """The chunk's real content from the Docling sidecar: its table rows, its image files, its text, and the PDF pages."""
        c = self.chunk(chunk_id)
        if c is None:
            return None
        tables, images = [], []
        for ref in c.refs:
            if ref.type == "table" and (t := self.sidecar.table(c.document, ref.id)):
                tables.append(self._table(t))
            elif ref.type == "drawing" and (d := self.sidecar.drawing(c.document, ref.id)):
                if d.get("file") and Path(d["file"]).exists():
                    images.append(ImageContent(Path(d["file"]), mimetypes.guess_type(d["file"])[0] or "image/png", d.get("caption", "")))
        return ChunkContent(chunk_id, c.document, self.pages_of_chunk(chunk_id), c.kind, c.text, tuple(tables), tuple(images))

    # ---- composites ---------------------------------------------------------------------------------------

    def evidence_of_chunk(self, chunk_id: str) -> Evidence | None:
        c = self.chunk(chunk_id)
        return None if c is None else Evidence(c.document, self.pages_of_chunk(chunk_id), chunk_id, c.kind)

    def evidence_of_entity(self, name: str) -> list[Evidence]:
        return self._evidence(self.chunks_of_entity(name))

    def evidence_of_relation(self, a: str, b: str) -> list[Evidence]:
        return self._evidence(self.chunks_of_relation(a, b))

    def entities_of_page(self, document: str, page: int) -> list[str]:
        return list(dict.fromkeys(e for cid in self.chunks_of_page(document, page) for e in self.entities_of_chunk(cid)))

    def relations_of_page(self, document: str, page: int) -> list[Relation]:
        return list(dict.fromkeys(r for cid in self.chunks_of_page(document, page) for r in self.relations_of_chunk(cid)))

    def join(self, entities: list[str] = (), relations: list[Relation] = ()) -> Join:
        """Entities and relations -> their chunks -> evidence, as rows, with whatever could not be resolved listed."""
        out = Join()
        rows = [(e, self._entity_chunks.get(e)) for e in entities] + \
               [(self._key(*r), self._relation_chunks.get(self._key(*r))) for r in relations]
        for item, chunk_ids in rows:
            if chunk_ids is None:
                out.unknown_items.append(item)
                continue
            for chunk_id in chunk_ids:
                evidence = self.evidence_of_chunk(chunk_id)
                if evidence is None:
                    if chunk_id not in out.unresolved_chunks:
                        out.unresolved_chunks.append(chunk_id)
                else:
                    out.links.append(Link(item, chunk_id, evidence))
        return out

    def join_chunks(self, chunk_ids: list[str]) -> Join:
        """Chunks that are already known (for example from a retrieval result) -> evidence."""
        out = Join()
        for chunk_id in dict.fromkeys(chunk_ids):
            evidence = self.evidence_of_chunk(chunk_id)
            if evidence is None:
                out.unresolved_chunks.append(chunk_id)
            else:
                out.links.append(Link(chunk_id, chunk_id, evidence))
        return out

    def trace_entity(self, name: str) -> Trace:
        return self._trace(name, self.chunks_of_entity(name))

    def trace_relation(self, a: str, b: str) -> Trace:
        return self._trace(self._key(a, b), self.chunks_of_relation(a, b))

    # ---- plumbing -----------------------------------------------------------------------------------------

    def _build_chunk(self, chunk_id: str, rec: dict) -> Chunk:
        refs = tuple(SidecarRef(r.get("type", ""), r.get("id", "")) for r in (rec.get("sidecar") or {}).get("refs") or [])
        kinds = {KINDS.get(r.type, "text") for r in refs} or {"text"}
        return Chunk(chunk_id, rec.get("file_path", ""), "text" if "text" in kinds else sorted(kinds)[0],
                     rec.get("content", ""), int(rec.get("tokens") or 0), int(rec.get("chunk_order_index") or 0), refs)

    @staticmethod
    def _table(t: dict) -> TableContent:
        raw = t.get("content", "")
        try:
            rows = tuple(tuple(str(cell) for cell in row) for row in json.loads(raw)) if t.get("format") == "json" else ()
        except (ValueError, TypeError):
            rows = ()
        return TableContent(rows, t.get("caption", ""), tuple(t.get("footnotes") or ()), raw)

    def _evidence(self, chunk_ids: list[str]) -> list[Evidence]:
        return [e for e in (self.evidence_of_chunk(c) for c in chunk_ids) if e is not None]

    def _trace(self, item: Item, chunk_ids: list[str]) -> Trace:
        steps = []
        for cid in chunk_ids:
            c = self.chunk(cid)
            if c is not None:
                steps.append((c, tuple(self.blocks_of_chunk(cid)), tuple(self.locations_of_chunk(cid))))
        return Trace(item, tuple(steps))

    def _reverse_index(self) -> tuple[dict[str, list[str]], dict[str, list[Relation]]]:
        if self._reverse is None:
            ents: dict[str, list[str]] = {}
            rels: dict[str, list[Relation]] = {}
            for name, ids in self._entity_chunks.items():
                for c in ids:
                    ents.setdefault(c, []).append(name)
            for pair, ids in self._relation_chunks.items():
                for c in ids:
                    rels.setdefault(c, []).append(pair)
            self._reverse = (ents, rels)
        return self._reverse

    @staticmethod
    def _key(a: str, b: str) -> Relation:
        """Relations are undirected: both orders name the same relation."""
        return (a, b) if a <= b else (b, a)

    def _read(self, name: str) -> dict:
        path = self.kg_dir / name
        return json.loads(path.read_text()) if path.exists() else {}

    def __repr__(self) -> str:
        return (f"Provenance({len(self._entity_chunks)} entities, {len(self._relation_chunks)} relations, "
                f"{len(self._records)} chunks)")
