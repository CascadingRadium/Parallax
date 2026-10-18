"""Citations: which document pages a retrieved LightRAG chunk came from.

LightRAG's query results cite whole files only. Each chunk record, however, lists the sidecar items it was built
from (text blocks, tables, drawings), and Docling's sidecar files in `docling_dir/__parsed__/<pdf>.parsed/` give
every text block its page numbers (`positions[].anchor`); tables and drawings point at the block that holds them.
A block that spans several pages gives all of them, so a table or image is cited with its block's pages.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from lightrag.constants import PARSED_DIR_NAME

KINDS = {"block": "text", "table": "table", "drawing": "image", "equation": "equation"}


@dataclass(frozen=True)
class Citation:
    document: str                 # PDF filename
    pages: tuple[int, ...]        # 1-based page numbers, sorted; empty when the sidecar has no position for the chunk
    kind: str                     # "text", "table", "image" or "equation"
    excerpt: str = ""             # start of the chunk text

    def __str__(self) -> str:
        pages = ", ".join(map(str, self.pages))
        return f"{self.document}" + (f" p.{pages}" if pages else "") + f" ({self.kind})"


class PageIndex:
    """Chunk -> pages, read from the Docling sidecar of each parsed PDF (loaded once per PDF)."""

    def __init__(self, docling_dir: str | Path):
        self.parsed_root = Path(docling_dir) / PARSED_DIR_NAME
        self._cache: dict[str, dict] = {}        # every PDF's sidecar, kept: a scan across hundreds of PDFs must not reload them

    def cite(self, document: str, chunk: dict) -> Citation:
        """The Citation for a LightRAG text-chunk record (its `sidecar.refs` and `content`)."""
        refs = (chunk.get("sidecar") or {}).get("refs") or []
        sidecar = self._load(document)
        pages: set[int] = set()
        for ref in refs:
            block_id = ref.get("id") if ref.get("type") == "block" else sidecar["owner"].get(ref.get("id"))
            pages |= sidecar["pages"].get(block_id, set())
        kinds = {KINDS.get(r.get("type"), "text") for r in refs} or {"text"}
        kind = "text" if "text" in kinds else sorted(kinds)[0]
        return Citation(document, tuple(sorted(pages)), kind, " ".join((chunk.get("content") or "").split())[:200])

    # -- block-level lookups (the sidecar hops of the provenance chain) ----------------------------------------

    def blocks_of_ref(self, document: str, ref_type: str, ref_id: str) -> list[str]:
        """The text block a sidecar ref lives in: a block is itself, a table or drawing points at its block."""
        if ref_type == "block":
            return [ref_id]
        owner = self._load(document)["owner"].get(ref_id)
        return [owner] if owner else []

    def positions_of_block(self, document: str, block_id: str) -> list[tuple[int, tuple[float, ...], str]]:
        """(page, bbox [x0, y0, x1, y1], origin) for every place a block sits; origin is the bbox coordinate origin."""
        return list(self._load(document)["positions"].get(block_id, []))

    def pages_of_block(self, document: str, block_id: str) -> list[int]:
        return sorted({page for page, _, _ in self.positions_of_block(document, block_id)})

    def table(self, document: str, table_id: str) -> dict | None:
        """The sidecar record of a table (rows in `content`, plus caption and footnotes)."""
        return self._load(document)["tables"].get(table_id)

    def drawing(self, document: str, drawing_id: str) -> dict | None:
        """The sidecar record of a drawing, with `file` set to the absolute path of its image."""
        return self._load(document)["drawings"].get(drawing_id)

    def _load(self, document: str) -> dict:
        """{"positions": block id -> [(page, bbox, origin)], "pages": block id -> page set,
            "owner": table/drawing id -> block id}; empty if the PDF has no sidecar."""
        if document not in self._cache:
            self._cache[document] = self._read_sidecar(document)
        return self._cache[document]

    def _read_sidecar(self, document: str) -> dict:
        folder = self.parsed_root / f"{document}.parsed"
        out: dict = {"positions": {}, "pages": {}, "owner": {}, "tables": {}, "drawings": {}}
        for blocks in folder.glob("*.blocks.jsonl"):
            doc_origin = ""
            for line in blocks.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("type") == "meta":
                    doc_origin = (row.get("bbox_attributes") or {}).get("origin", "")
                elif row.get("type") == "content":
                    found = [(int(p["anchor"]), tuple(float(v) for v in p.get("range") or ()), p.get("origin") or doc_origin)
                             for p in row.get("positions", [])
                             if p.get("type") == "bbox" and str(p.get("anchor", "")).isdigit()]
                    out["positions"][row["blockid"]] = found
                    out["pages"][row["blockid"]] = {page for page, _, _ in found}
        for name, key in (("drawings", "drawings"), ("tables", "tables")):
            for f in folder.glob(f"*.{name}.json"):
                items = json.loads(f.read_text()).get(key, {})
                for item in (items.values() if isinstance(items, dict) else items):     # keyed by id, or a plain list
                    out["owner"][item["id"]] = item.get("blockid")
                    if name == "drawings" and item.get("path"):
                        item = {**item, "file": str(folder / item["path"])}
                    out[name][item["id"]] = item
        return out
