from __future__ import annotations

import base64
import json
from pathlib import Path

from lightrag import LightRAG
from lightrag.sidecar.ir import IRPosition
from lightrag.utils import validate_file_path_security

from parallax.corpus import Corpus
from parallax.layout import EquationRegion, ImageRegion, TableRegion, parse_layout


async def build_chunk(hit: dict, rag: LightRAG, corpus: Corpus) -> dict:
    chunk_id = hit["chunk_id"]
    content = hit["content"]
    name = hit["file_path"]

    chunk = {"chunk_id": chunk_id, "text": content, "tables": [], "images": [], "equations": [], "coordinates": []}
    record = await rag.text_chunks.get_by_id(chunk_id)
    if corpus.layout_dir(name).exists():
        return add_layout_row(chunk, record, corpus.layout_dir(name))

    doc = read_sidecar(corpus.sidecar_dir(name))
    owner = doc["owner"]
    positions = doc["positions"]
    tables = doc["tables"]
    equations = doc["equations"]
    drawings = doc["drawings"]

    for ref in record["sidecar"]["refs"]:
        kind, ref_id = ref["type"], ref["id"]

        if kind == "block":
            block = ref_id
        else:
            block = owner.get(ref_id)

        for page, bbox, origin in positions.get(block, []):
            chunk["coordinates"].append({"page": page, "type": kind, "bbox": bbox, "origin": origin})

        if kind == "table":
            table = tables[ref_id]
            if table.get("format") == "json":
                content = json.loads(table["content"])
            else:
                content = table.get("content", "")
            caption = table.get("caption", "")
            footnote = table.get("footnotes", [])
            chunk["tables"].append({"content": content, "caption": caption, "footnotes": footnote})
        elif kind == "equation":
            equation = equations[ref_id]
            latex = equation.get("content", "")
            caption = equation.get("caption", "")
            chunk["equations"].append({"latex": latex, "caption": caption})
        elif kind == "drawing":
            drawing = drawings[ref_id]
            image = Path(drawing.get("file", ""))
            caption = drawing.get("caption", "")
            chunk["images"].append(
                {
                    "image": base64.b64encode(image.read_bytes()).decode(),
                    "caption": caption,
                }
            )
    return chunk


def add_layout_row(chunk: dict, record: dict, folder: Path) -> dict:
    with (folder / "layout.jsonl").open("rb") as file:
        row = parse_layout(file)[record["chunk_order_index"]]

    chunk["layout"] = row.layout
    kind = {"text": "block", "image": "drawing"}.get(row.type, row.type)
    chunk["coordinates"].append({"page": row.page_idx + 1, "type": kind, "bbox": row.bbox, "origin": "LEFTTOP"})

    if isinstance(row, TableRegion):
        content = row.ocr_text or ""
        caption = row.table_caption or ""
        footnote = [row.table_footnote] if row.table_footnote else []
        chunk["tables"].append({"content": content, "caption": caption, "footnotes": footnote})
    elif isinstance(row, EquationRegion):
        latex = row.text
        caption = row.caption or ""
        chunk["equations"].append({"latex": latex, "caption": caption})
    elif isinstance(row, ImageRegion) and (folder / row.img_path).is_file():
        image = (folder / row.img_path).read_bytes()
        caption = row.img_caption or ""
        chunk["images"].append({"image": base64.b64encode(image).decode(), "caption": caption})
    return chunk


def read_sidecar(folder: Path) -> dict:
    sidecar: dict = {"positions": {}, "owner": {}, "tables": {}, "drawings": {}, "equations": {}}
    for blocks in folder.glob("*.blocks.jsonl"):
        document_origin = ""
        for line in blocks.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("type") == "meta":
                document_origin = (row.get("bbox_attributes") or {}).get("origin", "")
            elif row.get("type") == "content":
                positions = [IRPosition(**p) for p in row.get("positions", [])]
                sidecar["positions"][row["blockid"]] = [
                    (int(p.anchor), p.range, p.origin or document_origin) for p in positions if p.type == "bbox"
                ]
    for kind in ("tables", "drawings", "equations"):
        for path in folder.glob(f"*.{kind}.json"):
            items = json.loads(path.read_text()).get(kind, {})
            for item in items.values() if isinstance(items, dict) else items:
                sidecar["owner"][item["id"]] = item.get("blockid")
                image = validate_file_path_security(item.get("path", ""), folder) if kind == "drawings" and item.get("path") else None
                sidecar[kind][item["id"]] = {**item, "file": str(image)} if image else item
    return sidecar
