from __future__ import annotations

import base64
import json
from pathlib import Path

from lightrag.sidecar.ir import IRPosition
from lightrag.utils import validate_file_path_security

from parallax.corpus import Corpus
from parallax.layout import EquationRegion, ImageRegion, Region, TableRegion, parse_layout


class Provenance:
    def __init__(self, corpus: Corpus) -> None:
        self.corpus = corpus
        self.layouts: dict[str, list[Region]] = {}
        self.sidecars: dict[str, dict] = {}

    def view(self, chunk_id: str, record: dict) -> dict:
        name = record["file_path"]
        view = {"chunk_id": chunk_id, "file_path": name, "text": record["content"]}
        view |= {"tables": [], "images": [], "equations": [], "coordinates": []}
        folder = self.corpus.layout_dir(name)
        if folder.exists():
            if name not in self.layouts:
                with (folder / "layout.jsonl").open("rb") as file:
                    self.layouts[name] = parse_layout(file)
            return self.layout_view(view, self.layouts[name][record["chunk_order_index"]], folder)
        if name not in self.sidecars:
            self.sidecars[name] = read_sidecar(self.corpus.sidecar_dir(name))
        return self.sidecar_view(view, record, self.sidecars[name])

    def relative(self, path: str | Path) -> str:
        return str(Path(path).resolve().relative_to(self.corpus.root.resolve())) if path else ""

    def layout_view(self, view: dict, row: Region, folder: Path) -> dict:
        view["layout"] = row.layout
        kind = {"text": "block", "image": "drawing"}.get(row.type, row.type)
        view["coordinates"].append({"page": row.page_idx + 1, "type": kind, "bbox": row.bbox, "origin": "LEFTTOP"})
        if isinstance(row, TableRegion):
            footnote = [row.table_footnote] if row.table_footnote else []
            view["tables"].append({"content": row.ocr_text or "", "caption": row.table_caption or "", "footnotes": footnote})
        elif isinstance(row, EquationRegion):
            view["equations"].append({"latex": row.text, "caption": row.caption or ""})
        elif isinstance(row, ImageRegion) and (folder / row.img_path).is_file():
            view["images"].append({"file": self.relative(folder / row.img_path), "caption": row.img_caption or ""})
        return view

    def sidecar_view(self, view: dict, record: dict, doc: dict) -> dict:
        for ref in record["sidecar"]["refs"]:
            kind, ref_id = ref["type"], ref["id"]
            block = ref_id if kind == "block" else doc["owner"].get(ref_id)
            for page, bbox, origin in doc["positions"].get(block, []):
                view["coordinates"].append({"page": page, "type": kind, "bbox": bbox, "origin": origin})
            if kind == "table":
                table = doc["tables"][ref_id]
                content = json.loads(table["content"]) if table.get("format") == "json" else table.get("content", "")
                view["tables"].append({"content": content, "caption": table.get("caption", ""), "footnotes": table.get("footnotes", [])})
            elif kind == "equation":
                equation = doc["equations"][ref_id]
                view["equations"].append({"latex": equation.get("content", ""), "caption": equation.get("caption", "")})
            elif kind == "drawing":
                drawing = doc["drawings"][ref_id]
                view["images"].append({"file": self.relative(drawing.get("file", "")), "caption": drawing.get("caption", "")})
        return view


def render(view: dict, text: str, corpus: Corpus) -> dict:
    chunk = {key: value for key, value in view.items() if key != "file_path"}
    chunk["text"] = text
    chunk["images"] = [
        {"image": base64.b64encode((corpus.root / image["file"]).read_bytes()).decode(), "caption": image["caption"]}
        for image in view["images"]
    ]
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
