"""Convert a PDF with Docling, then preview evidence chunks over its native JSON.

This bypasses docling-serve and LightRAG's adapter; production ingestion is unchanged.
Model/cache downloads are placed in the experiment environment, not the home directory.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import logging
import os
import time
from collections import Counter
from pathlib import Path

from parallax.parsing.chunking import chunk_features, chunk_features_integrity
from parallax.parsing.feature_store import Feature


def native_features(document: dict, pdf: str) -> tuple[list[Feature], list[str]]:
    """Map native Docling body order, captions, cells, and item boxes into Features.

    Caption text is attached once to its owning visual. Furniture stays in the raw
    JSON but is excluded from evidence. Spanning table cells repeat their text in
    each covered grid slot; exact spans remain available in the raw JSON.
    """
    items = {item["self_ref"]: item for kind in ("texts", "tables", "pictures", "groups") for item in document.get(kind, [])}
    caption_refs = {c["$ref"] for kind in ("tables", "pictures") for v in document.get(kind, []) for c in v.get("captions", [])}
    features, warnings = [], []
    headings: list[tuple[int, str]] = []

    def text_of(ref):
        item = items[ref["$ref"]]
        return item.get("text") or item.get("orig", "")

    def walk(node):
        for child in node.get("children", []):
            item = items[child["$ref"]]
            if item["self_ref"].startswith("#/groups/"):
                yield from walk(item)
            else:
                yield item

    for item in walk(document["body"]):
        label = item.get("label", "")
        if item["self_ref"] in caption_refs or label in ("page_header", "page_footer"):
            continue
        if label == "caption":
            warnings.append(f"{item['self_ref']}: unlinked caption retained as text.")
        if label in ("section_header", "title"):
            depth = int(item.get("level", 1))
            while headings and headings[-1][0] >= depth:
                headings.pop()
            headings.append((depth, item.get("text", "")))
            continue
        positions = []
        for prov in item.get("prov", []):
            page = int(prov["page_no"])
            box = prov["bbox"]
            left, top, right, bottom = (float(box[k]) for k in ("l", "t", "r", "b"))
            origin = box.get("coord_origin", "TOPLEFT")
            if origin == "BOTTOMLEFT":
                height = float(document["pages"][str(page)]["size"]["height"])
                top, bottom = height - top, height - bottom
            elif origin != "TOPLEFT":
                raise ValueError(f"unsupported coordinate origin: {origin}")
            positions.append((page, (min(left, right), min(top, bottom), max(left, right), max(top, bottom))))
        kind = {"picture": "image", "table": "table", "formula": "equation"}.get(label, "text")
        rows = None
        text = item.get("text") or item.get("orig", "")
        if kind == "equation" and not item.get("text"):
            warnings.append(f"{item['self_ref']}: formula enrichment disabled; showing original PDF text and source crop, not LaTeX.")
        if kind in ("table", "image"):
            text = "\n".join(text_of(ref) for ref in item.get("captions", []))
            notes = [text_of(ref) for ref in item.get("footnotes", [])]
            if notes:
                text += "\nFootnotes: " + "\n".join(notes)
            if kind == "image" and not item.get("captions"):
                warnings.append(f"{item['self_ref']}: no linked caption; may be an uncaptioned panel. No inferred panel grouping.")
        if kind == "table":
            data = item["data"]
            grid = [[""] * data["num_cols"] for _ in range(data["num_rows"])]
            for cell in data.get("table_cells", []):
                r0, r1 = cell["start_row_offset_idx"], cell["end_row_offset_idx"]
                c0, c1 = cell["start_col_offset_idx"], cell["end_col_offset_idx"]
                if not (0 <= r0 < r1 <= len(grid) and 0 <= c0 < c1 <= data["num_cols"]):
                    raise ValueError(f"invalid cell span in {item['self_ref']}")
                for r in range(r0, r1):
                    for c in range(c0, c1):
                        grid[r][c] = cell.get("text", "")
            rows = tuple(tuple(row) for row in grid)
        if not positions:
            warnings.append(f"{item['self_ref']}: no source position; retained without page assignment.")
        if len({p for p, _ in positions}) > 1:
            warnings.append(f"{item['self_ref']}: Docling element spans pages; preserving it as one source unit.")
        seq = len(features) + 1
        features.append(
            Feature(
                id=f"{pdf}:{seq:06d}",
                pdf=pdf,
                seq=seq,
                type=kind,
                pages=tuple(sorted({p for p, _ in positions})),
                positions=tuple(positions),
                heading=headings[-1][1] if headings else "",
                parents=tuple(t for _, t in headings[:-1]),
                text=text.strip(),
                rows=rows,
                self_ref=item["self_ref"],
            )
        )
    return features, warnings


def render_sources(pdf: Path, output: Path, features: list[Feature]) -> list[Feature]:
    """Use Docling's boxes for crops; PyMuPDF only renders, without detecting layout."""
    from dataclasses import replace

    import pymupdf

    assets = output / "assets"
    assets.mkdir(exist_ok=True)
    rendered = []
    with pymupdf.open(pdf) as source:
        for f in features:
            image = ""
            if f.type in ("image", "table", "equation") and f.positions:
                page, box = f.positions[0]
                image = f"assets/page-{page:02d}-{f.type}-{f.seq}.png"
                source[page - 1].get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5), clip=pymupdf.Rect(box)).save(output / image)
            rendered.append(replace(f, image=image))
        for number, page in enumerate(source, 1):
            for f in features:
                color = {"image": (0.7, 0.2, 0.6), "table": (0.1, 0.6, 0.3), "equation": (0.8, 0.4, 0.1)}.get(f.type, (0.2, 0.4, 0.8))
                for p, box in f.positions:
                    if p == number:
                        page.draw_rect(box, color=color, width=0.7, overlay=True)
            page.get_pixmap(matrix=pymupdf.Matrix(0.8, 0.8)).save(assets / f"page-{number:02d}.png")
    return rendered


def convert(pdf: Path, output: Path, device: str, threads: int, cache: Path) -> tuple[dict, str]:
    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions()
    options.do_ocr = False  # This sample is born-digital, not scanned.
    options.do_table_structure = True
    options.accelerator_options = AcceleratorOptions(device=AcceleratorDevice(device), num_threads=threads)
    converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
    start = time.monotonic()
    converted = converter.convert(pdf)
    status = converted.status.value
    if status != "success":
        raise RuntimeError(f"Docling conversion returned {status}: {converted.errors}")
    document = converted.document.export_to_dict()
    (output / "docling.json").write_text(json.dumps(document, indent=2))
    (output / "docling.md").write_text(converted.document.export_to_markdown())
    (output / "conversion.json").write_text(
        json.dumps(
            {
                "status": status,
                "seconds": time.monotonic() - start,
                "device": device,
                "threads": threads,
                "ocr": False,
                "table_structure": True,
                "docling_version": importlib.metadata.version("docling"),
                "source_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
                "cache": str(cache.resolve()),
                "model_snapshots": {
                    folder.parent.name.removeprefix("models--").replace("--", "/"): sorted(p.name for p in folder.iterdir())
                    for folder in (cache / "huggingface" / "hub").glob("models--*/snapshots")
                },
            },
            indent=2,
        )
    )
    return document, status


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--docling-json", type=Path, help="reuse a previous native Docling export instead of converting")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--strategy", choices=("original", "integrity"), default="integrity", help="select the chunking function")
    parser.add_argument("--target-words", type=int, help="default: original=300, integrity=800")
    parser.add_argument("--max-words", type=int, help="default: original=500, integrity=1200")
    args = parser.parse_args()
    default_target, default_max = (300, 500) if args.strategy == "original" else (800, 1200)
    args.target_words = default_target if args.target_words is None else args.target_words
    args.max_words = default_max if args.max_words is None else args.max_words
    if not 0 < args.target_words <= args.max_words or args.threads < 1:
        parser.error("require 0 < target-words <= max-words and threads >= 1")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("output directory must be empty or new")
    args.output.mkdir(parents=True, exist_ok=True)
    cache = Path(".venvs/docling-preview/cache").resolve()
    os.environ.setdefault("HF_HOME", str(cache / "huggingface"))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache))
    os.environ.setdefault("OMP_NUM_THREADS", str(args.threads))
    logging.basicConfig(level=logging.INFO)
    if args.docling_json:
        document = json.loads(args.docling_json.read_text())
        status = "reused_native_json"
        (args.output / "docling.json").write_text(json.dumps(document, indent=2))
    else:
        document, status = convert(args.pdf, args.output, args.device, args.threads, cache)
    from table_superscripts import restore_tables

    formatted, corrections = restore_tables(document, args.pdf)
    (args.output / "table-formatting.json").write_text(json.dumps(corrections, indent=2))
    features, warnings = native_features(formatted, args.pdf.name)
    features = render_sources(args.pdf, args.output, features)
    chunker = {"original": chunk_features, "integrity": chunk_features_integrity}[args.strategy]
    chunks = chunker(features, target_words=args.target_words, max_words=args.max_words)
    # Reuse the first experiment's renderer/baseline, with identical budgets.
    from chunking_preview import fixed_baseline, write_report

    fixed = fixed_baseline(features, args.target_words)
    summary = dict(
        strategy=args.strategy,
        chunking_function=chunker.__name__,
        features=dict(Counter(f.type for f in features)),
        layout_chunks=dict(Counter(c.kind for c in chunks)),
        fixed_chunks=len(fixed),
        fixed_cross_page_chunks=sum(len(c["pages"]) > 1 for c in fixed),
        layout_cross_page_chunks=sum(len(c.pages) > 1 for c in chunks),
        visual_chunks_with_explicit_context=sum(bool(c.context_ids) for c in chunks),
        table_shapes=[
            {"ref": f.self_ref, "pages": f.pages, "rows": len(f.rows or ()), "columns": len(f.rows[0]) if f.rows else 0}
            for f in features
            if f.type == "table"
        ],
        target_words=args.target_words,
        max_words=args.max_words,
        restored_table_cells=sum(c["status"] == "restored" for c in corrections),
    )
    result = dict(
        document=args.pdf.name,
        sha256=hashlib.sha256(args.pdf.read_bytes()).hexdigest(),
        source_path=str(args.pdf.resolve()),
        parser=f"Docling {importlib.metadata.version('docling')}",
        status=status,
        bbox_origin="TOPLEFT",
        native_json_input=str(args.docling_json) if args.docling_json else None,
        limitations="Real Docling output with a direct native-JSON adapter, not LightRAG's bundle adapter. "
        "OCR disabled for this born-digital sample; no formula enrichment, VLM descriptions, KG construction, "
        "or retrieval scoring. Word budgets, not model tokens. Large tables remain atomic. "
        "Detected figures/tables still need inspection. Numeric superscripts are restored from matching source PDF glyphs; "
        "raw Docling JSON remains unchanged. Source images are rendered from Docling boxes.",
        pages=sorted({p for f in features for p in f.pages}),
        summary=summary,
        warnings=warnings,
        features=[f.to_dict() for f in features],
        layout_chunks=[c.to_dict() for c in chunks],
        fixed_chunks=fixed,
    )
    (args.output / "chunks.json").write_text(json.dumps(result, indent=2))
    write_report(args.output, result)
    print(json.dumps(summary, indent=2))
    print(f"Preview: {args.output / 'preview.html'}")


if __name__ == "__main__":
    main()
