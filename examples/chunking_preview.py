"""CPU-only PDF evidence preview. Use --help for options; outputs record limitations."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
from collections import Counter
from pathlib import Path

import pymupdf

from parallax.parsing.chunking import chunk_features
from parallax.parsing.feature_store import Feature

CAPTION = re.compile(r"^(Figure|Table)\s+(\d+)\s*:", re.I)
HEADING = re.compile(r"^(?:\d+(?:\.\d+)*\s+[A-Z]|Abstract$|References$)")


def extract_features(pdf: Path, output: Path) -> tuple[list[Feature], list[str]]:
    """Preview adapter, not Docling: detected tables and caption-associated figure crops.

    Figure regions are heuristic candidates assembled from images or vector paths
    above a caption. This intentionally records warnings instead of claiming OCR,
    exact layout detection, equation detection, or VLM understanding.
    """
    features, warnings = [], []
    assets = output / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    heading = ""
    with pymupdf.open(pdf) as doc:
        for number, page in enumerate(doc, 1):
            blocks = [b for b in page.get_text("dict", sort=True)["blocks"] if b["type"] == 0]
            records = []
            for i, block in enumerate(blocks):
                text = "\n".join("".join(s["text"] for s in line["spans"]) for line in block["lines"]).strip()
                if text and not (text.isdigit() and block["bbox"][1] > page.rect.height * 0.9):
                    records.append((i, pymupdf.Rect(block["bbox"]), text))
            captions = [(i, box, text) for i, box, text in records if CAPTION.match(text)]
            tables = page.find_tables().tables
            visual = []
            used_captions = set()
            for i, table in enumerate(tables):
                box = pymupdf.Rect(table.bbox)
                warnings.append(
                    f"Page {number}: detected table cells are unvalidated and may merge rows "
                    "or lose numerical formatting; use the crop to verify."
                )
                candidates = [
                    (j, b, t)
                    for j, b, t in captions
                    if t.lower().startswith("table") and j not in used_captions and min(abs(b.y1 - box.y0), abs(b.y0 - box.y1)) < 100
                ]
                cap = min(candidates, key=lambda c: min(abs(c[1].y1 - box.y0), abs(c[1].y0 - box.y1)), default=None)
                if cap:
                    used_captions.add(cap[0])
                visual.append(("table", box, cap, tuple(tuple("" if c is None else str(c) for c in row) for row in table.extract()), i))
            image_boxes = [pymupdf.Rect(i["bbox"]) for i in page.get_image_info()]
            paths = [pymupdf.Rect(d["rect"]) for d in page.get_drawings()]
            for index, (j, capbox, text) in enumerate(captions):
                if not text.lower().startswith("figure"):
                    continue
                floor = max((b.y1 for _, b, t in captions[:index] if t.lower().startswith("figure")), default=0)
                candidates = [b for b in image_boxes if b.y1 <= capbox.y0 + 5 and b.y0 >= floor and b.get_area() > 100]
                if not candidates:
                    candidates = [b for b in paths if b.y1 <= capbox.y0 + 5 and b.y0 >= floor and b.get_area() > 20]
                if not candidates:
                    warnings.append(f"Page {number}: no crop found for {text.split(':')[0]}; retained caption as text.")
                    continue
                region = pymupdf.Rect(candidates[0])
                for box in candidates[1:]:
                    region |= box
                # Include labels within the diagram's vertical span, but not the caption.
                for _, box, _ in records:
                    if box.y0 >= region.y0 - 10 and box.y1 <= region.y1 + 10:
                        region |= box
                used_captions.add(j)
                visual.append(("image", region, (j, capbox, text), None, j))
                warnings.append(f"Page {number}: {text.split(':')[0]} crop is heuristic; inspect the preview.")
            events = []
            for j, box, text in records:
                if j in used_captions:
                    continue
                # Visual labels/cells stay inside their visual evidence unit.
                if any((box & region).get_area() / max(box.get_area(), 1) > 0.5 for _, region, _, _, _ in visual):
                    continue
                events.append((box.y0, "text", box, text, None, ""))
            for kind, region, cap, rows, index in visual:
                crop = f"assets/page-{number:02d}-{kind}-{index}.png"
                page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5), clip=region).save(output / crop)
                boxes = region | cap[1] if cap else region
                events.append((boxes.y0, kind, boxes, cap[2] if cap else "Uncaptioned detected table", rows, crop))
            events.sort(key=lambda e: (e[0], e[2].x0))
            for _, kind, box, _, _, _ in events:
                color = {"text": (0.2, 0.4, 0.8), "image": (0.7, 0.2, 0.6), "table": (0.1, 0.6, 0.3)}[kind]
                page.draw_rect(box, color=color, width=0.7, overlay=True)
            annotated = page.get_pixmap(matrix=pymupdf.Matrix(0.8, 0.8))
            annotated.save(assets / f"page-{number:02d}.png")
            for _, kind, box, text, rows, image in events:
                if kind == "text" and len(text.split()) < 20 and HEADING.match(text):
                    heading = " ".join(text.split())
                seq = len(features) + 1
                features.append(
                    Feature(
                        id=f"{pdf.name}:{seq:06d}",
                        pdf=pdf.name,
                        seq=seq,
                        type=kind,
                        pages=(number,),
                        positions=((number, tuple(box)),),
                        heading=heading,
                        text=text,
                        rows=rows,
                        image=image,
                        self_ref=f"preview/page/{number}/element/{seq}",
                    )
                )
    return features, warnings


def fixed_baseline(features: list[Feature], words: int) -> list[dict]:
    """Fixed word windows over the same extracted evidence, without overlap."""
    stream = []
    for f in features:
        content = f.text + ("\n" + "\n".join(" | ".join(r) for r in f.rows) if f.rows else "")
        stream.extend((word, f.id, f.pages) for word in content.split())
    return [
        dict(
            id=f"fixed:{i // words + 1:06d}",
            text=" ".join(w for w, _, _ in part),
            source_ids=list(dict.fromkeys(s for _, s, _ in part)),
            pages=sorted({p for _, _, pages in part for p in pages}),
        )
        for i in range(0, len(stream), words)
        if (part := stream[i : i + words])
    ]


def write_report(output: Path, result: dict) -> None:
    def esc(value):
        return html.escape(str(value), quote=True)

    def cell_html(value):
        return re.sub(r"\^\{([+−\-]?\d+)\}", r"<sup>\1</sup>", esc(value))

    cards = []
    for c in result["layout_chunks"]:
        image = f'<img class="crop" src="{esc(c["image"])}" alt="Source crop">' if c["image"] else ""
        table = ""
        if c["rows"]:
            table = (
                "<table>"
                + "".join("<tr>" + "".join(f"<td>{cell_html(cell)}</td>" for cell in row) + "</tr>" for row in c["rows"])
                + "</table>"
            )
        cards.append(
            f"<article><h3>{esc(c['id'])} · {esc(c['kind'])}</h3>"
            f"<p>Pages {esc(c['pages'])} · Section: {esc(' / '.join(c['section']))}</p>"
            f"<p>Target sources: {esc(c['source_ids'])}</p><pre>{esc(c['text'])}</pre>{image}{table}"
            f"<details><summary>Separate extraction context</summary><p>{esc(c['context_ids'])}</p>"
            f"<pre>{esc(c['context'])}</pre></details></article>"
        )
    baseline = "".join(
        f"<article><h3>{esc(c['id'])} · Pages {esc(c['pages'])}</h3><pre>{esc(c['text'])}</pre></article>" for c in result["fixed_chunks"]
    )
    page_links = " ".join(f'<a href="assets/page-{p:02d}.png">Page {p}</a>' for p in result["pages"])
    report = (
        '<!doctype html><meta charset="utf-8"><title>Chunking preview</title><style>'
        "body{font:16px system-ui;max-width:1100px;margin:32px auto;padding:0 16px;background:#f4f5f7}"
        "article{background:white;padding:20px;margin:16px 0;border:1px solid #ccd3dd;border-radius:8px}"
        "pre{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.6 system-ui}.crop{max-width:100%;max-height:650px}"
        "table{border-collapse:collapse;display:block;overflow:auto}td{border:1px solid #ccc;padding:5px}"
        "h3{overflow-wrap:anywhere}a{margin-right:12px}</style>"
    )
    report += f"<h1>Chunking preview: {esc(result['document'])}</h1><p>{esc(result['limitations'])}</p>"
    report += "<h2>Summary</h2><pre>" + esc(json.dumps(result["summary"], indent=2)) + "</pre>"
    report += "<h2>Source pages</h2>" + page_links + "<h2>Layout-aware evidence</h2>" + "".join(cards)
    report += "<h2>Fixed word-window comparison</h2>" + baseline
    report += "<h2>Extraction warnings</h2><pre>" + esc("\n".join(result["warnings"])) + "</pre>"
    (output / "preview.html").write_text(report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-words", type=int, default=300)
    parser.add_argument("--max-words", type=int, default=500)
    args = parser.parse_args()
    if not 0 < args.target_words <= args.max_words:
        parser.error("require 0 < target-words <= max-words")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("output directory must be empty or new")
    args.output.mkdir(parents=True, exist_ok=True)
    features, warnings = extract_features(args.pdf, args.output)
    chunks = chunk_features(features, target_words=args.target_words, max_words=args.max_words)
    fixed = fixed_baseline(features, args.target_words)
    summary = dict(
        features=dict(Counter(f.type for f in features)),
        layout_chunks=dict(Counter(c.kind for c in chunks)),
        fixed_chunks=len(fixed),
        fixed_cross_page_chunks=sum(len(c["pages"]) > 1 for c in fixed),
        layout_cross_page_chunks=sum(len(c.pages) > 1 for c in chunks),
        visual_chunks_with_explicit_context=sum(bool(c.context_ids) for c in chunks),
        target_words=args.target_words,
        max_words=args.max_words,
    )
    result = dict(
        document=args.pdf.name,
        sha256=hashlib.sha256(args.pdf.read_bytes()).hexdigest(),
        source_path=str(args.pdf.resolve()),
        parser=f"PyMuPDF {pymupdf.VersionBind}",
        bbox_origin="TOPLEFT",
        limitations="Experimental PyMuPDF adapter, not Docling or LightRAG. Figure crops and headings are heuristic. "
        "No OCR, VLM descriptions, KG extraction, retrieval scoring, or model-token budgeting. "
        "Large tables remain atomic; this is not a TopoGraphRAG-Bench evaluation.",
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
