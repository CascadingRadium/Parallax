"""Restore numeric superscripts using PDF glyph evidence, never digit patterns alone."""

from __future__ import annotations

import copy
import re


def restore_cell(text: str, glyphs: list[dict]) -> tuple[str, str]:
    """Insert ^{...} only when source text agrees and smaller digits are raised.

    Glyphs have c, flags, size, and origin fields. Preserve Docling's spelling and
    whitespace; only insert exponent markers. Return a reason for skipped cells.
    """
    glyphs = [g for g in glyphs if not g["c"].isspace()]
    offsets = [i for i, c in enumerate(text) if not c.isspace()]
    if not any(g["flags"] & 1 for g in glyphs):
        return text, "no_superscript"
    if "".join(g["c"] for g in glyphs) != "".join(text.split()):
        return text, "source_text_mismatch"
    ranges = []
    i = 0
    while i < len(glyphs):
        if not glyphs[i]["flags"] & 1:
            i += 1
            continue
        start = i
        while i < len(glyphs) and glyphs[i]["flags"] & 1:
            i += 1
        exponent = "".join(g["c"] for g in glyphs[start:i])
        if not start or not re.fullmatch(r"[+−-]?\d+", exponent):
            continue
        base = glyphs[start - 1]
        raised = glyphs[start:i]
        if not re.fullmatch(r"[A-Za-z0-9)]", base["c"]):
            continue
        if all(g["size"] <= 0.9 * base["size"] and g["origin"][1] <= base["origin"][1] - 0.15 * base["size"] for g in raised):
            ranges.append((offsets[start], offsets[i - 1] + 1))
    for start, end in reversed(ranges):
        text = text[:start] + "^{" + text[start:end] + "}" + text[end:]
    return text, "restored" if ranges else "unsupported_superscript"


def restore_tables(document: dict, pdf) -> tuple[dict, list[dict]]:
    """Use Docling cell boxes to select source glyphs; leave native JSON untouched."""
    import pymupdf

    output = copy.deepcopy(document)
    audit = []
    with pymupdf.open(pdf) as source:
        cache = {}
        for table in output.get("tables", []):
            pages = {p["page_no"] for p in table.get("prov", [])}
            if len(pages) != 1:
                audit.append({"table": table["self_ref"], "status": "skipped", "reason": "ambiguous_table_page"})
                continue
            page_no = next(iter(pages))
            if page_no not in cache:
                cache[page_no] = [
                    dict(c=char["c"], bbox=char["bbox"], origin=char["origin"], flags=span["flags"], size=span["size"])
                    for block in source[page_no - 1].get_text("rawdict")["blocks"]
                    for line in block.get("lines", [])
                    for span in line["spans"]
                    for char in span["chars"]
                ]
            for cell in table["data"].get("table_cells", []):
                bbox = cell.get("bbox")
                if not bbox:
                    continue
                x0, y0, x1, y1 = (bbox[k] for k in ("l", "t", "r", "b"))
                origin = bbox.get("coord_origin", "TOPLEFT")
                if origin == "BOTTOMLEFT":
                    height = source[page_no - 1].rect.height
                    y0, y1 = height - y0, height - y1
                elif origin != "TOPLEFT":
                    raise ValueError(f"unsupported cell coordinate origin: {origin}")
                rect = pymupdf.Rect(min(x0, x1) - 0.5, min(y0, y1) - 0.5, max(x0, x1) + 0.5, max(y0, y1) + 0.5)
                glyphs = [
                    g
                    for g in cache[page_no]
                    if rect.contains(pymupdf.Rect(g["bbox"]).tl + (pymupdf.Rect(g["bbox"]).br - pymupdf.Rect(g["bbox"]).tl) * 0.5)
                ]
                before = cell.get("text", "")
                after, reason = restore_cell(before, glyphs)
                if reason == "no_superscript":
                    continue
                audit.append(
                    dict(
                        table=table["self_ref"],
                        page=page_no,
                        row=cell["start_row_offset_idx"],
                        column=cell["start_col_offset_idx"],
                        original=before,
                        text=after,
                        status="restored" if after != before else "unchanged",
                        reason=reason,
                    )
                )
                cell["text"] = after
    return output, audit
