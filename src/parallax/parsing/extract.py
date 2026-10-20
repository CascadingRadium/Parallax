"""Docling's output for one PDF -> its features.

Docling's raw bundle is normalised by LightRAG's own Docling adapter (the one its parse stage uses) into blocks, tables, images
and equations with their pages and boxes. Here each of those becomes one `Feature` with an id made by us, in reading order:
a block's text first, then its tables, images and equations.
"""

from __future__ import annotations

import re
from pathlib import Path

from lightrag.parser.external.docling import DoclingIRBuilder

from parallax.parsing.feature_store import Feature, make_feature_id

_PLACEHOLDER = re.compile(r"\{\{(TBL|IMG|EQ|EQI):([^}]+)\}\}")


def features_from_bundle(pdf: str, bundle_dir: Path) -> tuple[list[Feature], str]:
    """The features of `pdf` from Docling's bundle in `bundle_dir`, and the coordinate origin of their boxes (e.g. LEFTBOTTOM)."""
    ir = DoclingIRBuilder().normalize_from_workdir(bundle_dir, document_name=pdf)
    assets = {a.ref: a for a in ir.assets}
    out: list[Feature] = []

    def add(type_: str, block, **fields) -> None:
        seq = len(out) + 1
        positions = tuple(
            (int(p.anchor), tuple(float(v) for v in p.range or ())) for p in block.positions if p.type == "bbox" and str(p.anchor).isdigit()
        )
        out.append(
            Feature(
                id=make_feature_id(pdf, seq),
                pdf=pdf,
                seq=seq,
                type=type_,
                pages=tuple(sorted({page for page, _ in positions})),
                positions=positions,
                heading=block.heading,
                parents=tuple(block.parent_headings),
                **fields,
            )
        )

    for block in ir.blocks:
        inline = {e.placeholder_key: e.latex for e in block.equations if not e.is_block}

        def latex(m, inline=inline):
            return inline.get(m.group(2), "") if m.group(1) == "EQI" else ""

        text = _PLACEHOLDER.sub(latex, block.content_template).strip()
        if text:
            add("text", block, text=text)
        for t in block.tables:
            add(
                "table",
                block,
                text=t.caption,
                rows=tuple(tuple(map(str, r)) for r in t.rows) if t.rows is not None else None,
                html=t.html,
                self_ref=t.self_ref,
            )
        for d in block.drawings:
            asset = assets.get(d.asset_ref)
            add(
                "image",
                block,
                text=d.caption,
                image=_relative(asset.source, bundle_dir) if asset and asset.source else "",
                self_ref=d.self_ref,
            )
        for e in block.equations:
            if e.is_block:
                add("equation", block, text=e.caption, latex=e.latex, self_ref=e.self_ref)
    return out, (ir.bbox_attributes or {}).get("origin", "")


def _relative(source, root: Path) -> str:
    try:
        return str(Path(source).relative_to(root))
    except ValueError:
        return Path(source).name
