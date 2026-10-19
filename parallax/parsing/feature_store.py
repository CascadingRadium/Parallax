"""FeatureStore: the database the Docling wrapper owns, in `Settings.features_dir`.

    meta.json           the mapping  pdf name -> feature ids  (plus a little bookkeeping), persisted next to the data
    db/<pdf>.jsonl      the features themselves, one JSON object per line, each keyed by its feature id
    bundles/<pdf>/      Docling's raw output for the PDF (its JSON, markdown, images): what LightRAG's Docling engine reads

A PDF is identified by its file name only. Every feature gets an id made by the wrapper, not by Docling: the PDF name, a colon
and a counter that starts at 1 and only goes up inside that PDF (`1303434.pdf:000001`). `meta.json` is the commit point: a PDF
"has features" only once its entry is there, so a crash half way through leaves nothing the store would trust.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

META_VERSION = 1
TYPES = ("text", "table", "image", "equation")


class FeatureExists(Exception):
    """Features for this PDF name are already stored; the wrapper rejects a second request for the same name."""


def make_feature_id(pdf: str, seq: int) -> str:
    return f"{pdf}:{seq:06d}"


def pdf_of_feature(feature_id: str) -> str:
    """The PDF name a feature id belongs to (the part before the last colon)."""
    return feature_id.rsplit(":", 1)[0]


@dataclass(frozen=True)
class Feature:
    """One thing Docling found in a PDF: a block of text, a table, an image or an equation."""
    id: str
    pdf: str
    seq: int                                              # 1, 2, 3 ... in reading order inside the PDF
    type: str                                             # "text" | "table" | "image" | "equation"
    pages: tuple[int, ...] = ()                           # 1-based pages it sits on
    positions: tuple[tuple[int, tuple[float, ...]], ...] = ()   # (page, [x0, y0, x1, y1]); the origin is in the PDF's metadata
    heading: str = ""
    parents: tuple[str, ...] = ()                         # the headings above it, outermost first
    text: str = ""                                        # the text; for a table, image or equation its caption
    rows: tuple[tuple[str, ...], ...] | None = None       # a table's rows
    html: str | None = None                               # a table stored as HTML instead of rows
    image: str = ""                                       # an image's file, relative to the PDF's bundle folder
    latex: str = ""                                       # an equation's LaTeX
    self_ref: str = ""                                    # where it lives in Docling's own JSON, e.g. "#/tables/0"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Feature":
        return cls(
            id=d["id"], pdf=d["pdf"], seq=int(d["seq"]), type=d["type"], pages=tuple(d.get("pages", ())),
            positions=tuple((int(p), tuple(float(v) for v in box)) for p, box in d.get("positions", ())),
            heading=d.get("heading", ""), parents=tuple(d.get("parents", ())), text=d.get("text", ""),
            rows=None if d.get("rows") is None else tuple(tuple(map(str, r)) for r in d["rows"]),
            html=d.get("html"), image=d.get("image", ""), latex=d.get("latex", ""), self_ref=d.get("self_ref", ""))


class FeatureStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self._lock = threading.Lock()
        self._meta: dict | None = None

    # -- the pdf name -> feature ids mapping -----------------------------------------------------------------------

    def has(self, pdf: str) -> bool:
        return pdf in self._load()["pdfs"]

    def pdfs(self) -> list[str]:
        return sorted(self._load()["pdfs"])

    def ids(self, pdf: str) -> list[str]:
        """The feature ids of a PDF, in order; empty if it has none."""
        return list(self._load()["pdfs"].get(pdf, {}).get("feature_ids", []))

    def info(self, pdf: str) -> dict:
        """The PDF's bookkeeping (feature count, source size, when it was added, the bbox origin), without the id list."""
        entry = self._load()["pdfs"].get(pdf)
        return {k: v for k, v in entry.items() if k != "feature_ids"} if entry else {}

    def __len__(self) -> int:
        return len(self._load()["pdfs"])

    # -- the features ------------------------------------------------------------------------------------------------

    def features(self, pdf: str) -> list[Feature]:
        if not self.has(pdf):
            return []
        path = self._db_path(pdf)
        return [Feature.from_dict(json.loads(line)) for line in path.read_text().splitlines() if line.strip()]

    def feature(self, feature_id: str) -> Feature | None:
        """One feature by its id (reads that PDF's file)."""
        pdf = pdf_of_feature(feature_id)
        if feature_id not in self.ids(pdf):
            return None
        return next((f for f in self.features(pdf) if f.id == feature_id), None)

    def bundle_dir(self, pdf: str) -> Path:
        """Docling's raw output for a PDF (where its images live)."""
        return self.root / "bundles" / pdf

    def staging_dir(self, pdf: str) -> Path:
        """Where a bundle is written before it is committed."""
        return self.root / "bundles" / f"{pdf}.partial"

    # -- writing -----------------------------------------------------------------------------------------------------

    def add(self, pdf: str, features: list[Feature], *, source_size: int = 0, bbox_origin: str = "") -> None:
        """Commit a PDF's features. The bundle must already be at `bundle_dir(pdf)`. Raises FeatureExists if the name is
        already stored: a name is never overwritten."""
        with self._lock:
            meta = self._load()
            if pdf in meta["pdfs"]:
                raise FeatureExists(pdf)
            ids = [f.id for f in features]
            if len(set(ids)) != len(ids) or any(pdf_of_feature(i) != pdf for i in ids):
                raise ValueError(f"feature ids must be unique and prefixed with {pdf!r}")
            db = self._db_path(pdf)
            db.parent.mkdir(parents=True, exist_ok=True)
            self._atomic_write(db, "".join(json.dumps(f.to_dict()) + "\n" for f in features))
            meta["pdfs"][pdf] = {"feature_ids": ids, "count": len(ids), "source_size": source_size, "bbox_origin": bbox_origin,
                                 "added_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
            self._atomic_write(self.root / "meta.json", json.dumps(meta))       # the commit point

    # -- plumbing ----------------------------------------------------------------------------------------------------

    def _db_path(self, pdf: str) -> Path:
        return self.root / "db" / f"{pdf}.jsonl"

    def _load(self) -> dict:
        path = self.root / "meta.json"
        if self._meta is None or not path.exists() or self._stamp != path.stat().st_mtime_ns:
            self._meta = json.loads(path.read_text()) if path.exists() else {"version": META_VERSION, "pdfs": {}}
            self._stamp = path.stat().st_mtime_ns if path.exists() else None
        return self._meta

    @staticmethod
    def _atomic_write(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(text)
        os.replace(tmp, path)

    def __repr__(self) -> str:
        return f"FeatureStore({len(self)} PDFs, {self.root})"
