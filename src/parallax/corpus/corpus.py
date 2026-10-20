"""Corpus: the folder of PDFs that goes through the pipeline.

A Corpus is a thin, read-mostly view over one directory. It does not parse anything; later modules take a Corpus and
decide what to do with each PDF. A PDF is identified by its file name and nothing else: the same bytes under two names
are two documents, and keeping names unique is the user's responsibility.
"""

from __future__ import annotations

import shutil
from collections.abc import Iterable, Iterator
from pathlib import Path

PDF_MAGIC = b"%PDF"


def pdf_name(name: str) -> str:
    """A safe stored name for a PDF: a bare file name (no folders) ending in lowercase `.pdf` (which is what the corpus lists)."""
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError(f"{name!r} is not a plain file name")
    if not name.lower().endswith(".pdf"):
        raise ValueError(f"{name!r} is not a .pdf file")
    stem = name[:-4]
    if not stem.strip("."):
        raise ValueError(f"{name!r} has no usable name")
    return stem + ".pdf"


class Corpus:
    def __init__(self, root: str | Path, only: Iterable[str] | None = None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._only = None if only is None else set(only)

    def add_file(self, src: str | Path, name: str | None = None) -> str:
        """Copy a PDF into the corpus and return the name it is stored under."""
        src = Path(src)
        with src.open("rb") as f:
            if not f.read(len(PDF_MAGIC)).startswith(PDF_MAGIC):
                raise ValueError(f"{src} is not a PDF")
        name = pdf_name(name or src.name)
        shutil.copy2(src, self.root / name)
        return name

    def add_bytes(self, name: str, data: bytes) -> str:
        name = pdf_name(name)
        if not data.startswith(PDF_MAGIC):
            raise ValueError(f"{name} is not a PDF")
        (self.root / name).write_bytes(data)
        return name

    def subset(self, names: Iterable[str]) -> Corpus:
        """A view over the same folder restricted to `names` (unknown names are ignored)."""
        return Corpus(self.root, names)

    def path(self, name: str) -> Path:
        return self.root / name

    def names(self) -> list[str]:
        found = {p.name for p in self.root.glob("*.pdf")}
        return sorted(found if self._only is None else found & self._only)

    def __contains__(self, name: str) -> bool:
        return name in self.names()

    def __len__(self) -> int:
        return len(self.names())

    def __iter__(self) -> Iterator[Path]:
        return (self.path(n) for n in self.names())

    def __repr__(self) -> str:
        return f"Corpus({len(self)} PDFs in {self.root})"
