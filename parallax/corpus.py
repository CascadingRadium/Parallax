"""Corpus: the folder of PDFs that goes through the pipeline.

A Corpus is a thin, read-mostly view over one directory. It does not parse anything;
later modules take a Corpus and decide what to do with each PDF.
"""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from typing import Iterable, Iterator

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
        self._aliases: dict[str, str] | None = None

    def add_file(self, src: str | Path, name: str | None = None) -> str:
        """Copy a PDF into the corpus and return the name it is stored under."""
        src = Path(src)
        with src.open("rb") as f:
            if not f.read(len(PDF_MAGIC)).startswith(PDF_MAGIC):
                raise ValueError(f"{src} is not a PDF")
        name = pdf_name(name or src.name)
        shutil.copy2(src, self.root / name)
        self._aliases = None
        return name

    def add_bytes(self, name: str, data: bytes) -> str:
        name = pdf_name(name)
        if not data.startswith(PDF_MAGIC):
            raise ValueError(f"{name} is not a PDF")
        (self.root / name).write_bytes(data)
        self._aliases = None
        return name

    def subset(self, names: Iterable[str]) -> "Corpus":
        """A view over the same folder restricted to `names` (unknown names are ignored)."""
        view = Corpus(self.root, names)
        view._aliases = self._aliases                      # the same folder has the same aliases: do not hash it all again
        return view

    def path(self, name: str) -> Path:
        return self.root / name

    def names(self) -> list[str]:
        found = {p.name for p in self.root.glob("*.pdf")}
        return sorted(found if self._only is None else found & self._only)

    def aliases(self) -> dict[str, str]:
        """{copy: original} for PDFs whose bytes are identical to an earlier one (the first name in sorted order is the
        original). A copy is never parsed or indexed: it is the same document, so it shares the original's features and graph
        entries. Computed over the whole folder, so a subset sees the same aliases."""
        if self._aliases is None:
            by_size: dict[int, list[str]] = {}
            for name in sorted(p.name for p in self.root.glob("*.pdf")):
                by_size.setdefault(self.path(name).stat().st_size, []).append(name)
            out: dict[str, str] = {}
            for same_size in by_size.values():             # identical files have identical sizes: hash only those
                first: dict[str, str] = {}
                for name in same_size if len(same_size) > 1 else ():
                    digest = hashlib.sha256()
                    with self.path(name).open("rb") as f:
                        for block in iter(lambda: f.read(1 << 20), b""):
                            digest.update(block)
                    key = digest.hexdigest()
                    if key in first:
                        out[name] = first[key]
                    else:
                        first[key] = name
            self._aliases = out
        return self._aliases

    def canonical(self, name: str) -> str:
        """The PDF that holds this document's features and index entries (itself, unless it is an identical copy)."""
        return self.aliases().get(name, name)

    def unique_names(self) -> list[str]:
        """names() without the identical copies."""
        aliases = self.aliases()
        return [n for n in self.names() if n not in aliases]

    def __contains__(self, name: str) -> bool:
        return name in self.names()

    def __len__(self) -> int:
        return len(self.names())

    def __iter__(self) -> Iterator[Path]:
        return (self.path(n) for n in self.names())

    def __repr__(self) -> str:
        return f"Corpus({len(self)} PDFs in {self.root})"
