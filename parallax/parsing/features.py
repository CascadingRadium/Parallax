"""DoclingFeatures: run Docling over PDFs ahead of the knowledge-graph build.

LightRAG's Docling engine keeps each PDF's parse result as a bundle (`<pdf>.docling_raw/` next to the sidecar) and reuses it
whenever it is still valid: the PDF is unchanged and the Docling options and endpoint are the same. This module fills that
cache in advance, with LightRAG's own parser hook and in the place it looks, so Docling and the VLM never need the GPU at the
same time: `parse` runs only docling-serve; a later `build` loads only Qwen and finds every bundle already there.
"""

from __future__ import annotations

import asyncio
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pymupdf

from lightrag.constants import PARSED_DIR_NAME
from lightrag.parser.external.docling import is_bundle_valid, raw_dir_for_parsed_dir
from lightrag.parser.external.docling.parser import DoclingParser
from lightrag.parser.external import clear_dir_contents

from parallax.config import Settings
from parallax.corpus import Corpus
from parallax.parsing.docling_service import DoclingService


@dataclass
class FeatureReport:
    parsed: dict[str, float] = field(default_factory=dict)      # PDF -> seconds, parsed in this run
    cached: list[str] = field(default_factory=list)             # PDF already had a valid bundle
    failed: dict[str, str] = field(default_factory=dict)        # PDF -> error

    def __repr__(self) -> str:
        return f"FeatureReport({len(self.parsed)} parsed, {len(self.cached)} cached, {len(self.failed)} failed)"


class DoclingFeatures:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.service = DoclingService(settings)

    def raw_dir(self, name: str) -> Path:
        """Where LightRAG keeps the bundle for a PDF: `<docling dir>/__parsed__/<pdf>.docling_raw`."""
        return raw_dir_for_parsed_dir(self.settings.docling_dir / PARSED_DIR_NAME / f"{name}.parsed")

    def is_parsed(self, corpus: Corpus, name: str) -> bool:
        """True if LightRAG would reuse the existing bundle for this PDF (same file, same Docling options and endpoint)."""
        os.environ.update(self.service.lightrag_env())               # the options signature is computed from these
        return is_bundle_valid(self.raw_dir(name), corpus.path(name))

    def missing(self, corpus: Corpus, names: list[str] | None = None) -> list[str]:
        aliases = corpus.aliases()                                  # identical copies share their original's features
        return [n for n in (names if names is not None else corpus.names()) if n not in aliases and not self.is_parsed(corpus, n)]

    async def parse(self, corpus: Corpus, names: list[str] | None = None,
                    on_progress: Callable[[str], None] = lambda line: None) -> FeatureReport:
        """Parse every wanted PDF that has no valid bundle yet. Starts docling-serve only if there is something to parse."""
        report = FeatureReport()
        aliases = corpus.aliases()
        wanted = [n for n in (names if names is not None else corpus.names()) if n not in aliases]
        todo = []
        for n in wanted:
            (report.cached if self.is_parsed(corpus, n) else todo).append(n)
        if not todo:
            return report
        await asyncio.to_thread(self.service.start)
        try:
            parser = DoclingParser()
            for i, name in enumerate(todo, 1):
                raw = self.raw_dir(name)
                raw.mkdir(parents=True, exist_ok=True)
                clear_dir_contents(raw)                              # LightRAG wipes a stale bundle before it downloads
                start = time.time()
                try:
                    with pymupdf.open(corpus.path(name)) as pdf:     # a corrupt PDF fails here, not the whole run
                        pages = max(pdf.page_count, 1)
                    await parser.download_into(raw, corpus.path(name), upload_name=name)
                    report.parsed[name] = time.time() - start
                    on_progress(f"[{i}/{len(todo)}] {name}: {pages} pages in {report.parsed[name]:.0f}s "
                                f"({report.parsed[name] / pages:.2f} s/page)")
                except Exception as e:
                    report.failed[name] = f"{type(e).__name__}: {e}"
                    on_progress(f"[{i}/{len(todo)}] {name}: FAILED {report.failed[name][:120]}")
        finally:
            await asyncio.to_thread(self.service.stop)
        return report
