"""DoclingFeatures: the Docling wrapper. A PDF name goes in; its features land in the feature DB, once.

    request(pdf name)  ->  features for that name already stored?  yes: rejected, nothing runs
                           no:  Docling parses the PDF (or a valid bundle already on disk is adopted), the wrapper turns the
                                output into features with ids of its own, and stores them with the name -> ids mapping

The store (`FeatureStore`, in `Settings.features_dir`) holds the mapping, the feature DB and Docling's raw bundle for each PDF.
The LightRAG wrapper reads from it; it never asks Docling for anything. A PDF is identified by its name only.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf
from lightrag.constants import PARSED_DIR_NAME
from lightrag.parser.external.docling import is_bundle_valid
from lightrag.parser.external.docling.parser import DoclingParser

from parallax.config import Settings
from parallax.corpus import Corpus
from parallax.parsing.docling_service import DoclingService
from parallax.parsing.extract import features_from_bundle
from parallax.parsing.feature_store import FeatureStore


@dataclass
class FeatureReport:
    parsed: dict[str, float] = field(default_factory=dict)
    adopted: list[str] = field(default_factory=list)
    exists: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)

    def __repr__(self) -> str:
        return (
            f"FeatureReport({len(self.parsed)} parsed, {len(self.adopted)} adopted, {len(self.exists)} already stored, "
            f"{len(self.failed)} failed)"
        )


class DoclingFeatures:
    def __init__(self, settings: Settings, service: DoclingService | None = None, attach: Callable[[], Awaitable[None]] | None = None):
        """`service`: a docling-serve that is already managed elsewhere (the engine's). Without one, this wrapper starts a
        server only when something needs parsing, and stops it afterwards.
        `attach`: awaited only when a PDF really needs Docling (not for a cached bundle), to give it the GPU first."""
        self.settings = settings
        self._attach = attach
        self.store = FeatureStore(settings.features_dir)
        self._own_service = service is None
        self.service = service or DoclingService(settings)

    def missing(self, corpus: Corpus, names: list[str] | None = None) -> list[str]:
        """The PDFs (of `names`, default all) with no features in the store yet."""
        return [n for n in (names if names is not None else corpus.names()) if not self.store.has(n)]

    async def parse(
        self, corpus: Corpus, names: list[str] | None = None, on_progress: Callable[[str], None] = lambda line: None
    ) -> FeatureReport:
        """Give the wrapper PDF names. A name that already has features is rejected (nothing runs); a name with a valid
        Docling bundle on disk from an earlier run is adopted; the rest are parsed. Starts docling-serve only if needed."""
        report = FeatureReport()
        todo = []
        for name in names if names is not None else corpus.names():
            if name not in corpus:
                report.failed[name] = "not in the corpus"
            elif self.store.has(name):
                report.exists.append(name)
            else:
                todo.append(name)
        os.environ.update(self.service.lightrag_env())  # a bundle is valid only for these Docling options
        needs_docling = []
        for name in todo:
            old = self.settings.docling_dir / PARSED_DIR_NAME / f"{name}.docling_raw"
            if old.is_dir() and is_bundle_valid(old, corpus.path(name)):
                self._finish(name, corpus, report, on_progress, adopt_from=old)
            else:
                needs_docling.append(name)
        if not needs_docling:
            return report
        if self._attach:
            await self._attach()
        await asyncio.to_thread(self.service.start)  # a no-op when it is up; restarts one that died
        try:
            parser = DoclingParser()
            for i, name in enumerate(needs_docling, 1):
                staging = self.store.staging_dir(name)
                shutil.rmtree(staging, ignore_errors=True)
                staging.mkdir(parents=True)
                start = time.time()
                try:
                    with pymupdf.open(corpus.path(name)) as pdf:  # a corrupt PDF fails here, not the whole run
                        pages = max(pdf.page_count, 1)
                    await parser.download_into(staging, corpus.path(name), upload_name=name)
                    self._finish(
                        name, corpus, report, on_progress, seconds=time.time() - start, pages=pages, position=(i, len(needs_docling))
                    )
                except Exception as e:
                    shutil.rmtree(staging, ignore_errors=True)
                    report.failed[name] = f"{type(e).__name__}: {e}"
                    on_progress(f"[{i}/{len(needs_docling)}] {name}: FAILED {report.failed[name][:120]}")
        finally:
            if self._own_service:
                await asyncio.to_thread(self.service.stop)
        return report

    def _finish(
        self,
        name: str,
        corpus: Corpus,
        report: FeatureReport,
        on_progress,
        *,
        adopt_from: Path | None = None,
        seconds: float = 0.0,
        pages: int = 1,
        position: tuple[int, int] = (1, 1),
    ) -> None:
        """Turn a parsed (or adopted) bundle into features and commit them with the name -> ids mapping."""
        staging, final = self.store.staging_dir(name), self.store.bundle_dir(name)
        try:
            if adopt_from is not None:
                shutil.rmtree(staging, ignore_errors=True)
                shutil.copytree(adopt_from, staging)
            features, origin = features_from_bundle(name, staging)
            shutil.rmtree(final, ignore_errors=True)  # a bundle left by a crash before its features were committed
            os.replace(staging, final)
            self.store.add(name, features, source_size=corpus.path(name).stat().st_size, bbox_origin=origin)
        except Exception as e:
            shutil.rmtree(staging, ignore_errors=True)
            report.failed[name] = f"{type(e).__name__}: {e}"
            on_progress(f"{name}: FAILED {report.failed[name][:120]}")
            return
        if adopt_from is not None:
            report.adopted.append(name)
            on_progress(f"{name}: {len(features)} features from an existing Docling bundle (Docling not run)")
        else:
            report.parsed[name] = seconds
            on_progress(
                f"[{position[0]}/{position[1]}] {name}: {pages} pages, {len(features)} features in {seconds:.0f}s "
                f"({seconds / pages:.2f} s/page)"
            )
