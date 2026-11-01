from __future__ import annotations

import tarfile
from datetime import UTC, datetime
from pathlib import Path

CORPUS_DIR = "data"
INDEX_DIR = "index"


def write_backup(folder: Path, corpus: Path, index: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"parallax-{datetime.now(UTC):%Y%m%d-%H%M%S}.tar"
    partial = target.with_suffix(".partial")
    try:
        with tarfile.open(partial, "w:") as tar:
            tar.add(corpus, arcname=CORPUS_DIR)
            tar.add(index, arcname=INDEX_DIR)
    except OSError:
        partial.unlink(missing_ok=True)
        raise
    return partial.rename(target)


def unpack_backup(file: Path, folder: Path) -> None:
    try:
        with tarfile.open(file, "r:") as tar:
            tar.extractall(folder, filter="data")
    except tarfile.TarError as error:
        raise ValueError(f"not a tar file: {error}") from None
    entries = list(folder.iterdir())
    if sorted(entry.name for entry in entries) != sorted((CORPUS_DIR, INDEX_DIR)) or not all(entry.is_dir() for entry in entries):
        raise ValueError(f"expected exactly {CORPUS_DIR}/ and {INDEX_DIR}/ at the root")
