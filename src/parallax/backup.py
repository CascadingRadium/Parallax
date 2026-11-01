from __future__ import annotations

import tarfile
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import BinaryIO

CORPUS_DIR = "data"
INDEX_DIR = "index"
CHUNK_BYTES = 1024 * 1024


def backup_name() -> str:
    return f"parallax-{datetime.now(UTC):%Y%m%d-%H%M%S}.tar"


def write_backup(file: BinaryIO, corpus: Path, index: Path) -> None:
    with tarfile.open(fileobj=file, mode="w:") as tar:
        tar.add(corpus, arcname=CORPUS_DIR)
        tar.add(index, arcname=INDEX_DIR)


def read_chunks(file: BinaryIO) -> Iterator[bytes]:
    with file:
        while chunk := file.read(CHUNK_BYTES):
            yield chunk


def unpack_backup(file: BinaryIO, folder: Path) -> None:
    try:
        with tarfile.open(fileobj=file, mode="r:") as tar:
            tar.extractall(folder, filter="data")
    except tarfile.TarError as error:
        raise ValueError(f"not a tar file: {error}") from None
    entries = list(folder.iterdir())
    if sorted(entry.name for entry in entries) != sorted((CORPUS_DIR, INDEX_DIR)) or not all(entry.is_dir() for entry in entries):
        raise ValueError(f"expected exactly {CORPUS_DIR}/ and {INDEX_DIR}/ at the root")
