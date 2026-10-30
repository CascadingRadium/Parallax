from __future__ import annotations

import shutil
from pathlib import Path

from lightrag.constants import PARSED_DIR_NAME


class Corpus:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def add(self, name: str, data: bytes) -> None:
        (self.root / name).write_bytes(data)

    def clear(self) -> None:
        for entry in self.root.iterdir():
            if entry.is_dir():
                shutil.rmtree(entry)
            else:
                entry.unlink()

    def path(self, name: str) -> Path:
        return self.root / name

    def sidecar_dir(self, name: str) -> Path:
        return self.root / PARSED_DIR_NAME / f"{name}.parsed"
