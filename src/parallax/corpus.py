from __future__ import annotations

from pathlib import Path

from lightrag.constants import PARSED_DIR_NAME


class Corpus:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def add(self, name: str, data: bytes) -> None:
        (self.root / name).write_bytes(data)

    def path(self, name: str) -> Path:
        return self.root / name

    def sidecar_dir(self, name: str) -> Path:
        return self.root / PARSED_DIR_NAME / f"{name}.parsed"

    def names(self) -> list[str]:
        return sorted(p.name for p in self.root.iterdir() if p.is_file())

    def __contains__(self, name: str) -> bool:
        return name in self.names()
