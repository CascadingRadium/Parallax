from __future__ import annotations

import shutil
from pathlib import Path

from lightrag.constants import PARSED_DIR_NAME

from parallax.layout import IMAGES_DIR


class Corpus:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def add(self, name: str, data: bytes) -> None:
        (self.root / name).write_bytes(data)

    def add_layout(self, name: str, jsonl: bytes, images: dict[str, bytes]) -> None:
        folder = self.layout_dir(name)
        (folder / IMAGES_DIR).mkdir(parents=True, exist_ok=True)
        (folder / "layout.jsonl").write_bytes(jsonl)
        for path, data in images.items():
            (folder / path).write_bytes(data)

    def clear(self) -> None:
        for entry in self.root.iterdir():
            if entry.is_dir():
                shutil.rmtree(entry)
            else:
                entry.unlink()

    def path(self, name: str) -> Path:
        return self.root / name

    def layout_dir(self, name: str) -> Path:
        return self.root / f"{name}.layout"

    def sidecar_dir(self, name: str) -> Path:
        return self.root / PARSED_DIR_NAME / f"{name}.parsed"
