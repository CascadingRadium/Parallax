from __future__ import annotations

import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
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

    @contextmanager
    def stage_upload(self, name: str, pdf: bytes, layout: tuple[bytes, dict[str, bytes]] | None) -> Iterator[None]:
        with tempfile.TemporaryDirectory(dir=self.root) as folder:
            staging = Corpus(Path(folder) / "new")
            staging.add(name, pdf)
            if layout is not None:
                staging.add_layout(name, *layout)
            backups = Path(folder) / "previous"
            backups.mkdir()
            installed = []
            replaced = []
            try:
                for target in (self.root / name, self.layout_dir(name)):
                    if target.exists():
                        backup = backups / target.name
                        target.replace(backup)
                        replaced.append((backup, target))
                    source = staging.root / target.name
                    if source.exists():
                        source.replace(target)
                        installed.append((target, source))
                yield
            except BaseException:
                for target, source in reversed(installed):
                    target.replace(source)
                for backup, target in reversed(replaced):
                    backup.replace(target)
                raise

    def clear(self) -> None:
        for entry in self.root.iterdir():
            if entry.is_dir():
                shutil.rmtree(entry)
            else:
                entry.unlink()

    def layout_dir(self, name: str) -> Path:
        return self.root / f"{name}.layout"

    def sidecar_dir(self, name: str) -> Path:
        return self.root / PARSED_DIR_NAME / f"{name}.parsed"
