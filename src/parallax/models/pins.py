"""The Hugging Face models Parallax needs, pinned to exact commits (`requirements/pins.json`, the single source of truth).

The Dockerfile downloads exactly these into the normal Hugging Face cache; the code requests these commits by hash, so
a later change to a repo's `main` branch cannot change what runs. (Docling asks for its own models by name, `main` or a
tag; `docker/download_models.py` makes those names resolve to the pinned commits in the cache.)
OCR needs no download: its models ship inside the `rapidocr` pip package.
"""

from __future__ import annotations

import json
from pathlib import Path

PINS_FILE = Path(__file__).resolve().parents[1] / "requirements" / "pins.json"      # shipped inside the package
PINS: dict[str, dict] = json.loads(PINS_FILE.read_text())


def revision_of(repo_id: str) -> str | None:
    """The pinned commit for a repo, or None for a repo that is not pinned (for example one set through PARALLAX_LLM_ID)."""
    return PINS.get(repo_id, {}).get("revision")
