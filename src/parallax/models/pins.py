"""The Hugging Face models Parallax needs, pinned to exact commits (`pins.json` at the repository root, the single source of truth).

The Dockerfile downloads exactly these into the normal Hugging Face cache; the code requests these commits by hash, so
a later change to a repo's `main` branch cannot change what runs. (Docling asks for its own models by name, `main` or a
tag; `docker/download_models.py` makes those names resolve to the pinned commits in the cache.)
OCR needs no download: its models ship inside the `rapidocr` pip package.

The file is read from `PARALLAX_PINS` when set (the Docker image sets it, since an installed wheel has no repository root),
otherwise from the root of the source checkout.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from parallax.config import REPO_ROOT

PINS_FILE = Path(os.environ.get("PARALLAX_PINS") or REPO_ROOT / "pins.json")
PINS: dict[str, dict] = json.loads(PINS_FILE.read_text())


def revision_of(repo_id: str) -> str | None:
    """The pinned commit for a repo, or None for a repo that is not pinned (for example one set through PARALLAX_LLM_ID)."""
    return PINS.get(repo_id, {}).get("revision")
