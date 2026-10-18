import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))          # `import helpers`

from helpers import build_fake_index                      # noqa: E402
from parallax.config import Settings                      # noqa: E402


@pytest.fixture
def settings(tmp_path) -> Settings:
    """Settings rooted in a temp folder; the embedder on the CPU so nothing can reach for a GPU."""
    return Settings(data_dir=tmp_path / "data", embed_device="cpu", docling_venv=tmp_path / "venv")


@pytest.fixture
def index(settings) -> dict:
    """A fake LightRAG index for acme.pdf, beta.pdf and nosidecar.pdf (see helpers.build_fake_index)."""
    return build_fake_index(settings)
