from __future__ import annotations

import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = Path(tempfile.mkdtemp())
ENV = {
    "DOCLING_ENDPOINT": "http://docling",
    "ENCODER_DIM": "2",
    "ENCODER_ENDPOINT": "http://encoder",
    "ENCODER_MAX_TOKENS": "512",
    "ENCODER_MODEL": "encoder",
    "GRAPH_REFRESH_SECONDS": "0.01",
    "INDEX_DIR": str(SCRATCH / "index"),
    "INPUT_DIR": str(SCRATCH / "data"),
    "LLM_ENDPOINT": "http://llm",
    "LLM_MODEL": "llm",
    "WALKER_ENDPOINT": "http://walker",
}
os.environ.update(ENV)
os.environ["NLTK_DATA"] = str(ROOT / "misc" / "wordnet")
