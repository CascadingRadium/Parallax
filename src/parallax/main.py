"""The backend: start the HTTP API and serve until stopped (SIGINT / SIGTERM).

    python -m parallax.main          (the Docker image's command; `parallax serve` does the same)

Host, port and everything else come from PARALLAX_* environment variables (see parallax/config/settings.py). Uploaded PDFs are
ingested in the background for as long as the server runs; on shutdown the stores are flushed and the vLLM server stopped.
"""

from __future__ import annotations

import logging

import uvicorn

from parallax.api.app import create_app
from parallax.config import Settings
from parallax.pipeline import UnsupportedGpu


def serve(settings: Settings | None = None) -> int:
    settings = settings or Settings.from_env()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for noisy in ("bm25s", "nano-vectordb", "httpx"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    try:
        app = create_app(settings)                                 # reads the GPU first: nothing is loaded without a usable one
    except UnsupportedGpu as e:
        raise SystemExit(f"parallax: {e}") from None
    # one worker: LightRAG's stores, the pipeline and the GPU belong to this process
    uvicorn.run(app, host=settings.api_host, port=settings.api_port, workers=1)
    return 0


def main() -> int:
    return serve()


if __name__ == "__main__":
    raise SystemExit(main())
