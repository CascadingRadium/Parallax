"""Command line: python -m parallax [--data-dir DIR] <command>

    add FILE...   copy PDFs into the corpus                       (no models loaded)
    status        the corpus and the index state                  (no models loaded)
    build         run the whole pipeline over the corpus, with progress
    chat          ask questions of the built index, with sources and pages
    serve         start the HTTP API
    doctor        check the GPU, the model cache and the docling environment

Everything here is a thin wrapper over the same ParallaxService the HTTP API uses.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

from parallax.config import Settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="parallax", description="PDF -> Docling -> LightRAG knowledge graph -> chat")
    parser.add_argument("--data-dir", type=Path, help="where the PDFs and the index live (default ~/parallax_data)")
    sub = parser.add_subparsers(dest="command", required=True)
    add = sub.add_parser("add", help="copy PDFs into the corpus")
    add.add_argument("files", nargs="+", type=Path)
    sub.add_parser("status", help="the corpus and the index state")
    sub.add_parser("build", help="build the index over every PDF in the corpus")
    sub.add_parser("chat", help="ask questions of the built index")
    serve = sub.add_parser("serve", help="start the HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    sub.add_parser("doctor", help="check the setup")
    args = parser.parse_args(argv)

    settings = Settings.from_env(**({"data_dir": args.data_dir} if args.data_dir else {}))
    handlers = {"add": lambda: _add(settings, args.files), "status": lambda: _status(settings),
                "build": lambda: asyncio.run(_build(settings)), "chat": lambda: asyncio.run(_chat(settings)),
                "serve": lambda: _serve(settings, args.host, args.port), "doctor": lambda: _doctor(settings)}
    return handlers[args.command]()


def _quiet() -> None:
    """Keep the terminal readable: LightRAG logs every query step and resets its own level on import, so set it after."""
    from lightrag.utils import logger as lightrag_logger
    lightrag_logger.setLevel(logging.WARNING)
    for noisy in ("bm25s", "nano-vectordb", "httpx"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


# -- commands -------------------------------------------------------------------------------------------------

def _add(settings: Settings, files: list[Path]) -> int:
    from parallax.corpus import Corpus
    corpus, failed = Corpus(settings.pdf_dir), 0
    for f in files:
        name = f.stem + ".pdf"
        if name in corpus:
            print(f"skipped  {name}: already in the corpus")
        else:
            try:
                print(f"added    {corpus.add_file(f, name)}")
            except (OSError, ValueError) as e:
                print(f"failed   {f}: {e}")
                failed += 1
    return 1 if failed else 0


def _offline_statuses(settings: Settings) -> dict[str, str | None]:
    """LightRAG's status for each corpus PDF, read from its status file (no models needed)."""
    from parallax.corpus import Corpus
    path = settings.kg_dir / "kv_store_doc_status.json"
    known = {}
    if path.exists():
        for rec in json.loads(path.read_text()).values():
            known[rec.get("file_path")] = str(getattr(rec.get("status"), "value", rec.get("status")))
    return {name: known.get(name) for name in Corpus(settings.pdf_dir).names()}


def _status(settings: Settings) -> int:
    from parallax.api.service import index_state
    from parallax.rag.bm25 import Bm25Indexes
    statuses = _offline_statuses(settings)
    print(f"data dir: {settings.data_dir}\nindex:    {index_state(statuses)}   (bm25: {'built' if Bm25Indexes.from_settings(settings).exists() else 'not built'})")
    for name, status in statuses.items():
        print(f"  {name:40s} {status or 'not indexed'}")
    return 0


async def _build(settings: Settings) -> int:
    _quiet()
    from parallax.api.service import BUILDING, BUILT, ParallaxService
    service = ParallaxService(settings)
    if not service.corpus.names():
        print("the corpus is empty; add PDFs first: parallax add FILE...")
        return 1
    print("starting models and docling ...")
    await service.start()
    try:
        status, last = await service.build_index(), ""
        while status.state == BUILDING:
            line = ", ".join(f"{p.name}: {p.status or 'queued'}" for p in status.pdfs)
            if line != last:
                print(line, flush=True)
                last = line
            await asyncio.sleep(5)
            status = await service.status()
        print(f"index: {status.state}" + (f"  ({status.error})" if status.error else ""))
        return 0 if status.state == BUILT else 1
    finally:
        await service.stop()


async def _chat(settings: Settings) -> int:
    _quiet()
    from parallax.api.service import BUILT, ParallaxService, index_state
    state = index_state(_offline_statuses(settings))
    if state != BUILT:
        print(f"the index is {state}; build it first: parallax build")
        return 1
    service = ParallaxService(settings)
    print("loading the model ...")
    await service.start()
    try:
        print("ask a question (empty line or /quit to leave)")
        while True:
            try:
                question = (await asyncio.to_thread(input, "\nyou> ")).strip()
            except EOFError:
                break
            if not question or question in ("/quit", "/exit"):
                break
            retrieval, generation = await service.rag(question)
            print(f"\n{generation.answer}\n\nsources:")
            for c in retrieval.chunks:
                print(f"  - {c.evidence}")
    finally:
        await service.stop()
    return 0


def _serve(settings: Settings, host: str, port: int) -> int:
    import uvicorn
    from parallax.api.app import create_app
    uvicorn.run(create_app(settings), host=host, port=port)       # one worker: the model lives in this process
    return 0


def _doctor(settings: Settings) -> int:
    """Check the setup and print what is missing. Loads no models."""
    from parallax.parsing.docling_service import DoclingService
    problems = 0

    def report(ok: bool, label: str, detail: str = "", required: bool = True) -> None:
        nonlocal problems
        print(f"  {'ok  ' if ok else ('FAIL' if required else 'warn')}  {label}" + (f": {detail}" if detail else ""))
        problems += (not ok) and required

    print(f"python {sys.version.split()[0]}")
    try:
        import torch
        gpu = torch.cuda.is_available()
        report(gpu, "CUDA GPU", f"{torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB, "
               f"torch {torch.__version__} (cuda {torch.version.cuda})" if gpu else f"torch {torch.__version__} sees no GPU")
        if gpu:
            report(torch.cuda.get_device_properties(0).total_memory / 2**30 >= 11, "GPU memory for the 4-bit Qwen3.5-9B (needs ~11 GiB with headroom)")
    except ImportError:
        report(False, "torch", "not installed")
    try:
        from huggingface_hub import scan_cache_dir
        from parallax.models.pins import PINS
        from huggingface_hub.errors import CacheNotFound
        try:
            cached = {r.repo_id: {v.commit_hash for v in r.revisions} for r in scan_cache_dir().repos}
        except CacheNotFound:                                   # a fresh container: nothing is cached yet
            cached = {}
        for repo_id, spec in PINS.items():
            have = spec["revision"] in cached.get(repo_id, set())
            report(have, f"model {repo_id}", f"pinned {spec['revision'][:10]} is in the Hugging Face cache" if have
                   else f"pinned {spec['revision'][:10]} is not cached; it downloads on first use ({spec['used_for']})", required=False)
    except Exception as e:
        report(False, "Hugging Face cache", str(e), required=False)
    report(DoclingService(settings).installed(), "docling-serve environment", str(settings.docling_venv) if DoclingService(settings).installed()
           else "not installed; run: python -c \"from parallax.config import Settings; from parallax.parsing.docling_service import DoclingService; DoclingService(Settings.from_env()).install()\"")
    try:
        import causal_conv1d  # noqa: F401
        report(True, "causal_conv1d kernel", required=False)
    except ImportError:
        report(False, "causal_conv1d kernel", "missing: Qwen3.5 runs, but slower (see requirements.txt)", required=False)
    try:
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        probe = settings.data_dir / ".write_test"
        probe.write_text("x")
        probe.unlink()
        report(True, "data dir writable", str(settings.data_dir))
    except OSError as e:
        report(False, "data dir writable", str(e))
    print("ready" if not problems else f"{problems} problem(s) found")
    return 1 if problems else 0
