"""Command line: python -m parallax [--data-dir DIR] <command>

    add FILE...   copy PDFs into the corpus                       (no models loaded)
    status        the corpus and the index state                  (no models loaded)
    parse         run Docling on the GPU over PDFs first and keep the features (no LLM needed)
    run           event-driven pipeline: Docling and LightRAG alternate on the GPU (bulk ingest, no API)
    chat          ask questions of the searchable PDFs, with sources and pages
    serve         start the backend: the HTTP API, with uploads ingested in the background (same as python -m parallax.main)
    doctor        check the GPU, the model cache and the docling environment

`chat` and `serve` use the same ParallaxService as the HTTP API.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from pathlib import Path

from parallax.config import Settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="parallax", description="PDF -> Docling -> LightRAG knowledge graph -> chat")
    parser.add_argument("--data-dir", type=Path, help="where the PDFs and the index live (default ~/parallax_data)")
    sub = parser.add_subparsers(dest="command", required=True)
    add = sub.add_parser("add", help="copy PDFs into the corpus")
    add.add_argument("files", nargs="+", type=Path)
    status = sub.add_parser("status", help="the corpus and the index state")
    status.add_argument("-v", "--verbose", action="store_true", help="also list every PDF that has been submitted, with its status")
    parse = sub.add_parser("parse", help="run Docling over PDFs ahead of ingest, into the feature DB")
    parse.add_argument("--only-from", type=Path, help='parse only the PDFs named in this JSON file (a list of names, or {"pdfs": [...]})')
    run = sub.add_parser("run", help="the event-driven pipeline: Docling and LightRAG take turns on the GPU, each fed by a CPU stager")
    run.add_argument("--only-from", type=Path, help='run only the PDFs named in this JSON file (a list of names, or {"pdfs": [...]})')
    run.add_argument("--batch-size", type=int, default=10, help="PDFs per GPU batch, for both workers")
    sub.add_parser("chat", help="ask questions of the built index")
    serve = sub.add_parser("serve", help="start the HTTP API")
    serve.add_argument("--host", help="default: PARALLAX_API_HOST or 127.0.0.1")
    serve.add_argument("--port", type=int, help="default: PARALLAX_API_PORT or 8000")
    sub.add_parser("doctor", help="check the setup")
    args = parser.parse_args(argv)

    settings = Settings.from_env(**({"data_dir": args.data_dir} if args.data_dir else {}))
    handlers = {
        "add": lambda: _add(settings, args.files),
        "status": lambda: _status(settings, args.verbose),
        "parse": lambda: asyncio.run(_parse(settings, args)),
        "run": lambda: asyncio.run(_run(settings, args)),
        "chat": lambda: asyncio.run(_chat(settings)),
        "serve": lambda: _serve(settings, args.host, args.port),
        "doctor": lambda: _doctor(settings),
    }
    return handlers[args.command]()


def _quiet() -> None:
    """Keep the terminal readable: LightRAG logs every query step and resets its own level on import, so set it after."""
    from lightrag.utils import logger as lightrag_logger

    lightrag_logger.setLevel(logging.WARNING)
    for noisy in ("bm25s", "nano-vectordb", "httpx"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _placement():
    """How the GPU is shared (swap or resident); exits with the reason when there is no GPU or it has under 12 GB."""
    from parallax.pipeline import UnsupportedGpu, detect_placement

    try:
        return detect_placement()
    except UnsupportedGpu as e:
        raise SystemExit(f"parallax: {e}") from None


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
    for _ in range(3):  # LightRAG may be rewriting the file during ingest
        try:
            records = json.loads(path.read_text()).values() if path.exists() else []
            break
        except ValueError:
            time.sleep(0.3)
    else:
        records = []
    for rec in records:
        known[rec.get("file_path")] = str(getattr(rec.get("status"), "value", rec.get("status")))
    return {name: known.get(name) for name in Corpus(settings.pdf_dir).names()}


def _install_hint(module: str, cls: str) -> str:
    code = f"from parallax.config import Settings; from {module} import {cls}; {cls}(Settings.from_env()).install()"
    return f'not installed; run: python -c "{code}"'


def _status(settings: Settings, verbose: bool = False) -> int:
    """What a server started now would find: searchable PDFs (in the KG ledger), parsed ones waiting for LightRAG, the rest."""
    from collections import Counter

    from parallax.corpus import Corpus
    from parallax.parsing.feature_store import FeatureStore
    from parallax.rag.bm25 import Bm25Indexes
    from parallax.rag.ledger import KgLedger

    names = Corpus(settings.pdf_dir).names()
    store, ledger = FeatureStore(settings.features_dir), KgLedger(settings.kg_dir)
    searchable = set(ledger.pdfs())
    parsed = {n for n in store.pdfs() if n not in searchable}
    print(
        f"data dir: {settings.data_dir}\ncorpus:   {len(names)} PDFs: {sum(n in searchable for n in names)} searchable, "
        f"{sum(n in parsed for n in names)} parsed (waiting for LightRAG), "
        f"{sum(n not in searchable and n not in parsed for n in names)} not parsed; "
        f"bm25: {'built' if Bm25Indexes.from_settings(settings).exists() else 'not built'}"
    )
    statuses = _offline_statuses(settings)
    print("lightrag: " + ", ".join(f"{n} {s or 'not submitted'}" for s, n in Counter(statuses.values()).most_common()))
    if len(names) <= 20 or verbose:
        for name in names:
            state = "searchable" if name in searchable else "parsed" if name in parsed else "not parsed"
            if len(names) <= 20 or name in searchable or name in parsed:  # with 799 PDFs, list only those touched
                print(f"  {name:40s} {state:12s} lightrag: {statuses.get(name) or '-'}")
    return 0


def _batch_names(path: Path | None) -> list[str] | None:
    """The PDF names in a JSON file (a list, or an object with a "pdfs" list), or None for 'every PDF'."""
    if path is None:
        return None
    try:
        data = json.loads(path.read_text())
        return [str(n) for n in (data["pdfs"] if isinstance(data, dict) else data)]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise SystemExit(f"cannot read a PDF list from {path}: {type(e).__name__}: {e}") from None


async def _parse(settings: Settings, args) -> int:
    """Phase one: Docling alone, on the GPU. Each PDF name that has no features yet gets them, once; a name that already has
    features is rejected."""
    from parallax.corpus import Corpus
    from parallax.parsing.features import DoclingFeatures

    names = _batch_names(args.only_from)
    features, corpus = DoclingFeatures(settings), Corpus(settings.pdf_dir)
    wanted = names if names is not None else corpus.names()
    todo = features.missing(corpus, wanted)
    print(f"{len(wanted)} PDFs: {len(wanted) - len(todo)} already have features (rejected), {len(todo)} to do")
    if not todo:
        return 0
    _placement()  # Docling runs on the GPU: exit with the reason without one
    started = time.time()
    report = await features.parse(corpus, wanted, on_progress=lambda line: print(f"[{time.time() - started:6.0f}s] {line}", flush=True))
    print(f"done: {report}")
    return 1 if report.failed else 0


async def _run(settings: Settings, args) -> int:
    """Both workers in one process: the Docling worker fills the feature DB, the LightRAG worker drains it, one GPU between them."""
    _quiet()
    from parallax.corpus import Corpus
    from parallax.parsing.features import DoclingFeatures
    from parallax.pipeline import GpuHandoff, Pipeline
    from parallax.rag.engine import RagEngine
    from parallax.rag.ingest import Ingestor

    placement = _placement()
    settings = placement.settings(settings)
    corpus = Corpus(settings.pdf_dir)
    names = _batch_names(args.only_from)
    wanted = names if names is not None else corpus.names()
    if not wanted:
        print("nothing to do; add PDFs first: parallax add FILE...")
        return 1
    engine = RagEngine(settings, parse=False, serve_llm=False)  # docling-serve and vLLM belong to the handoff
    print("starting models ...")
    await engine.start()
    handoff = GpuHandoff.of(engine, placement.resident)
    started = time.time()
    try:
        pipeline = Pipeline(
            corpus,
            DoclingFeatures(settings, engine.docling, attach=handoff.to_docling),
            Ingestor(engine),
            docling_detach=handoff.to_llm,
            attach=handoff.to_llm,
            docling_batch=args.batch_size,
            rag_batch=args.batch_size,
            on_event=lambda line: print(f"[{time.time() - started:6.0f}s] {line}", flush=True),
        )
        async with pipeline:
            try:
                sub = pipeline.submit(wanted)
                print(f"{len(sub.accepted)} PDFs queued for Docling, {len(sub.rejected)} already parsed (checked against the KG ledger)")
                await pipeline.drain()
            finally:
                handoff.close()  # before the workers are cancelled: their close hooks must not restart vLLM
        for name, err in sorted(pipeline.failed.items()):
            print(f"FAILED {name}: {err[:160]}")
        print(f"done in {time.time() - started:.0f}s; KG ledger: {len(pipeline.ledger.pdfs())} PDFs; failed: {len(pipeline.failed)}")
        return 1 if pipeline.failed else 0
    finally:
        await engine.stop()


async def _chat(settings: Settings) -> int:
    _quiet()
    from parallax.api.service import ParallaxService
    from parallax.rag.ledger import KgLedger

    if not KgLedger(settings.kg_dir).pdfs():
        print("no PDF is searchable yet; ingest some first: parallax run, or upload them to parallax serve")
        return 1
    service = ParallaxService(settings, ingest=False, placement=_placement())
    print("loading the model ...")
    await service.start()
    try:
        print(f"{len(service.searchable)} PDFs searchable. Ask a question (empty line or /quit to leave)")
        while True:
            try:
                question = (await asyncio.to_thread(input, "\nyou> ")).strip()
            except EOFError:
                break
            if not question or question in ("/quit", "/exit"):
                break
            retrieval, generation = await service.answer(question)
            print(f"\n{generation.answer}\n\nsources:")
            for c in retrieval.chunks:
                print(f"  - {c.evidence}")
    finally:
        await service.stop()
    return 0


def _serve(settings: Settings, host: str | None, port: int | None) -> int:
    import dataclasses

    from parallax.main import serve

    return serve(dataclasses.replace(settings, **{k: v for k, v in (("api_host", host), ("api_port", port)) if v is not None}))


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
        report(
            gpu,
            "CUDA GPU",
            f"{torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GiB, "
            f"torch {torch.__version__} (cuda {torch.version.cuda})"
            if gpu
            else f"torch {torch.__version__} sees no GPU",
        )
    except ImportError:
        report(False, "torch", "not installed")
    try:
        from parallax.pipeline import UnsupportedGpu, detect_placement

        try:
            placement = detect_placement()
            report(
                True,
                "GPU memory",
                f"{placement.vram_gb} GB: "
                + ("Docling and the LLM stay on the GPU together" if placement.resident else "Docling and the LLM take turns on the GPU"),
            )
        except UnsupportedGpu as e:
            report(False, "GPU memory", str(e))
    except ImportError as e:  # the pipeline imports torch: without it the check cannot run
        report(False, "GPU memory", f"cannot check: {e}")
    try:
        from huggingface_hub import scan_cache_dir
        from huggingface_hub.errors import CacheNotFound

        from parallax.models.pins import PINS

        try:
            cached = {r.repo_id: {v.commit_hash for v in r.revisions} for r in scan_cache_dir().repos}
        except CacheNotFound:  # a fresh container: nothing is cached yet
            cached = {}
        for repo_id, spec in PINS.items():
            have = spec["revision"] in cached.get(repo_id, set())
            report(
                have,
                f"model {repo_id}",
                f"pinned {spec['revision'][:10]} is in the Hugging Face cache"
                if have
                else f"pinned {spec['revision'][:10]} is not cached; it downloads on first use ({spec['used_for']})",
                required=False,
            )
    except Exception as e:
        report(False, "Hugging Face cache", str(e), required=False)
    report(
        DoclingService(settings).installed(),
        "docling-serve environment",
        str(settings.docling_venv)
        if DoclingService(settings).installed()
        else _install_hint("parallax.parsing.docling_service", "DoclingService"),
    )
    from parallax.models.llm import LlmClient
    from parallax.models.vllm_service import VllmService

    report(
        VllmService(settings).installed(),
        "vLLM environment",
        str(settings.vllm_venv) if VllmService(settings).installed() else _install_hint("parallax.models.vllm_service", "VllmService"),
    )
    up = asyncio.run(LlmClient(settings).healthy())
    report(
        up,
        f"LLM server ({settings.llm_served_name} at {settings.llm_endpoint})",
        "answering" if up else "not running (started on demand)",
        required=False,
    )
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
