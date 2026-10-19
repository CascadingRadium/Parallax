"""Command line: python -m parallax [--data-dir DIR] <command>

    add FILE...   copy PDFs into the corpus                       (no models loaded)
    status        the corpus and the index state                  (no models loaded)
    qa-batch      sample dev questions and list the PDFs that hold their answers (a reproducible test batch)
    parse         run Docling on the GPU over PDFs first and keep the features (no LLM needed)
    run           event-driven pipeline: Docling and LightRAG alternate on the GPU
    build         run the whole pipeline over the corpus (or a batch of it), with progress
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
    qa = sub.add_parser("qa-batch", help="sample questions from a QA set and list the PDFs that support them")
    qa.add_argument("--qa", type=Path, help="QA file (default: <data-dir>/qa_dev.qaset.jsonl)")
    qa.add_argument("-n", type=int, default=10, help="how many questions to sample")
    qa.add_argument("--seed", type=int, default=0, help="the same seed gives the same sample")
    qa.add_argument("--out", type=Path, help="where to write the batch (default: <data-dir>/batch_dev_n<N>_seed<S>.json)")
    parse = sub.add_parser("parse", help="run Docling over PDFs ahead of the build, into the cache the build reuses")
    parse.add_argument("--only-from", type=Path, help="parse only the PDFs listed in this batch file (from qa-batch)")
    parse.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="where Docling runs (default: the GPU)")
    build = sub.add_parser("build", help="build the index over the corpus, or a batch of it")
    build.add_argument("--only-from", type=Path, help="build only the PDFs listed in this batch file (from qa-batch)")
    build.add_argument("--batch-size", type=int, help="index this many PDFs per pass, flushing to disk after each pass")
    build.add_argument("--max-batches", type=int, help="stop after this many batches; run again to continue")
    run = sub.add_parser("run", help="the event-driven pipeline: Docling and LightRAG take turns on the GPU, each fed by a CPU stager")
    run.add_argument("--only-from", type=Path, help="run only the PDFs listed in this batch file (from qa-batch)")
    run.add_argument("--batch-size", type=int, default=10, help="PDFs per GPU batch, for both workers")
    run.add_argument("--device", default="cuda", choices=["cuda", "cpu"], help="where Docling runs (default: the GPU)")
    sub.add_parser("chat", help="ask questions of the built index")
    serve = sub.add_parser("serve", help="start the HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    sub.add_parser("doctor", help="check the setup")
    args = parser.parse_args(argv)

    settings = Settings.from_env(**({"data_dir": args.data_dir} if args.data_dir else {}))
    handlers = {"add": lambda: _add(settings, args.files), "status": lambda: _status(settings, args.verbose),
                "qa-batch": lambda: _qa_batch(settings, args), "parse": lambda: asyncio.run(_parse(settings, args)), "build": lambda: asyncio.run(_build(settings, args)), "run": lambda: asyncio.run(_run(settings, args)), "chat": lambda: asyncio.run(_chat(settings)),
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
    for attempt in range(3):                                   # LightRAG may be rewriting the file while a build runs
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


def _status(settings: Settings, verbose: bool = False) -> int:
    from parallax.api.service import index_state
    from parallax.rag.bm25 import Bm25Indexes
    statuses = _offline_statuses(settings)
    from collections import Counter
    done = sum(s == "processed" for s in statuses.values())
    print(f"data dir: {settings.data_dir}\nindex:    {index_state(statuses)}   ({done}/{len(statuses)} PDFs indexed, "
          f"bm25: {'built' if Bm25Indexes.from_settings(settings).exists() else 'not built'})")
    print("          " + ", ".join(f"{n} {s or 'not indexed'}" for s, n in Counter(statuses.values()).most_common()))
    from parallax.parsing.feature_store import FeatureStore
    from parallax.rag.ledger import KgLedger
    print(f"          feature DB: {len(FeatureStore(settings.features_dir))} PDFs with features | "
          f"KG ledger: {len(KgLedger(settings.kg_dir).pdfs())} PDFs ingested")
    if len(statuses) <= 20 or verbose:
        for name, status in statuses.items():
            if len(statuses) <= 20 or status:                   # with 799 PDFs, list only those already submitted
                print(f"  {name:40s} {status or 'not indexed'}")
    return 0


def _batch_names(path: Path | None) -> list[str] | None:
    """The PDF names in a batch file written by qa-batch, or None for 'every PDF'."""
    if path is None:
        return None
    try:
        return list(json.loads(path.read_text())["pdfs"])
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise SystemExit(f"cannot read a PDF list from {path}: {type(e).__name__}: {e}")


def _qa_batch(settings: Settings, args) -> int:
    """Sample questions, find the PDFs that hold their gold evidence, and write the batch to a file. Loads no models."""
    import pymupdf
    from parallax.corpus import Corpus
    from parallax.qa import QASet
    qa_path = args.qa or settings.data_dir / "qa_dev.qaset.jsonl"
    corpus = Corpus(settings.pdf_dir)
    sample = QASet.load(qa_path).sample(args.n, args.seed, available=set(corpus.names()))
    pdfs = sorted(sample.documents())

    def pages(name: str) -> int:
        with pymupdf.open(corpus.path(name)) as pdf:
            return pdf.page_count
    counts = {name: pages(name) for name in pdfs}
    for q in sample:
        gold = ", ".join(f"{e.document} p.{','.join(map(str, e.pages))}" for e in q.evidence)
        print(f"{q.id:8s} [{q.hop_type}] {q.question[:110]}\n         gold: {gold}")
    print(f"\n{len(sample)} questions need {len(pdfs)} PDFs, {sum(counts.values())} pages in total:")
    print("  " + ", ".join(f"{n} ({counts[n]}p)" for n in pdfs))
    out = args.out or settings.data_dir / f"batch_dev_n{args.n}_seed{args.seed}.json"
    out.write_text(json.dumps({
        "qa_file": str(qa_path), "seed": args.seed, "n": args.n, "pdfs": pdfs, "pages": counts,
        "questions": [{"id": q.id, "question": q.question, "answers": q.answers,
                       "evidence": [{"document": e.document, "pages": list(e.pages)} for e in q.evidence]} for q in sample]}, indent=2))
    print(f"\nbatch written to {out}\nbuild it:  parallax --data-dir {settings.data_dir} build --only-from {out}")
    return 0


async def _parse(settings: Settings, args) -> int:
    """Phase one: Docling alone (on the GPU by default). Each PDF name that has no features yet gets them, once; a name that
    already has features is rejected."""
    import dataclasses
    from parallax.corpus import Corpus
    from parallax.parsing.features import DoclingFeatures
    settings = dataclasses.replace(settings, docling_device=args.device)
    names = _batch_names(args.only_from)
    features, corpus = DoclingFeatures(settings), Corpus(settings.pdf_dir)
    wanted = names if names is not None else corpus.names()
    todo = features.missing(corpus, wanted)
    print(f"{len(wanted)} PDFs: {len(wanted) - len(todo)} already have features (rejected), {len(todo)} to do (Docling on {args.device})")
    if not todo:
        return 0
    started = time.time()
    report = await features.parse(corpus, wanted, on_progress=lambda line: print(f"[{time.time() - started:6.0f}s] {line}", flush=True))
    print(f"done: {report}")
    return 1 if report.failed else 0


async def _build(settings: Settings, args) -> int:
    _quiet()
    from parallax.api.service import BUILDING, BUILT, PARTIAL, ParallaxService
    names = _batch_names(args.only_from)
    from parallax.corpus import Corpus
    from parallax.parsing.features import DoclingFeatures
    corpus = Corpus(settings.pdf_dir)
    if not corpus.names():
        print("the corpus is empty; add PDFs first: parallax add FILE...")
        return 1
    unparsed = DoclingFeatures(settings).missing(corpus, names)
    service = ParallaxService(settings, parse=bool(unparsed))          # docling-serve only if some PDF has no features yet
    print(f"starting models{' and docling (' + str(len(unparsed)) + ' PDFs not parsed yet)' if unparsed else ' (every PDF already has features: docling not needed)'} ...")
    await service.start()
    try:
        status = await service.build_index(names, args.batch_size, args.max_batches)
        last, started = "", time.time()
        while status.state == BUILDING:
            wanted = set(names) if names is not None else None
            shown = [p for p in status.pdfs if wanted is None or p.name in wanted]
            counts = ", ".join(f"{n} {s}" for s, n in sorted(_count(p.status or "queued" for p in shown).items()))
            line = (f"batch {status.batch[0] + 1}/{status.batch[1]}  " if status.batch else "") + counts
            if line != last:
                print(f"[{time.time() - started:6.0f}s] {line}", flush=True)
                last = line
            await asyncio.sleep(10)
            status = await service.status()
        print(f"[{time.time() - started:6.0f}s] index: {status.state}" + (f"  ({status.error})" if status.error else ""))
        return 0 if status.state in (BUILT, PARTIAL) else 1
    finally:
        await service.stop()


async def _run(settings: Settings, args) -> int:
    """Both workers in one process: the Docling worker fills the feature DB, the LightRAG worker drains it, one GPU between them."""
    _quiet()
    import dataclasses
    from parallax.corpus import Corpus
    from parallax.parsing.features import DoclingFeatures
    from parallax.pipeline import Pipeline
    from parallax.rag.engine import RagEngine
    from parallax.rag.ingest import Ingestor
    settings = dataclasses.replace(settings, docling_device=args.device)
    corpus = Corpus(settings.pdf_dir)
    names = _batch_names(args.only_from)
    wanted = names if names is not None else corpus.names()
    if not wanted:
        print("nothing to do; add PDFs first: parallax add FILE...")
        return 1
    engine = RagEngine(settings, parse=False, serve_llm=False)    # docling-serve and vLLM are the pipeline's, one per GPU turn
    print("starting models ...")
    await engine.start()
    started = time.time()
    try:
        pipeline = Pipeline(corpus, DoclingFeatures(settings, engine.docling), Ingestor(engine), service=engine.docling,
                            attach=lambda: asyncio.to_thread(engine.vllm.start), detach=lambda: asyncio.to_thread(engine.vllm.stop),
                            docling_batch=args.batch_size, rag_batch=args.batch_size,
                            on_event=lambda line: print(f"[{time.time() - started:6.0f}s] {line}", flush=True))
        async with pipeline:
            sub = pipeline.submit(wanted)
            print(f"{len(sub.accepted)} PDFs queued for Docling, {len(sub.rejected)} already parsed (checked against the KG ledger)")
            await pipeline.drain()
        for name, err in sorted(pipeline.failed.items()):
            print(f"FAILED {name}: {err[:160]}")
        print(f"done in {time.time() - started:.0f}s; KG ledger: {len(pipeline.ledger.pdfs())} PDFs; failed: {len(pipeline.failed)}")
        return 1 if pipeline.failed else 0
    finally:
        await engine.stop()


def _count(items) -> dict:
    out: dict = {}
    for i in items:
        out[i] = out.get(i, 0) + 1
    return out


async def _chat(settings: Settings) -> int:
    _quiet()
    from parallax.api.service import ParallaxService, SEARCHABLE, index_state
    state = index_state(_offline_statuses(settings))
    if state not in SEARCHABLE:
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
    uvicorn.run(create_app(settings), host=host, port=port)       # one worker: LightRAG's stores live in this process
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
            report(torch.cuda.get_device_properties(0).total_memory / 2**30 >= 11, "GPU memory for Qwen3.5-9B 4-bit on vLLM (needs ~11 GiB)")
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
    from parallax.models.llm import LlmClient
    from parallax.models.vllm_service import VllmService
    report(VllmService(settings).installed(), "vLLM environment", str(settings.vllm_venv) if VllmService(settings).installed()
           else "not installed; run: python -c \"from parallax.config import Settings; from parallax.models.vllm_service import VllmService; VllmService(Settings.from_env()).install()\"")
    up = asyncio.run(LlmClient(settings).healthy())
    report(up, f"LLM server ({settings.llm_served_name} at {settings.llm_endpoint})", "answering" if up else "not running (started on demand)", required=False)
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
