"""The backend with fakes for the engine, Docling and LightRAG: uploads ingest themselves, and only fully ingested PDFs answer."""

from __future__ import annotations

import asyncio
import dataclasses
from dataclasses import dataclass

import httpx
import pytest

from helpers import A_TEXT, B_TEXT, FakeEngine, FakeLlm, FakeRag, pdf_bytes
from parallax.api.app import create_app
from parallax.api.service import INDEXING_STAGES, ParallaxService
from parallax.config import Settings
from parallax.pipeline import Placement
from parallax.rag.ledger import KgLedger


async def until(cond, timeout=5.0):
    async def poll():
        while not cond():
            await asyncio.sleep(0.005)

    await asyncio.wait_for(poll(), timeout)


class FakeStore:
    def __init__(self):
        self.data: dict[str, list[str]] = {}

    def has(self, n):
        return n in self.data

    def pdfs(self):
        return sorted(self.data)

    def ids(self, n):
        return list(self.data[n])


@dataclass
class FakeParseReport:
    failed: dict


class FakeFeatures:
    def __init__(self, bad=()):
        self.store, self.bad = FakeStore(), set(bad)

    async def parse(self, corpus, names, on_progress=lambda line: None):
        failed = {}
        for n in names:
            if n in self.bad:
                failed[n] = "corrupt PDF"
            else:
                self.store.data[n] = [f"{n}:000001"]
        return FakeParseReport(failed)


@dataclass
class FakeResult:
    name: str
    status: str
    error: str = ""


class FakeIngestor:
    """Records each PDF in the ledger once `gate` is open, like LightRAG finishing a batch."""

    def __init__(self, store, ledger):
        self.store, self.ledger, self.gate, self.calls = store, ledger, asyncio.Event(), []
        self.status, self.chunks = "processing", 3  # what progress() reports for a PDF being indexed

    async def ingest(self, corpus, names):
        self.calls.append(list(names))
        await self.gate.wait()
        for n in names:
            self.ledger.record(n, self.store.ids(n))
        return type("R", (), {"results": [FakeResult(n, "processed") for n in names], "bm25": (1, 1)})()

    async def progress(self, name):
        return self.status, self.chunks


@pytest.fixture
def backend(settings, index):
    """A started service over the fake index (chunks for acme.pdf and beta.pdf), an HTTP client, and its fakes."""
    rag = FakeRag()
    rag.data_result = {
        "status": "success",
        "data": {
            "chunks": [
                {"chunk_id": A_TEXT, "content": "Acme Corp is led by CEO Dana Whitfield."},
                {"chunk_id": B_TEXT, "content": "Beta Labs builds sensors."},
            ],
            "entities": [
                {"entity_name": "Acme Corp", "entity_type": "org", "description": "a company"},
                {"entity_name": "Beta Labs", "entity_type": "org", "description": "a lab"},
            ],
            "relationships": [{"src_id": "Acme Corp", "tgt_id": "Dana Whitfield", "description": "CEO", "keywords": "leads"}],
        },
    }

    async def make(**kw):
        placement, settle = Placement.of(kw.pop("vram_gb", 12)), kw.pop("settle", 0.0)
        features = FakeFeatures(kw.pop("bad", ()))
        ledger = KgLedger(settings.kg_dir)
        for name in kw.pop("ingested", ()):
            features.store.data[name] = [f"{name}:000001"]
            ledger.record(name, features.store.ids(name))
        ingestor = FakeIngestor(features.store, ledger)
        engine = FakeEngine(dataclasses.replace(settings, **kw), rag=rag, llm=FakeLlm("Dana Whitfield [1]"))
        service = ParallaxService(
            engine.settings, engine=engine, features=features, ingestor=ingestor, poll=0.01, placement=placement, settle=settle
        )
        await service.start()
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(service=service)), base_url="http://test")
        return service, client, ingestor

    return make


async def upload(client, name, data=None):
    return await client.post("/ingest", files={"file": (name, data or pdf_bytes(name), "application/pdf")})


async def stop(service, client):
    await client.aclose()
    await service.stop()


async def test_an_upload_is_searchable_only_once_its_ingest_is_complete(backend):
    service, client, ingestor = await backend()
    try:
        r = await upload(client, "acme.pdf")
        assert r.status_code == 201 and r.json()["searchable"] is False
        await until(lambda: ingestor.calls)  # parsed, and LightRAG has started on it
        assert (await client.get("/ingest")).json()["documents"][0]["state"] == "ingesting"
        r = await client.post("/search", json={"question": "who leads Acme?"})
        assert r.status_code == 409 and r.json()["detail"]["state"] == "ingesting"
        ingestor.gate.set()
        await until(lambda: service.pdf_status("acme.pdf").searchable)
        index = (await client.get("/ingest")).json()
        assert index["state"] == "ready" and index["counts"] == {"searchable": 1}
        r = await client.post("/search", json={"question": "who leads Acme?"})
        assert r.status_code == 200 and r.json()["answer"] == "Dana Whitfield [1]"
        assert [e["document"] for e in r.json()["evidence"]] == ["acme.pdf"]
    finally:
        await stop(service, client)


async def test_metrics_lists_only_documents_still_being_ingested_with_their_stage(backend):
    service, client, ingestor = await backend()
    try:
        assert (await client.get("/metrics")).json() == {"documents": []}
        await upload(client, "acme.pdf")
        await until(lambda: ingestor.calls)  # parsed, and the indexing worker has it
        r = await client.get("/metrics")
        [doc] = r.json()["documents"]
        assert r.status_code == 200
        assert doc["name"] == "acme.pdf" and doc["stage"] == "chunk_processing" and doc["chunks_total"] == 3
        assert doc["size_bytes"] > 0 and doc["elapsed_seconds"] >= 0
        ingestor.gate.set()
        await until(lambda: service.pdf_status("acme.pdf").searchable)
        assert (await client.get("/metrics")).json() == {"documents": []}
        assert (await client.post("/metrics")).status_code == 405
    finally:
        await stop(service, client)


@pytest.mark.parametrize("status, stage", INDEXING_STAGES.items())
async def test_metrics_names_the_stage_from_the_indexing_status(backend, status, stage):
    service, client, ingestor = await backend()
    try:
        ingestor.status, ingestor.chunks = status, None
        await upload(client, "acme.pdf")
        await until(lambda: ingestor.calls)
        [doc] = (await client.get("/metrics")).json()["documents"]
        assert doc["stage"] == stage and doc["chunks_total"] is None
    finally:
        await stop(service, client)


async def test_metrics_shows_a_document_waiting_for_its_turn_as_queued(backend):
    service, client, ingestor = await backend(settle=60)  # the feature worker waits 60 s before it takes the GPU
    try:
        await upload(client, "acme.pdf")
        [doc] = (await client.get("/metrics")).json()["documents"]
        assert doc["stage"] == "queued" and doc["chunks_total"] is None
        assert not ingestor.calls
    finally:
        await stop(service, client)


async def test_metrics_leaves_out_a_failed_document(backend):
    service, client, ingestor = await backend(bad=("bad.pdf",))
    try:
        await upload(client, "bad.pdf")
        await until(lambda: service.pdf_status("bad.pdf").state == "failed")
        assert (await client.get("/metrics")).json() == {"documents": []}
    finally:
        await stop(service, client)


async def test_results_from_pdfs_that_are_not_searchable_are_dropped(backend):
    service, client, ingestor = await backend(ingested=["acme.pdf"])
    service.corpus.add_bytes("acme.pdf", pdf_bytes("acme"))
    service.corpus.add_bytes("beta.pdf", pdf_bytes("beta"))  # in the corpus and in LightRAG's stores, but not ingested yet
    service.searchable = {"acme.pdf"}
    try:
        body = (await client.post("/retrieve", json={"question": "q", "include_images": False})).json()
        assert [c["document"] for c in body["chunks"]] == ["acme.pdf"]
        assert [e["name"] for e in body["entities"]] == ["Acme Corp"]  # Beta Labs is only in beta.pdf
        assert [(x["src"], x["tgt"]) for x in body["relations"]] == [("Acme Corp", "Dana Whitfield")]
    finally:
        await stop(service, client)


async def test_uploads_while_ingesting_are_queued_not_refused(backend):
    service, client, ingestor = await backend()
    try:
        await upload(client, "acme.pdf")
        await until(lambda: ingestor.calls)
        r = await upload(client, "beta.pdf")
        assert r.status_code == 201
        assert service.pdf_status("beta.pdf").state in ("queued", "parsing", "parsed", "ingesting")
        ingestor.gate.set()
        await until(lambda: service.searchable == {"acme.pdf", "beta.pdf"})
    finally:
        await stop(service, client)


async def test_a_restart_makes_the_ledger_searchable_and_queues_the_rest(backend, settings):
    from parallax.corpus import Corpus

    corpus = Corpus(settings.pdf_dir)
    corpus.add_bytes("acme.pdf", pdf_bytes("acme"))
    corpus.add_bytes("beta.pdf", pdf_bytes("beta"))
    service, client, ingestor = await backend(ingested=["acme.pdf"])
    try:
        assert service.searchable == {"acme.pdf"}
        assert (settings.bm25_dir).exists()  # rebuilt on start
        await until(lambda: ingestor.calls)
        assert ingestor.calls == [["beta.pdf"]]  # only what was not ingested before
        assert (await client.post("/search", json={"question": "q"})).status_code == 200
    finally:
        await stop(service, client)


async def test_bad_uploads_and_failed_parses(backend):
    service, client, ingestor = await backend(bad=["broken.pdf"])
    try:
        assert (await upload(client, "notes.txt", b"hello")).status_code == 422
        assert (await upload(client, "acme.pdf")).status_code == 201
        assert (await upload(client, "acme.pdf")).status_code == 409
        await upload(client, "broken.pdf")
        await until(lambda: service.pdf_status("broken.pdf").state == "failed")
        assert service.pdf_status("broken.pdf").error == "corrupt PDF"
    finally:
        await stop(service, client)


async def test_health_fails_when_the_llm_or_a_pipeline_task_is_down(backend):
    service, client, ingestor = await backend()
    try:
        assert (await client.get("/health")).status_code == 200
        service.engine.vllm.healthy = False
        assert (await client.get("/health")).status_code == 503
        service.engine.vllm.healthy = True
        service.pipeline._tasks[0].cancel()
        await asyncio.sleep(0.01)
        assert (await client.get("/health")).status_code == 503
    finally:
        await stop(service, client)


async def test_vllm_holds_the_gpu_between_docling_turns(backend):
    service, client, ingestor = await backend()
    try:
        assert service.engine.vllm.running and not service.engine.docling.running
        await upload(client, "acme.pdf")
        await until(lambda: ingestor.calls)  # parsed (Docling's turn is over), now ingesting
        assert service.handoff.owner == "llm" and service.engine.vllm.running and not service.engine.docling.running
        ingestor.gate.set()
    finally:
        await stop(service, client)


async def test_questions_get_503_while_docling_has_the_gpu(backend, settings):
    from parallax.corpus import Corpus

    Corpus(settings.pdf_dir).add_bytes("acme.pdf", pdf_bytes("acme"))
    service, client, ingestor = await backend(ingested=["acme.pdf"])
    try:
        assert (await client.post("/search", json={"question": "q"})).status_code == 200
        await service.handoff.to_docling()  # a Docling turn: the LLM is down
        for path in ("/search", "/retrieve", "/rag"):
            r = await client.post(path, json={"question": "q"})
            assert r.status_code == 503 and "try again" in r.json()["detail"]
        assert (await client.get("/health")).status_code == 200  # busy, not broken
        await service.handoff.to_llm()
        assert (await client.post("/search", json={"question": "q"})).status_code == 200
    finally:
        await stop(service, client)


async def test_with_16_gb_both_servers_stay_up_and_questions_are_never_rejected(backend, settings):
    from parallax.corpus import Corpus

    Corpus(settings.pdf_dir).add_bytes("acme.pdf", pdf_bytes("acme"))
    service, client, ingestor = await backend(ingested=["acme.pdf"], vram_gb=16)
    try:
        assert service.engine.vllm.running and service.engine.docling.running
        await service.handoff.to_docling()  # a Docling turn: only the compute alternates
        assert service.engine.vllm.running and service.engine.docling.running
        for path in ("/search", "/retrieve", "/rag"):
            assert (await client.post(path, json={"question": "q"})).status_code == 200
    finally:
        await stop(service, client)


async def test_the_service_sizes_vllm_for_the_cards_memory():
    for gb, share in ((12, 0.88), (15, 0.88), (16, 0.66), (24, 0.44)):
        service = ParallaxService(Settings(), placement=Placement.of(gb))
        assert service.settings.llm_gpu_memory == share and service.engine.vllm.settings.llm_gpu_memory == share
    chat = ParallaxService(Settings(), ingest=False, placement=Placement.of(24))  # questions only: vLLM alone, its full share
    assert chat.settings.llm_gpu_memory == 0.88 and not chat.handoff.resident


async def test_serving_without_a_usable_gpu_exits_with_the_reason(monkeypatch):
    from parallax import main
    from parallax.pipeline import UnsupportedGpu

    def refuse(*a, **k):
        raise UnsupportedGpu("the GPU has 8 GB VRAM: less than the 12 GB Parallax needs")

    monkeypatch.setattr(main, "create_app", refuse)
    with pytest.raises(SystemExit, match="less than the 12 GB"):
        main.serve(Settings())


async def test_a_vllm_that_fails_to_come_back_after_docling_fails_the_health_check(backend, settings):
    from parallax.corpus import Corpus

    Corpus(settings.pdf_dir).add_bytes("acme.pdf", pdf_bytes("acme"))
    service, client, ingestor = await backend(ingested=["acme.pdf"])
    try:
        await service.handoff.to_docling()
        assert (await client.get("/health")).status_code == 200  # Docling's turn: busy, not broken

        def refuse():
            raise RuntimeError("vLLM exited")

        service.engine.vllm.start, service.engine.vllm.healthy = refuse, False
        with pytest.raises(RuntimeError):
            await service.handoff.to_llm()
        assert service.handoff.owner is None
        assert (await client.get("/health")).status_code == 503  # nothing usable on the GPU any more
    finally:
        await stop(service, client)


async def test_vllm_is_not_started_at_startup_when_docling_has_pdfs_to_parse(backend, settings):
    from parallax.corpus import Corpus

    Corpus(settings.pdf_dir).add_bytes("acme.pdf", pdf_bytes("acme"))
    service, client, ingestor = await backend()  # acme.pdf has no features: Docling goes first
    try:
        await until(lambda: ingestor.calls)
        assert service.handoff.owner == "llm" and service.engine.vllm.running  # brought up once, at the end of Docling's turn
        ingestor.gate.set()
    finally:
        await stop(service, client)


async def test_retrieval_filters_with_the_provenance_and_pdfs_it_retrieved_with(backend, settings, monkeypatch):
    from parallax.api import service as service_module
    from parallax.corpus import Corpus
    from parallax.rag.provenance import Evidence
    from parallax.rag.retriever import Retrieval, RetrievedChunk

    corpus = Corpus(settings.pdf_dir)
    for n in ("acme.pdf", "beta.pdf"):
        corpus.add_bytes(n, pdf_bytes(n))
    service, client, ingestor = await backend(ingested=["acme.pdf"])
    seen = []

    class Retriever:
        def __init__(self, engine, provenance, mode):
            seen.append(provenance)

        async def retrieve(self, question):
            service.searchable.add("beta.pdf")  # _promote lands while the retrieval runs
            service._provenance = object()
            return Retrieval(
                question,
                chunks=[
                    RetrievedChunk("c1", "a", Evidence("acme.pdf", (1,), "c1")),
                    RetrievedChunk("c2", "b", Evidence("beta.pdf", (), "c2")),
                ],
            )

    try:
        await until(lambda: service.handoff.owner == "llm")  # beta.pdf had to be parsed first
        before = service.provenance
        monkeypatch.setattr(service_module, "LightRagRetriever", Retriever)
        r = await service.retrieve("q")
        assert seen == [before] and [c.evidence.document for c in r.chunks] == ["acme.pdf"]
    finally:
        service._provenance = before
        await stop(service, client)
