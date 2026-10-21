"""The pipeline's pieces with fakes: no GPU, no models, no docling-serve."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

import pytest

from parallax.corpus import Corpus
from parallax.pipeline import Gpu, GpuWorker, Pipeline, Staging
from parallax.rag.ledger import KgLedger


async def until(cond, timeout=5.0):
    async def poll():
        while not cond():
            await asyncio.sleep(0.005)

    await asyncio.wait_for(poll(), timeout)


def test_gpu_singleton_and_reset():
    Gpu.reset()
    assert Gpu.instance() is Gpu.instance()
    first = Gpu.instance()
    Gpu.reset()
    assert Gpu.instance() is not first


async def test_gpu_is_exclusive_and_fair():
    gpu, order, inside = Gpu(), [], 0

    async def job(who):
        nonlocal inside
        async with gpu.hold(who):
            inside += 1
            assert inside == 1 and gpu.holder == who
            order.append(who)
            await asyncio.sleep(0.01)
            inside -= 1

    await asyncio.gather(*(job(w) for w in "abcd"))
    assert order == list("abcd") and gpu.holder is None and gpu.waiting == []


async def test_gpu_released_on_error_and_cancel_while_waiting():
    gpu = Gpu()
    with pytest.raises(RuntimeError):
        async with gpu.hold("a"):
            raise RuntimeError("boom")
    assert not gpu.busy
    async with gpu.hold("b"):
        waiter = asyncio.create_task(gpu.hold("c").__aenter__())
        await asyncio.sleep(0.01)
        assert gpu.waiting == ["c"]
        waiter.cancel()
        await asyncio.gather(waiter, return_exceptions=True)
        assert gpu.waiting == []
    assert not gpu.busy
    async with gpu.hold("d"):
        pass


async def test_staging_dedupes_orders_and_tracks_inflight():
    s = Staging()
    assert s.put("a") and s.put("b") and not s.put("a")
    assert len(s) == 2 and "a" in s
    batch = s.take(1)
    assert batch == ["a"] and len(s) == 1 and "a" in s and s.busy == 2
    assert not s.put("a")  # in flight: refused
    s.done(batch)
    assert "a" not in s and s.put("a")
    assert s.take(10) == ["b", "a"] and s.take(10) == []


async def test_staging_tells_a_waiting_name_from_one_in_flight():
    s = Staging()
    s.put("a")
    assert not s.in_flight("a")
    batch = s.take(1)
    assert s.in_flight("a") and not s.in_flight("b")
    s.done(batch)
    assert not s.in_flight("a")


async def test_staging_wait_blocks_until_put():
    s = Staging()
    waiter = asyncio.create_task(s.wait())
    await asyncio.sleep(0.01)
    assert not waiter.done()
    s.put("x")
    await asyncio.wait_for(waiter, 1)
    s.take(1)
    blocked = asyncio.create_task(s.wait())
    await asyncio.sleep(0.01)
    assert not blocked.done()
    blocked.cancel()


async def test_worker_drains_staging_including_late_arrivals_in_one_hold():
    gpu, staging, seen = Gpu(), Staging(), []

    async def process(batch):
        seen.append((list(batch), gpu.holder))
        if batch == ["a", "b"]:
            staging.put("late")  # the CPU keeps feeding while the worker holds the GPU
        await asyncio.sleep(0.01)

    worker = GpuWorker("w", gpu, staging, process, batch_size=2)
    for n in "abc":
        staging.put(n)
    task = asyncio.create_task(worker.run())
    await until(lambda: staging.busy == 0 and len(seen) == 2)
    assert [b for b, _ in seen] == [["a", "b"], ["c", "late"]]
    assert all(h == "w" for _, h in seen)
    await until(lambda: not gpu.busy)
    assert gpu.log.count(("acquire", "w")) == 1  # one hold for the whole drain
    task.cancel()


async def test_worker_open_close_per_hold_and_survives_errors():
    gpu, staging, events, errors = Gpu(), Staging(), [], []

    async def process(batch):
        events.append(("process", list(batch)))
        if "bad" in batch:
            raise ValueError("nope")

    async def open_():
        events.append(("open", gpu.holder))

    async def close():
        events.append(("close", gpu.holder))

    worker = GpuWorker("w", gpu, staging, process, batch_size=1, open=open_, close=close, on_error=lambda b, e: errors.append((b, str(e))))
    staging.put("bad")
    staging.put("good")
    task = asyncio.create_task(worker.run())
    await until(lambda: ("close", "w") in events)
    assert events == [("open", "w"), ("process", ["bad"]), ("process", ["good"]), ("close", "w")]
    assert errors == [(["bad"], "nope")] and worker.batches == [["good"]]
    staging.put("again")
    await until(lambda: events.count(("open", "w")) == 2)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert not gpu.busy


def test_worker_rejects_bad_batch_size():
    with pytest.raises(ValueError):
        GpuWorker("w", Gpu(), Staging(), None, batch_size=0)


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
class FakeReport:
    failed: dict = field(default_factory=dict)


class FakeFeatures:
    def __init__(self, store, gpu, bad=()):
        self.store, self.gpu, self.bad, self.calls = store, gpu, set(bad), []

    async def parse(self, corpus, names, on_progress=lambda _: None):
        assert self.gpu.holder == "docling"
        self.calls.append(list(names))
        await asyncio.sleep(0.01)
        report = FakeReport()
        for n in names:
            if n in self.bad:
                report.failed[n] = "corrupt"
            else:
                self.store.data[n] = [f"{n}:000001", f"{n}:000002"]
        return report


@dataclass
class FakeResult:
    name: str
    status: str
    error: str = ""


class FakeIngestor:
    def __init__(self, store, ledger, gpu, bad=()):
        self.store, self.ledger, self.gpu, self.bad, self.calls = store, ledger, gpu, set(bad), []

    async def ingest(self, corpus, names):
        assert self.gpu.holder == "lightrag"
        self.calls.append(list(names))
        await asyncio.sleep(0.01)
        results = []
        for n in names:
            if n in self.bad:
                results.append(FakeResult(n, "failed", "extraction error"))
            else:
                self.ledger.record(n, self.store.ids(n))
                results.append(FakeResult(n, "processed"))
        return type("R", (), {"results": results, "bm25": (1, 1)})()


@pytest.fixture
def rig(tmp_path):
    from helpers import pdf_bytes

    corpus = Corpus(tmp_path / "pdfs")
    for i in range(5):
        corpus.add_bytes(f"d{i}.pdf", pdf_bytes(f"doc {i}"))
    gpu, store = Gpu(), FakeStore()
    ledger = KgLedger(tmp_path / "kg")

    def make(bad_parse=(), bad_ingest=(), **kw):
        feats, ing = FakeFeatures(store, gpu, bad_parse), FakeIngestor(store, ledger, gpu, bad_ingest)
        return Pipeline(corpus, feats, ing, gpu=gpu, poll=0.02, **kw), feats, ing

    return corpus, gpu, store, ledger, make


async def test_pipeline_end_to_end_alternates_and_never_overlaps(rig):
    corpus, gpu, store, ledger, make = rig
    pipeline, feats, ing = make(docling_batch=2, rag_batch=2)
    async with pipeline:
        sub = pipeline.submit(corpus.names())
        assert sub.accepted == corpus.names() and not sub.rejected
        await asyncio.wait_for(pipeline.drain(), 10)
    assert sorted(ledger.pdfs()) == corpus.names() and not pipeline.failed
    assert sorted(n for b in feats.calls for n in b) == corpus.names()
    assert sorted(n for b in ing.calls for n in b) == corpus.names()
    held = [who for kind, who in gpu.log if kind == "acquire"]
    released = [who for kind, who in gpu.log if kind == "release"]
    assert held == released  # strictly acquire, release, acquire, release ...
    assert [e[0] for e in gpu.log] == ["acquire", "release"] * (len(gpu.log) // 2)
    assert {"docling", "lightrag"} <= set(held)


async def test_pipeline_rejects_stored_unknown_and_duplicate_names(rig):
    corpus, gpu, store, ledger, make = rig
    pipeline, feats, ing = make()
    store.data["d0.pdf"] = ["d0.pdf:000001"]
    sub = pipeline.submit(["d0.pdf", "ghost.pdf", "d1.pdf", "d1.pdf"])
    assert sub.accepted == ["d1.pdf"]
    assert sub.rejected == {"d0.pdf": "features already stored", "ghost.pdf": "not in the corpus", "d1.pdf": "already queued"}


async def test_pump_ingests_parsed_but_never_ingested_features(rig):
    """Features left in store A by an earlier run (or crash) reach the KG without Docling running again."""
    corpus, gpu, store, ledger, make = rig
    pipeline, feats, ing = make()
    store.data["d0.pdf"] = ["d0.pdf:000001"]
    ledger.record("d1.pdf", ["d1.pdf:000001"])
    store.data["d1.pdf"] = ["d1.pdf:000001"]  # already in the ledger: skipped
    async with pipeline:
        pipeline.submit(["d0.pdf", "d1.pdf"])
        await asyncio.wait_for(pipeline.drain(), 5)
    assert feats.calls == [] and ing.calls == [["d0.pdf"]]
    assert ledger.pdfs() == ["d0.pdf", "d1.pdf"]


async def test_failures_are_recorded_and_not_retried(rig):
    corpus, gpu, store, ledger, make = rig
    pipeline, feats, ing = make(bad_parse={"d0.pdf"}, bad_ingest={"d1.pdf"})
    async with pipeline:
        pipeline.submit(["d0.pdf", "d1.pdf", "d2.pdf"])
        await asyncio.wait_for(pipeline.drain(), 5)
        await asyncio.sleep(0.1)  # several pump rounds: no retry loop
    assert pipeline.failed.keys() == {"d0.pdf", "d1.pdf"}
    assert pipeline.failed["d0.pdf"] == "corrupt" and "extraction error" in pipeline.failed["d1.pdf"]
    assert ledger.pdfs() == ["d2.pdf"]
    assert sum(b.count("d1.pdf") for b in ing.calls) == 1


async def test_ingest_crash_is_a_failure_not_a_dead_pipeline(rig):
    corpus, gpu, store, ledger, make = rig
    pipeline, feats, ing = make()

    async def boom(corpus, names):
        raise RuntimeError("lightrag exploded")

    ing.ingest = boom
    async with pipeline:
        pipeline.submit(["d0.pdf"])
        await asyncio.wait_for(pipeline.drain(), 5)
    assert "lightrag exploded" in pipeline.failed["d0.pdf"]


async def test_docling_serve_runs_only_while_docling_holds_the_gpu(rig):
    corpus, gpu, store, ledger, make = rig
    calls = []

    async def start():
        calls.append(("start", gpu.holder))

    async def stop():
        calls.append(("stop", gpu.holder))

    pipeline, feats, ing = make(docling_attach=start, docling_detach=stop)
    async with pipeline:
        pipeline.submit(["d0.pdf"])
        await asyncio.wait_for(pipeline.drain(), 5)
    assert calls == [("start", "docling"), ("stop", "docling")]


async def test_resubmitting_a_failed_name_clears_the_failure(rig):
    corpus, gpu, store, ledger, make = rig
    pipeline, feats, ing = make(bad_parse={"d0.pdf"})
    async with pipeline:
        pipeline.submit(["d0.pdf"])
        await asyncio.wait_for(pipeline.drain(), 5)
        assert "d0.pdf" in pipeline.failed
        feats.bad.clear()
        pipeline.submit(["d0.pdf"])
        assert "d0.pdf" not in pipeline.failed
        await asyncio.wait_for(pipeline.drain(), 5)
    assert ledger.pdfs() == ["d0.pdf"]


async def test_models_are_resident_only_during_their_workers_turn(rig):
    """Whole-GPU ownership: docling-serve and Qwen are never on the GPU together, and neither is left there after its turn."""
    corpus, gpu, store, ledger, make = rig
    resident, snapshots = set(), []

    async def docling_up():
        resident.add("docling")

    async def docling_down():
        resident.discard("docling")

    async def attach():
        resident.add("qwen")

    async def detach():
        resident.discard("qwen")

    pipeline, feats, ing = make(
        docling_attach=docling_up, docling_detach=docling_down, attach=attach, detach=detach, docling_batch=2, rag_batch=2
    )
    orig_parse, orig_ingest = feats.parse, ing.ingest

    async def parse(*a, **k):
        snapshots.append(("parse", set(resident)))
        return await orig_parse(*a, **k)

    async def ingest(*a, **k):
        snapshots.append(("ingest", set(resident)))
        return await orig_ingest(*a, **k)

    feats.parse, ing.ingest = parse, ingest
    async with pipeline:
        pipeline.submit(corpus.names())
        await asyncio.wait_for(pipeline.drain(), 10)
    await until(lambda: not gpu.busy)
    assert resident == set()
    assert snapshots and all(r == {"docling"} for kind, r in snapshots if kind == "parse")
    assert all(r == {"qwen"} for kind, r in snapshots if kind == "ingest")


async def test_worker_closes_even_if_open_fails():
    gpu, staging, events = Gpu(), Staging(), []

    async def open_():
        events.append("open")
        raise RuntimeError("out of memory")

    async def close():
        events.append("close")

    worker = GpuWorker("w", gpu, staging, None, open=open_, close=close)
    staging.put("a")
    with pytest.raises(RuntimeError):
        await asyncio.wait_for(worker.run(), 2)
    assert events == ["open", "close"] and not gpu.busy


async def test_llm_reply_length_is_capped_by_settings(monkeypatch):
    """A caller asking for more tokens than llm_max_new_tokens gets the cap; asking for fewer is honoured."""
    from parallax.config import Settings
    from parallax.models.llm import LlmClient

    sent = []

    class Completions:
        async def create(self, **kw):
            sent.append(kw["max_tokens"])
            msg = type("M", (), {"content": "ok"})
            return type("R", (), {"choices": [type("C", (), {"message": msg})]})

    llm = LlmClient(Settings(llm_max_new_tokens=1000))
    monkeypatch.setattr(llm._client, "chat", type("Chat", (), {"completions": Completions()}))
    await llm.agenerate("hi", max_new_tokens=5000)
    await llm.agenerate("hi", max_new_tokens=200)
    await llm.agenerate("hi")
    assert sent == [1000, 200, 1000]


def handoff_rig():
    from parallax.pipeline import GpuHandoff

    resident, log = set(), []

    def hook(action, name):
        async def run():
            await asyncio.sleep(0.01)
            (resident.add if action == "start" else resident.discard)(name)
            log.append(f"{action} {name}")

        return run

    h = GpuHandoff(hook("start", "vllm"), hook("stop", "vllm"), hook("start", "docling"), hook("stop", "docling"))
    return h, resident, log


async def test_handoff_never_has_both_servers_on_the_gpu():
    h, resident, log = handoff_rig()
    await h.to_llm()
    assert resident == {"vllm"} and h.owner == "llm"
    await h.to_docling()
    assert resident == {"docling"} and h.owner == "docling"
    await h.to_llm()
    assert resident == {"vllm"}
    assert log == ["start vllm", "stop vllm", "start docling", "stop docling", "start vllm"]


async def test_questions_are_rejected_during_docling_and_docling_waits_for_questions():
    from parallax.pipeline import GpuBusy

    h, resident, log = handoff_rig()
    await h.to_llm()
    entered, release = asyncio.Event(), asyncio.Event()

    async def question():
        async with h.llm():
            assert resident == {"vllm"}
            entered.set()
            await release.wait()

    q1 = asyncio.create_task(question())
    await entered.wait()
    swap = asyncio.create_task(h.to_docling())
    await asyncio.sleep(0.05)
    assert resident == {"vllm"} and not swap.done()  # Docling waits for the question in flight
    with pytest.raises(GpuBusy):  # and from now on no new question starts
        async with h.llm():
            pass
    release.set()
    await swap
    assert resident == {"docling"}
    with pytest.raises(GpuBusy):  # rejected at once, not queued
        async with h.llm():
            pass
    await h.to_llm()
    await q1
    async with h.llm():
        assert resident == {"vllm"}


async def test_a_closed_handoff_does_not_bring_vllm_back():
    h, resident, log = handoff_rig()
    await h.to_docling()
    h.close()
    await h.to_llm()
    assert resident == {"docling"} and "start vllm" not in log


async def test_a_cancelled_docling_turn_does_not_leave_questions_rejected():
    from parallax.pipeline import GpuBusy

    h, resident, log = handoff_rig()
    await h.to_llm()
    entered, release = asyncio.Event(), asyncio.Event()

    async def question():
        async with h.llm():
            entered.set()
            await release.wait()

    q = asyncio.create_task(question())
    await entered.wait()
    swap = asyncio.create_task(h.to_docling())  # waits for the question in flight
    await asyncio.sleep(0.02)
    swap.cancel()
    await asyncio.gather(swap, return_exceptions=True)
    with pytest.raises(GpuBusy):
        async with h.llm():
            pass
    await h.to_llm()  # the worker's close hook: owner is still the LLM
    release.set()
    await q
    async with h.llm():  # vLLM never went down, and questions work again
        assert resident == {"vllm"}


async def test_a_docling_start_that_failed_is_torn_down_before_vllm_starts():
    from parallax.pipeline import GpuHandoff

    resident = set()

    async def start_vllm():
        resident.add("vllm")

    async def stop_vllm():
        resident.discard("vllm")

    async def start_docling():
        resident.add("docling")  # the process is up and holding the GPU...
        raise RuntimeError("did not become healthy")  # ...but the start failed

    async def stop_docling():
        resident.discard("docling")

    h = GpuHandoff(start_vllm, stop_vllm, start_docling, stop_docling)
    await h.to_llm()
    with pytest.raises(RuntimeError):
        await h.to_docling()
    await h.to_llm()
    assert resident == {"vllm"}


async def test_resident_handoff_starts_both_once_and_never_rejects_questions():
    from parallax.pipeline import GpuHandoff

    resident, log = set(), []

    def hook(action, name):
        async def run():
            (resident.add if action == "start" else resident.discard)(name)
            log.append(f"{action} {name}")

        return run

    h = GpuHandoff(hook("start", "vllm"), hook("stop", "vllm"), hook("start", "docling"), hook("stop", "docling"), resident=True)
    await h.to_llm()
    assert resident == {"vllm", "docling"}
    await h.to_docling()  # a Docling turn: compute only, nothing is swapped
    async with h.llm():
        assert resident == {"vllm", "docling"}
    await h.to_llm()
    assert log == ["start vllm", "start docling"]
    h.close()


async def test_a_question_that_outlasts_the_drain_timeout_loses_vllm_with_gpu_busy():
    from parallax.pipeline import GpuBusy, GpuHandoff

    resident = set()

    async def up(name):
        resident.add(name)

    async def down(name):
        resident.discard(name)

    h = GpuHandoff(lambda: up("vllm"), lambda: down("vllm"), lambda: up("docling"), lambda: down("docling"), drain_timeout=0.02)
    await h.to_llm()

    async def question():
        async with h.llm():
            while "vllm" in resident:
                await asyncio.sleep(0.005)
            raise ConnectionError("vLLM went away")

    q = asyncio.create_task(question())
    await asyncio.sleep(0.01)
    await asyncio.wait_for(h.to_docling(), 1)  # does not wait for the question for ever
    assert resident == {"docling"}
    with pytest.raises(GpuBusy):  # the caller is told to retry, not handed a connection error
        await q


async def test_a_settling_worker_takes_names_that_arrive_together_in_one_turn(rig):
    corpus, gpu, store, ledger, make = rig
    pipeline, feats, ing = make(docling_settle=0.1)
    async with pipeline:
        pipeline.submit(["d0.pdf"])
        await asyncio.sleep(0.03)
        pipeline.submit(["d1.pdf"])
        await asyncio.wait_for(pipeline.drain(), 5)
    assert feats.calls == [["d0.pdf", "d1.pdf"]]


async def test_docling_takes_the_gpu_only_for_a_pdf_it_must_parse(settings):
    from helpers import pdf_bytes
    from parallax.parsing.features import DoclingFeatures

    calls = []

    class Service:
        def lightrag_env(self):
            return {}

        def start(self):
            calls.append("start")
            raise RuntimeError("stop here")

    async def attach():
        calls.append("attach")

    corpus = Corpus(settings.pdf_dir)
    corpus.add_bytes("d0.pdf", pdf_bytes("doc 0"))
    features = DoclingFeatures(settings, service=Service(), attach=attach)
    await features.parse(corpus, [])  # nothing to parse: the GPU is not asked for
    assert calls == []
    with pytest.raises(RuntimeError, match="stop here"):
        await features.parse(corpus, ["d0.pdf"])
    assert calls == ["attach", "start"]  # the GPU first, then docling-serve


async def test_stage_of_follows_a_pdf_through_the_pipeline(rig):
    corpus, gpu, store, ledger, make = rig
    pipeline, _, _ = make()
    name = "d0.pdf"
    assert pipeline.stage_of(name) is None  # not submitted
    pipeline.submit([name])
    assert pipeline.stage_of(name) == "queued"
    batch = pipeline.docling_staging.take(1)
    assert pipeline.stage_of(name) == "feature_extraction"
    store.data[name] = [f"{name}:000001"]  # parsed: features stored, not yet in the KG
    pipeline.docling_staging.done(batch)
    assert pipeline.stage_of(name) == "awaiting_indexing"
    pipeline.rag_staging.put(name)
    assert pipeline.stage_of(name) == "awaiting_indexing"  # staged for the indexing worker, not taken yet
    batch = pipeline.rag_staging.take(1)
    assert pipeline.stage_of(name) == "indexing"
    ledger.record(name, store.ids(name))
    pipeline.rag_staging.done(batch)
    assert pipeline.stage_of(name) is None  # done


async def test_stage_of_is_none_for_a_failed_pdf(rig):
    corpus, gpu, store, ledger, make = rig
    pipeline, _, _ = make()
    pipeline.submit(["d0.pdf"])
    pipeline.failed["d0.pdf"] = "corrupt"
    assert pipeline.stage_of("d0.pdf") is None
