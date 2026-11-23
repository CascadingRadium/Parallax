from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from parallax.walk.judge import Judge, to_logit


def judge_with(requests: list[dict], score=lambda index: 0.1 * index, **kwargs) -> Judge:
    def reply(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        results = [{"index": index, "relevance_score": score(index)} for index in reversed(range(len(body["documents"])))]
        return httpx.Response(200, json={"results": results})

    judge = Judge("http://judge", "model", **kwargs)
    judge.client = httpx.AsyncClient(base_url="http://judge", transport=httpx.MockTransport(reply))
    return judge


def test_requests_are_the_plain_rerank_body():
    requests: list[dict] = []
    scores = asyncio.run(judge_with(requests).scores("q", ["a", "b", "c"]))
    assert scores == [0.0, 0.1, 0.2]
    assert requests[0] == {"model": "model", "query": "q", "documents": ["a", "b", "c"]}


def test_paths_are_trimmed_from_the_front():
    requests: list[dict] = []
    asyncio.run(judge_with(requests, max_chars=12).scores("q", ["old: x | new: y", "short"]))
    assert requests[0]["documents"] == ["new: y", "short"]


def test_large_batches_are_split_and_reassembled_in_order():
    requests: list[dict] = []
    scores = asyncio.run(judge_with(requests).scores("q", [str(i) for i in range(70)]))
    assert [len(body["documents"]) for body in requests] == [64, 6]
    assert scores[:2] == [0.0, 0.1] and scores[64:66] == [0.0, 0.1]


def test_probabilities_are_returned_as_logits():
    requests: list[dict] = []
    scores = asyncio.run(judge_with(requests, scores="probability").scores("q", ["a", "b", "c"]))
    assert scores == pytest.approx([to_logit(0.0), to_logit(0.1), to_logit(0.2)])
    assert scores[1] == pytest.approx(-2.1972245773)  # log(0.1 / 0.9)


def test_logits_declared_as_probabilities_fail_loudly():
    with pytest.raises(RuntimeError, match="outside"):
        asyncio.run(judge_with([], score=lambda index: 3.5 - index, scores="probability").scores("q", ["a", "b"]))


def test_unknown_score_kind_is_rejected():
    with pytest.raises(ValueError):
        Judge("http://judge", "model", scores="prob")
