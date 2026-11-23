from __future__ import annotations

import asyncio
import math

import httpx

BATCH = 64
PATH_JOIN = " | "
SCORES = ("logit", "probability")
CLIP = 1e-7


def to_logit(p: float) -> float:
    p = min(max(p, CLIP), 1 - CLIP)
    return math.log(p) - math.log1p(-p)


def trim(answer: str, max_chars: int) -> str:
    if len(answer) <= max_chars:
        return answer
    tail = answer[-max_chars:]
    cut = tail.find(PATH_JOIN)
    return tail[cut + len(PATH_JOIN) :] if 0 <= cut < len(tail) - len(PATH_JOIN) else tail


class Judge:
    def __init__(
        self,
        endpoint: str,
        model: str,
        max_chars: int | None = None,
        scores: str = "logit",
    ) -> None:
        if scores not in SCORES:
            raise ValueError(f"scores must be one of {SCORES}, not {scores!r}")
        self.client = httpx.AsyncClient(base_url=endpoint, timeout=300, trust_env=False)
        self.model = model
        self.max_chars = max_chars
        self.kind = scores

    async def scores(self, question: str, answers: list[str]) -> list[float]:
        if self.max_chars is not None:
            answers = [trim(answer, self.max_chars) for answer in answers]
        batches = [answers[start : start + BATCH] for start in range(0, len(answers), BATCH)]
        replies = await asyncio.gather(*(self.rerank(question, batch) for batch in batches))
        scores = [score for reply in replies for score in reply]
        if self.kind == "probability":
            if any(not 0 <= score <= 1 for score in scores):
                raise RuntimeError(f"{self.model} returned scores outside [0, 1]; its server sends logits (CROSS_ENCODER_SCORES=logit)")
            scores = [to_logit(score) for score in scores]
        return scores

    async def rerank(self, question: str, batch: list[str]) -> list[float]:
        body = {"model": self.model, "query": question, "documents": batch}
        reply = await self.client.post("/rerank", json=body)
        reply.raise_for_status()
        by_index = {result["index"]: result["relevance_score"] for result in reply.json()["results"]}
        return [by_index[index] for index in range(len(batch))]

    async def close(self) -> None:
        await self.client.aclose()
