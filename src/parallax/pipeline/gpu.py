"""Gpu: the one GPU, as a lock. Whoever computes on it (docling-serve, then the vLLM server for LightRAG) holds it; everyone else waits.

The lock is fair (first to ask, first served), so a worker that releases and immediately wants it again goes behind the other.
`Gpu.instance()` is the process-wide GPU; tests build a private `Gpu()` or call `Gpu.reset()`.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager


class Gpu:
    _instance: "Gpu | None" = None

    def __init__(self):
        self._lock = asyncio.Lock()
        self.holder: str | None = None          # who holds it now
        self.waiting: list[str] = []            # who is queued for it, in order
        self.log: list[tuple[str, str]] = []    # ("acquire" | "release", who), for inspection

    @classmethod
    def instance(cls) -> "Gpu":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        cls._instance = None

    @asynccontextmanager
    async def hold(self, who: str):
        self.waiting.append(who)
        try:
            await self._lock.acquire()
        finally:
            self.waiting.remove(who)
        self.holder = who
        self.log.append(("acquire", who))
        try:
            yield self
        finally:
            self.holder = None
            self.log.append(("release", who))
            self._lock.release()

    @property
    def busy(self) -> bool:
        return self.holder is not None
