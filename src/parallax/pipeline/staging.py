"""Staging: a worker's waiting room. A CPU task puts names in; the GPU worker takes them out in batches.

A name is in one of three places: staged (waiting), in flight (taken, being processed) or neither. `put` refuses a name that is
staged or in flight, so a PDF is never queued twice. The worker calls `done` when a batch is finished.
"""

from __future__ import annotations

import asyncio


class Staging:
    def __init__(self):
        self._queue: dict[str, None] = {}
        self._inflight: set[str] = set()
        self._ready = asyncio.Event()

    def put(self, name: str) -> bool:
        """Stage a name. False if it is already staged or in flight."""
        if name in self._queue or name in self._inflight:
            return False
        self._queue[name] = None
        self._ready.set()
        return True

    def take(self, n: int) -> list[str]:
        """Up to `n` names, oldest first, now in flight."""
        batch = list(self._queue)[:n]
        for name in batch:
            del self._queue[name]
        self._inflight.update(batch)
        if not self._queue:
            self._ready.clear()
        return batch

    def done(self, batch: list[str]) -> None:
        self._inflight.difference_update(batch)

    async def wait(self) -> None:
        """Block until something is staged."""
        await self._ready.wait()

    def __len__(self) -> int:
        return len(self._queue)

    def in_flight(self, name: str) -> bool:
        return name in self._inflight

    def __contains__(self, name: str) -> bool:
        return name in self._queue or name in self._inflight

    @property
    def busy(self) -> int:
        """Names staged or in flight."""
        return len(self._queue) + len(self._inflight)
