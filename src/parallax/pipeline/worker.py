"""GpuWorker: waits for work in its staging area, takes the GPU, and works until the staging area is empty.

    wait for staging to be non-empty -> wait `settle` seconds -> acquire the GPU -> open()
    -> take a batch, process it, repeat while staging has names
    -> close() -> release the GPU

The staging area keeps filling while the worker holds the GPU, so it keeps going until the CPU has nothing more for it. A batch
that raises is reported through `on_error` and the worker carries on with the next one. `settle` lets names that arrive
just after the first one join its turn, for a worker whose turn is expensive to start.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable

from parallax.pipeline.gpu import Gpu
from parallax.pipeline.staging import Staging

log = logging.getLogger(__name__)


class GpuWorker:
    def __init__(
        self,
        name: str,
        gpu: Gpu,
        staging: Staging,
        process: Callable[[list[str]], Awaitable[None]],
        batch_size: int = 10,
        open: Callable[[], Awaitable[None]] | None = None,
        close: Callable[[], Awaitable[None]] | None = None,
        on_error: Callable[[list[str], Exception], None] | None = None,
        settle: float = 0.0,
    ):
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.name, self.gpu, self.staging, self.process = name, gpu, staging, process
        self.batch_size, self.open, self.close, self.on_error, self.settle = batch_size, open, close, on_error, settle
        self.batches: list[list[str]] = []

    async def run(self) -> None:
        while True:
            await self.staging.wait()
            if self.settle:
                await asyncio.sleep(self.settle)
            async with self.gpu.hold(self.name):
                try:
                    if self.open:
                        await self.open()
                    while len(self.staging):
                        batch = self.staging.take(self.batch_size)
                        try:
                            await self.process(batch)
                            self.batches.append(batch)
                        except Exception as e:
                            log.exception("%s: batch %s failed", self.name, batch)
                            if self.on_error:
                                self.on_error(batch, e)
                        finally:
                            self.staging.done(batch)
                finally:
                    if self.close:
                        await self.close()
