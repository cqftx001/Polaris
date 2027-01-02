"""Wakes those who wait for a run, within this process."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from uuid import UUID


class Broadcaster:
    """Wakes the readers of a run after a write to it, within this process."""

    def __init__(self) -> None:
        self._readers: defaultdict[UUID, set[asyncio.Event]] = defaultdict(set)
        self.closing = False

    def notify(self, run_id: UUID) -> None:
        for wake in self._readers.get(run_id, ()):
            wake.set()

    def close(self) -> None:
        """End all streams, now and from now on. Clients reconnect to the next process."""
        self.closing = True
        for readers in self._readers.values():
            for wake in readers:
                wake.set()

    @property
    def reader_count(self) -> int:
        return sum(len(readers) for readers in self._readers.values())

    @contextmanager
    def reading(self, run_id: UUID) -> Iterator[asyncio.Event]:
        wake = asyncio.Event()
        self._readers[run_id].add(wake)
        try:
            yield wake
        finally:
            self._readers[run_id].discard(wake)
            if not self._readers[run_id]:
                del self._readers[run_id]
