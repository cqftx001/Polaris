"""A run's events as Server-Sent Events, resumable by event id (Plan.md §6.6, T1.7).

The journal is the only source. A reader asks it for the events after the last one it
has sent, again and again; the broadcaster only tells it when to look. So replaying and
following live are the same thing, with no seam between them where an event could get
lost or be sent twice, and a missed wake-up costs time but no event.

A reader waits a little between two reads, longer the more readers there are. So many
readers get their events in larger portions, instead of slowing down the run they watch.

Nothing is buffered per client. A slow one just asks later, and does not hold a database
connection while it waits. The server disconnects one that stops reading (app.py).
This works because there is one process; with several, the
wake-up would have to go through Redis (Plan.md §3).

Events with an ``id`` are the run's events. Two others have none, because they are not
stored and a client must not resume from them:

- ``waiting``: the run needs the user (see ``action``). The stream stays open. For
  ``approve`` it says which calls wait, for how long and why.
- ``end``: the run has ended and there is nothing more to come.
"""

from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from collections.abc import AsyncGenerator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from starlette.responses import StreamingResponse
from starlette.types import Send

from polaris.core.events import RunStatus, RunStatusChanged
from polaris.core.journal import Journal

_PAGE = 200
_ACTIONS = {
    RunStatus.PAUSED: "approve",
    RunStatus.NEEDS_ATTENTION: "decide",
}


@dataclass(frozen=True)
class StreamOptions:
    heartbeat_s: float = 15.0  # keeps proxies from closing an idle connection
    poll_s: float = 5.0  # in case a write came from somewhere else
    send_timeout_s: float = 30.0  # a client that takes nothing for so long is disconnected
    min_interval_s: float = 0.05  # between two reads of the journal by one client
    interval_per_reader_s: float = 0.005  # so all clients together read at most 200 times a second
    max_interval_s: float = 1.0

    def interval_s(self, readers: int) -> float:
        wanted = max(self.min_interval_s, readers * self.interval_per_reader_s)
        return min(wanted, self.max_interval_s)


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


async def run_events(
    journal: Journal,
    broadcaster: Broadcaster,
    run_id: UUID,
    *,
    user_id: str,
    after: int,
    options: StreamOptions,
) -> AsyncGenerator[str, None]:
    clock = asyncio.get_running_loop().time
    seq = after
    announced: RunStatus | None = None
    with broadcaster.reading(run_id) as wake:
        yield ": connected\n\n"
        last_sent = clock()
        while not broadcaster.closing:
            wake.clear()  # before reading, so a write during or after it wakes us again
            read_at = clock()
            status, events = await journal.events_page(run_id, seq, user_id=user_id, limit=_PAGE)
            for event in events:
                yield _format(event.payload.type, event.model_dump_json(), event.seq)
                seq, last_sent = event.seq, clock()
                if isinstance(event.payload, RunStatusChanged):
                    announced = None  # it may wait for something else now, in the same status
            if len(events) == _PAGE:
                continue
            if status.terminal:
                yield _format("end", json.dumps({"status": status}))
                return
            # The status is the one after the last event, so nothing has resolved it yet.
            if status in _ACTIONS and status is not announced:
                waiting: dict[str, Any] = {"status": status, "action": _ACTIONS[status]}
                if status is RunStatus.PAUSED:
                    calls = await journal.pending_approvals(run_id, user_id=user_id)
                    waiting["approvals"] = [call.model_dump(mode="json") for call in calls]
                if waiting.get("approvals") != []:
                    announced = status
                    yield _format("waiting", json.dumps(waiting))
                    last_sent = clock()
                # Otherwise it was decided since the read above, which has woken us.
            try:
                async with asyncio.timeout(options.poll_s):
                    await wake.wait()
            except TimeoutError:
                if clock() - last_sent >= options.heartbeat_s:
                    yield ": heartbeat\n\n"
                    last_sent = clock()
            pause = read_at + options.interval_s(broadcaster.reader_count) - clock()
            if pause > 0 and not broadcaster.closing:
                await asyncio.sleep(pause)


def _format(event: str, data: str, seq: int | None = None) -> str:
    # JSON has no raw line breaks, so the data always fits one line.
    return (f"id: {seq}\n" if seq is not None else "") + f"event: {event}\ndata: {data}\n\n"


class EventStream(StreamingResponse):
    """Ends when the client disconnects: Starlette watches for that."""

    media_type = "text/event-stream"

    def __init__(self, content: AsyncGenerator[str, None]):
        # no: proxies must pass every event on at once.
        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        super().__init__(content, headers=headers)
        self._events = content

    async def stream_response(self, send: Send) -> None:
        try:
            await super().stream_response(send)
        finally:
            await self._events.aclose()


def parse_event_id(value: str | None) -> int:
    """Raises ValueError. An empty id means "from the start", as in the SSE standard."""
    if not value:
        return 0
    if not (value.isascii() and value.isdigit() and len(value) <= 9):
        raise ValueError("not an event id of this API")
    return int(value)


__all__: list[Any] = [
    "Broadcaster",
    "EventStream",
    "StreamOptions",
    "parse_event_id",
    "run_events",
]
