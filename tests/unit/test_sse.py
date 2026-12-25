from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any, cast
from uuid import UUID

import pytest

from polaris.api.sse import Broadcaster, StreamOptions, parse_event_id, run_events
from polaris.core.events import RunEvent, RunStatus, RunStatusChanged, TextDelta
from polaris.core.journal import Journal

RUN_ID = UUID(int=1)


async def test_a_write_right_after_the_read_is_not_missed() -> None:
    """Without the slow poll nothing else would wake the reader."""
    broadcaster = Broadcaster()
    written = 0

    class FakeJournal:
        async def events_page(self, run_id: UUID, seq: int, **_: Any) -> Any:
            nonlocal written
            page = [
                RunEvent(
                    run_id=run_id,
                    seq=n,
                    created_at=datetime.now(UTC),
                    payload=TextDelta(step_no=1, text="x"),
                )
                for n in range(seq + 1, written + 1)
            ]
            status = RunStatus.SUCCEEDED if written == 3 else RunStatus.RUNNING
            if written < 3:  # the next event is stored before the reader gets to wait
                written += 1
                broadcaster.notify(run_id)
            return status, page

    events = run_events(
        cast(Journal, FakeJournal()),
        broadcaster,
        RUN_ID,
        user_id="u",
        after=0,
        options=StreamOptions(poll_s=60, min_interval_s=0),
    )
    async with asyncio.timeout(2):
        chunks = [chunk async for chunk in events]
    assert [c.split("\n")[0] for c in chunks] == [
        ": connected",
        "id: 1",
        "id: 2",
        "id: 3",
        "event: end",
    ]
    assert broadcaster.reader_count == 0


async def shown(*pages: tuple[RunStatus, list[RunStatus]]) -> list[str]:
    """What a reader is sent if its reads find these run states and status events."""
    broadcaster, left, seq = Broadcaster(), list(pages), 0

    class FakeJournal:
        async def events_page(self, run_id: UUID, after: int, **_: Any) -> Any:
            nonlocal seq
            status, changes = left.pop(0)
            page = []
            for change in changes:
                seq += 1
                page.append(
                    RunEvent(
                        run_id=run_id,
                        seq=seq,
                        created_at=datetime.now(UTC),
                        payload=RunStatusChanged(from_status=None, to_status=change),
                    )
                )
            broadcaster.notify(run_id)
            return status, page

    events = run_events(
        cast(Journal, FakeJournal()),
        broadcaster,
        RUN_ID,
        user_id="u",
        after=0,
        options=StreamOptions(poll_s=60, min_interval_s=0),
    )
    async with asyncio.timeout(2):
        chunks = [chunk async for chunk in events]
    return [
        name for c in chunks if (name := c.split("event: ")[-1].split("\n")[0]) != ": connected"
    ]


async def test_a_reader_that_missed_the_time_in_between_is_told_again() -> None:
    attention = RunStatus.NEEDS_ATTENTION
    again = [RunStatus.QUEUED, RunStatus.RUNNING, attention]
    assert await shown((attention, [attention]), (attention, again), (RunStatus.CANCELLED, [])) == [
        "run_status_changed",
        "waiting",
        *["run_status_changed"] * 3,
        "waiting",
        "end",
    ]


async def test_a_reader_waits_between_two_reads() -> None:
    broadcaster, reads = Broadcaster(), []

    class BusyJournal:
        async def events_page(self, run_id: UUID, after: int, **_: Any) -> Any:
            reads.append(asyncio.get_running_loop().time())
            broadcaster.notify(run_id)  # there is always something new
            return RunStatus.SUCCEEDED if len(reads) == 4 else RunStatus.RUNNING, []

    options = StreamOptions(min_interval_s=0.05)
    journal = cast(Journal, BusyJournal())
    async for _ in run_events(journal, broadcaster, RUN_ID, user_id="u", after=0, options=options):
        pass
    assert reads[-1] - reads[0] >= 0.14


def test_many_readers_read_less_often() -> None:
    options = StreamOptions()
    assert [options.interval_s(n) for n in (1, 10, 20, 100, 1000)] == [0.05, 0.05, 0.1, 0.5, 1.0]


@pytest.mark.parametrize(("value", "expected"), [(None, 0), ("", 0), ("0", 0), ("17", 17)])
def test_event_ids(value: str | None, expected: int) -> None:
    assert parse_event_id(value) == expected
