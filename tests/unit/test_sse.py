from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any, cast
from uuid import UUID

import pytest

from polaris.api.sse import Broadcaster, StreamOptions, parse_event_id, run_events
from polaris.core.events import RunEvent, RunStatus, TextDelta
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
        options=StreamOptions(poll_s=60),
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


@pytest.mark.parametrize(("value", "expected"), [(None, 0), ("", 0), ("0", 0), ("17", 17)])
def test_event_ids(value: str | None, expected: int) -> None:
    assert parse_event_id(value) == expected
