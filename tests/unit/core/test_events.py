from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

import pytest
from pydantic import ValidationError

from polaris.core.budget import TokenUsage
from polaris.core.events import (
    RUN_EVENT,
    InvocationStatus,
    ModelResponseRecorded,
    RunCreated,
    RunEvent,
    RunStatus,
    RunStatusChanged,
    TextDelta,
    TextReset,
    ToolInvocationUpdated,
)
from polaris.core.messages import ToolCall, ToolResult

RUN_ID = uuid4()
NOW = datetime(2026, 12, 24, 21, 0, tzinfo=UTC)
SHA = "a" * 64


@pytest.mark.parametrize(
    "payload",
    [
        RunCreated(input_hash=SHA),
        RunStatusChanged(from_status=None, to_status=RunStatus.QUEUED),
        RunStatusChanged(
            from_status=RunStatus.RUNNING, to_status=RunStatus.FAILED, reason="budget:steps"
        ),
        TextDelta(step_no=1, text="B+ 树"),
        TextReset(step_no=1, attempt=2),
        ModelResponseRecorded(
            step_no=1,
            tool_calls=(ToolCall(id="c1", name="search_notes", arguments={"q": "x"}),),
            usage=TokenUsage(input_tokens=100, output_tokens=12),
            finish_reason="tool_calls",
        ),
        ToolInvocationUpdated(
            invocation_id=uuid4(),
            step_no=1,
            call_index=0,
            tool_name="search_notes",
            status=InvocationStatus.SUCCEEDED,
            result=ToolResult(call_id="c1", name="search_notes", status="ok", content="hit"),
        ),
    ],
)
def test_every_event_type_round_trips(payload: object) -> None:
    event = RunEvent.model_validate(
        {"run_id": RUN_ID, "seq": 1, "created_at": NOW, "payload": payload}
    )

    restored = RUN_EVENT.validate_json(RUN_EVENT.dump_json(event))

    assert restored == event
    assert type(restored.payload) is type(event.payload)


def test_naive_datetime_and_non_positive_seq_are_rejected() -> None:
    payload = TextDelta(step_no=1, text="x")
    with pytest.raises(ValidationError):
        RunEvent(run_id=RUN_ID, seq=1, created_at=datetime(2026, 12, 24), payload=payload)
    with pytest.raises(ValidationError):
        RunEvent(run_id=RUN_ID, seq=0, created_at=NOW, payload=payload)


def test_unknown_event_type_is_rejected() -> None:
    with pytest.raises(ValidationError):
        RUN_EVENT.validate_python(
            {
                "run_id": str(RUN_ID),
                "seq": 1,
                "created_at": NOW.isoformat(),
                "payload": {"type": "nope"},
            }
        )


def test_input_hash_must_be_sha256_hex() -> None:
    with pytest.raises(ValidationError):
        RunCreated(input_hash="not-a-hash")


def test_terminal_states() -> None:
    assert {s for s in RunStatus if s.terminal} == {
        RunStatus.SUCCEEDED,
        RunStatus.FAILED,
        RunStatus.CANCELLED,
    }
