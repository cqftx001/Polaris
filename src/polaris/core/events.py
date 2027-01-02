"""Run and invocation states, and the events written to the execution journal.

The same events feed SSE: a client resumes with the last ``seq``
it saw. Only the state *names* live here; the journal enforces the transitions.

``run_usage`` is what the whole run has used up to that event. It is stored with the
run, so recovery (T1.6) continues with the budget that is really left.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal
from uuid import UUID

from pydantic import AwareDatetime, Field, PositiveInt, TypeAdapter

from polaris.core._base import DomainModel
from polaris.core.budget import BudgetUsage, TokenUsage
from polaris.core.messages import ToolCall, ToolResult


class RunStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    WAITING = "waiting"  # for another agent. It does not take the place of a worker
    PAUSED = "paused"  # waiting for approval or user input. The trial of a skill: for tokens
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"
    NEEDS_ATTENTION = "needs_attention"  # a side effect's outcome is unknown

    @property
    def terminal(self) -> bool:
        return self in {RunStatus.SUCCEEDED, RunStatus.FAILED, RunStatus.CANCELLED}


class InvocationStatus(StrEnum):
    PENDING = "pending"  # intent recorded, not started
    AWAITING_APPROVAL = "awaiting_approval"
    RUNNING = "running"  # about to call, or calling, the tool
    WAITING = "waiting"  # another agent works on it, see core.agents
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    DENIED = "denied"
    UNKNOWN = "unknown"  # crashed while RUNNING and cannot be confirmed


class RunCreated(DomainModel):
    type: Literal["run_created"] = "run_created"
    input_hash: str = Field(pattern=r"^[0-9a-f]{64}$")  # SHA-256 hex


class RunStatusChanged(DomainModel):
    type: Literal["run_status_changed"] = "run_status_changed"
    from_status: RunStatus | None
    to_status: RunStatus
    reason: str | None = None
    run_usage: BudgetUsage | None = None


class TextDelta(DomainModel):
    """Streamed model text. Journaled so SSE can replay it after a reconnect."""

    type: Literal["text_delta"] = "text_delta"
    step_no: PositiveInt
    text: str


class TextReset(DomainModel):
    """The model call is being retried: drop all text shown for this step so far."""

    type: Literal["text_reset"] = "text_reset"
    step_no: PositiveInt
    attempt: int = Field(ge=2)  # the attempt that is about to start


class ModelResponseRecorded(DomainModel):
    """A complete model response, written before any of its tools run."""

    type: Literal["model_response"] = "model_response"
    step_no: PositiveInt
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    usage: TokenUsage = TokenUsage()
    finish_reason: str | None = None  # decides whether a text-only response is an answer
    run_usage: BudgetUsage | None = None


class RunContinued(DomainModel):
    """A Stop hook did not accept the answer of this step, so the model goes on."""

    type: Literal["run_continued"] = "run_continued"
    step_no: PositiveInt
    message: str = Field(min_length=1)  # what the model is told
    run_usage: BudgetUsage | None = None


class ToolInvocationUpdated(DomainModel):
    type: Literal["tool_invocation"] = "tool_invocation"
    invocation_id: UUID
    step_no: PositiveInt
    call_index: int = Field(ge=0)
    tool_name: str
    status: InvocationStatus
    result: ToolResult | None = None
    run_usage: BudgetUsage | None = None


class ContextCompacted(DomainModel):
    """The model sees less from now on. Counts only: the summary is in ``compactions``."""

    type: Literal["context_compacted"] = "context_compacted"
    step_no: PositiveInt  # the step whose request was too large
    summarized_messages: int = Field(ge=0)  # replaced by a summary
    cleared_results: int = Field(ge=0)  # replaced by a note; the model can read them again
    tokens_before: int = Field(ge=0)  # estimates
    tokens_after: int = Field(ge=0)
    run_usage: BudgetUsage | None = None


EventPayload = Annotated[
    RunCreated
    | RunStatusChanged
    | TextDelta
    | TextReset
    | ModelResponseRecorded
    | RunContinued
    | ToolInvocationUpdated
    | ContextCompacted,
    Field(discriminator="type"),
]


class RunEvent(DomainModel):
    run_id: UUID
    seq: PositiveInt  # per-run, strictly increasing; doubles as the SSE event id
    created_at: AwareDatetime
    payload: EventPayload


RUN_EVENT = TypeAdapter(RunEvent)
