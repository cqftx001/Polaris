"""Request and response bodies."""

from __future__ import annotations

from typing import Annotated, Literal
from uuid import UUID

from pydantic import AwareDatetime, Field, JsonValue, StringConstraints

from polaris.core._base import DomainModel
from polaris.core.budget import BudgetUsage
from polaris.core.events import RunStatus
from polaris.core.sessions import SessionRecord, StoredMessage

MAX_MESSAGE_CHARS = 32_000

Trimmed = StringConstraints(strip_whitespace=True, min_length=1)


class SessionCreate(DomainModel):
    title: Annotated[str, Trimmed, Field(max_length=200)] | None = None


class SessionList(DomainModel):
    sessions: list[SessionRecord]


class MessageList(DomainModel):
    messages: list[StoredMessage]


class RunCreate(DomainModel):
    content: Annotated[str, Trimmed, Field(max_length=MAX_MESSAGE_CHARS)]


class OpenCall(DomainModel):
    """A tool call that waits for a decision of the user."""

    invocation_id: UUID
    tool_name: str
    arguments: dict[str, JsonValue]
    message: str  # what is known about it


class RunView(DomainModel):
    id: UUID
    session_id: UUID | None
    status: RunStatus
    status_reason: str | None  # set if the run ended without a complete answer
    cancel_requested: bool
    answer: str | None  # set once the run has ended, if the model answered
    needs_decision: list[OpenCall]
    usage: BudgetUsage
    created_at: AwareDatetime
    updated_at: AwareDatetime


class Decision(DomainModel):
    """``succeeded``: the call took effect. ``failed``: it did not. ``retry``: run it again."""

    decision: Literal["succeeded", "failed", "retry"]
    note: str = Field(default="", max_length=4_000)  # shown to the model as the result


class Health(DomainModel):
    status: Literal["ok", "recovering", "worker_stopped"]
