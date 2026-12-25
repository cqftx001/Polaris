"""Provider-neutral types exchanged between the agent loop and model providers.

Only what V0 needs is defined here. T1.1 replaces the plain-dict messages and
tools with typed domain models; the event and error types are meant to stay.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


@dataclass(frozen=True)
class ModelRequest:
    """One model call. Messages and tools use the OpenAI-compatible dict shape for now."""

    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] = field(default_factory=list)
    max_output_tokens: int | None = None


@dataclass(frozen=True)
class TextDelta:
    text: str


@dataclass(frozen=True)
class ToolCallComplete:
    """A tool call whose arguments have fully arrived.

    Providers emit this only after the whole call is received, so a stream that
    breaks mid-call never produces a half-built tool call (Plan.md §6.6).
    """

    call_id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class Usage:
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class Finish:
    reason: str  # "stop" or "tool_calls"


ModelEvent = TextDelta | ToolCallComplete | Usage | Finish


class ModelErrorKind(StrEnum):
    RATE_LIMIT = "rate_limit"  # 429; may carry retry_after
    RETRYABLE = "retryable"  # 5xx, timeouts
    STREAM_INTERRUPTED = "stream_interrupted"  # connection dropped mid-stream
    FATAL = "fatal"  # bad request, auth: never retried


class ModelProviderError(Exception):
    """Raised by a provider. The gateway decides whether to retry from ``kind``."""

    def __init__(self, kind: ModelErrorKind, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.kind = kind
        self.retry_after = retry_after

    @property
    def retryable(self) -> bool:
        return self.kind is not ModelErrorKind.FATAL
