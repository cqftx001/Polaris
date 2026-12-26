"""Provider-neutral types exchanged between the agent loop and model providers.

Messages are the typed domain messages from ``polaris.core.messages`` (T1.1).
Tool definitions stay plain JSON-schema dicts until the tool registry (T1.3).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from polaris.core.messages import INVALID_TOOL_NAME, TOOL_NAME_PATTERN, Message, ToolCall


@dataclass(frozen=True)
class ModelRequest:
    """One model call."""

    messages: list[Message]
    tools: list[dict[str, Any]] = field(default_factory=list)
    max_output_tokens: int | None = None
    temperature: float | None = None  # None: the provider's default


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
    # Raw argument text when it was not valid JSON (arguments is then {}).
    # The tool executor turns this into an error result for the model (T1.3).
    invalid_arguments: str | None = None

    def to_tool_call(self) -> ToolCall:
        """The domain form, for the journal, the message history and the executor."""
        return ToolCall(
            id=self.call_id,
            name=self.name if re.fullmatch(TOOL_NAME_PATTERN, self.name) else INVALID_TOOL_NAME,
            arguments=self.arguments,
            invalid_arguments=self.invalid_arguments,
        )


@dataclass(frozen=True)
class Usage:
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class Finish:
    reason: str  # provider finish reason, e.g. "stop", "tool_calls", "length"


ModelEvent = TextDelta | ToolCallComplete | Usage | Finish


@dataclass(frozen=True)
class StreamReset:
    """Emitted by the gateway before retrying a call that already streamed output.

    Consumers must discard every event received since the call (or the last
    reset) started: the retry streams the whole response again.
    """

    attempt: int  # the attempt that is about to start (2 = first retry)
    reason: ModelErrorKind


GatewayEvent = ModelEvent | StreamReset


class ModelErrorKind(StrEnum):
    RATE_LIMIT = "rate_limit"  # 429; may carry retry_after
    RETRYABLE = "retryable"  # 5xx, timeouts
    STREAM_INTERRUPTED = "stream_interrupted"  # connection dropped mid-stream
    # Never retried:
    FATAL = "fatal"  # the key, the account or the configuration
    REJECTED = "rejected"  # the content of this request
    CONTEXT_TOO_LONG = "context_too_long"


class ModelProviderError(Exception):
    """Raised by a provider. The gateway decides whether to retry from ``kind``."""

    def __init__(self, kind: ModelErrorKind, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.kind = kind
        self.retry_after = retry_after

    @property
    def retryable(self) -> bool:
        return self.kind in {
            ModelErrorKind.RATE_LIMIT,
            ModelErrorKind.RETRYABLE,
            ModelErrorKind.STREAM_INTERRUPTED,
        }
