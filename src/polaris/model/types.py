"""Provider-neutral types exchanged between the agent loop and model providers.

Messages are the typed domain messages from ``polaris.core.messages`` (T1.1).
Tool definitions stay plain JSON-schema dicts until the tool registry (T1.3).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any
from uuid import UUID

from polaris.core.messages import INVALID_TOOL_NAME, TOOL_NAME_PATTERN, Message, ToolCall


class CallPurpose(StrEnum):
    ANSWER = "answer"  # a step of a run, also of a workflow
    COMPACTION = "compaction"  # the summary of a long conversation
    MEMORY = "memory"  # summaries, facts and daily notes, mostly in the background
    SKILL = "skill"  # drafts of skills and the grades of their trials, see ``polaris.skills``


class CallStatus(StrEnum):
    """Of a request in the ledger, see ``core.quota``."""

    HELD = "held"  # it was sent, or is about to be
    SETTLED = "settled"
    RELEASED = "released"  # it took nothing: the provider refused it, or it was never sent
    LOST = "lost"  # its process died. Counts in full


@dataclass(frozen=True)
class Payer:
    """Whose daily tokens a call takes, and what for."""

    user_id: str
    purpose: CallPurpose
    run_id: UUID | None = None
    # The call may only begin while less than this part of the daily tokens is taken. For work that
    # the user has not asked for, so that the rest is left for them.
    share: float = 1.0


class QuotaExceeded(Exception):
    """The user has no tokens left for this call today. It was not sent."""


class BudgetSpent(Exception):
    """An attempt has failed, and what it took leaves the run nothing for another one."""


@dataclass(frozen=True)
class ModelRequest:
    """One model call."""

    messages: list[Message]
    tools: list[dict[str, Any]] = field(default_factory=list)
    max_output_tokens: int | None = None
    temperature: float | None = None  # None: the provider's default
    payer: Payer | None = None  # a gateway with a meter needs it. Providers do not see to it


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
    """Raised by a provider. The gateway decides whether to retry from ``kind``.

    ``refused``: the model has certainly not worked on the request, so it took no tokens. After a
    timeout or most errors of the server nobody knows. None: as usual for the kind.
    """

    def __init__(
        self,
        kind: ModelErrorKind,
        message: str,
        retry_after: float | None = None,
        *,
        refused: bool | None = None,
    ):
        super().__init__(message)
        self.kind = kind
        self.retry_after = retry_after
        unknown = {ModelErrorKind.RETRYABLE, ModelErrorKind.STREAM_INTERRUPTED}
        self.refused = kind not in unknown if refused is None else refused

    @property
    def retryable(self) -> bool:
        return self.kind in {
            ModelErrorKind.RATE_LIMIT,
            ModelErrorKind.RETRYABLE,
            ModelErrorKind.STREAM_INTERRUPTED,
        }
