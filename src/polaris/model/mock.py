"""A scripted, deterministic model provider for tests (T0.2).

Each call to ``stream`` consumes the next scripted turn. A turn is a list of
steps that are played in order: text chunks, complete tool calls, usage, a
delay, or an error. Errors can be placed anywhere in a turn, so a test can
simulate a 429 before any output or a stream that drops halfway.

The provider records every request so tests can assert on what was sent.
Running out of turns raises ``ScriptExhausted`` instead of inventing output.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import re
from array import array
from collections.abc import AsyncGenerator, AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import Any

from polaris.model.embedding import DIMENSIONS, Embedded
from polaris.model.types import (
    Finish,
    ModelErrorKind,
    ModelEvent,
    ModelProviderError,
    ModelRequest,
    TextDelta,
    ToolCallComplete,
    Usage,
)


@dataclass(frozen=True)
class Text:
    """Emit ``text`` as TextDelta events of at most ``chunk_size`` characters."""

    text: str
    chunk_size: int = 8

    def __post_init__(self) -> None:
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    call_id: str | None = None  # defaults to a deterministic id per call


@dataclass(frozen=True)
class EmitUsage:
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class Delay:
    seconds: float


@dataclass(frozen=True)
class Fail:
    kind: ModelErrorKind
    message: str = "scripted failure"
    retry_after: float | None = None
    refused: bool | None = None  # None: as usual for the kind


Step = Text | ToolCall | EmitUsage | Delay | Fail | Finish  # by itself it ends in a usual way
Turn = Sequence[Step]


class ScriptExhausted(AssertionError):
    """The code under test made more model calls than the script provides."""


class MockProvider:
    def __init__(self, turns: Sequence[Turn]):
        self._turns: list[Turn] = list(turns)
        self._next = 0
        self.requests: list[ModelRequest] = []

    @property
    def remaining_turns(self) -> int:
        return len(self._turns) - self._next

    async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelEvent, None]:
        self.requests.append(request)
        call_no = len(self.requests)
        if self._next >= len(self._turns):
            raise ScriptExhausted(f"model call #{call_no} has no scripted turn")
        turn = self._turns[self._next]
        self._next += 1

        tool_index = 0
        for step in turn:
            match step:
                case Text(text=text, chunk_size=size):
                    for start in range(0, len(text), size):
                        yield TextDelta(text[start : start + size])
                case ToolCall(name=name, arguments=arguments, call_id=call_id):
                    yield ToolCallComplete(
                        call_id=call_id or f"call_{call_no}_{tool_index}",
                        name=name,
                        arguments=dict(arguments),
                    )
                    tool_index += 1
                case EmitUsage(input_tokens=inp, output_tokens=out):
                    yield Usage(inp, out)
                case Delay(seconds=seconds):
                    await asyncio.sleep(seconds)
                case Fail(kind=kind, message=message, retry_after=retry_after, refused=refused):
                    raise ModelProviderError(kind, message, retry_after, refused=refused)
                case Finish():
                    yield step
                    return

        yield Finish("tool_calls" if tool_index else "stop")


async def collect(stream: AsyncIterator[ModelEvent]) -> list[ModelEvent]:
    """Drain a stream into a list (test helper)."""
    return [event async for event in stream]


class MockEmbedder:
    """Deterministic vectors. Texts that share words, or Chinese characters, are close."""

    name = "mock"
    model = "mock-embedding"
    query_prefix = ""
    max_texts = 10
    query_timeout_s = 5.0
    related_meaning = 0.7
    related_question = 0.3
    related_mention = 0.6

    def __init__(self, *errors: ModelProviderError | None) -> None:
        """``errors``: what the first requests raise; None for one that works."""
        self.requests: list[list[str]] = []
        self._errors = list(errors)

    async def embed(self, texts: Sequence[str]) -> Embedded:
        self.requests.append(list(texts))
        if self._errors and (error := self._errors.pop(0)):
            raise error
        return Embedded([self.vector(text) for text in texts], sum(map(len, texts)))

    @staticmethod
    def vector(text: str) -> array[float]:
        values = [0.0] * DIMENSIONS
        for word in re.findall(r"[a-z0-9]+|[^\W a-z0-9]", text.lower()) or [""]:
            digest = hashlib.sha256(word.encode()).digest()
            values[int.from_bytes(digest[:4]) % DIMENSIONS] += 1.0
        length = math.sqrt(sum(value * value for value in values))
        return array("f", (value / length for value in values))
