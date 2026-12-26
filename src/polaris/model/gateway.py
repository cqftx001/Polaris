"""Model gateway: retries with backoff on top of a provider (Plan.md §6.6, T1.2).

Retry rules:
- FATAL, REJECTED and CONTEXT_TOO_LONG errors are raised at once.
- Other errors are retried up to ``max_attempts`` calls in total.
- A 429 with Retry-After waits that long (capped); otherwise exponential
  backoff with full jitter.
- If the failed attempt had already streamed events, a ``StreamReset`` is
  emitted before the retry so consumers drop the partial output. Incomplete
  tool calls are never emitted by providers, so none can leak into a retry.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import aclosing
from dataclasses import dataclass

from polaris.core.budget import TokenUsage
from polaris.model.provider import ModelProvider
from polaris.model.types import (
    Finish,
    GatewayEvent,
    ModelProviderError,
    ModelRequest,
    StreamReset,
    TextDelta,
    ToolCallComplete,
    Usage,
)
from polaris.observability import tracing


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3
    base_delay_s: float = 0.5
    max_delay_s: float = 8.0
    max_retry_after_s: float = 30.0

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")

    def delay(
        self, failed_attempt: int, error: ModelProviderError, rng: Callable[[], float]
    ) -> float:
        if error.retry_after is not None:
            return min(error.retry_after, self.max_retry_after_s)
        cap = min(self.max_delay_s, self.base_delay_s * 2 ** (failed_attempt - 1))
        return rng() * cap  # full jitter


@dataclass(frozen=True)
class ModelResponse:
    content: str
    tool_calls: tuple[ToolCallComplete, ...]
    usage: TokenUsage
    finish_reason: str
    attempts: int


class IncompleteResponse(RuntimeError):
    """The stream ended without a Finish event."""


class ModelGateway:
    def __init__(
        self,
        provider: ModelProvider,
        policy: RetryPolicy | None = None,
        *,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: Callable[[], float] = random.random,
    ):
        self._provider = provider
        self._policy = policy or RetryPolicy()
        self._sleep = sleep
        self._rng = rng
        # For the traces. Scripted providers have neither.
        self.provider_name: str | None = getattr(provider, "name", None)
        self.model: str | None = getattr(provider, "model", None)

    async def stream(self, request: ModelRequest) -> AsyncGenerator[GatewayEvent, None]:
        for attempt in range(1, self._policy.max_attempts + 1):
            emitted = False
            tracing.model_attempt(attempt)
            try:
                async with aclosing(self._provider.stream(request)) as events:
                    async for event in events:
                        emitted = True
                        yield event
                return
            except ModelProviderError as error:
                delay = None
                if error.retryable and attempt < self._policy.max_attempts:
                    delay = self._policy.delay(attempt, error, self._rng)
                tracing.model_attempt_failed(
                    attempt, error.kind, streamed=emitted, retry_in_s=delay
                )
                if delay is None:
                    raise
                if emitted:
                    yield StreamReset(attempt=attempt + 1, reason=error.kind)
                await self._sleep(delay)

    async def complete(
        self,
        request: ModelRequest,
        on_event: Callable[[GatewayEvent], Awaitable[None]] | None = None,
    ) -> ModelResponse:
        """Consume the stream into one response, honouring resets.

        ``on_event`` sees every event as it arrives, e.g. to forward text to a client.
        """
        text: list[str] = []
        calls: list[ToolCallComplete] = []
        usage = TokenUsage()
        attempts = 1
        async with aclosing(self.stream(request)) as events:
            async for event in events:
                if on_event is not None:
                    await on_event(event)
                match event:
                    case StreamReset(attempt=attempt):
                        text, calls, usage, attempts = [], [], TokenUsage(), attempt
                    case TextDelta(text=t):
                        text.append(t)
                    case ToolCallComplete():
                        calls.append(event)
                    case Usage(input_tokens=i, output_tokens=o):
                        usage = TokenUsage(input_tokens=i, output_tokens=o)
                    case Finish(reason=reason):
                        return ModelResponse("".join(text), tuple(calls), usage, reason, attempts)
        raise IncompleteResponse("model stream ended without a finish event")
