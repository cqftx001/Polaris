"""Model gateway: retries with backoff on top of a provider (Plan.md §6.6, T1.2).

Retry rules:
- FATAL, REJECTED and CONTEXT_TOO_LONG errors are raised at once.
- Other errors are retried up to ``max_attempts`` calls in total.
- A 429 with Retry-After waits that long (capped); otherwise exponential
  backoff with full jitter.
- There is no retry if what the call has taken so far leaves the run no budget for it.
- If the failed attempt had already streamed events, a ``StreamReset`` is
  emitted before the retry so consumers drop the partial output. Incomplete
  tool calls are never emitted by providers, so none can leak into a retry.

With a ``Meter``, each attempt is paid from the daily tokens of a user: some are set aside before
it is sent, and what it took is counted when it has ended. This is the one place that all calls
go through, so none is forgotten. The budget of a run counts the same numbers, see ``Spent``.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import random
from collections.abc import AsyncGenerator, Awaitable, Callable, Coroutine
from contextlib import aclosing, suppress
from dataclasses import dataclass, replace
from typing import Any, Protocol, Self
from uuid import UUID, uuid4

from sqlalchemy.exc import SQLAlchemyError

from polaris.context.tokens import TokenCount, estimate_message, estimate_tokens, estimate_tools
from polaris.core.budget import TokenUsage
from polaris.model.provider import ModelProvider
from polaris.model.types import (
    BudgetSpent,
    Finish,
    GatewayEvent,
    ModelEvent,
    ModelProviderError,
    ModelRequest,
    Payer,
    StreamReset,
    TextDelta,
    ToolCallComplete,
    Usage,
)
from polaris.observability import tracing

logger = logging.getLogger(__name__)

# Set aside for an answer that nothing limits. That is so only without daily tokens: with them, the
# meter limits it.
OUTPUT_ALLOWANCE = 4_000

# How long the ledger may take to count a call. After a cancellation, that is all the time there is.
_SETTLE_S = 10.0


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
    usage: TokenUsage  # of all attempts, see ``Spent``
    finish_reason: str
    attempts: int


class IncompleteResponse(RuntimeError):
    """The stream ended without a Finish event."""


class Spent:
    """What a call has taken with all its attempts, also those that failed. The caller makes one,
    as there is no response to read it from if the call fails.

    ``too_much``: whether the caller cannot pay for more after that. Asked before each retry."""

    def __init__(self, too_much: Callable[[TokenUsage], bool] = lambda usage: False) -> None:
        self.usage = TokenUsage()
        self.too_much = too_much


class Meter(Protocol):
    """See ``core.quota.Quota``."""

    @property
    def max_output_tokens(self) -> int | None:
        """No request may ask for more, so an answer cannot take more than what was set aside
        for it. None: no limit."""
        ...

    def largest(self, share: float) -> int | None:
        """What a request with this ``Payer.share`` may take at most, with its answer, to fit into
        each day on which it may begin. None: no limit."""
        ...

    async def reserve(
        self, id_: UUID, payer: Payer, model: str | None, expected: TokenUsage
    ) -> None:
        """Raises QuotaExceeded."""
        ...

    async def settle(self, id_: UUID, usage: TokenUsage | None, *, estimated: bool) -> None:
        """None: the call took nothing."""
        ...


def _input(request: ModelRequest) -> int:
    return sum(map(estimate_message, request.messages)) + estimate_tools(request.tools)


class _Attempt:
    """What one request to the provider has taken."""

    def __init__(self, request: ModelRequest):
        self.input = _input(request)
        self.refused = False
        self._text = TokenCount()
        self._calls = 0  # by an estimate
        self._usage: TokenUsage | None = None

    def see(self, event: ModelEvent) -> None:
        match event:
            case TextDelta(text=text):
                self._text.add(text)
            case ToolCallComplete(name=name, arguments=arguments, invalid_arguments=invalid):
                given = invalid or json.dumps(arguments, ensure_ascii=False)
                self._calls += estimate_tokens(name) + estimate_tokens(given)
            case Usage(input_tokens=i, output_tokens=o):
                self._usage = TokenUsage(input_tokens=i, output_tokens=o)

    def failed(self, error: ModelProviderError) -> None:
        self.refused = error.refused

    def taken(self) -> tuple[TokenUsage | None, bool]:
        """And whether that is an estimate: a stream that breaks, or that the user stops, never
        says it, and some services never do. The provider has read the input by then, and bills
        what it has written. After a timeout nobody knows if it has. Then it counts too."""
        if self._usage:
            return self._usage, False
        output = self._text.tokens + self._calls
        if self.refused and not output:
            return None, False
        return TokenUsage(input_tokens=self.input, output_tokens=output), True


class ModelGateway:
    _meter: Meter | None = None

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

    @property
    def settings(self) -> dict[str, Any]:
        """What decides how the model answers, as JSON and without secrets."""
        return {
            "provider": self.provider_name,
            "model": self.model,
            "max_output_tokens": self._meter.max_output_tokens if self._meter else None,
            **getattr(self._provider, "settings", {}),
        }

    def metered(self, meter: Meter) -> Self:
        """The same gateway, but every call needs a ``payer`` with enough tokens left."""
        made = copy.copy(self)
        made._meter = meter
        return made

    def fits(self, request: ModelRequest) -> bool:
        """Whether there are tokens for it on each day on which it may begin, see
        ``Meter.largest``. If not, waiting may not help. For callers that can ask for less: nothing
        is reserved, and only ``reserve`` decides."""
        if self._meter is None or request.payer is None:
            return True
        most = self._meter.largest(request.payer.share)
        return most is None or self.expected(request).total <= most

    def expected(self, request: ModelRequest) -> TokenUsage:
        """What it may take at most, by an estimate. That is what is set aside for it."""
        return TokenUsage(
            input_tokens=_input(request),
            output_tokens=self._longest_answer(request) or OUTPUT_ALLOWANCE,
        )

    def _longest_answer(self, request: ModelRequest) -> int | None:
        limits = [request.max_output_tokens]
        if self._meter:
            limits.append(self._meter.max_output_tokens)
        return min((limit for limit in limits if limit is not None), default=None)

    async def _attempt(
        self, request: ModelRequest, spent: Spent
    ) -> AsyncGenerator[ModelEvent, None]:
        """One request to the provider, paid for."""
        id_, attempt, meter = uuid4(), _Attempt(request), self._meter
        if meter:
            if (payer := request.payer) is None:
                raise TypeError("nobody pays for this call")  # a bug. It must not go unnoticed
            expected = self.expected(request)
            request = replace(request, max_output_tokens=self._longest_answer(request))
            await self._reserve(meter, id_, payer, expected)
        try:
            async with aclosing(self._provider.stream(request)) as events:
                async for event in events:
                    attempt.see(event)
                    yield event
        except ModelProviderError as error:
            attempt.failed(error)
            raise
        finally:  # also if the caller stops reading, or is cancelled
            taken, estimated = attempt.taken()
            spent.usage += taken or TokenUsage()
            if meter:
                await _settle(meter, id_, taken, estimated)

    async def _reserve(self, meter: Meter, id_: UUID, payer: Payer, expected: TokenUsage) -> None:
        reserving = asyncio.create_task(meter.reserve(id_, payer, self.model, expected))

        async def give_back() -> None:
            with suppress(Exception):  # then nothing is stored
                await reserving
            await _count(meter, id_, None, False)

        try:
            await asyncio.shield(reserving)
        except asyncio.CancelledError:
            await _unbroken(give_back())
            raise

    async def stream(
        self, request: ModelRequest, spent: Spent | None = None
    ) -> AsyncGenerator[GatewayEvent, None]:
        """Raises ModelProviderError, QuotaExceeded and BudgetSpent."""
        spent = spent or Spent()
        for attempt in range(1, self._policy.max_attempts + 1):
            emitted = False
            tracing.model_attempt(attempt)
            try:
                async with aclosing(self._attempt(request, spent)) as events:
                    async for event in events:
                        emitted = True
                        yield event
                return
            except ModelProviderError as error:
                delay = None
                again = error.retryable and attempt < self._policy.max_attempts
                broke = again and spent.too_much(spent.usage)
                if again and not broke:
                    delay = self._policy.delay(attempt, error, self._rng)
                tracing.model_attempt_failed(
                    attempt, error.kind, streamed=emitted, retry_in_s=delay
                )
                if broke:
                    raise BudgetSpent from error
                if delay is None:
                    raise
                if emitted:
                    yield StreamReset(attempt=attempt + 1, reason=error.kind)
                await self._sleep(delay)

    async def complete(
        self,
        request: ModelRequest,
        on_event: Callable[[GatewayEvent], Awaitable[None]] | None = None,
        spent: Spent | None = None,
    ) -> ModelResponse:
        """Consume the stream into one response, honouring resets.

        ``on_event`` sees every event as it arrives, e.g. to forward text to a client.
        ``spent`` says what it has taken, also if this raises.
        """
        spent = spent or Spent()
        text: list[str] = []
        calls: list[ToolCallComplete] = []
        reason: str | None = None
        attempts = 1
        async with aclosing(self.stream(request, spent)) as events:
            async for event in events:
                if on_event is not None:
                    await on_event(event)
                match event:
                    case StreamReset(attempt=attempt):
                        text, calls, attempts = [], [], attempt
                    case TextDelta(text=t):
                        text.append(t)
                    case ToolCallComplete():
                        calls.append(event)
                    case Finish(reason=reason):
                        break
        # Only now, after the stream was closed, is the last attempt counted.
        if reason is None:
            raise IncompleteResponse("model stream ended without a finish event")
        return ModelResponse("".join(text), tuple(calls), spent.usage, reason, attempts)


async def _unbroken(work: Coroutine[Any, Any, None]) -> None:
    """Await it also if this is cancelled meanwhile, and only then pass that on: a transaction that
    is cut off could leave tokens set aside that nobody gives back.

    But only for ``_SETTLE_S`` in all, whether the cancellation comes now or was the reason to get
    here. If the database does not answer, the next start counts the tokens.
    """
    clock = asyncio.get_running_loop().time
    task, end, cancelled = asyncio.create_task(work), clock() + _SETTLE_S, False
    while not task.done() and (left := end - clock()) > 0:
        try:
            await asyncio.wait({task}, timeout=left)
        except asyncio.CancelledError:
            cancelled = True
    if not task.done():
        logger.warning("could not count the tokens of a call: the database does not answer")
        task.cancel()  # and not awaited, as that could take long too
    task.add_done_callback(_look_at)
    if cancelled:
        raise asyncio.CancelledError
    if task.done():
        task.result()


def _look_at(task: asyncio.Task[None]) -> None:
    """So that asyncio does not complain about an error that nobody has seen."""
    if not task.cancelled():
        task.exception()


async def _settle(meter: Meter, id_: UUID, usage: TokenUsage | None, estimated: bool) -> None:
    await _unbroken(_count(meter, id_, usage, estimated))


async def _count(meter: Meter, id_: UUID, usage: TokenUsage | None, estimated: bool) -> None:
    try:
        await meter.settle(id_, usage, estimated=estimated)
    except (SQLAlchemyError, OSError) as error:
        # The answer is worth more than the count. The tokens stay set aside until the next start,
        # which counts them in full.
        logger.warning("could not count the tokens of a call: %s", type(error).__name__)
