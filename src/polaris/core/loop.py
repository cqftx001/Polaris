"""The single-agent ReAct loop: budgets, cancellation, repeat detection (Plan.md §6, T1.4).

Each step is one model call followed by the tool calls it asked for, in order.
The loop holds no database code. It reports what happens through an ``EventSink``
and awaits it, so a sink that persists events (T1.5) has the model response stored
before any of its tools run (§6.1).

Whatever ends the run, every tool call in the returned history has an answer.
Providers reject a history with unanswered calls, so the session can go on.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable, Coroutine, Sequence
from dataclasses import dataclass, field, replace
from decimal import Decimal
from enum import StrEnum
from typing import Any, Protocol
from uuid import UUID, uuid5

from polaris.core.budget import (
    Budget,
    BudgetLimit,
    BudgetUsage,
    Pricing,
    exhausted_limit,
)
from polaris.core.events import (
    EventPayload,
    InvocationStatus,
    ModelResponseRecorded,
    RunStatus,
    RunStatusChanged,
    TextDelta,
    TextReset,
    ToolInvocationUpdated,
)
from polaris.core.messages import AssistantMessage, Message, ToolCall, ToolResult
from polaris.core.text import storable
from polaris.model.gateway import IncompleteResponse, ModelGateway, ModelResponse
from polaris.model.types import (
    GatewayEvent,
    ModelProviderError,
    ModelRequest,
    StreamReset,
    ToolCallComplete,
)
from polaris.model.types import TextDelta as ModelTextDelta
from polaris.tools.executor import ToolErrorCode, ToolExecutor
from polaris.tools.registry import ToolContext

logger = logging.getLogger(__name__)

# Fixed forever: changing it changes the idempotency keys of stored invocations.
INVOCATION_NAMESPACE = UUID("5b0f0c5e-3f0e-4d0c-9a53-6f1f5a4c7d21")


def invocation_id(run_id: UUID, step_no: int, call_index: int) -> UUID:
    """Deterministic, so recovery finds the same invocation again (§6.1)."""
    return uuid5(INVOCATION_NAMESPACE, f"{run_id}:{step_no}:{call_index}")


class EventSink(Protocol):
    async def __call__(self, *payloads: EventPayload) -> None:
        """Record the payloads in order. Payloads passed together belong in one transaction.

        An exception stops the run. The user's cancel and the deadline never interrupt
        a write: the loop waits for it to finish first. Only cancelling the asyncio
        task (worker shutdown) can, and only for events other than streamed text.
        Payloads hold no characters that JSON or PostgreSQL cannot store.
        """
        ...


class StopReason(StrEnum):
    """Why a run ended without an answer."""

    CANCELLED = "cancelled"
    BUDGET = "budget"  # detail: the BudgetLimit
    REPEATED_CALLS = "repeated_calls"  # detail: the tool name
    OUTCOME_UNKNOWN = "outcome_unknown"  # detail: the tool name
    MODEL_ERROR = "model_error"  # detail: the ModelErrorKind
    EMPTY_RESPONSE = "empty_response"
    OUTPUT_TRUNCATED = "output_truncated"  # the response hit the output token limit
    CONTENT_FILTERED = "content_filtered"
    UNEXPECTED_FINISH = "unexpected_finish"  # detail: the provider's finish reason


@dataclass(frozen=True)
class RunOutcome:
    status: RunStatus
    reason: StopReason | None  # None only for SUCCEEDED
    detail: str | None
    text: str  # the answer; if the final response was cut off, the part that arrived
    messages: tuple[Message, ...]  # the input messages plus everything this run added
    usage: BudgetUsage


@dataclass(frozen=True)
class RepeatPolicy:
    """Limits on consecutive calls with the same tool and arguments."""

    refuse_after: int = 3  # further identical calls are answered with an error
    stop_after: int = 5  # one more identical call ends the run

    def __post_init__(self) -> None:
        if not 1 <= self.refuse_after <= self.stop_after:
            raise ValueError("need 1 <= refuse_after <= stop_after")


@dataclass(frozen=True)
class _Stop:
    status: RunStatus
    reason: StopReason
    detail: str | None = None


_CANCELLED = _Stop(RunStatus.CANCELLED, StopReason.CANCELLED)


def _over_budget(limit: BudgetLimit) -> _Stop:
    return _Stop(RunStatus.FAILED, StopReason.BUDGET, limit.value)


@dataclass
class _Run:
    """Mutable state of one run."""

    run_id: UUID
    budget: Budget
    cancel: asyncio.Event
    emit: EventSink
    clock: Callable[[], float]
    messages: list[Message]
    usage: BudgetUsage = field(default_factory=BudgetUsage)
    text: str = ""
    last_call: str | None = None
    streak: int = 0  # consecutive calls identical to last_call, itself included

    def __post_init__(self) -> None:
        self._started = self.clock()

    def current_usage(self) -> BudgetUsage:
        elapsed = max(0.0, self.clock() - self._started)
        return self.usage.model_copy(update={"wall_seconds": elapsed})

    def stop_before_step(self) -> _Stop | None:
        # Used-up tool calls only forbid more tool calls: the model must still get
        # to answer from the results it already has.
        return self._stop(self.current_usage().model_copy(update={"tool_calls": 0}))

    def stop_before_tool(self) -> _Stop | None:
        return self._stop(self.current_usage())

    def _stop(self, usage: BudgetUsage) -> _Stop | None:
        if self.cancel.is_set():
            return _CANCELLED
        limit = exhausted_limit(self.budget, usage)
        return _over_budget(limit) if limit else None

    def count_repeat(self, call: ToolCall) -> int:
        signature = json.dumps([call.name, call.arguments, call.invalid_arguments], sort_keys=True)
        self.streak = self.streak + 1 if signature == self.last_call else 1
        self.last_call = signature
        return self.streak


class AgentLoop:
    """Runs one agent. Stateless between runs, so one instance can serve many.

    Without ``pricing`` the cost of a call is unknown: it is counted as zero and
    ``Budget.max_cost_usd`` cannot be enforced. The token limit still applies.
    """

    def __init__(
        self,
        gateway: ModelGateway,
        executor: ToolExecutor,
        *,
        pricing: Pricing | None = None,
        repeats: RepeatPolicy | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._gateway = gateway
        self._executor = executor
        self._pricing = pricing
        self._repeats = repeats or RepeatPolicy()
        self._clock = clock

    async def run(
        self,
        run_id: UUID,
        messages: Sequence[Message],
        *,
        budget: Budget,
        emit: EventSink,
        cancel: asyncio.Event | None = None,
    ) -> RunOutcome:
        """Run until the model answers or something stops it.

        Setting ``cancel`` is the user's request: a model call is interrupted, a
        running tool finishes, and the run ends CANCELLED. Cancelling the asyncio
        task instead (worker shutdown) propagates and emits nothing, so the run
        stays RUNNING in the journal and recovery can pick it up (T1.6).

        The caller moves the run to RUNNING; the loop emits the final status. An
        exception from the sink, or a bug, propagates without a final status.

        Pass a ``run_id`` to ``run()`` only once. Every call starts at step 1 with an
        unused budget, so a second one would reuse the invocation ids of the first.
        Resuming a run is added with recovery (T1.6).
        """
        run = _Run(
            run_id=run_id,
            budget=budget,
            cancel=cancel or asyncio.Event(),
            emit=emit,
            clock=self._clock,
            messages=list(messages),
        )
        stop = await self._steps(run)
        outcome = RunOutcome(
            status=stop.status if stop else RunStatus.SUCCEEDED,
            reason=stop.reason if stop else None,
            detail=stop.detail if stop else None,
            text=run.text,
            messages=tuple(run.messages),
            usage=run.current_usage(),
        )
        await emit(
            RunStatusChanged(
                from_status=RunStatus.RUNNING,
                to_status=outcome.status,
                reason=_describe(stop),
                run_usage=outcome.usage,
            )
        )
        return outcome

    async def _steps(self, run: _Run) -> _Stop | None:
        """Returns why the run stopped, or None once the model has answered."""
        while True:
            if stop := run.stop_before_step():
                return stop
            step_no = run.usage.steps + 1
            response = await self._call_model(run, step_no)
            if isinstance(response, _Stop):
                return response

            cost = self._pricing.cost(response.usage) if self._pricing else Decimal(0)
            run.usage = run.usage.add(steps=1, tokens=response.usage, cost_usd=cost)
            content = storable(response.content)
            calls = _domain_calls(response.tool_calls, run.run_id, step_no)
            await run.emit(
                ModelResponseRecorded(
                    step_no=step_no,
                    content=content,
                    tool_calls=calls,
                    usage=response.usage,
                    finish_reason=storable(response.finish_reason),
                    run_usage=run.current_usage(),
                ),
                *(
                    _update(run, step_no, index, call, InvocationStatus.PENDING)
                    for index, call in enumerate(calls)
                ),
            )
            if content or calls:
                run.messages.append(AssistantMessage(content=content, tool_calls=calls))
            stop = _check_complete(response)
            if stop or not calls:
                run.text = content
            if calls:
                stop = await self._run_tools(run, step_no, calls, stop)
            if stop or not calls:
                return stop

    async def _call_model(self, run: _Run, step_no: int) -> ModelResponse | _Stop:
        async def forward(event: GatewayEvent) -> None:
            match event:
                case ModelTextDelta(text=text):
                    await _finish_write(run.emit(TextDelta(step_no=step_no, text=storable(text))))
                case StreamReset(attempt=attempt):
                    await _finish_write(run.emit(TextReset(step_no=step_no, attempt=attempt)))

        # The request gets its own list: run.messages keeps growing.
        request = ModelRequest(list(run.messages), self._executor.registry.definitions())
        remaining = run.budget.max_wall_seconds - run.current_usage().wall_seconds
        call = asyncio.create_task(self._gateway.complete(request, forward))
        cancelled = asyncio.create_task(run.cancel.wait())
        try:
            await asyncio.wait(
                {call, cancelled},
                timeout=max(0.0, remaining),
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            interrupted = not call.done()
            call.cancel()
            cancelled.cancel()
            await asyncio.wait({call, cancelled})
        # Being interrupted explains any model error that arrives while shutting down.
        if interrupted and (
            call.cancelled()
            or isinstance(call.exception(), (ModelProviderError, IncompleteResponse))
        ):
            return _CANCELLED if run.cancel.is_set() else _over_budget(BudgetLimit.WALL_TIME)
        try:
            return call.result()
        except ModelProviderError as error:
            # Provider messages can quote request details, so only the kind is reported.
            logger.warning("model call failed (run %s, step %d): %s", run.run_id, step_no, error)
            return _Stop(RunStatus.FAILED, StopReason.MODEL_ERROR, error.kind.value)
        except IncompleteResponse:
            return _Stop(RunStatus.FAILED, StopReason.MODEL_ERROR, "incomplete_response")

    async def _run_tools(
        self, run: _Run, step_no: int, calls: tuple[ToolCall, ...], stop: _Stop | None
    ) -> _Stop | None:
        """Answer every call. With ``stop`` already set, none of them is executed."""
        for index, call in enumerate(calls):
            stop = stop or run.stop_before_tool()
            if stop is None:
                streak = run.count_repeat(call)
                if streak > self._repeats.stop_after:
                    stop = _Stop(RunStatus.FAILED, StopReason.REPEATED_CALLS, call.name)
            if stop is not None:
                result = _refused(
                    call,
                    ToolErrorCode.NOT_EXECUTED,
                    f"Not executed: the run stopped first ({_describe(stop)}).",
                )
            elif streak > self._repeats.refuse_after:
                result = _refused(
                    call,
                    ToolErrorCode.REPEATED_CALL,
                    f"Not executed: this is the same call {streak} times in a row. Use the earlier "
                    "results, try different arguments or another tool, or answer now.",
                )
            else:
                run.usage = run.usage.add(tool_calls=1)
                await run.emit(_update(run, step_no, index, call, InvocationStatus.RUNNING))
                ctx = ToolContext(run.run_id, invocation_id(run.run_id, step_no, index))
                result = await self._executor.execute(call, ctx)
                if result.error_code == ToolErrorCode.OUTCOME_UNKNOWN:
                    stop = _Stop(RunStatus.NEEDS_ATTENTION, StopReason.OUTCOME_UNKNOWN, call.name)
            run.messages.append(result.to_message())
            await run.emit(_update(run, step_no, index, call, _status(result), result))
        return stop


async def _finish_write(write: Coroutine[Any, Any, None]) -> None:
    """Await a sink write. If cancelled meanwhile, let the write finish first."""
    task = asyncio.create_task(write)
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        await asyncio.wait({task})
        if not task.cancelled() and (error := task.exception()):
            raise error from None  # a failed write stops the run, cancelled or not
        raise


def _domain_calls(
    calls: tuple[ToolCallComplete, ...], run_id: UUID, step_no: int
) -> tuple[ToolCall, ...]:
    """Clean up the calls and replace empty and duplicate ids.

    Providers and the history reject such ids. New ids include part of the run id,
    because the runs of a session share one history.
    """
    clean = [
        replace(
            call,
            call_id=storable(call.call_id),
            arguments=storable(call.arguments),
            invalid_arguments=storable(call.invalid_arguments),
        )
        for call in calls
    ]
    taken = {call.call_id for call in clean}
    seen: set[str] = set()
    fixed: list[ToolCall] = []
    for index, call in enumerate(clean):
        call_id = call.call_id
        if not call_id or call_id in seen:
            call_id = f"call_{run_id.hex[-12:]}_{step_no}_{index}"
            while call_id in taken:
                call_id += "_"
            taken.add(call_id)
        seen.add(call_id)
        fixed.append(replace(call, call_id=call_id).to_tool_call())
    return tuple(fixed)


def _check_complete(response: ModelResponse) -> _Stop | None:
    """Only a response the model finished may count as an answer or run tools.

    A cut-off call can look complete: without any argument text it parses as ``{}``.
    """
    match response.finish_reason:
        case "length":
            return _Stop(RunStatus.FAILED, StopReason.OUTPUT_TRUNCATED)
        case "content_filter":
            return _Stop(RunStatus.FAILED, StopReason.CONTENT_FILTERED)
        case "stop" | "tool_calls" if response.tool_calls:
            return None
        case "stop":
            if response.content.strip():
                return None
            return _Stop(RunStatus.FAILED, StopReason.EMPTY_RESPONSE)
        case other:
            return _Stop(RunStatus.FAILED, StopReason.UNEXPECTED_FINISH, storable(other))


def _refused(call: ToolCall, code: ToolErrorCode, message: str) -> ToolResult:
    return ToolResult(
        call_id=call.id, name=call.name, status="error", content=message, error_code=code.value
    )


def _status(result: ToolResult) -> InvocationStatus:
    if result.status == "denied":
        return InvocationStatus.DENIED
    if result.error_code == ToolErrorCode.OUTCOME_UNKNOWN:
        return InvocationStatus.UNKNOWN
    # INVALID_OUTPUT means the tool did its work and only the output was unusable.
    if result.status == "ok" or result.error_code == ToolErrorCode.INVALID_OUTPUT:
        return InvocationStatus.SUCCEEDED
    return InvocationStatus.FAILED


def _update(
    run: _Run,
    step_no: int,
    index: int,
    call: ToolCall,
    status: InvocationStatus,
    result: ToolResult | None = None,
) -> ToolInvocationUpdated:
    return ToolInvocationUpdated(
        invocation_id=invocation_id(run.run_id, step_no, index),
        step_no=step_no,
        call_index=index,
        tool_name=call.name,
        status=status,
        result=result,
        run_usage=run.current_usage(),
    )


def _describe(stop: _Stop | None) -> str | None:
    if stop is None:
        return None
    return f"{stop.reason}:{stop.detail}" if stop.detail else stop.reason.value
