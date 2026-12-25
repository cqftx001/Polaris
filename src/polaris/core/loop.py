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
from collections.abc import Callable, Coroutine, Mapping, Sequence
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
from polaris.tools.registry import SideEffect, ToolContext, ToolRegistry

logger = logging.getLogger(__name__)

# Fixed forever: changing it changes the idempotency keys of stored invocations.
INVOCATION_NAMESPACE = UUID("5b0f0c5e-3f0e-4d0c-9a53-6f1f5a4c7d21")

_FINISHED = frozenset(
    {
        InvocationStatus.SUCCEEDED,
        InvocationStatus.FAILED,
        InvocationStatus.DENIED,
        InvocationStatus.UNKNOWN,
    }
)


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
    # Set by the worker: the run kept failing without getting any further.
    RECOVERY_FAILED = "recovery_failed"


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
class RecordedCall:
    """What the journal knows about a tool call of an earlier attempt at the run."""

    status: InvocationStatus
    attempts: int = 0
    # As declared when the call was recorded. None if no such tool was registered.
    side_effect: SideEffect | None = None
    retry_safe: bool | None = None
    result: ToolResult | None = None


@dataclass(frozen=True)
class Progress:
    """How far a run got before it was interrupted. Load it with ``Journal.progress``."""

    responses: tuple[ModelResponseRecorded, ...] = ()
    calls: Mapping[tuple[int, int], RecordedCall] = field(default_factory=dict)
    usage: BudgetUsage = field(default_factory=BudgetUsage)
    partial_text: bool = False  # text of the step after ``responses`` was streamed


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
    progress: Progress
    text: str = ""
    # Refusals of calls that a stop left unexecuted. They are stored together with the
    # final status, so a crash never leaves a run that is half stopped.
    closing: list[ToolInvocationUpdated] = field(default_factory=list)
    last_call: str | None = None
    streak: int = 0  # consecutive calls identical to last_call, itself included

    def __post_init__(self) -> None:
        self._started = self.clock()
        self.usage = self.progress.usage

    def current_usage(self) -> BudgetUsage:
        elapsed = max(0.0, self.clock() - self._started)
        return self.usage.add(wall_seconds=elapsed)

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

    @property
    def registry(self) -> ToolRegistry:
        return self._executor.registry

    async def run(
        self,
        run_id: UUID,
        messages: Sequence[Message],
        *,
        budget: Budget,
        emit: EventSink,
        cancel: asyncio.Event | None = None,
        progress: Progress | None = None,
    ) -> RunOutcome:
        """Run until the model answers or something stops it.

        Setting ``cancel`` is the user's request: a model call is interrupted, a
        running tool finishes, and the run ends CANCELLED. Cancelling the asyncio
        task instead (worker shutdown) propagates and emits nothing, so the run
        stays RUNNING in the journal and recovery can pick it up.

        The caller moves the run to RUNNING; the loop emits the final status. An
        exception from the sink, or a bug, propagates without a final status.

        ``progress`` continues an interrupted run: stored responses are not generated
        again, finished tool calls are not repeated, and the budget goes on where it
        was. ``messages`` are still the ones the run started with. Without it the run
        starts at step 1, so a run id with stored progress must always bring it.
        """
        run = _Run(
            run_id=run_id,
            budget=budget,
            cancel=cancel or asyncio.Event(),
            emit=emit,
            clock=self._clock,
            messages=list(messages),
            progress=progress or Progress(),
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
            *run.closing,
            RunStatusChanged(
                from_status=RunStatus.RUNNING,
                to_status=outcome.status,
                reason=_describe(stop),
                run_usage=outcome.usage,
            ),
        )
        return outcome

    async def _steps(self, run: _Run) -> _Stop | None:
        """Returns why the run stopped, or None once the model has answered."""
        cancelled = run.cancel.is_set()
        for recorded in run.progress.responses:
            finished, stop = await self._finish_step(run, recorded)
            if finished:  # only the final status was missing
                return _CANCELLED if cancelled else stop  # §14.2
        restarted = run.progress.partial_text
        while True:
            if stop := run.stop_before_step():
                return stop
            step_no = run.usage.steps + 1
            if restarted:  # this step streams again from the beginning
                await run.emit(TextReset(step_no=step_no, attempt=2))
                restarted = False
            response = await self._call_model(run, step_no)
            if isinstance(response, _Stop):
                return response

            cost = self._pricing.cost(response.usage) if self._pricing else Decimal(0)
            run.usage = run.usage.add(steps=1, tokens=response.usage, cost_usd=cost)
            recorded = ModelResponseRecorded(
                step_no=step_no,
                content=storable(response.content),
                tool_calls=_domain_calls(response.tool_calls, run.run_id, step_no),
                usage=response.usage,
                finish_reason=storable(response.finish_reason),
                run_usage=run.current_usage(),
            )
            await run.emit(
                recorded,
                *(
                    _update(run, step_no, index, call, InvocationStatus.PENDING)
                    for index, call in enumerate(recorded.tool_calls)
                ),
            )
            finished, stop = await self._finish_step(run, recorded)
            if finished:
                return stop

    async def _finish_step(
        self, run: _Run, response: ModelResponseRecorded
    ) -> tuple[bool, _Stop | None]:
        """Do what a stored response asks for. Returns whether the run is over, and why."""
        calls = response.tool_calls
        if response.content or calls:
            run.messages.append(AssistantMessage(content=response.content, tool_calls=calls))
        stop = _check_complete(response)
        if stop or not calls:
            run.text = response.content
        if calls:
            stop = await self._run_tools(run, response.step_no, calls, stop)
        return stop is not None or not calls, stop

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
            known = run.progress.calls.get((step_no, index))
            if known and known.status in _FINISHED:
                assert known.result is not None  # the journal stores both together
                result = known.result
                if result.error_code != ToolErrorCode.NOT_EXECUTED:
                    run.count_repeat(call)
            elif known and known.attempts:
                if stop is None and run.cancel.is_set():
                    stop = _CANCELLED  # §14.2: cancelling wins over an unknown outcome here
                elif stop is None and known.status is InvocationStatus.PENDING:
                    stop = run.stop_before_step()  # the user has already been asked
                result = await self._run_again(run, step_no, index, call, known, stop)
            else:
                stop = stop or run.stop_before_tool()
                if stop is None and known and known.status is InvocationStatus.AWAITING_APPROVAL:
                    raise RuntimeError(f"{call.name} still needs approval, so the run cannot go on")
                if stop is None and run.count_repeat(call) > self._repeats.stop_after:
                    stop = _Stop(RunStatus.FAILED, StopReason.REPEATED_CALLS, call.name)
                if stop is not None:
                    result = _refused(
                        call,
                        ToolErrorCode.NOT_EXECUTED,
                        f"Not executed: the run stopped first ({_describe(stop)}).",
                    )
                elif run.streak > self._repeats.refuse_after:
                    result = _refused(
                        call,
                        ToolErrorCode.REPEATED_CALL,
                        f"Not executed: this is the same call {run.streak} times in a row. Use "
                        "the earlier results, try different arguments or another tool, or "
                        "answer now.",
                    )
                else:
                    run.usage = run.usage.add(tool_calls=1)
                    result = await self._execute(run, step_no, index, call)

            run.messages.append(result.to_message())
            if result.error_code == ToolErrorCode.OUTCOME_UNKNOWN:
                stop = stop or _Stop(
                    RunStatus.NEEDS_ATTENTION, StopReason.OUTCOME_UNKNOWN, call.name
                )
            if known and known.status in _FINISHED:
                continue
            update = _update(run, step_no, index, call, _status(result), result)
            if stop is None:
                await run.emit(update)
            else:
                run.closing.append(update)
        return stop

    async def _execute(self, run: _Run, step_no: int, index: int, call: ToolCall) -> ToolResult:
        await run.emit(_update(run, step_no, index, call, InvocationStatus.RUNNING))
        ctx = ToolContext(run.run_id, invocation_id(run.run_id, step_no, index))
        return await self._executor.execute(call, ctx)

    async def _run_again(
        self,
        run: _Run,
        step_no: int,
        index: int,
        call: ToolCall,
        known: RecordedCall,
        stop: _Stop | None,
    ) -> ToolResult:
        """Deal with a call that was started before and has no result (§6.2).

        Either the process died while it was running. Then it is executed again, with the
        same invocation id, only if both the declaration stored with it and the current
        one say that this cannot repeat a side effect. Or its outcome was unknown and the
        user chose to run it again (it is PENDING).

        It already counts as a tool call, so only other limits stop it. Whatever happens,
        the result must not claim that the call had no effect: the earlier attempt may
        have had one.
        """
        run.count_repeat(call)
        tool = self._executor.registry.get(call.name)
        harmless = known.side_effect in {None, SideEffect.NONE}
        chosen = known.status is InvocationStatus.PENDING
        if not chosen:
            repeatable = not tool.failure_is_ambiguous if tool else harmless
            if not repeatable or not (harmless or known.retry_safe):
                return _refused(
                    call,
                    ToolErrorCode.OUTCOME_UNKNOWN,
                    "The process stopped while the tool was running. "
                    "It may already have taken effect.",
                )
        stop = stop or run.stop_before_step()
        if stop is None and tool and (chosen or known.attempts <= tool.max_reruns):
            result = await self._execute(run, step_no, index, call)
            if result.error_code != ToolErrorCode.INVALID_ARGUMENTS:  # so the tool did run
                if result.error_code == ToolErrorCode.TOOL_FAILED and not harmless:
                    # It vouches for this attempt only.
                    note = " An earlier attempt may already have taken effect."
                    result = result.model_copy(update={"content": result.content + note})
                return result
        message = f"The tool was started {known.attempts} time(s) without a known result"
        message += " and was not run again."
        if harmless:
            return _refused(call, ToolErrorCode.INTERRUPTED, message)
        message += " It may already have taken effect. Check before calling it again."
        code = ToolErrorCode.OUTCOME_UNKNOWN if chosen else ToolErrorCode.INTERRUPTED
        return _refused(call, code, message)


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


def _check_complete(response: ModelResponseRecorded) -> _Stop | None:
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
            return _Stop(RunStatus.FAILED, StopReason.UNEXPECTED_FINISH, other)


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
