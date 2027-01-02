"""The single-agent ReAct loop: budgets, cancellation, repeat detection.

Each step is one model call followed by the tool calls it asked for, in order.
The loop holds no database code. It reports what happens through an ``EventSink``
and awaits it, so a sink that persists events (T1.5) has the model response stored
before any of its tools run.

Whatever ends the run, every tool call in the returned history has an answer.
Providers reject a history with unanswered calls, so the session can go on.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import time
from collections.abc import Awaitable, Callable, Collection, Coroutine, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from decimal import Decimal
from enum import StrEnum
from typing import Any, Protocol
from uuid import UUID

from polaris.context.builder import Compacted, Context, Layers, RunInput
from polaris.context.compaction import KEEP, ContextLimits, summary_request, usable_text
from polaris.context.entries import Entry
from polaris.context.tokens import estimate_tools
from polaris.core.budget import (
    Budget,
    BudgetLimit,
    BudgetUsage,
    Pricing,
    TokenUsage,
    exhausted_limit,
)
from polaris.core.events import (
    ContextCompacted,
    EventPayload,
    InvocationStatus,
    ModelResponseRecorded,
    RunContinued,
    RunStatus,
    RunStatusChanged,
    TextDelta,
    TextReset,
    ToolInvocationUpdated,
)
from polaris.core.ids import invocation_id as invocation_id
from polaris.core.messages import AssistantMessage, Message, ToolCall, ToolResult, UserMessage
from polaris.core.text import storable
from polaris.ext.hooks import MAX_CONTINUATIONS, Compaction, Hooks, Stopping, ToolUse
from polaris.model.gateway import IncompleteResponse, Meter, ModelGateway, ModelResponse, Spent
from polaris.model.types import (
    BudgetSpent,
    CallPurpose,
    GatewayEvent,
    ModelErrorKind,
    ModelProviderError,
    ModelRequest,
    Payer,
    QuotaExceeded,
    StreamReset,
    ToolCallComplete,
)
from polaris.model.types import TextDelta as ModelTextDelta
from polaris.observability import tracing
from polaris.security.untrusted import new_id
from polaris.tools.executor import ToolErrorCode, ToolExecutor
from polaris.tools.registry import READ_TOOL, SideEffect, Tool, ToolContext, ToolRegistry

logger = logging.getLogger(__name__)

_FINISHED = frozenset(
    {
        InvocationStatus.SUCCEEDED,
        InvocationStatus.FAILED,
        InvocationStatus.DENIED,
        InvocationStatus.UNKNOWN,
    }
)


def continue_message(text: str) -> UserMessage:
    """How the model is told that a Stop hook did not accept its answer."""
    return UserMessage(content=f"[Automatic check, not written by the user] {text}")


class Start(StrEnum):
    STARTED = "started"  # the call is RUNNING: execute it now
    REFUSED = "refused"
    PAUSED = "paused"  # the call waits for the user's approval, and so does the run
    CANCELLED = "cancelled"  # the user has cancelled the run
    HANDED_OVER = "handed_over"  # another agent works on it. The run waits, without a worker


@dataclass(frozen=True)
class Started:
    start: Start
    message: str = ""  # why it was refused


class EventSink(Protocol):
    async def __call__(self, *payloads: EventPayload) -> None:
        """Record the payloads in order. Payloads passed together belong in one transaction.

        An exception stops the run. The user's cancel and the deadline never interrupt
        a write: the loop waits for it to finish first. Only cancelling the asyncio
        task (worker shutdown) can, and only for events other than streamed text.
        Payloads hold no characters that JSON or PostgreSQL cannot store.
        """
        ...

    async def start_call(
        self,
        call: ToolCall,
        running: ToolInvocationUpdated,
        waiting: ToolInvocationUpdated | None,
    ) -> Started:
        """Check the permission for ``call`` and record what follows from it.

        The only way to get a call to RUNNING, and so to its execution. Check and record
        are one transaction. If the call needs an approval it does not have, that stores
        ``waiting`` and pauses the run. Without ``waiting`` the call is refused instead.
        """
        ...

    async def compacted(self, event: ContextCompacted, compacted: Compacted) -> None:
        """Store what the model sees from now on, with the event, in one transaction."""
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
    CONTEXT_OVERFLOW = "context_overflow"  # too large even after compacting it
    APPROVAL_NEEDED = "approval_needed"  # detail: the tool name. The run is PAUSED
    AGENT_WORKING = "agent_working"  # detail: the tool name. The run is WAITING
    # Set by the worker: the run kept failing without getting any further.
    RECOVERY_FAILED = "recovery_failed"
    UNKNOWN_PROFILE = "unknown_profile"  # detail: its name


_ABOUT_A_TOOL = {
    StopReason.REPEATED_CALLS,
    StopReason.OUTCOME_UNKNOWN,
    StopReason.APPROVAL_NEEDED,
    StopReason.AGENT_WORKING,
}

# In tokens, for a loop that must not take more than its budget.
_LEAST_ANSWER = 1_000
_LONGEST_ANSWER = 8_000

# The journal has stored these together with their cause. The run goes on later.
_SUSPENDED = {StopReason.APPROVAL_NEEDED, StopReason.AGENT_WORKING}


@dataclass(frozen=True)
class RunOutcome:
    status: RunStatus
    reason: StopReason | None  # None only for SUCCEEDED
    # If PAUSED or WAITING, ``messages`` ends with calls that have no answer yet.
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
    continued: Mapping[int, str] = field(default_factory=dict)  # by step: Stop hook messages
    partial_text: bool = False  # text of the step after ``responses`` was streamed
    # What other agents have taken for this run, or may still take. Apart from ``usage``, whose
    # steps number the steps of this run.
    agent_tokens: int = 0
    agent_cost_usd: Decimal = Decimal(0)


@dataclass(frozen=True)
class _Stop:
    status: RunStatus
    reason: StopReason
    detail: str | None = None


_CANCELLED = _Stop(RunStatus.CANCELLED, StopReason.CANCELLED)
_OVERFLOW = _Stop(RunStatus.FAILED, StopReason.CONTEXT_OVERFLOW)


# How a run ends that may go on tomorrow, as its ``status_reason``.
OUT_OF_DAILY_TOKENS = f"{StopReason.BUDGET}:{BudgetLimit.DAILY_TOKENS}"


def _over_budget(limit: BudgetLimit) -> _Stop:
    return _Stop(RunStatus.FAILED, StopReason.BUDGET, limit.value)


@dataclass
class _Run:
    """Mutable state of one run."""

    run_id: UUID
    user_id: str
    budget: Budget
    cancel: asyncio.Event
    emit: EventSink
    clock: Callable[[], float]
    messages: list[Message]
    context: Context  # what the model sees of them
    progress: Progress
    no_summary: bool = False  # a hook has objected, in the current decision
    compact_at: int = 0  # estimated tokens from which on the context is compacted
    text: str = ""
    # Refusals of calls that a stop left unexecuted. They are stored together with the
    # final status, so a crash never leaves a run that is half stopped.
    closing: list[ToolInvocationUpdated] = field(default_factory=list)
    last_call: str | None = None
    continuations: int = 0
    tool_ran: bool = False  # the current call reached its tool
    # Results in ``closing`` that the PostToolUse hooks get once they are stored.
    unwatched: list[tuple[ToolUse, ToolResult]] = field(default_factory=list)
    streak: int = 0  # consecutive calls identical to last_call, itself included

    def __post_init__(self) -> None:
        self._started = self.clock()
        self.usage = self.progress.usage

    def add(self, message: Message, step_no: int, call_index: int | None = None) -> None:
        self.messages.append(message)
        entry = Entry(message, None, self.run_id, step_no, call_index)
        self.context = self.context.extended([entry])

    def current_usage(self, usage: BudgetUsage | None = None) -> BudgetUsage:
        elapsed = max(0.0, self.clock() - self._started)
        return (usage or self.usage).add(wall_seconds=elapsed)

    def stop_before_step(self, usage: BudgetUsage | None = None) -> _Stop | None:
        """``usage``: instead of what is known to be used."""
        # Used-up tool calls only forbid more tool calls: the model must still get
        # to answer from the results it already has.
        return self._stop(self.current_usage(usage).model_copy(update={"tool_calls": 0}))

    def stop_before_tool(self) -> _Stop | None:
        return self._stop(self.current_usage())

    def _stop(self, usage: BudgetUsage) -> _Stop | None:
        if self.cancel.is_set():
            return _CANCELLED
        taken = TokenUsage(input_tokens=self.progress.agent_tokens)
        usage = usage.add(tokens=taken, cost_usd=self.progress.agent_cost_usd)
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

    _share = 1.0  # of the daily tokens, see ``Payer``
    _waits = False  # without daily tokens, a run is PAUSED and not FAILED
    _asks = True  # the user, if a call needs an approval. Otherwise it is refused
    _strict = False  # no request that could take more than what is left of the budget
    _agents: frozenset[str] = frozenset()  # tools that hand a call over, also if switched off

    def __init__(
        self,
        gateway: ModelGateway,
        executor: ToolExecutor,
        *,
        pricing: Pricing | None = None,
        repeats: RepeatPolicy | None = None,
        hooks: Hooks | None = None,
        limits: ContextLimits | None = None,
        layers: Layers | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._gateway = gateway
        self._executor = executor
        self._pricing = pricing
        self._repeats = repeats or RepeatPolicy()
        self._hooks = hooks or Hooks()
        self._limits = limits or ContextLimits()
        self._layers = layers or Layers()
        self._clock = clock

    @property
    def registry(self) -> ToolRegistry:
        return self._executor.registry

    @property
    def limits(self) -> ContextLimits:
        return self._limits

    @property
    def gateway(self) -> ModelGateway:
        return self._gateway

    @property
    def pricing(self) -> Pricing | None:
        return self._pricing

    @property
    def settings(self) -> dict[str, Any]:
        """All but the model, the tools and the skills that decides how a run goes. As JSON."""
        return {
            "rules": self._layers.rules,
            "context": self._limits.max_tokens,
            "repeats": [self._repeats.refuse_after, self._repeats.stop_after],
            "prices": self._pricing.model_dump(mode="json") if self._pricing else None,
            "hooks": self._hooks.names,
        }

    @property
    def hooks(self) -> Hooks:
        return self._hooks

    def metered(self, meter: Meter) -> AgentLoop:
        """The same loop, but its calls are paid from the daily tokens of the user of a run."""
        made = copy.copy(self)
        made._gateway = self._gateway.metered(meter)
        return made

    def with_tools(
        self, *tools: Tool[Any], skills: str = "", hooks: Hooks | None = None
    ) -> AgentLoop:
        """The same loop with more tools, and the index of the skills. This one stays as it is.

        ``hooks`` replace its own."""
        return AgentLoop(
            self._gateway,
            ToolExecutor(self.registry.extended(tools)),
            pricing=self._pricing,
            repeats=self._repeats,
            hooks=hooks or self._hooks,
            limits=self._limits,
            layers=replace(self._layers, skills=skills or self._layers.skills),
            clock=self._clock,
        )

    def with_skills(
        self, index: str, tool: Tool[Any] | None, withdrawn: Collection[UUID] = ()
    ) -> AgentLoop:
        """The same loop, but with this index and this ``load_skill``: a user can have skills of
        their own. No ``tool``: there are none. ``withdrawn``: calls of ``load_skill`` whose text
        must not be shown any more."""
        made = copy.copy(self)
        if tool:
            made._executor = ToolExecutor(self.registry.replacing(tool))
        made._layers = replace(self._layers, skills=index, withdrawn=frozenset(withdrawn))
        return made

    def for_trials(self, change: Callable[[Tool[Any]], Tool[Any]], share: float) -> AgentLoop:
        """The same rules, model and limits with changed tools. Hooks for conversations do not
        apply to it. No model call begins once this share of the daily tokens is taken. The run
        is PAUSED then, with ``OUT_OF_DAILY_TOKENS``: whoever has started it can queue it again
        later, and it goes on after the last answer that is stored."""
        made = copy.copy(self)
        made._executor = ToolExecutor(self.registry.map(change))
        made._hooks = self._hooks.for_tools()
        made._share = share
        made._waits = True
        return made

    def limited(self, rules: str, tools: Iterable[str]) -> AgentLoop:
        """The same model, prices and limits for a run of a workflow, but with other rules and
        only these tools. Hooks for conversations do not apply to it."""
        return AgentLoop(
            self._gateway,
            ToolExecutor(self.registry.subset(tools)),
            pricing=self._pricing,
            repeats=self._repeats,
            hooks=self._hooks.for_tools(),
            limits=self._limits,
            layers=Layers(rules=rules),
            clock=self._clock,
        )

    def for_agent(self, rules: str, tools: Iterable[Tool[Any]], hooks: Hooks) -> AgentLoop:
        """The same model, prices and limits for an agent that works for another one. It has only
        these tools, and nobody that it could ask."""
        made = copy.copy(self)
        made._executor = ToolExecutor(ToolRegistry(tools))
        made._hooks = hooks
        made._layers = Layers(rules=rules)
        made._asks = False
        made._strict = True
        return made

    def with_agents(self, tools: Sequence[Tool[Any]], *, offered: bool) -> AgentLoop:
        """Not ``offered``: the model cannot call them, but calls of them are still known."""
        made = copy.copy(self)
        if offered:
            made._executor = ToolExecutor(self.registry.extended(tools))
        made._agents = frozenset(tool.name for tool in tools)
        return made

    async def run(
        self,
        run_id: UUID,
        messages: Sequence[Message] | RunInput,
        *,
        user_id: str,
        budget: Budget,
        emit: EventSink,
        cancel: asyncio.Event | None = None,
        progress: Progress | None = None,
    ) -> RunOutcome:
        """Run until the model answers or something stops it.

        ``user_id`` is the owner of the run. Tools get it, and only see that user's data.

        Setting ``cancel`` is the user's request: a model call is interrupted, a
        running tool finishes, and the run ends CANCELLED. Cancelling the asyncio
        task instead (worker shutdown) propagates and emits nothing, so the run
        stays RUNNING in the journal and recovery can pick it up.

        If a tool call needs an approval, the run is PAUSED and this returns. To go on,
        call it again with the progress, as after an interruption. The same goes for a run
        that waits for daily tokens, see ``for_trials``, and for one that is WAITING for another
        agent, see ``core.agents``.

        The caller moves the run to RUNNING; the loop emits the final status. An
        exception from the sink, or a bug, propagates without a final status.

        ``progress`` continues an interrupted run: stored responses are not generated
        again, finished tool calls are not repeated, and the budget goes on where it
        was. ``messages`` are still the ones the run started with, now with the latest
        compaction, as ``Journal.run_input`` loads them. Without it the run
        starts at step 1, so a run id with stored progress must always bring it.
        """
        given = messages if isinstance(messages, RunInput) else RunInput.of(messages)
        context = Context.start(
            given,
            self._layers,
            tools_tokens=estimate_tools(self.registry.definitions()),
            readable=self.registry.get(READ_TOOL) is not None,
        )
        run = _Run(
            run_id=run_id,
            user_id=user_id,
            budget=budget,
            cancel=cancel or asyncio.Event(),
            emit=emit,
            clock=self._clock,
            messages=[entry.message for entry in given.entries],
            context=context,
            compact_at=self._limits.next_check(context.compacted.tokens),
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
        if outcome.reason in _SUSPENDED:
            self._trace_stop(outcome)
            return outcome  # start_call has stored it
        await emit(
            *run.closing,
            RunStatusChanged(
                from_status=RunStatus.RUNNING,
                to_status=outcome.status,
                reason=_describe(stop),
                run_usage=outcome.usage,
            ),
        )
        self._trace_stop(outcome)
        for use, result in run.unwatched:
            await self._hooks.post_tool_use(use, result)
        return outcome

    def _out_of_tokens(self) -> _Stop:
        stop = _over_budget(BudgetLimit.DAILY_TOKENS)
        return replace(stop, status=RunStatus.PAUSED) if self._waits else stop

    def _trace_stop(self, outcome: RunOutcome) -> None:
        detail = outcome.detail
        if outcome.reason is StopReason.UNEXPECTED_FINISH:
            detail = None  # the provider's words
        elif outcome.reason in _ABOUT_A_TOOL:
            detail = self._known_tool(detail or "")
        tracing.stopped(outcome.status, outcome.reason, detail, outcome.usage)

    def _known_tool(self, name: str) -> str | None:
        tool = self._executor.registry.get(name)
        return tool.name if tool else None

    async def _steps(self, run: _Run) -> _Stop | None:
        """Returns why the run stopped, or None once the model has answered."""
        cancelled = run.cancel.is_set()
        for recorded in run.progress.responses:
            if _has_open_calls(run.progress, recorded):
                with tracing.step(recorded.step_no, replayed=True):
                    finished, stop = await self._finish_step(run, recorded)
            else:
                finished, stop = await self._finish_step(run, recorded)
            if finished and stop is None and await self._goes_on(run, recorded):
                continue
            if finished:  # e.g. only the final status was missing
                return _CANCELLED if cancelled else stop
        restarted = run.progress.partial_text
        while True:
            if stop := run.stop_before_step():
                return stop
            step_no = run.usage.steps + 1
            with tracing.step(step_no, replayed=False):
                if restarted:  # this step streams again from the beginning
                    await run.emit(TextReset(step_no=step_no, attempt=2))
                    restarted = False
                answered = await self._ask_model(run, step_no)
                if isinstance(answered, _Stop):
                    return answered
                finished, stop = await self._finish_step(run, answered)
                if finished and (stop or not await self._goes_on(run, answered)):
                    return stop

    async def _ask_model(self, run: _Run, step_no: int) -> ModelResponseRecorded | _Stop:
        """Returns the response once it is stored."""
        if stop := await self._make_room(run, step_no):
            return stop
        answered = await self._answer(run, step_no)
        if isinstance(answered, _Stop) and answered.detail == ModelErrorKind.CONTEXT_TOO_LONG:
            # Our estimate or our limit was wrong. Once more with less.
            if stop := await self._make_room(run, step_no, forced=True):
                return stop
            answered = await self._answer(run, step_no)
            if isinstance(answered, _Stop) and answered.detail == ModelErrorKind.CONTEXT_TOO_LONG:
                return _OVERFLOW
        return answered

    async def _make_room(self, run: _Run, step_no: int, *, forced: bool = False) -> _Stop | None:
        """Compact the context if it is due. Returns why the run cannot go on."""
        before = run.context.tokens
        if before < run.compact_at and not forced:
            return None
        run.no_summary = False
        for keep in KEEP[-1:] if forced else KEEP:
            if stop := await self._compact(run, step_no, keep, forced=forced):
                return stop
            if run.context.tokens < self._limits.max_tokens:
                break
        left = run.context.tokens
        if run.context.memory and (left >= self._limits.max_tokens or (forced and left >= before)):
            # It is only there to help.
            run.context = replace(run.context, memory="")
            left = run.context.tokens
        if left >= self._limits.max_tokens or (forced and left >= before):
            return _OVERFLOW
        run.compact_at = self._limits.next_check(left)
        return run.stop_before_step()  # the summary has used some of the budget

    async def _compact(self, run: _Run, step_no: int, keep: int, *, forced: bool) -> _Stop | None:
        """One attempt. If it achieves nothing, everything stays as it is."""
        before = run.context
        with tracing.compaction():
            older = before.older_than(keep)
            made = before.clear(older)
            due = forced or made.tokens >= self._limits.enough
            if older and due and not run.no_summary:
                summarized = await self._summarize(run, made, older)
                if isinstance(summarized, _Stop):
                    return summarized
                made = summarized or made
            if made.tokens >= before.tokens:
                tracing.compacted(done=False, tokens_before=before.tokens)
                return None
            event = ContextCompacted(
                step_no=step_no,
                summarized_messages=len(before.entries) - len(made.entries),
                cleared_results=max(0, made.cleared_results - before.cleared_results),
                tokens_before=before.tokens,
                tokens_after=made.tokens,
                run_usage=run.current_usage(),
            )
            await run.emit.compacted(event, made.compacted)
            run.context = made
            tracing.compacted(
                done=True,
                tokens_before=event.tokens_before,
                tokens_after=event.tokens_after,
                summarized=event.summarized_messages,
                cleared=event.cleared_results,
            )
        logger.info(
            "context compacted from about %d to %d tokens: %d messages summarized, "
            "%d tool results cleared",
            event.tokens_before,
            event.tokens_after,
            event.summarized_messages,
            event.cleared_results,
        )
        return None

    async def _summarize(
        self, run: _Run, context: Context, older: Sequence[Entry]
    ) -> Context | _Stop | None:
        """None if there is no summary: then nothing may be left out."""
        covered = tuple(entry.message for entry in older)
        asked = asyncio.create_task(self._hooks.pre_compact(Compaction(run.run_id, covered)))
        await self._wait(run, asked)  # they may call a model, which takes a while
        if stop := run.stop_before_step():
            return stop
        if not asked.cancelled() and isinstance(asked.exception(), QuotaExceeded):
            return self._out_of_tokens()  # the answer needs even more of them
        if asked.cancelled() or asked.result():
            logger.warning("a PreCompact hook did not allow the compaction, or failed")
            run.no_summary = True  # it would say the same to the next attempt at once
            return None
        request = replace(
            summary_request(context.compacted, older, self._limits),
            payer=Payer(run.user_id, CallPurpose.COMPACTION, run.run_id, self._share),
        )
        with tracing.model_call(self._gateway.provider_name, self._gateway.model):
            response = await self._complete(run, request, None)
            if isinstance(response, _Stop):
                tracing.model_gave_no_answer(response.reason, response.detail)
                if response.reason is StopReason.MODEL_ERROR:
                    logger.warning("no summary: %s", response.detail)
                    return None
                return response
            self._trace_answer(response)
        text = storable(response.content).strip()
        if response.tool_calls or not usable_text(
            text, response.finish_reason, self._limits.summary_tokens
        ):
            logger.warning("the summary cannot be used")
            return None
        made = context.cover(older, text, new_id())
        return made if made.tokens < context.tokens else None

    async def _answer(self, run: _Run, step_no: int) -> ModelResponseRecorded | _Stop:
        with tracing.model_call(self._gateway.provider_name, self._gateway.model):
            response = await self._call_model(run, step_no)
            if isinstance(response, _Stop):
                tracing.model_gave_no_answer(response.reason, response.detail)
                return response
            self._trace_answer(response)
        run.usage = run.usage.add(steps=1)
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
        return recorded

    def _cost(self, tokens: TokenUsage) -> Decimal | None:
        return self._pricing.cost(tokens) if self._pricing else None

    def _trace_answer(self, response: ModelResponse) -> None:
        tracing.model_answered(
            usage=response.usage,
            finish_reason=response.finish_reason,
            cost_usd=self._cost(response.usage),
        )

    async def _goes_on(self, run: _Run, answered: ModelResponseRecorded) -> bool:
        """The model has answered. Let the Stop hooks decide whether that is enough.

        They are not asked if the run could not go on anyway: then the answer stands.
        """
        text = run.progress.continued.get(answered.step_no)
        if text is None:
            if run.continuations >= MAX_CONTINUATIONS or run.stop_before_step():
                return False
            wanted = await self._hooks.stop(
                Stopping(run.run_id, answered.content, run.continuations)
            )
            if wanted is None:
                return False
            text = storable(wanted)
            await run.emit(
                RunContinued(step_no=answered.step_no, message=text, run_usage=run.current_usage())
            )
            tracing.continued(answered.step_no)
        run.continuations += 1
        run.add(continue_message(text), answered.step_no)
        return True

    async def _finish_step(
        self, run: _Run, response: ModelResponseRecorded
    ) -> tuple[bool, _Stop | None]:
        """Do what a stored response asks for. Returns whether the run is over, and why."""
        calls = response.tool_calls
        if response.content or calls:
            run.add(AssistantMessage(content=response.content, tool_calls=calls), response.step_no)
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

        request = ModelRequest(
            run.context.messages,
            self._executor.registry.definitions(),
            payer=Payer(run.user_id, CallPurpose.ANSWER, run.run_id, self._share),
        )
        return await self._complete(run, request, forward)

    async def _complete(
        self,
        run: _Run,
        request: ModelRequest,
        forward: Callable[[GatewayEvent], Awaitable[None]] | None,
    ) -> ModelResponse | _Stop:
        """One model call within the limits of the run. What it takes counts for the run, also if
        there is no answer."""

        def spend(taken: TokenUsage) -> BudgetUsage:
            return run.usage.add(tokens=taken, cost_usd=self._cost(taken) or Decimal(0))

        if self._strict:
            within = self._within_budget(run, request)
            if isinstance(within, _Stop):
                return within
            request = within

        def too_much(taken: TokenUsage) -> bool:
            """For another try of the same request."""
            usage = spend(taken)
            if self._strict:
                room, _ = self._room(run, usage, request)
                if room < (request.max_output_tokens or 0):
                    return True
            return run.stop_before_step(usage) is not None

        spent = Spent(too_much=too_much)
        call = asyncio.create_task(self._gateway.complete(request, forward, spent))
        interrupted = await self._wait(run, call)
        run.usage = spend(spent.usage)
        # Being interrupted explains any model error that arrives while shutting down.
        if interrupted and (
            call.cancelled()
            or isinstance(call.exception(), (ModelProviderError, IncompleteResponse, BudgetSpent))
        ):
            return _CANCELLED if run.cancel.is_set() else _over_budget(BudgetLimit.WALL_TIME)
        try:
            return call.result()
        except ModelProviderError as error:
            # Provider messages can quote request details, so only the kind is reported.
            kind = error.kind.value
            logger.warning("model call failed (run %s): %s", run.run_id, kind)
            return _Stop(RunStatus.FAILED, StopReason.MODEL_ERROR, kind)
        except QuotaExceeded:
            return self._out_of_tokens()
        except BudgetSpent:
            stop = run.stop_before_step()
            assert stop or self._strict  # what is used never gets less
            return stop or _over_budget(self._room(run, run.usage, request)[1])
        except IncompleteResponse:
            return _Stop(RunStatus.FAILED, StopReason.MODEL_ERROR, "incomplete_response")

    def _within_budget(self, run: _Run, request: ModelRequest) -> ModelRequest | _Stop:
        """The request with an answer no longer than what is left allows, by an estimate. If there
        is probably no room for another one after it, it gets no tools: then the model answers
        with what it has."""
        if request.tools:
            room, _ = self._room(run, run.usage, request)
            if room < 2 * self._gateway.expected(request).input_tokens or room < _LEAST_ANSWER:
                request = replace(request, tools=[])  # which are a part of the input too
        room, limit = self._room(run, run.usage, request)
        if room < _LEAST_ANSWER:
            return _over_budget(limit)
        longest = request.max_output_tokens or _LONGEST_ANSWER
        return replace(request, max_output_tokens=min(room, longest))

    def _room(
        self, run: _Run, usage: BudgetUsage, request: ModelRequest
    ) -> tuple[int, BudgetLimit]:
        """How many tokens the answer may have, and which limit says so. Negative if not even the
        question fits."""
        asked = TokenUsage(input_tokens=self._gateway.expected(request).input_tokens)
        room, limit = run.budget.max_total_tokens - usage.tokens.total - asked.total, "tokens"
        if self._pricing:
            money = run.budget.max_cost_usd - usage.cost_usd - self._pricing.cost(asked)
            price = self._pricing.usd_per_million_output
            payable = int(money * 1_000_000 / price) if price else (room if money > 0 else -1)
            if payable < room:
                room, limit = payable, "cost"
        return room, BudgetLimit(limit)

    async def _wait(self, run: _Run, task: asyncio.Task[Any]) -> bool:
        """Until it is done, or the user cancels the run, or its time is up. Then the task is
        cancelled, and this returns True."""
        remaining = run.budget.max_wall_seconds - run.current_usage().wall_seconds
        cancelled = asyncio.create_task(run.cancel.wait())
        try:
            await asyncio.wait(
                {task, cancelled},
                timeout=max(0.0, remaining),
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            interrupted = not task.done()
            task.cancel()
            cancelled.cancel()
            await asyncio.wait({task, cancelled})
        return interrupted

    async def _run_tools(
        self, run: _Run, step_no: int, calls: tuple[ToolCall, ...], stop: _Stop | None
    ) -> _Stop | None:
        """Answer every call. With ``stop`` already set, none of them is executed.

        If a call needs an approval, or is handed over to another agent, it and the ones after
        it stay as they are. What comes after an agent was asked for without its result, so
        nothing of that may change anything.
        """
        agent: str | None = None
        for index, call in enumerate(calls):
            known = run.progress.calls.get((step_no, index))
            before, tool_ = agent, self._executor.registry.get(call.name)
            if call.name in self._agents:
                agent = call.name
            if known and known.status in _FINISHED:
                assert known.result is not None  # the journal stores both together
                if known.result.error_code != ToolErrorCode.NOT_EXECUTED:
                    run.count_repeat(call)
                stop = _add_result(run, step_no, index, call, known.result, stop)
                continue
            writes = tool_ is not None and tool_.side_effect is not SideEffect.NONE
            if before and writes and stop is None and not (known and known.attempts):
                result = _refused(
                    call,
                    ToolErrorCode.NOT_EXECUTED,
                    f"Not executed: you asked for it before you had the result of {before}. Read "
                    "that first, and call this again if it is still right.",
                )
                _add_result(run, step_no, index, call, result, None)
                await run.emit(_update(run, step_no, index, call, _status(result), result))
                continue
            tool = self._known_tool(call.name)
            with tracing.tool_call(tool, invocation_id(run.run_id, step_no, index)):
                stop = await self._answer_call(run, step_no, index, call, known, stop)
            if stop and stop.status in {RunStatus.PAUSED, RunStatus.WAITING}:
                return stop
        return stop

    async def _answer_call(
        self,
        run: _Run,
        step_no: int,
        index: int,
        call: ToolCall,
        known: RecordedCall | None,
        stop: _Stop | None,
    ) -> _Stop | None:
        """Execute or refuse one call that has no result yet. Returns why the run stops."""
        run.tool_ran = False
        starts = known.attempts if known else 0
        if known and known.status is InvocationStatus.WAITING:
            raise RuntimeError(f"{call.name} still works, so the run cannot go on")
        if known and known.attempts:
            if stop is None and run.cancel.is_set():
                stop = _CANCELLED  # cancelling wins over an unknown outcome here
            elif stop is None and known.status is InvocationStatus.PENDING:
                stop = run.stop_before_step()  # the user has already been asked
            result, stop = await self._run_again(run, step_no, index, call, known, stop)
        else:
            stop = stop or run.stop_before_tool()
            if stop is None and known and known.status is InvocationStatus.AWAITING_APPROVAL:
                raise RuntimeError(f"{call.name} still needs approval, so the run cannot go on")
            if stop is None and run.count_repeat(call) > self._repeats.stop_after:
                stop = _Stop(RunStatus.FAILED, StopReason.REPEATED_CALLS, call.name)
            if stop is None and run.streak <= self._repeats.refuse_after:
                admitted = await self._admit(run, step_no, index, call)
                if isinstance(admitted, _Stop):
                    stop = admitted
                    if stop.status is RunStatus.PAUSED:
                        waiting = InvocationStatus.AWAITING_APPROVAL
                        tracing.tool_stopped(waiting, ran=False, starts=starts)
                        return stop
                    if stop.status is RunStatus.WAITING:
                        tracing.tool_stopped(InvocationStatus.WAITING, ran=False, starts=1)
                        return stop
                else:
                    result = admitted or await self._execute(run, step_no, index, call)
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

        stop = _add_result(run, step_no, index, call, result, stop)
        update = _update(run, step_no, index, call, _status(result), result)
        use = _use(run, step_no, index, call)
        if stop is None:
            await run.emit(update)
        else:
            run.closing.append(update)
        tracing.tool_stopped(
            update.status,
            ran=run.tool_ran,
            starts=starts + run.tool_ran,
            error_code=result.error_code,
        )
        if run.tool_ran and stop is None:
            await self._hooks.post_tool_use(use, result)
        elif run.tool_ran:
            run.unwatched.append((use, result))
        return stop

    async def _admit(
        self, run: _Run, step_no: int, index: int, call: ToolCall, *, again: bool = False
    ) -> ToolResult | _Stop | None:
        """Everything that decides whether a call may run. None: execute it now.

        ``again``: it was started before, so it counts as a tool call already, and the
        run does not pause for it.
        """
        before = run.usage
        if not again:
            run.usage = before.add(tool_calls=1)
        if error := self._executor.check(call):
            return error
        if objection := await self._hooks.pre_tool_use(_use(run, step_no, index, call)):
            return _denied(call, objection)
        running = _update(run, step_no, index, call, InvocationStatus.RUNNING)
        run.usage = before
        # The hooks may have taken a while.
        if stop := run.stop_before_step() if again else run.stop_before_tool():
            return stop
        waiting = _update(run, step_no, index, call, InvocationStatus.AWAITING_APPROVAL)
        asks = self._asks and not again
        started = await run.emit.start_call(call, running, waiting if asks else None)
        match started.start:
            case Start.PAUSED:
                return _Stop(RunStatus.PAUSED, StopReason.APPROVAL_NEEDED, call.name)
            case Start.CANCELLED:
                return _CANCELLED
        if not again:
            run.usage = before.add(tool_calls=1)
        if started.start is Start.HANDED_OVER:
            return _Stop(RunStatus.WAITING, StopReason.AGENT_WORKING, call.name)
        return None if started.start is Start.STARTED else _denied(call, started.message)

    async def _execute(self, run: _Run, step_no: int, index: int, call: ToolCall) -> ToolResult:
        run.tool_ran = True
        ctx = ToolContext(run.user_id, run.run_id, invocation_id(run.run_id, step_no, index))
        return await self._executor.execute(call, ctx)

    async def _run_again(
        self,
        run: _Run,
        step_no: int,
        index: int,
        call: ToolCall,
        known: RecordedCall,
        stop: _Stop | None,
    ) -> tuple[ToolResult, _Stop | None]:
        """Deal with a call that was started before and has no result.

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
                message = "The process stopped while the tool was running. "
                message += "It may already have taken effect."
                return _refused(call, ToolErrorCode.OUTCOME_UNKNOWN, message), stop
        over = stop or run.stop_before_step()
        why = ""
        if over is None and tool and (chosen or known.attempts <= tool.max_reruns):
            admitted = await self._admit(run, step_no, index, call, again=True)
            if isinstance(admitted, _Stop):
                stop = admitted if admitted is _CANCELLED else stop
            elif admitted:
                why = f" {admitted.content}"
            else:
                result = await self._execute(run, step_no, index, call)
                certain = {ToolErrorCode.TOOL_FAILED, ToolErrorCode.UNAVAILABLE}
                if result.error_code in certain and not harmless:
                    # It vouches for this attempt only.
                    note = " An earlier attempt may already have taken effect."
                    result = result.model_copy(update={"content": result.content + note})
                return result, stop
        message = f"The tool was started {known.attempts} time(s) without a known result"
        message += f" and was not run again.{why}"
        if harmless:
            return _refused(call, ToolErrorCode.INTERRUPTED, message), stop
        message += " It may already have taken effect. Check before calling it again."
        code = ToolErrorCode.OUTCOME_UNKNOWN if chosen else ToolErrorCode.INTERRUPTED
        return _refused(call, code, message), stop


def _has_open_calls(progress: Progress, response: ModelResponseRecorded) -> bool:
    """Whether there is anything left to do for a stored response."""
    calls = (
        progress.calls.get((response.step_no, index)) for index in range(len(response.tool_calls))
    )
    return any(call is None or call.status not in _FINISHED for call in calls)


def _add_result(
    run: _Run,
    step_no: int,
    index: int,
    call: ToolCall,
    result: ToolResult,
    stop: _Stop | None,
) -> _Stop | None:
    run.add(result.to_message(), step_no, index)
    if stop is None and result.error_code == ToolErrorCode.OUTCOME_UNKNOWN:
        return _Stop(RunStatus.NEEDS_ATTENTION, StopReason.OUTCOME_UNKNOWN, call.name)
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


def _denied(call: ToolCall, message: str) -> ToolResult:
    return ToolResult(call_id=call.id, name=call.name, status="denied", content=storable(message))


def _use(run: _Run, step_no: int, index: int, call: ToolCall) -> ToolUse:
    return ToolUse(run.run_id, invocation_id(run.run_id, step_no, index), call)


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
