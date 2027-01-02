from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Sequence
from dataclasses import dataclass, field, replace
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid4

import pytest

from polaris.context.builder import Compacted
from polaris.context.tokens import estimate_message
from polaris.core.budget import Budget, BudgetUsage, Pricing, TokenUsage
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
from polaris.core.loop import (
    AgentLoop,
    Progress,
    RecordedCall,
    RepeatPolicy,
    RunOutcome,
    Start,
    Started,
    StopReason,
    invocation_id,
)
from polaris.core.messages import AssistantMessage, Message, ToolMessage, ToolResult, UserMessage
from polaris.core.messages import ToolCall as DomainCall
from polaris.core.messages import ToolCall as ToolCallMessage
from polaris.ext.hooks import Block, Continue, Hooks, Stopping, ToolUse
from polaris.model.gateway import ModelGateway
from polaris.model.mock import Delay, EmitUsage, Fail, MockProvider, Text, ToolCall, Turn
from polaris.model.provider import ModelProvider
from polaris.model.types import (
    Finish,
    ModelErrorKind,
    ModelEvent,
    ModelProviderError,
    ModelRequest,
    ToolCallComplete,
)
from polaris.model.types import TextDelta as ModelText
from polaris.tools.executor import ToolError, ToolExecutor, ToolUnavailable
from polaris.tools.registry import SideEffect, Tool, ToolArgs, ToolContext, ToolRegistry

RUN_ID = UUID(int=7)
QUESTION = UserMessage(content="hi")


class Args(ToolArgs):
    q: str = ""


class RawProvider:
    """Plays exact provider events, for responses MockProvider cannot script."""

    def __init__(self, *turns: Sequence[ModelEvent]):
        self._turns = iter(turns)

    async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelEvent, None]:
        for event in next(self._turns):
            yield event


class Sink:
    """Records everything. Whether a call may start is up to ``Harness.starts``."""

    def __init__(self, harness: Harness):
        self._harness = harness

    async def __call__(self, *payloads: EventPayload) -> None:
        await self._harness.record(*payloads)

    async def start_call(
        self,
        call: ToolCallMessage,
        running: ToolInvocationUpdated,
        waiting: ToolInvocationUpdated | None,
    ) -> Started:
        started = self._harness.starts.get(call.name, Started(Start.STARTED))
        if started.start is Start.STARTED:
            await self._harness.record(running)
        if started.start is Start.PAUSED:
            assert waiting
            await self._harness.record(waiting)
        if started.start is Start.HANDED_OVER:
            await self._harness.record(running.model_copy(update={"status": S.WAITING}))
        return started

    async def compacted(self, event: ContextCompacted, compacted: Compacted) -> None:
        await self._harness.record(event)
        self._harness.stored.append(compacted)


@dataclass
class Harness:
    """Runs the loop with a ``look`` tool and records everything in one timeline."""

    cancel: asyncio.Event = field(default_factory=asyncio.Event)
    now: float = 0.0
    tool_seconds: float = 0.0  # how far a tool call moves the fake clock
    cancel_in_tool: bool = False
    timeline: list[EventPayload | str] = field(default_factory=list)
    stored: list[Compacted] = field(default_factory=list)
    contexts: list[ToolContext] = field(default_factory=list)

    starts: dict[str, Started] = field(default_factory=dict)  # by tool name; STARTED if missing
    hooks: Hooks = field(default_factory=Hooks)

    async def record(self, *payloads: EventPayload) -> None:
        self.timeline.extend(payloads)

    @property
    def emit(self) -> Sink:
        return Sink(self)

    async def look(self, args: Args, ctx: ToolContext) -> str:
        self.timeline.append(f"ran {args.q}")
        self.contexts.append(ctx)
        self.now += self.tool_seconds
        if self.cancel_in_tool:
            self.cancel.set()
            await asyncio.sleep(0.01)  # a real await, where an interruption would land
        return f"saw {args.q}"

    async def crash(self, args: Args, ctx: ToolContext) -> str:
        if self.cancel_in_tool:
            self.cancel.set()
        raise RuntimeError("connection lost after sending")

    async def run(
        self,
        turns: Sequence[Turn] | ModelProvider,
        *,
        budget: Budget | None = None,
        pricing: Pricing | None = None,
        repeats: RepeatPolicy | None = None,
        history: Sequence[Message] = (QUESTION,),
        run_id: UUID = RUN_ID,
        progress: Progress | None = None,
    ) -> RunOutcome:
        async def no_sleep(seconds: float) -> None:
            pass

        provider = MockProvider(turns) if isinstance(turns, Sequence) else turns
        registry = ToolRegistry(
            [
                Tool("look", "Look.", Args, self.look, side_effect=SideEffect.NONE),
                Tool("send", "Send.", Args, self.crash),
            ]
        )
        loop = AgentLoop(
            ModelGateway(provider, sleep=no_sleep),
            ToolExecutor(registry),
            pricing=pricing,
            repeats=repeats,
            hooks=self.hooks,
            clock=lambda: self.now,
        )
        outcome = await loop.run(
            run_id,
            history,
            user_id="u",
            budget=budget or Budget(),
            emit=self.emit,
            cancel=self.cancel,
            progress=progress,
        )
        self.check_invariants(outcome, history)
        return outcome

    def check_invariants(self, outcome: RunOutcome, history: Sequence[Message]) -> None:
        """What must hold however a run ends."""
        assert outcome.messages[: len(history)] == tuple(history)
        if outcome.status is RunStatus.PAUSED:
            assert self.updates()[-1].status is InvocationStatus.AWAITING_APPROVAL
            return
        if outcome.status is RunStatus.WAITING:
            assert self.updates()[-1].status is InvocationStatus.WAITING
            return
        assert_every_call_is_answered(outcome.messages)
        assert (outcome.reason is None) == (outcome.status is RunStatus.SUCCEEDED)
        last = self.timeline[-1]
        assert isinstance(last, RunStatusChanged)
        assert (last.from_status, last.to_status) == (RunStatus.RUNNING, outcome.status)
        # Every recorded intent reaches a final state.
        final = {e.invocation_id: e.status for e in self.updates()}
        assert not {InvocationStatus.PENDING, InvocationStatus.RUNNING} & set(final.values())

    def updates(self) -> list[ToolInvocationUpdated]:
        return [e for e in self.timeline if isinstance(e, ToolInvocationUpdated)]

    @property
    def ran(self) -> list[str]:
        return [e for e in self.timeline if isinstance(e, str)]


def assert_every_call_is_answered(messages: Sequence[Message]) -> None:
    waiting: list[str] = []
    for message in messages:
        if isinstance(message, ToolMessage):
            assert waiting.pop(0) == message.tool_call_id
        else:
            assert waiting == []
            if isinstance(message, AssistantMessage):
                waiting = [call.id for call in message.tool_calls]
    assert waiting == []


def look(q: str = "x", call_id: str | None = None) -> ToolCall:
    return ToolCall("look", {"q": q}, call_id)


def tool_messages(outcome: RunOutcome) -> list[ToolMessage]:
    return [m for m in outcome.messages if isinstance(m, ToolMessage)]


def ending(outcome: RunOutcome) -> tuple[RunStatus, StopReason | None, str | None]:
    return outcome.status, outcome.reason, outcome.detail


# --- answering ---


async def test_tool_results_go_back_to_the_model_until_it_answers() -> None:
    provider = MockProvider(
        [[Text("hm"), look("a"), look("b"), EmitUsage(10, 2)], [Text("done"), EmitUsage(20, 3)]]
    )
    h = Harness()
    outcome = await h.run(provider)

    assert ending(outcome) == (RunStatus.SUCCEEDED, None, None)
    assert outcome.text == "done"
    assert h.ran == ["ran a", "ran b"]
    first, second = provider.requests
    rules, *asked = first.messages
    assert (rules.role, asked) == ("system", [QUESTION])
    assert second.messages == [rules, *outcome.messages[:-1]]
    assert [m.content for m in tool_messages(outcome)] == ["saw a", "saw b"]
    assert [t["function"]["name"] for t in first.tools] == ["look", "send"]
    assert outcome.usage.tokens == TokenUsage(input_tokens=30, output_tokens=5)
    assert (outcome.usage.steps, outcome.usage.tool_calls) == (2, 2)


async def test_response_and_intents_are_recorded_before_any_tool_runs() -> None:
    h = Harness()
    await h.run([[look("a"), look("b")], [Text("done")]])

    def label(event: EventPayload | str) -> str:
        if isinstance(event, ToolInvocationUpdated):
            return f"{event.call_index}:{event.status}"
        return event if isinstance(event, str) else event.type

    assert [label(e) for e in h.timeline] == [
        "model_response",
        "0:pending",
        "1:pending",
        "0:running",
        "ran a",
        "0:succeeded",
        "1:running",
        "ran b",
        "1:succeeded",
        "text_delta",
        "model_response",
        "run_status_changed",
    ]


async def test_response_and_its_intents_reach_the_sink_together() -> None:
    batches: list[list[str]] = []

    class Recording(Harness):
        async def record(self, *payloads: EventPayload) -> None:
            batches.append([p.type for p in payloads])
            await super().record(*payloads)

    await Recording().run([[look()], [Text("done")]])
    assert batches[0] == ["model_response", "tool_invocation"]


async def test_no_tool_runs_if_the_response_could_not_be_recorded() -> None:
    class Failing(Harness):
        async def record(self, *payloads: EventPayload) -> None:
            raise OSError("database is down")

    h = Failing()
    with pytest.raises(OSError):
        await h.run([[look()]])
    assert h.ran == []


async def test_invocation_ids_are_stable_and_distinct() -> None:
    h = Harness()
    await h.run([[look("a"), look("b")], [look("a")], [Text("done")]])

    ids = [ctx.invocation_id for ctx in h.contexts]
    assert ids == [invocation_id(RUN_ID, *at) for at in ((1, 0), (1, 1), (2, 0))]
    assert len({*ids, invocation_id(UUID(int=8), 1, 0)}) == 4
    # Stored ids depend on this value: it may never change.
    assert ids[0] == UUID("d694dced-953c-5d6b-904f-9e0535d5e308")
    assert {e.invocation_id for e in h.updates()} == set(ids)


async def test_a_retried_stream_resets_the_text() -> None:
    h = Harness()
    outcome = await h.run(
        [[Text("half"), Fail(ModelErrorKind.STREAM_INTERRUPTED)], [Text("whole")]]
    )
    assert outcome.text == "whole"
    assert h.timeline[:3] == [
        TextDelta(step_no=1, text="half"),
        TextReset(step_no=1, attempt=2),
        TextDelta(step_no=1, text="whole"),
    ]
    assert outcome.usage.steps == 1


async def test_bad_tool_calls_are_answered_and_the_run_goes_on() -> None:
    h = Harness()
    outcome = await h.run([[ToolCall("nope"), ToolCall("look", {"z": 1})], [Text("ok")]])
    assert outcome.status is RunStatus.SUCCEEDED
    assert [m.is_error for m in tool_messages(outcome)] == [True, True]
    assert h.updates()[-1].status is InvocationStatus.FAILED


# --- budget ---


@pytest.mark.parametrize(
    ("budget", "detail"),
    [
        (Budget(max_steps=1), "steps"),
        (Budget(max_total_tokens=100), "tokens"),
        (Budget(max_cost_usd=Decimal("0.0001")), "cost"),
    ],
)
async def test_used_up_budget_fails_the_run_before_its_tools(budget: Budget, detail: str) -> None:
    h = Harness()
    pricing = Pricing(usd_per_million_input=Decimal(1), usd_per_million_output=Decimal(1))
    outcome = await h.run([[look(), EmitUsage(90, 10)]], budget=budget, pricing=pricing)

    assert ending(outcome) == (RunStatus.FAILED, StopReason.BUDGET, detail)
    assert h.timeline[-1] == RunStatusChanged(
        from_status=RunStatus.RUNNING,
        to_status=RunStatus.FAILED,
        reason=f"budget:{detail}",
        run_usage=outcome.usage,
    )
    assert h.ran == []
    assert "Not executed" in tool_messages(outcome)[0].content
    assert outcome.usage.tool_calls == 0
    assert outcome.usage.cost_usd == Decimal("0.0001")


async def test_an_answer_that_uses_up_the_budget_still_counts() -> None:
    outcome = await Harness().run(
        [[Text("done"), EmitUsage(90, 10)]], budget=Budget(max_steps=1, max_total_tokens=100)
    )
    assert outcome.status is RunStatus.SUCCEEDED


async def test_after_the_last_allowed_tool_call_the_model_may_still_answer() -> None:
    outcome = await Harness().run([[look()], [Text("done")]], budget=Budget(max_tool_calls=1))
    assert (outcome.status, outcome.text) == (RunStatus.SUCCEEDED, "done")


async def test_tool_calls_beyond_the_limit_are_not_run() -> None:
    h = Harness()
    outcome = await h.run([[look("a"), look("b")]], budget=Budget(max_tool_calls=1))
    assert ending(outcome) == (RunStatus.FAILED, StopReason.BUDGET, "tool_calls")
    assert h.ran == ["ran a"]


async def test_time_spent_in_a_tool_counts_against_the_wall_time() -> None:
    h = Harness(tool_seconds=60)
    outcome = await h.run([[look("a"), look("b")]], budget=Budget(max_wall_seconds=60))
    assert ending(outcome) == (RunStatus.FAILED, StopReason.BUDGET, "wall_time")
    assert h.ran == ["ran a"]
    assert outcome.usage.wall_seconds == 60


async def test_wall_time_interrupts_a_slow_model_call() -> None:
    async with asyncio.timeout(5):
        outcome = await Harness().run(
            [[Text("a"), Delay(60)]], budget=Budget(max_wall_seconds=0.05)
        )
    assert ending(outcome) == (RunStatus.FAILED, StopReason.BUDGET, "wall_time")


# --- cancellation ---


async def test_cancelled_before_the_first_step() -> None:
    provider = MockProvider([])
    h = Harness()
    h.cancel.set()
    outcome = await h.run(provider)
    assert ending(outcome) == (RunStatus.CANCELLED, StopReason.CANCELLED, None)
    assert provider.requests == []


async def test_cancel_interrupts_a_model_call() -> None:
    class CancelOnText(Harness):
        async def record(self, *payloads: EventPayload) -> None:
            await super().record(*payloads)
            if isinstance(payloads[0], TextDelta):
                self.cancel.set()

    h = CancelOnText()
    async with asyncio.timeout(5):
        outcome = await h.run([[Text("a"), Delay(60), look()]])
    assert outcome.status is RunStatus.CANCELLED
    assert outcome.usage.tokens.total > 0  # the model has read the question
    assert outcome.messages == (QUESTION,)
    assert h.ran == []


async def test_cancel_lets_the_running_tool_finish_and_starts_no_other() -> None:
    h = Harness(cancel_in_tool=True)
    outcome = await h.run([[look("a"), look("b")]])
    assert outcome.status is RunStatus.CANCELLED
    assert h.ran == ["ran a"]
    first, second = tool_messages(outcome)
    assert (first.content, first.is_error) == ("saw a", False)
    assert "Not executed" in second.content


@pytest.mark.parametrize("turn", [[Text("a"), Delay(60)], [look()]])
async def test_task_cancellation_propagates_without_a_final_status(turn: Turn) -> None:
    started = asyncio.Event()

    class Hanging(Harness):
        async def record(self, *payloads: EventPayload) -> None:
            await super().record(*payloads)
            if isinstance(payloads[0], TextDelta):
                started.set()

        async def look(self, args: Args, ctx: ToolContext) -> str:
            started.set()
            await asyncio.sleep(60)
            return ""

    h = Hanging()
    before = asyncio.all_tasks()
    task = asyncio.create_task(h.run([turn]))
    async with asyncio.timeout(5):
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert not any(isinstance(e, RunStatusChanged) for e in h.timeline)
    assert asyncio.all_tasks() == before  # no model call is left running


# --- repeated calls ---


async def test_repeats_are_refused_first_and_then_end_the_run() -> None:
    h = Harness()
    provider = MockProvider([[look()]] * 6)
    outcome = await h.run(provider)

    assert ending(outcome) == (RunStatus.FAILED, StopReason.REPEATED_CALLS, "look")
    assert h.ran == ["ran x"] * 3
    codes = [e.result.error_code for e in h.updates() if e.result]
    assert codes == [None] * 3 + ["repeated_call"] * 2 + ["not_executed"]
    assert provider.remaining_turns == 0


async def test_the_model_can_recover_after_a_refused_repeat() -> None:
    h = Harness()
    outcome = await h.run(
        [[look(), look(), look()], [look("y")], [look()], [Text("done")]],
        repeats=RepeatPolicy(refuse_after=2, stop_after=3),
    )
    assert outcome.status is RunStatus.SUCCEEDED
    assert h.ran == ["ran x", "ran x", "ran y", "ran x"]


async def test_argument_order_does_not_hide_a_repeat() -> None:
    def call(arguments: dict[str, Any]) -> ToolCall:
        return ToolCall("nope", arguments)

    h = Harness()
    await h.run(
        [[call({"a": 1, "b": 2}), call({"b": 2, "a": 1})], [Text("done")]],
        repeats=RepeatPolicy(refuse_after=1, stop_after=2),
    )
    assert [e.result.error_code for e in h.updates() if e.result] == [
        "unknown_tool",
        "repeated_call",
    ]


def test_repeat_policy_rejects_impossible_limits() -> None:
    with pytest.raises(ValueError):
        RepeatPolicy(refuse_after=3, stop_after=2)


# --- other endings ---


async def test_an_unknown_side_effect_needs_attention() -> None:
    h = Harness()
    outcome = await h.run([[ToolCall("send"), look()]])
    assert ending(outcome) == (RunStatus.NEEDS_ATTENTION, StopReason.OUTCOME_UNKNOWN, "send")
    assert h.ran == []
    final = {e.call_index: e.status for e in h.updates()}
    assert final == {0: InvocationStatus.UNKNOWN, 1: InvocationStatus.FAILED}


async def test_model_errors_end_the_run_after_the_gateway_gives_up() -> None:
    outcome = await Harness().run([[Fail(ModelErrorKind.RETRYABLE, "secret")]] * 3)
    assert ending(outcome) == (RunStatus.FAILED, StopReason.MODEL_ERROR, "retryable")


async def test_what_failed_attempts_took_counts_for_the_run() -> None:
    """Also if there is no answer in the end, and by an estimate if the model does not say it."""
    asked = estimate_message(QUESTION)
    broken: Turn = [EmitUsage(1_000, 100), Fail(ModelErrorKind.STREAM_INTERRUPTED)]
    unknown: Turn = [Text("你好"), Fail(ModelErrorKind.STREAM_INTERRUPTED)]
    pricing = Pricing(usd_per_million_input=Decimal(1), usd_per_million_output=Decimal(10))

    outcome = await Harness().run([broken, broken, [Text("ok"), EmitUsage(1_000, 100)]])
    assert outcome.usage.tokens == TokenUsage(input_tokens=3_000, output_tokens=300)
    assert outcome.usage.steps == 1

    h = Harness()
    outcome = await h.run([broken, broken, unknown], pricing=pricing)
    assert ending(outcome)[1] is StopReason.MODEL_ERROR
    assert outcome.usage.tokens.output_tokens == 202
    assert outcome.usage.tokens.input_tokens >= 2_000 + asked
    assert outcome.usage.cost_usd == pricing.cost(outcome.usage.tokens)
    last = h.timeline[-1]
    assert isinstance(last, RunStatusChanged) and last.run_usage == outcome.usage  # it is stored


@pytest.mark.parametrize(
    ("budget", "detail", "requests"),
    [
        (Budget(max_total_tokens=1_000), "tokens", 1),
        (Budget(max_total_tokens=1_500), "tokens", 2),
        (Budget(max_cost_usd=Decimal("0.002")), "cost", 2),
        (Budget(), "", 3),
    ],
)
async def test_a_call_is_not_tried_again_without_a_budget_for_it(
    budget: Budget, detail: str, requests: int
) -> None:
    broken: Turn = [Text("a"), EmitUsage(900, 100), Fail(ModelErrorKind.STREAM_INTERRUPTED)]
    pricing = Pricing(usd_per_million_input=Decimal(1), usd_per_million_output=Decimal(1))
    provider = MockProvider([broken] * 3)
    outcome = await Harness().run(provider, budget=budget, pricing=pricing)
    assert len(provider.requests) == requests
    assert outcome.usage.tokens.total == 1_000 * requests
    if detail:
        assert ending(outcome) == (RunStatus.FAILED, StopReason.BUDGET, detail)
    else:
        assert ending(outcome)[1] is StopReason.MODEL_ERROR


async def test_a_stream_without_a_finish_is_a_model_error() -> None:
    outcome = await Harness().run(RawProvider([ModelText("a")]))
    assert ending(outcome) == (RunStatus.FAILED, StopReason.MODEL_ERROR, "incomplete_response")


@pytest.mark.parametrize(
    ("events", "reason", "detail"),
    [
        ([Finish("stop")], StopReason.EMPTY_RESPONSE, None),
        ([ModelText(" \n"), Finish("stop")], StopReason.EMPTY_RESPONSE, None),
        ([ModelText("a"), Finish("length")], StopReason.OUTPUT_TRUNCATED, None),
        ([Finish("content_filter")], StopReason.CONTENT_FILTERED, None),
        ([ModelText("a"), Finish("overloaded")], StopReason.UNEXPECTED_FINISH, "overloaded"),
    ],
)
async def test_incomplete_answers_are_never_a_success(
    events: list[ModelEvent], reason: StopReason, detail: str | None
) -> None:
    h = Harness()
    outcome = await h.run(RawProvider(events))
    assert ending(outcome) == (RunStatus.FAILED, reason, detail)
    recorded = [e for e in h.timeline if isinstance(e, ModelResponseRecorded)]
    assert [e.finish_reason for e in recorded] == [
        e.reason for e in events if isinstance(e, Finish)
    ]


async def test_empty_and_duplicate_call_ids_are_repaired() -> None:
    taken = f"call_{RUN_ID.hex[-12:]}_1_1"  # what the second call would be renamed to
    calls = [
        ToolCallComplete(i, "look", {"q": str(n)}) for n, i in enumerate(["a", "a", "", taken])
    ]
    h = Harness()
    outcome = await h.run(
        RawProvider([*calls, Finish("tool_calls")], [ModelText("ok"), Finish("stop")])
    )
    assert outcome.status is RunStatus.SUCCEEDED
    ids = [m.tool_call_id for m in tool_messages(outcome)]
    run = RUN_ID.hex[-12:]
    assert ids == ["a", f"call_{run}_1_1_", f"call_{run}_1_2", taken]
    assert [m.content for m in tool_messages(outcome)] == ["saw 0", "saw 1", "saw 2", "saw 3"]


async def test_an_interrupted_model_call_is_cleaned_up_before_the_run_returns() -> None:
    closed = False

    class SlowToClose:
        async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelEvent, None]:
            nonlocal closed
            try:
                await asyncio.sleep(60)
                yield Finish("stop")
            finally:
                await asyncio.sleep(0.01)
                closed = True

    async with asyncio.timeout(5):
        await Harness().run(SlowToClose(), budget=Budget(max_wall_seconds=0.1))
    assert closed


@pytest.mark.parametrize(
    ("result", "status"),
    [
        # The tool did its work; only its output could not be read.
        ({"status": "error", "error_code": "invalid_output"}, InvocationStatus.SUCCEEDED),
        ({"status": "denied"}, InvocationStatus.DENIED),
        ({"status": "error", "error_code": "timeout"}, InvocationStatus.FAILED),
    ],
)
async def test_tool_results_map_to_invocation_states(
    result: dict[str, Any], status: InvocationStatus
) -> None:
    class Fixed(ToolExecutor):
        async def execute(self, call: DomainCall, ctx: ToolContext) -> ToolResult:
            return ToolResult(call_id=call.id, name=call.name, content="", **result)

        def check(self, call: DomainCall) -> None:
            return None

    h = Harness()
    loop = AgentLoop(ModelGateway(MockProvider([[look()], [Text("done")]])), Fixed(ToolRegistry()))
    outcome = await loop.run(RUN_ID, [QUESTION], user_id="u", budget=Budget(), emit=h.emit)
    h.check_invariants(outcome, [QUESTION])
    assert h.updates()[-1].status is status


async def test_repaired_ids_differ_between_runs_of_one_session() -> None:
    def turns() -> RawProvider:
        return RawProvider(
            [ToolCallComplete("", "look", {}), Finish("tool_calls")],
            [ModelText("ok"), Finish("stop")],
        )

    first = await Harness().run(turns(), run_id=UUID(int=1))
    second = await Harness().run(turns(), run_id=UUID(int=2), history=first.messages)
    ids = [m.tool_call_id for m in tool_messages(second)]
    assert len(ids) == len(set(ids)) == 2


# --- incomplete responses with tool calls ---


@pytest.mark.parametrize(
    ("finish", "reason", "detail"),
    [
        ("length", StopReason.OUTPUT_TRUNCATED, None),
        ("content_filter", StopReason.CONTENT_FILTERED, None),
        ("overloaded", StopReason.UNEXPECTED_FINISH, "overloaded"),
    ],
)
async def test_calls_from_an_incomplete_response_never_run(
    finish: str, reason: StopReason, detail: str | None
) -> None:
    h = Harness()
    calls = [ToolCallComplete("a", "look", {}), ToolCallComplete("b", "look", {"q": "x"})]
    outcome = await h.run(RawProvider([ModelText("let me"), *calls, Finish(finish)]))
    assert ending(outcome) == (RunStatus.FAILED, reason, detail)
    assert h.ran == []
    assert [e.result.error_code for e in h.updates() if e.result] == ["not_executed"] * 2
    assert outcome.text == "let me"


async def test_calls_run_when_the_provider_finishes_with_stop() -> None:
    h = Harness()
    call = ToolCallComplete("a", "look", {"q": "x"})
    outcome = await h.run(RawProvider([call, Finish("stop")], [ModelText("ok"), Finish("stop")]))
    assert outcome.status is RunStatus.SUCCEEDED
    assert h.ran == ["ran x"]


# --- interrupting a model call ---


class SlowSink(Harness):
    """The first text write is still running when the run is interrupted."""

    budget_only = False  # interrupted by the deadline instead of a cancel
    written = False
    error: Exception | None = None

    async def record(self, *payloads: EventPayload) -> None:
        if isinstance(payloads[0], TextDelta):
            if not self.budget_only:
                self.cancel.set()
            await asyncio.sleep(0.3 if self.budget_only else 0.05)
            if self.error:
                raise self.error
            self.written = True
        await super().record(*payloads)


@pytest.mark.parametrize("budget_only", [False, True])
async def test_a_text_write_finishes_before_the_interruption(budget_only: bool) -> None:
    h = SlowSink()
    h.budget_only = budget_only
    limit = Budget(max_wall_seconds=0.1) if budget_only else Budget()
    outcome = await h.run([[Text("abcd", chunk_size=2)]], budget=limit)
    assert outcome.reason is (StopReason.BUDGET if budget_only else StopReason.CANCELLED)
    assert h.written
    assert [e for e in h.timeline if isinstance(e, TextDelta)] == [TextDelta(step_no=1, text="ab")]


async def test_a_write_that_fails_during_the_interruption_is_not_hidden() -> None:
    h = SlowSink()
    h.error = OSError("database is down")
    with pytest.raises(OSError):
        await h.run([[Text("a")]])


async def test_cancel_wins_over_a_model_error_raised_while_closing() -> None:
    h = Harness()

    class BadClose:
        async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelEvent, None]:
            h.cancel.set()
            try:
                await asyncio.sleep(60)
                yield Finish("stop")
            except asyncio.CancelledError:
                raise ModelProviderError(ModelErrorKind.FATAL, "closing failed") from None

    async with asyncio.timeout(5):
        outcome = await h.run(BadClose())
    assert outcome.status is RunStatus.CANCELLED


# --- stored text ---


async def test_unstorable_characters_are_replaced_before_events_and_tools() -> None:
    bad, good = "a\x00b\ud800", "a\ufffdb\ufffd"
    h = Harness()
    outcome = await h.run(
        RawProvider(
            [
                ModelText(bad),
                ToolCallComplete(bad, "look", {"q": bad}),
                ToolCallComplete("c2", "look", {}, invalid_arguments=bad),
                Finish("tool_calls"),
            ],
            [ModelText(bad), Finish("stop")],
        )
    )
    assert h.ran == [f"ran {good}"]
    assert outcome.text == good
    assert h.timeline[0] == TextDelta(step_no=1, text=good)
    recorded = next(e for e in h.timeline if isinstance(e, ModelResponseRecorded))
    assert recorded.content == good
    first, second = recorded.tool_calls
    assert (first.id, first.arguments, second.invalid_arguments) == (good, {"q": good}, good)
    for event in h.timeline:
        if not isinstance(event, str):
            assert "\\u0000" not in event.model_dump_json()


async def test_ids_that_become_equal_after_cleaning_are_repaired() -> None:
    calls = [ToolCallComplete(i, "look", {"q": i[0]}) for i in ("a\x00", "a\ud800")]
    outcome = await Harness().run(
        RawProvider([*calls, Finish("tool_calls")], [ModelText("ok"), Finish("stop")])
    )
    assert outcome.status is RunStatus.SUCCEEDED


# --- gaps found by the review ---


async def test_the_model_deadline_counts_time_already_used() -> None:
    h = Harness(tool_seconds=59.95)
    async with asyncio.timeout(5):
        outcome = await h.run([[look()], [Delay(60)]], budget=Budget(max_wall_seconds=60))
    assert ending(outcome) == (RunStatus.FAILED, StopReason.BUDGET, "wall_time")


async def test_different_tools_or_bad_arguments_are_not_repeats() -> None:
    def broken(raw: str, call_id: str) -> ToolCallComplete:
        return ToolCallComplete(call_id, "look", {}, invalid_arguments=raw)

    calls = [
        ToolCallComplete("a", "look", {}),
        ToolCallComplete("b", "other", {}),
        broken("{", "c"),
        broken("[", "d"),
    ]
    h = Harness()
    await h.run(
        RawProvider([*calls, Finish("tool_calls")], [ModelText("ok"), Finish("stop")]),
        repeats=RepeatPolicy(refuse_after=1, stop_after=1),
    )
    assert [e.result.error_code for e in h.updates() if e.result] == [
        None,
        "unknown_tool",
        "invalid_arguments",
        "invalid_arguments",
    ]


async def test_a_later_cancel_does_not_hide_an_unknown_side_effect() -> None:
    h = Harness(cancel_in_tool=True)
    outcome = await h.run([[ToolCall("send"), look()]])
    assert h.cancel.is_set()
    assert outcome.status is RunStatus.NEEDS_ATTENTION


# --- continuing an interrupted run (T1.6) ---


def recorded(*calls: DomainCall, step_no: int = 1, content: str = "") -> ModelResponseRecorded:
    return ModelResponseRecorded(
        step_no=step_no,
        content=content,
        tool_calls=calls,
        finish_reason="tool_calls" if calls else "stop",
    )


def domain_call(call_id: str = "a", name: str = "tool") -> DomainCall:
    return DomainCall(id=call_id, name=name, arguments={"q": "x"})


NONE, LOCAL, EXTERNAL = SideEffect.NONE, SideEffect.LOCAL, SideEffect.EXTERNAL


@pytest.mark.parametrize(
    ("stored", "current", "expected"),
    [
        # stored and current declaration: (side effect, retry safe); None: no such tool
        ((NONE, False), (NONE, False), "rerun"),
        ((LOCAL, True), (LOCAL, True), "rerun"),
        ((EXTERNAL, False), (EXTERNAL, False), "unknown"),
        # The declaration changed: the more cautious one counts.
        ((EXTERNAL, False), (EXTERNAL, True), "unknown"),
        ((EXTERNAL, False), (NONE, False), "unknown"),
        ((NONE, False), (EXTERNAL, False), "unknown"),
        ((LOCAL, True), (LOCAL, False), "unknown"),
        ((LOCAL, True), (NONE, False), "rerun"),
        # The tool is gone: it cannot run again, so only its first attempt matters.
        ((NONE, False), None, "error"),
        ((LOCAL, True), None, "unknown"),
        ((None, None), None, "error"),
    ],
)
async def test_an_interrupted_call_is_repeated_only_if_that_is_safe(
    stored: tuple[SideEffect | None, bool | None],
    current: tuple[SideEffect, bool] | None,
    expected: str,
) -> None:
    h = Harness()
    tools = ToolRegistry()
    if current:
        effect, retry_safe = current
        tools.register(Tool("tool", "T.", Args, h.look, side_effect=effect, retry_safe=retry_safe))
    known = RecordedCall(InvocationStatus.RUNNING, 1, stored[0], stored[1])
    loop = AgentLoop(ModelGateway(MockProvider([[Text("done")]])), ToolExecutor(tools))
    outcome = await loop.run(
        RUN_ID,
        [QUESTION],
        user_id="u",
        budget=Budget(),
        emit=h.emit,
        progress=Progress((recorded(domain_call()),), {(1, 0): known}, BudgetUsage(steps=1)),
    )
    h.check_invariants(outcome, [QUESTION])
    status = h.updates()[-1].status
    if expected == "unknown":
        assert outcome.status is RunStatus.NEEDS_ATTENTION
        assert (h.ran, status) == ([], InvocationStatus.UNKNOWN)
    else:
        assert outcome.status is RunStatus.SUCCEEDED
        assert h.ran == (["ran x"] if expected == "rerun" else [])
        assert [ctx.invocation_id for ctx in h.contexts] == [invocation_id(RUN_ID, 1, 0)] * len(
            h.ran
        )


@pytest.mark.parametrize(("attempts", "ran"), [(2, 1), (3, 0)])
async def test_reruns_are_limited(attempts: int, ran: int) -> None:
    h = Harness()
    known = RecordedCall(InvocationStatus.RUNNING, attempts, NONE, False)
    progress = Progress(
        (recorded(domain_call(name="look")),),
        {(1, 0): known},
        BudgetUsage(steps=1, tool_calls=1),
    )
    # The interrupted call has been counted: the used-up limit does not stop its rerun.
    outcome = await h.run([[Text("done")]], progress=progress, budget=Budget(max_tool_calls=1))
    assert outcome.status is RunStatus.SUCCEEDED
    assert len(h.ran) == ran
    assert outcome.usage.tool_calls == 1
    assert tool_messages(outcome)[0].is_error == (ran == 0)


def finished(content: str) -> RecordedCall:
    result = ToolResult(call_id="a", name="look", status="ok", content=content)
    return RecordedCall(InvocationStatus.SUCCEEDED, 1, NONE, False, result)


async def test_stored_work_is_reused_and_usage_goes_on() -> None:
    h = Harness()
    provider = MockProvider([[Text("done"), EmitUsage(1, 1)]])
    usage = BudgetUsage(steps=1, tokens=TokenUsage(input_tokens=5), wall_seconds=7, tool_calls=1)
    h.now = 100.0
    outcome = await h.run(
        provider,
        progress=Progress(
            (recorded(domain_call(name="look")),), {(1, 0): finished("stored")}, usage
        ),
    )
    assert (outcome.status, outcome.text, h.ran) == (RunStatus.SUCCEEDED, "done", [])
    assert [m.content for m in tool_messages(outcome)] == ["stored"]
    assert (outcome.usage.steps, outcome.usage.tokens.total) == (2, 7)
    assert (outcome.usage.wall_seconds, outcome.usage.tool_calls) == (7, 1)
    responses = [e for e in h.timeline if isinstance(e, ModelResponseRecorded)]
    assert [e.step_no for e in responses] == [2]


@pytest.mark.parametrize(
    ("response", "end"),
    [
        (recorded(content="done"), (RunStatus.SUCCEEDED, None, None)),
        (
            recorded(content="d").model_copy(update={"finish_reason": "length"}),
            (RunStatus.FAILED, StopReason.OUTPUT_TRUNCATED, None),
        ),
        (
            recorded(domain_call(name="look")).model_copy(update={"finish_reason": "length"}),
            (RunStatus.FAILED, StopReason.OUTPUT_TRUNCATED, None),
        ),
    ],
)
async def test_a_stored_last_response_only_needs_its_final_status(
    response: ModelResponseRecorded, end: tuple[Any, ...]
) -> None:
    provider = MockProvider([])
    h = Harness()
    outcome = await h.run(provider, progress=Progress((response,), {}, BudgetUsage(steps=1)))
    assert ending(outcome) == end
    assert (provider.requests, h.ran) == ([], [])


async def test_an_unknown_outcome_without_its_status_change_still_needs_attention() -> None:
    result = ToolResult(
        call_id="a", name="send", status="error", content="?", error_code="outcome_unknown"
    )
    known = RecordedCall(InvocationStatus.UNKNOWN, 1, EXTERNAL, False, result)
    h = Harness()
    response = recorded(domain_call(name="send"), domain_call("b", "look"))
    outcome = await h.run([], progress=Progress((response,), {(1, 0): known}, BudgetUsage(steps=1)))
    assert ending(outcome) == (RunStatus.NEEDS_ATTENTION, StopReason.OUTCOME_UNKNOWN, "send")
    assert h.ran == []


async def test_repeats_are_counted_across_the_interruption() -> None:
    calls = [domain_call(str(n), "look") for n in range(4)]
    h = Harness()
    done = {
        (1, n): RecordedCall(
            InvocationStatus.SUCCEEDED,
            1,
            NONE,
            False,
            ToolResult(call_id=str(n), name="look", status="ok", content=""),
        )
        for n in range(3)
    }
    await h.run([[Text("ok")]], progress=Progress((recorded(*calls),), done, BudgetUsage(steps=1)))
    [refused] = [e.result for e in h.updates() if e.result]
    assert refused.error_code == "repeated_call"
    assert h.ran == []


@pytest.mark.parametrize("partial", [True, False])
async def test_partial_text_is_reset_before_the_step_streams_again(partial: bool) -> None:
    h = Harness()
    await h.run([[Text("a")]], progress=Progress(partial_text=partial))
    resets = [e for e in h.timeline if isinstance(e, TextReset)]
    assert resets == [TextReset(step_no=1, attempt=2)] * partial
    if partial:
        assert h.timeline[0] == resets[0]


async def test_closing_calls_and_the_final_status_reach_the_sink_together() -> None:
    batches: list[list[str]] = []

    class Recording(Harness):
        async def record(self, *payloads: EventPayload) -> None:
            batches.append([p.type for p in payloads])
            await super().record(*payloads)

    await Recording().run([[ToolCall("send"), look(), look("b")]])
    assert batches[-1] == ["tool_invocation"] * 3 + ["run_status_changed"]


def retried(attempts: int = 1) -> RecordedCall:
    """The user chose to run a call with an unknown outcome again."""
    return RecordedCall(InvocationStatus.PENDING, attempts, EXTERNAL, False)


def one_call(known: RecordedCall, name: str = "send", **usage: Any) -> Progress:
    response = recorded(domain_call(name=name))
    return Progress((response,), {(1, 0): known}, BudgetUsage(steps=1, **usage))


async def test_a_retry_is_not_charged_or_stopped_by_the_tool_call_budget() -> None:
    h = Harness()
    outcome = await h.run(
        [[Text("done")]],
        progress=one_call(retried(), "look", tool_calls=1),
        budget=Budget(max_tool_calls=1),
    )
    assert (outcome.status, outcome.usage.tool_calls) == (RunStatus.SUCCEEDED, 1)
    assert len(h.ran) == 1


async def test_a_retry_that_the_time_budget_stops_stays_unknown() -> None:
    h = Harness()
    outcome = await h.run(
        [], progress=one_call(retried(), wall_seconds=99), budget=Budget(max_wall_seconds=9)
    )
    assert ending(outcome) == (RunStatus.FAILED, StopReason.BUDGET, "wall_time")
    [message] = tool_messages(outcome)
    assert "may already have taken effect" in message.content
    assert h.updates()[-1].status is InvocationStatus.UNKNOWN


async def test_a_retry_of_a_tool_that_is_gone_stays_unknown() -> None:
    h = Harness()
    outcome = await h.run([], progress=one_call(retried(), "removed"))
    assert outcome.status is RunStatus.NEEDS_ATTENTION
    assert "may already have taken effect" in tool_messages(outcome)[0].content


async def test_a_call_awaiting_approval_is_never_executed_on_resume() -> None:
    known = RecordedCall(InvocationStatus.AWAITING_APPROVAL, 0, NONE, False)
    h = Harness()
    with pytest.raises(RuntimeError, match="approval"):
        await h.run([[Text("done")]], progress=one_call(known, "look"))
    assert h.ran == []


@pytest.mark.parametrize("finish_reason", ["stop", "length"])
async def test_a_cancelled_run_with_a_stored_answer_ends_cancelled(finish_reason: str) -> None:
    response = recorded(content="answer").model_copy(update={"finish_reason": finish_reason})
    h = Harness()
    h.cancel.set()
    outcome = await h.run([], progress=Progress((response,), {}, BudgetUsage(steps=1)))
    assert (ending(outcome), outcome.text) == (
        (RunStatus.CANCELLED, StopReason.CANCELLED, None),
        "answer",
    )


async def test_a_retry_whose_arguments_no_longer_fit_stays_unknown() -> None:
    """The tool changed since, so the executor rejects the call without running it."""
    h = Harness()
    call = domain_call(name="send").model_copy(update={"arguments": {"q": ["not", "text"]}})
    progress = Progress((recorded(call),), {(1, 0): retried()}, BudgetUsage(steps=1))
    outcome = await h.run([], progress=progress)
    assert outcome.status is RunStatus.NEEDS_ATTENTION
    assert h.ran == []
    assert "may already have taken effect" in tool_messages(outcome)[0].content


@pytest.mark.parametrize("error", [ToolError, ToolUnavailable])
async def test_a_definite_failure_of_a_retry_does_not_vouch_for_the_first_attempt(
    error: type[ToolError],
) -> None:
    async def fail(args: Args, ctx: ToolContext) -> str:
        raise error("The server refused.")

    h = Harness()
    loop = AgentLoop(
        ModelGateway(MockProvider([[Text("ok")]])),
        ToolExecutor(ToolRegistry([Tool("send", "S.", Args, fail)])),
    )
    outcome = await loop.run(
        RUN_ID, [QUESTION], user_id="u", budget=Budget(), emit=h.emit, progress=one_call(retried())
    )
    assert outcome.status is RunStatus.SUCCEEDED
    assert tool_messages(outcome)[0].content == (
        "The server refused. An earlier attempt may already have taken effect."
    )


# --- permissions, approvals and hooks (T1.8) ---


def outcomes(h: Harness) -> list[tuple[int, InvocationStatus]]:
    return [(e.call_index, e.status) for e in h.updates() if e.status is not S.PENDING]


S = InvocationStatus


async def test_an_approval_pauses_the_run_in_the_middle_of_a_batch() -> None:
    h = Harness(tool_seconds=2, starts={"send": Started(Start.PAUSED)})
    outcome = await h.run([[look("a"), ToolCall("send", call_id="s"), look("b")]])
    assert ending(outcome) == (RunStatus.PAUSED, StopReason.APPROVAL_NEEDED, "send")
    assert outcomes(h) == [(0, S.RUNNING), (0, S.SUCCEEDED), (1, S.AWAITING_APPROVAL)]
    assert h.ran == ["ran a"]
    assert [m.content for m in tool_messages(outcome)] == ["saw a"]  # the others are open
    waiting = h.updates()[-1]
    assert waiting.run_usage
    assert waiting.run_usage.tool_calls == 1  # not counted until it runs
    assert waiting.run_usage.wall_seconds == 2


async def test_a_run_ends_for_now_when_another_agent_takes_over() -> None:
    h = Harness(starts={"send": Started(Start.HANDED_OVER)})
    outcome = await h.run([[look("a"), ToolCall("send", call_id="s"), look("b")]])
    assert ending(outcome) == (RunStatus.WAITING, StopReason.AGENT_WORKING, "send")
    assert outcomes(h) == [(0, S.RUNNING), (0, S.SUCCEEDED), (1, S.WAITING)]
    assert h.ran == ["ran a"]
    assert outcome.usage.tool_calls == 2  # it counts from the start


async def test_what_other_agents_took_counts_for_the_budget_only() -> None:
    h = Harness()
    progress = Progress(agent_tokens=90, agent_cost_usd=Decimal("0.5"))
    budget = Budget(max_total_tokens=100)
    outcome = await h.run([[look("a"), EmitUsage(8, 3)]], budget=budget, progress=progress)
    assert ending(outcome) == (RunStatus.FAILED, StopReason.BUDGET, "tokens")
    assert outcome.usage.tokens.total == 11


def strict(h: Harness, script: list[Any], **options: Any) -> tuple[AgentLoop, MockProvider]:
    provider = MockProvider(script)
    tool = Tool("look", "Look.", Args, h.look, side_effect=SideEffect.NONE)
    loop = AgentLoop(ModelGateway(provider), ToolExecutor(ToolRegistry()), **options)
    return loop.for_agent("Rules.", [tool], Hooks()), provider


async def test_an_agent_keeps_within_its_part_of_the_budget() -> None:
    """Before each request it is known how long the answer may be, and whether it is the last."""
    h = Harness()
    script = [[look("a"), EmitUsage(3_000, 100)], [Text("ok"), EmitUsage(4_500, 50)]]
    loop, provider = strict(h, script)
    budget = Budget(max_total_tokens=10_000)
    question = UserMessage(content="长" * 2_500)
    outcome = await loop.run(RUN_ID, [question], user_id="u", budget=budget, emit=h.emit)
    assert outcome.status is RunStatus.SUCCEEDED
    first, last = provider.requests
    assert first.tools and not last.tools  # then it has to answer
    assert last.max_output_tokens and first.max_output_tokens
    assert last.max_output_tokens < first.max_output_tokens <= 8_000


@pytest.mark.parametrize(
    ("budget", "prices", "limit"),
    [
        (Budget(max_total_tokens=3_000), None, "tokens"),
        (Budget(max_cost_usd=Decimal("0.01")), (1, 10), "cost"),
        (Budget(max_cost_usd=Decimal("0.002")), (1, 0), "cost"),
    ],
)
async def test_an_agent_makes_no_request_that_does_not_fit(
    budget: Budget, prices: tuple[int, int] | None, limit: str
) -> None:
    h = Harness()
    pricing = None
    if prices:
        pricing = Pricing(
            usd_per_million_input=Decimal(prices[0]), usd_per_million_output=Decimal(prices[1])
        )
    loop, provider = strict(h, [], pricing=pricing)
    question = [UserMessage(content="长" * 2_500)]
    outcome = await loop.run(RUN_ID, question, user_id="u", budget=budget, emit=h.emit)
    assert ending(outcome) == (RunStatus.FAILED, StopReason.BUDGET, limit)
    assert not provider.requests


async def test_an_agent_answers_if_only_the_tools_do_not_fit() -> None:
    h = Harness()
    question = [UserMessage(content="长" * 2_500)]
    loop, provider = strict(h, [[Text("ok")]] * 2)
    await loop.run(RUN_ID, question, user_id="u", budget=Budget(), emit=h.emit)
    [free] = provider.requests
    with_tools = loop._gateway.expected(free).input_tokens
    without = loop._gateway.expected(replace(free, tools=[])).input_tokens
    assert without < with_tools
    budget = Budget(max_total_tokens=without + 1_000)
    outcome = await loop.run(uuid4(), question, user_id="u", budget=budget, emit=Harness().emit)
    assert outcome.status is RunStatus.SUCCEEDED
    assert (provider.requests[1].tools, provider.requests[1].max_output_tokens) == ([], 1_000)


async def test_an_agent_does_not_try_again_beyond_its_budget() -> None:
    """A broken stream has taken tokens as well."""
    h = Harness()
    broken = [Text("x"), EmitUsage(20_000, 10), Fail(ModelErrorKind.STREAM_INTERRUPTED)]
    for total, status, requests in ((40_000, "succeeded", 2), (27_000, "failed", 1)):
        loop, provider = strict(h, [broken, [Text("ok"), EmitUsage(5_000, 10)]])
        question = [UserMessage(content="长" * 2_500)]
        budget = Budget(max_total_tokens=total)
        outcome = await loop.run(uuid4(), question, user_id="u", budget=budget, emit=Harness().emit)
        assert (outcome.status, len(provider.requests)) == (status, requests)
        assert outcome.usage.tokens.total <= total


async def test_a_call_refused_by_the_rules_is_answered_and_the_batch_goes_on() -> None:
    h = Harness(starts={"send": Started(Start.REFUSED, "Not allowed.")})
    outcome = await h.run([[ToolCall("send"), look("b")], [Text("ok")]])
    assert outcome.status is RunStatus.SUCCEEDED
    assert [m.content for m in tool_messages(outcome)] == ["Not allowed.", "saw b"]
    assert outcomes(h) == [(0, S.DENIED), (1, S.RUNNING), (1, S.SUCCEEDED)]
    assert outcome.usage.tool_calls == 2  # or the model could ask for ever


async def test_a_cancel_seen_when_a_call_starts_ends_the_run() -> None:
    h = Harness(starts={"send": Started(Start.CANCELLED)})
    outcome = await h.run([[ToolCall("send"), look()]])
    assert outcome.status is RunStatus.CANCELLED
    assert outcomes(h) == [(0, S.FAILED), (1, S.FAILED)]


async def test_nobody_is_asked_about_a_call_that_cannot_run() -> None:
    h = Harness(starts={"send": Started(Start.PAUSED), "nope": Started(Start.PAUSED)})
    asked: list[str] = []

    async def note(use: ToolUse) -> None:
        asked.append(use.call.name)

    h.hooks.on_pre_tool_use("note", note)
    outcome = await h.run([[ToolCall("send", {"x": 1}), ToolCall("nope")], [Text("ok")]])
    assert outcomes(h) == [(0, S.FAILED), (1, S.FAILED)]
    assert (outcome.status, asked) == (RunStatus.SUCCEEDED, [])


async def test_a_rerun_that_would_need_a_new_approval_is_not_made() -> None:
    known = RecordedCall(S.RUNNING, 1, NONE, False)
    h = Harness(starts={"look": Started(Start.REFUSED, "It would need approval.")})
    outcome = await h.run([[Text("ok")]], progress=one_call(known, "look"))
    assert (outcome.status, h.ran) == (RunStatus.SUCCEEDED, [])
    [message] = tool_messages(outcome)
    assert message.content.endswith("was not run again. It would need approval.")


async def test_a_refused_retry_of_an_unsafe_call_stays_unknown() -> None:
    h = Harness(starts={"send": Started(Start.REFUSED, "Not allowed.")})
    outcome = await h.run([], progress=one_call(retried()))
    assert outcome.status is RunStatus.NEEDS_ATTENTION
    assert outcomes(h) == [(0, S.UNKNOWN)]


@pytest.mark.parametrize("start", list(Start))
async def test_a_hook_blocks_a_call_before_permissions_are_checked(start: Start) -> None:
    """And without an objection, the permission check decides as if there were no hook."""
    h = Harness(starts={"look": Started(start, "Refused.")})
    watched: list[ToolResult] = []

    async def block(use: ToolUse) -> Block | None:
        return Block("bad\x00 q") if use.call.arguments["q"] == "bad" else None

    async def watch(use: ToolUse, result: ToolResult) -> None:
        watched.append(result)

    h.hooks.on_pre_tool_use("policy", block)
    h.hooks.on_post_tool_use("watch", watch)
    outcome = await h.run([[look("bad"), look("good")], [Text("ok")]])
    assert outcomes(h)[0] == (0, S.DENIED)
    assert "Blocked by policy" in tool_messages(outcome)[0].content
    assert "\x00" not in tool_messages(outcome)[0].content
    assert h.ran == (["ran good"] if start is Start.STARTED else [])
    assert [r.content for r in watched] == (["saw good"] if start is Start.STARTED else [])


async def test_a_watching_hook_learns_of_failures_after_they_are_stored() -> None:
    h = Harness()

    async def watch(use: ToolUse, result: ToolResult) -> None:
        h.timeline.append(f"told {result.error_code}")
        raise RuntimeError("bug in the hook")

    h.hooks.on_post_tool_use("watch", watch)
    crash = Tool("crash", "C.", Args, h.crash, side_effect=SideEffect.NONE)
    loop = AgentLoop(
        ModelGateway(MockProvider([[ToolCall("crash")], [Text("ok")]])),
        ToolExecutor(ToolRegistry([crash])),
        hooks=h.hooks,
    )
    outcome = await loop.run(RUN_ID, [QUESTION], user_id="u", budget=Budget(), emit=h.emit)
    assert outcome.status is RunStatus.SUCCEEDED
    told = next(i for i, e in enumerate(h.timeline) if isinstance(e, str))
    stored = h.timeline[told - 1]
    assert isinstance(stored, ToolInvocationUpdated)
    assert stored.status is S.FAILED
    assert h.timeline[told] == "told internal_error"


def insisting(h: Harness) -> list[Stopping]:
    """A Stop hook that is never content. Returns what it is asked."""
    asked: list[Stopping] = []

    async def go_on(stopping: Stopping) -> Continue:
        asked.append(stopping)
        return Continue("Add a source.")

    h.hooks.on_stop("sources", go_on)
    return asked


async def test_a_stop_hook_can_keep_the_run_going_three_times() -> None:
    h = Harness()
    asked = insisting(h)
    provider = MockProvider([[Text(str(n))] for n in range(4)])
    outcome = await h.run(provider)
    assert (outcome.status, outcome.text) == (RunStatus.SUCCEEDED, "3")
    assert [(s.answer, s.continuations) for s in asked] == [("0", 0), ("1", 1), ("2", 2)]
    last = provider.requests[1].messages[-1]
    assert isinstance(last, UserMessage)
    assert last.content.endswith("Add a source.")
    continued = [e.step_no for e in h.timeline if isinstance(e, RunContinued)]
    assert continued == [1, 2, 3]


async def test_the_count_of_the_stop_hook_survives_an_interruption() -> None:
    responses = tuple(
        recorded(content=str(n)).model_copy(update={"step_no": n, "finish_reason": "stop"})
        for n in (1, 2, 3)
    )
    progress = Progress(
        responses, {}, BudgetUsage(steps=3), continued={1: "Add a source.", 2: "Add a source."}
    )
    h = Harness()
    asked = insisting(h)
    provider = MockProvider([[Text("4")]])
    outcome = await h.run(provider, progress=progress)
    assert (outcome.status, outcome.text) == (RunStatus.SUCCEEDED, "4")
    assert [(s.answer, s.continuations) for s in asked] == [("3", 2)]
    roles = [m.role for m in provider.requests[0].messages]
    assert roles == ["system", "user", *["assistant", "user"] * 3]


async def test_a_stop_hook_is_not_asked_if_the_run_cannot_go_on() -> None:
    h = Harness()
    asked = insisting(h)
    outcome = await h.run([[Text("a")]], budget=Budget(max_steps=1))
    assert (ending(outcome), asked) == ((RunStatus.SUCCEEDED, None, None), [])
    outcome = await h.run([[Fail(ModelErrorKind.FATAL)]])
    assert (outcome.status, asked) == (RunStatus.FAILED, [])


async def test_a_watching_hook_learns_of_the_last_call_after_the_run_has_ended() -> None:
    """The result of a call that ends the run is stored with the final status."""
    h = Harness()

    async def watch(use: ToolUse, result: ToolResult) -> None:
        h.timeline.append(f"told {result.error_code}")

    h.hooks.on_post_tool_use("watch", watch)
    loop = AgentLoop(
        ModelGateway(MockProvider([[ToolCall("send"), look()]])),
        ToolExecutor(ToolRegistry([Tool("send", "S.", Args, h.crash)])),
        hooks=h.hooks,
    )
    outcome = await loop.run(RUN_ID, [QUESTION], user_id="u", budget=Budget(), emit=h.emit)
    assert outcome.status is RunStatus.NEEDS_ATTENTION
    assert isinstance(h.timeline[-2], RunStatusChanged)
    assert h.timeline[-1] == "told outcome_unknown"
    assert len(h.ran) == 1
