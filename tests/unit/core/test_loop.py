from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any
from uuid import UUID

import pytest

from polaris.core.budget import Budget, Pricing, TokenUsage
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
from polaris.core.loop import AgentLoop, RepeatPolicy, RunOutcome, StopReason, invocation_id
from polaris.core.messages import AssistantMessage, Message, ToolMessage, ToolResult, UserMessage
from polaris.core.messages import ToolCall as DomainCall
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
from polaris.tools.executor import ToolExecutor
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


@dataclass
class Harness:
    """Runs the loop with a ``look`` tool and records everything in one timeline."""

    cancel: asyncio.Event = field(default_factory=asyncio.Event)
    now: float = 0.0
    tool_seconds: float = 0.0  # how far a tool call moves the fake clock
    cancel_in_tool: bool = False
    timeline: list[EventPayload | str] = field(default_factory=list)
    contexts: list[ToolContext] = field(default_factory=list)

    async def emit(self, *payloads: EventPayload) -> None:
        self.timeline.extend(payloads)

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
            clock=lambda: self.now,
        )
        outcome = await loop.run(
            run_id, history, budget=budget or Budget(), emit=self.emit, cancel=self.cancel
        )
        self.check_invariants(outcome, history)
        return outcome

    def check_invariants(self, outcome: RunOutcome, history: Sequence[Message]) -> None:
        """What must hold however a run ends."""
        assert outcome.messages[: len(history)] == tuple(history)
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
    assert first.messages == [QUESTION]
    assert second.messages == list(outcome.messages[:-1])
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
        async def emit(self, *payloads: EventPayload) -> None:
            batches.append([p.type for p in payloads])
            await super().emit(*payloads)

    await Recording().run([[look()], [Text("done")]])
    assert batches[0] == ["model_response", "tool_invocation"]


async def test_no_tool_runs_if_the_response_could_not_be_recorded() -> None:
    class Failing(Harness):
        async def emit(self, *payloads: EventPayload) -> None:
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
        async def emit(self, *payloads: EventPayload) -> None:
            await super().emit(*payloads)
            if isinstance(payloads[0], TextDelta):
                self.cancel.set()

    h = CancelOnText()
    async with asyncio.timeout(5):
        outcome = await h.run([[Text("a"), Delay(60), look()]])
    assert outcome.status is RunStatus.CANCELLED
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
        async def emit(self, *payloads: EventPayload) -> None:
            await super().emit(*payloads)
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

    h = Harness()
    loop = AgentLoop(ModelGateway(MockProvider([[look()], [Text("done")]])), Fixed(ToolRegistry()))
    outcome = await loop.run(RUN_ID, [QUESTION], budget=Budget(), emit=h.emit)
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

    async def emit(self, *payloads: EventPayload) -> None:
        if isinstance(payloads[0], TextDelta):
            if not self.budget_only:
                self.cancel.set()
            await asyncio.sleep(0.3 if self.budget_only else 0.05)
            if self.error:
                raise self.error
            self.written = True
        await super().emit(*payloads)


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
