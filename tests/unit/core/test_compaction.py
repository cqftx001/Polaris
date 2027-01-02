"""The agent loop with a small context (T2.3)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Callable
from decimal import Decimal
from itertools import pairwise
from types import SimpleNamespace
from typing import Any
from uuid import UUID

import pytest

from polaris.context.builder import Compacted, RunInput
from polaris.context.compaction import ContextLimits
from polaris.core.budget import Budget, BudgetUsage, Pricing
from polaris.core.events import (
    ContextCompacted,
    EventPayload,
    ModelResponseRecorded,
    RunStatus,
    RunStatusChanged,
    ToolInvocationUpdated,
)
from polaris.core.loop import (
    OUT_OF_DAILY_TOKENS,
    AgentLoop,
    Progress,
    RecordedCall,
    RunOutcome,
    Start,
    Started,
    StopReason,
)
from polaris.core.messages import ToolCall as DomainCall
from polaris.core.messages import UserMessage
from polaris.ext.hooks import Block, Compaction, Hooks
from polaris.model.gateway import ModelGateway
from polaris.model.mock import Delay, EmitUsage, Fail, MockProvider, Text, ToolCall, Turn
from polaris.model.types import ModelErrorKind, ModelEvent, ModelRequest, QuotaExceeded
from polaris.tools.executor import ToolExecutor
from polaris.tools.registry import READ_TOOL, SideEffect, Tool, ToolArgs, ToolContext, ToolRegistry
from tests.unit.context.test_context import check

RUN_ID = UUID(int=9)
QUESTION = UserMessage(content="What now?")


class Args(ToolArgs):
    q: str = ""


class Agent:
    """A model that calls ``look`` for some steps, with results of ``size`` tokens."""

    def __init__(self, *, steps: int, size: int, readable: bool = True):
        self.steps, self.size = steps, size
        self.summary: Turn = [Text("They looked around."), EmitUsage(50, 5)]
        self.requests: list[ModelRequest] = []
        self.summaries: list[ModelRequest] = []
        self.events: list[EventPayload] = []
        self.stored: list[Compacted] = []
        self.hooks = Hooks()
        self.cancel = asyncio.Event()
        self.on_summary: Callable[[], None] = lambda: None
        tools = [Tool("look", "Look.", Args, self.look, side_effect=SideEffect.NONE)]
        if readable:
            tools.append(Tool(READ_TOOL, "R.", Args, self.look, side_effect=SideEffect.NONE))
        self.tools = ToolRegistry(tools)

    async def look(self, args: Args, ctx: ToolContext) -> str:
        return "数" * self.size

    async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelEvent, None]:
        check(request.messages)
        turn: Turn
        if not request.tools:
            self.summaries.append(request)
            self.on_summary()
            turn = self.summary
        else:
            self.requests.append(request)
            last = len(self.requests) > self.steps
            turn = [
                Text("done") if last else ToolCall("look", {"q": str(len(self.requests))}),
                EmitUsage(100, 10),
            ]
        async for event in MockProvider([turn]).stream(request):
            yield event

    async def __call__(self, *payloads: EventPayload) -> None:
        self.events.extend(payloads)

    async def start_call(
        self, call: DomainCall, running: ToolInvocationUpdated, waiting: Any
    ) -> Started:
        self.events.append(running)
        return Started(Start.STARTED)

    async def compacted(self, event: ContextCompacted, compacted: Compacted) -> None:
        self.events.append(event)
        self.stored.append(compacted)

    async def run(
        self,
        given: RunInput | None = None,
        progress: Progress | None = None,
        budget: Budget | None = None,
        max_tokens: int = 8_000,
    ) -> RunOutcome:
        async def no_sleep(seconds: float) -> None: ...

        loop = AgentLoop(
            ModelGateway(self, sleep=no_sleep),
            ToolExecutor(self.tools),
            hooks=self.hooks,
            limits=ContextLimits(max_tokens),
            pricing=Pricing(usd_per_million_input=Decimal(1), usd_per_million_output=Decimal(1)),
        )
        return await loop.run(
            RUN_ID,
            given or [QUESTION],
            user_id="u",
            budget=budget or Budget(max_steps=60, max_total_tokens=10_000_000, max_tool_calls=60),
            emit=self,
            cancel=self.cancel,
            progress=progress,
        )

    @property
    def compactions(self) -> list[ContextCompacted]:
        return [e for e in self.events if isinstance(e, ContextCompacted)]

    @property
    def restarts(self) -> int:
        """How often a request did not begin with all of the one before."""
        return sum(
            after.messages[: len(before.messages)] != before.messages
            for before, after in pairwise(self.requests)
        )


@pytest.mark.parametrize("readable", [True, False])
async def test_requests_only_change_at_a_compaction(readable: bool) -> None:
    agent = Agent(steps=40, size=700, readable=readable)
    outcome = await agent.run()
    assert outcome.status is RunStatus.SUCCEEDED
    assert len(agent.requests) == 41
    assert 1 < agent.restarts == len(agent.compactions) < 15
    assert len({request.messages[0].content for request in agent.requests}) == 1
    assert all("What now?" in request.messages[1].content for request in agent.requests)
    assert len(agent.summaries) > 1
    assert "They looked around." in agent.summaries[1].messages[1].content
    # Clearing is only possible with the tool to read a result again.
    assert any(e.cleared_results for e in agent.compactions) is readable
    # The run itself keeps everything.
    assert len(outcome.messages) == 1 + 2 * 40 + 1


async def test_clearing_results_is_enough_if_it_frees_a_lot() -> None:
    agent = Agent(steps=7, size=900)
    assert (await agent.run()).status is RunStatus.SUCCEEDED
    assert agent.summaries == []
    [event] = agent.compactions
    assert (event.cleared_results, event.summarized_messages) == (3, 0)
    assert event.tokens_after < event.tokens_before


async def test_endless_output_ends_the_run() -> None:
    agent = Agent(steps=100, size=9_000)
    agent.tools = ToolRegistry(
        [
            Tool(
                "look",
                "Look.",
                Args,
                agent.look,
                side_effect=SideEffect.NONE,
                max_output_chars=10_000,
            )
        ]
    )
    outcome = await agent.run()
    assert (outcome.status, outcome.reason) == (RunStatus.FAILED, StopReason.CONTEXT_OVERFLOW)
    assert (len(agent.requests), len(agent.summaries)) == (1, 0)  # nothing older to summarize

    # Every summary fails, while the results keep coming.
    agent = Agent(steps=100, size=900, readable=False)
    agent.summary = [Text("数" * 5_000)]
    outcome = await agent.run()
    assert outcome.reason is StopReason.CONTEXT_OVERFLOW
    assert len(agent.requests) < 12
    assert len(agent.summaries) <= 6
    assert agent.compactions == []


async def test_a_failed_summary_is_not_tried_again_at_every_step() -> None:
    agent = Agent(steps=25, size=250, readable=False)
    agent.summary = [Text(" ")]
    assert (await agent.run()).status is RunStatus.SUCCEEDED
    assert 1 <= len(agent.summaries) <= 3


@pytest.mark.parametrize(
    "failure", ["blocks", "raises", "hangs", "model", "empty", "long", "calls"]
)
async def test_without_a_summary_nothing_is_left_out(failure: str) -> None:
    agent = Agent(steps=7, size=900, readable=False)
    seen: list[Compaction] = []

    async def hook(compaction: Compaction) -> Block | None:
        seen.append(compaction)
        if failure == "raises":
            raise RuntimeError
        if failure == "hangs":
            await asyncio.sleep(60)
        return Block("no") if failure == "blocks" else None

    agent.hooks.on_pre_compact("hook", hook, timeout_s=0.01 if failure == "hangs" else 5)
    turns: dict[str, Turn] = {
        "model": [Fail(ModelErrorKind.FATAL)],
        "empty": [Text(" ")],
        "long": [Text("数" * 5_000)],
        "calls": [Text("Sure."), ToolCall("look")],
    }
    agent.summary = turns.get(failure, agent.summary)
    outcome = await agent.run(max_tokens=8_500)
    assert outcome.status is RunStatus.SUCCEEDED
    assert seen
    assert seen[0].run_id == RUN_ID
    assert bool(agent.summaries) is (failure not in {"blocks", "raises", "hangs"})
    assert (agent.compactions, agent.restarts) == ([], 0)


@pytest.mark.parametrize("always", [True, False])
async def test_a_failed_hook_is_not_asked_twice_for_one_decision(always: bool) -> None:
    agent = Agent(steps=9, size=900, readable=False)
    if not always:
        agent = Agent(steps=25, size=250, readable=False)
    asked: list[int] = []

    async def hook(compaction: Compaction) -> Block | None:
        asked.append(len(agent.requests))
        return Block("no") if always or len(asked) == 1 else None

    agent.hooks.on_pre_compact("hook", hook)
    await agent.run()
    assert asked
    assert len(asked) == len(set(asked))
    assert bool(agent.compactions) is not always  # the next decision is a new one


async def test_a_hook_without_daily_tokens_ends_the_run_for_that_reason() -> None:
    """And not because the context is too large, which it is as well."""
    agent = Agent(steps=9, size=900, readable=False)

    async def hook(compaction: Compaction) -> None:
        raise QuotaExceeded

    agent.hooks.on_pre_compact("memory", hook)
    outcome = await agent.run()
    assert (outcome.reason, outcome.detail) == (StopReason.BUDGET, "daily_tokens")
    assert not agent.summaries


async def test_a_slow_hook_does_not_hold_up_the_user_or_the_budget() -> None:
    for budget, reason in ((60.0, StopReason.CANCELLED), (0.2, StopReason.BUDGET)):
        agent = Agent(steps=7, size=900, readable=False)

        async def hook(
            compaction: Compaction, agent: Agent = agent, budget: float = budget
        ) -> None:
            if budget == 60.0:
                agent.cancel.set()
            await asyncio.sleep(60)

        agent.hooks.on_pre_compact("hook", hook, timeout_s=50)
        async with asyncio.timeout(5):
            outcome = await agent.run(budget=Budget(max_wall_seconds=budget))
        assert outcome.reason is reason
        assert not agent.summaries


async def test_a_summary_is_charged_but_is_no_step() -> None:
    agent = Agent(steps=12, size=900, readable=False)
    outcome = await agent.run()
    assert outcome.usage.steps == len(agent.requests) == 13
    extra = len(agent.summaries)
    assert extra
    assert outcome.usage.tokens.total == 13 * 110 + extra * 55
    assert agent.compactions[-1].run_usage
    responses = [e for e in agent.events if isinstance(e, ModelResponseRecorded)]
    assert len(responses) == 13


async def test_a_summary_obeys_the_budget_and_the_cancellation() -> None:
    agent = Agent(steps=12, size=900, readable=False)
    agent.summary = [Text("Short."), EmitUsage(1_000_000, 1)]
    outcome = await agent.run(budget=Budget(max_total_tokens=500_000))
    assert (outcome.status, outcome.reason) == (RunStatus.FAILED, StopReason.BUDGET)
    assert len(agent.summaries) == 1

    agent = Agent(steps=12, size=900, readable=False)
    agent.summary = [Delay(60), Text("Late.")]
    agent.on_summary = agent.cancel.set
    async with asyncio.timeout(5):
        outcome = await agent.run()
    assert outcome.status is RunStatus.CANCELLED
    assert agent.compactions == []


async def test_a_context_that_is_too_long_for_the_provider_is_compacted_once() -> None:
    agent = Agent(steps=5, size=300)
    real = agent.stream
    refuse = {4}

    async def stream(request: ModelRequest) -> AsyncGenerator[ModelEvent, None]:
        if request.tools and len(agent.requests) + 1 in refuse:
            refuse.clear()
            async for event in MockProvider([[Fail(ModelErrorKind.CONTEXT_TOO_LONG)]]).stream(
                request
            ):
                yield event
        async for event in real(request):
            yield event

    agent.stream = stream  # type: ignore[method-assign]
    assert (await agent.run()).status is RunStatus.SUCCEEDED
    assert len(agent.compactions) == 1

    always = Agent(steps=0, size=1)
    always.stream = MockProvider([[Fail(ModelErrorKind.CONTEXT_TOO_LONG)]]).stream  # type: ignore[method-assign]
    assert (await always.run()).reason is StopReason.CONTEXT_OVERFLOW


async def test_a_recovered_run_uses_the_stored_summary() -> None:
    agent = Agent(steps=8, size=900, readable=False)
    await agent.run()
    [event] = agent.compactions
    responses = tuple(e for e in agent.events if isinstance(e, ModelResponseRecorded))
    # As if it had died right after the compaction, before the model answered.
    again = Agent(steps=0, size=900, readable=False)
    progress = Progress(
        tuple(r for r in responses if r.step_no < event.step_no),
        {
            (e.step_no, e.call_index): RecordedCall(e.status, result=e.result)
            for e in agent.events
            if isinstance(e, ToolInvocationUpdated) and e.result
        },
        BudgetUsage(steps=event.step_no - 1),
    )
    given = RunInput(RunInput.of([QUESTION]).entries, agent.stored[0])
    outcome = await again.run(given, progress)
    assert outcome.status is RunStatus.SUCCEEDED
    assert again.summaries == []
    assert again.requests[0].messages == agent.requests[event.step_no - 1].messages


async def test_a_trial_has_its_share_for_summaries_too() -> None:
    agent = Agent(steps=12, size=900, readable=False)
    loop = AgentLoop(
        ModelGateway(agent), ToolExecutor(agent.tools), limits=ContextLimits(8_000)
    ).for_trials(lambda tool: tool, 0.5)
    outcome = await loop.run(
        RUN_ID,
        [QUESTION],
        user_id="u",
        budget=Budget(max_steps=60, max_total_tokens=10_000_000, max_tool_calls=60),
        emit=agent,
    )
    assert outcome.status is RunStatus.SUCCEEDED
    assert agent.summaries
    payers = [request.payer for request in [*agent.requests, *agent.summaries]]
    assert {payer.share for payer in payers if payer} == {0.5}


@pytest.mark.parametrize("trial", [True, False])
async def test_a_trial_waits_for_tokens_where_others_end(trial: bool) -> None:
    """Also if it is the summary that they do not suffice for."""

    async def refuse(request: ModelRequest) -> AsyncGenerator[ModelEvent, None]:
        if not request.tools:
            raise QuotaExceeded("no more today")
        async for event in agent.stream(request):
            yield event

    agent = Agent(steps=12, size=900, readable=False)
    provider = SimpleNamespace(stream=refuse)
    loop = AgentLoop(ModelGateway(provider), ToolExecutor(agent.tools), limits=ContextLimits(8_000))
    if trial:
        loop = loop.for_trials(lambda tool: tool, 0.5)
    outcome = await loop.run(RUN_ID, [QUESTION], user_id="u", budget=Budget(), emit=agent)
    assert outcome.status is (RunStatus.PAUSED if trial else RunStatus.FAILED)
    assert (outcome.reason, outcome.detail) == (StopReason.BUDGET, "daily_tokens")
    [change] = [e for e in agent.events if isinstance(e, RunStatusChanged)]
    assert (change.to_status, change.reason) == (outcome.status, OUT_OF_DAILY_TOKENS)
