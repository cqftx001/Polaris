"""The parts of the workflow base that need no database (T4.1)."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from polaris.context.builder import RunInput
from polaris.core.budget import Budget, BudgetUsage, TokenUsage
from polaris.core.events import RunStatus
from polaris.core.journal import run_input_hash
from polaris.core.loop import OUT_OF_DAILY_TOKENS, AgentLoop
from polaris.core.messages import ToolResult
from polaris.ext.hooks import Continue, Hooks, Stopping
from polaris.model.gateway import ModelGateway
from polaris.model.mock import MockProvider
from polaris.tools.executor import ToolErrorCode, ToolExecutor
from polaris.tools.registry import SideEffect, Tool, ToolArgs, ToolContext, ToolRegistry
from polaris.workflow.graph import _STORED
from polaris.workflow.program import ProgramCall, program_profile
from polaris.workflow.runs import GO_ON, Runs, Subtask, ToolOutcome, _read, _wait_since, run_id_for
from polaris.workflow.state import share, total_usage


def test_the_ids_never_change() -> None:
    """Otherwise workflows that wait in the database would do their work again."""
    assert str(run_id_for("t", "n", "i", 1)) == "b78c5757-222a-5d62-8048-5b6ac53d281e"
    assert str(run_id_for("t", "n", "i", 1, 1)) == "bac2ae1c-b249-5843-a684-b9b601e7363a"


async def test_a_node_that_runs_again_does_not_wait_again() -> None:
    async with asyncio.timeout(1):
        await _wait_since(datetime.now(UTC) - timedelta(seconds=61), 60)
        await _wait_since(datetime.now(UTC) - timedelta(seconds=59.9), 60)
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.1):
                await _wait_since(datetime.now(UTC), 60)


def test_every_part_of_the_place_counts() -> None:
    places: list[tuple[Any, ...]] = [
        ("a", "b", "c", 1),
        ("a:b", "c", "", 1),
        ("a", "b:c", "", 1),
        ("x", "b", "c", 1),
        ("a", "x", "c", 1),
        ("a", "b", "x", 1),
        ("a", "b", "c", 2),
        ("a", "b", "c", 1, 1),
        ("a", "b", "c", 1, 2),
    ]
    assert len({run_id_for(*place) for place in places}) == len(places)


def used(**values: Any) -> BudgetUsage:
    return BudgetUsage(**values)


def test_runs_share_what_is_left() -> None:
    total = Budget(
        max_steps=50,
        max_total_tokens=100_000,
        max_cost_usd=Decimal("2"),
        max_wall_seconds=1000,
        max_tool_calls=40,
    )
    spent = used(
        steps=10,
        tokens=TokenUsage(input_tokens=15_000, output_tokens=5_000),
        cost_usd=Decimal("0.5"),
        wall_seconds=250,
        tool_calls=10,
    )
    each = share(total, {"a": spent}, 2)
    assert each == Budget(
        max_steps=16,
        max_total_tokens=32_000,
        max_cost_usd=Decimal("0.6"),
        max_wall_seconds=300,
        max_tool_calls=12,
    )
    rest = share(total, {"a": spent}, 1, part=1)
    assert rest and rest.max_total_tokens == 80_000
    exact = share(Budget(max_total_tokens=30_000), {}, 6)
    assert exact and exact.max_total_tokens == 4_000


@pytest.mark.parametrize(
    "spent",
    [
        used(steps=19),
        used(tokens=TokenUsage(input_tokens=196_000)),
        used(tokens=TokenUsage(input_tokens=300_000)),  # more than there was
        used(cost_usd=Decimal("0.999")),
        used(wall_seconds=290),
        used(tool_calls=50),
    ],
)
def test_too_little_of_anything_is_not_shared(spent: BudgetUsage) -> None:
    assert share(Budget(), {}, 1) is not None
    assert share(Budget(), {"a": spent}, 1) is None


def test_usage_adds_up_and_can_be_stored() -> None:
    one = used(
        steps=1,
        tokens=TokenUsage(input_tokens=2, output_tokens=3),
        cost_usd=Decimal("0.1"),
        wall_seconds=4,
        tool_calls=5,
    )
    assert total_usage({"a": one, "b": one}) == used(
        steps=2,
        tokens=TokenUsage(input_tokens=4, output_tokens=6),
        cost_usd=Decimal("0.2"),
        wall_seconds=8,
        tool_calls=10,
    )
    serde = JsonPlusSerializer(allowed_msgpack_modules=_STORED)
    for value in (one, Budget()):
        restored = serde.loads_typed(serde.dumps_typed(value))
        assert restored == value and type(restored) is type(value)


class Args(ToolArgs):
    q: str = ""


async def _handler(args: Args, ctx: ToolContext) -> str:
    return "done"


def test_a_program_reaches_only_its_tool() -> None:
    names = ("one", "two")
    tools = ToolRegistry([Tool(name, "A tool.", Args, _handler) for name in names])
    loop_for = program_profile(tools)

    def reach(tool: str) -> list[str]:
        given = RunInput.of([ProgramCall(tool=tool, arguments={}).message()])
        return loop_for(given).registry.names

    assert (reach("one"), reach("three")) == (["one"], [])


def test_the_order_of_the_arguments_is_no_other_input() -> None:
    one = ProgramCall(tool="t", arguments={"a": 1, "b": {"c": 2, "d": 3}})
    other = ProgramCall(tool="t", arguments={"b": {"d": 3, "c": 2}, "a": 1})
    assert run_input_hash("u", [one.message()]) == run_input_hash("u", [other.message()])


async def test_no_stop_hook_talks_to_a_program() -> None:
    hooks = Hooks()

    async def more(stopping: Any) -> Continue:
        return Continue("More.")

    async def block(use: Any) -> Any:
        raise ValueError(uuid4())

    hooks.on_stop("more", more)
    hooks.on_pre_tool_use("block", block)
    given = RunInput.of([ProgramCall(tool="t", arguments={}).message()])
    limited = program_profile(ToolRegistry(), hooks)(given).hooks
    assert await limited.stop(None) is None  # type: ignore[arg-type]
    assert await limited.pre_tool_use(None)  # type: ignore[arg-type]
    assert await hooks.stop(None) == "More."  # type: ignore[arg-type]


async def test_a_limited_loop_has_only_the_named_tools_and_the_hooks_for_tools() -> None:
    async def run(args: ToolArgs, ctx: ToolContext) -> str:
        return ""

    async def stop(stopping: Any) -> Continue:
        return Continue("more")

    async def block(use: Any) -> Any:
        raise ValueError("no")

    hooks = Hooks()
    hooks.on_stop("s", stop)
    hooks.on_pre_tool_use("block", block)
    tools = ToolRegistry([Tool(name, "A tool.", ToolArgs, run) for name in ("read", "write")])
    loop = AgentLoop(ModelGateway(MockProvider([])), ToolExecutor(tools), hooks=hooks)
    limited = loop.limited("Only read.", ["read"])
    assert limited.registry.names == ["read"]
    assert (limited.gateway, limited.limits) == (loop.gateway, loop.limits)
    stopping = Stopping(uuid4(), "answer", 0)
    assert await loop.hooks.stop(stopping) == "more"
    assert await limited.hooks.stop(stopping) is None
    assert await limited.hooks.pre_tool_use(None)  # type: ignore[arg-type]


@pytest.mark.parametrize(("has_key", "transient"), [(True, True), (False, False)])
def test_a_write_that_was_interrupted_too_often(has_key: bool, transient: bool) -> None:
    """With a key it can do no harm to call it once more, so the user must be asked about it."""
    result = ToolResult(
        call_id="c", name="t", status="error", content="", error_code=ToolErrorCode.INTERRUPTED
    )
    call: Any = SimpleNamespace(result=result, side_effect=SideEffect.LOCAL, retry_safe=True)
    run: Any = SimpleNamespace(
        status=RunStatus.SUCCEEDED, status_reason=None, cancel_requested=False
    )
    assert _read(run, call, has_key=has_key) == (ToolOutcome.FAILED, "interrupted", transient)
    run.cancel_requested = True  # just before it ended
    assert _read(run, call, has_key=has_key) == (ToolOutcome.CANCELLED, "", False)


async def test_what_is_done_again_the_next_day_gets_only_the_rest_of_the_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    budgets: list[Budget] = []
    used = BudgetUsage(
        steps=3,
        tokens=TokenUsage(input_tokens=30_000, output_tokens=5_000),
        cost_usd=Decimal("0.3"),
        wall_seconds=100,
        tool_calls=4,
    )

    class Stopped(Runs):
        """Each run ends for want of daily tokens, after it has used some of its budget."""

        def __init__(self) -> None: ...

        async def _finished(self, *args: Any, budget: Budget, **kwargs: Any) -> Any:
            budgets.append(budget)
            return SimpleNamespace(
                id=uuid4(),
                usage=used,
                status=RunStatus.FAILED,
                status_reason=OUT_OF_DAILY_TOKENS,
                cancel_requested=False,
                tainted=False,
            )

    asked: list[str] = []

    def answer(question: dict[str, Any]) -> dict[str, Any]:
        asked.append(question["about"])
        return {"about": question["about"], "answer": GO_ON}

    monkeypatch.setattr("polaris.workflow.runs.interrupt", answer)
    given = Budget(
        max_steps=10,
        max_total_tokens=100_000,
        max_cost_usd=Decimal(1),
        max_wall_seconds=400,
        max_tool_calls=20,
    )
    task = Subtask("t", "plan", "1", "ann", tainted=False)
    result = await Stopped().run(task, [], profile="p", budget=given)
    assert [
        (b.max_steps, b.max_total_tokens, b.max_cost_usd, b.max_wall_seconds, b.max_tool_calls)
        for b in budgets
    ] == [
        (10, 100_000, Decimal(1), 400, 20),
        (7, 65_000, Decimal("0.7"), 300, 16),
        (4, 30_000, Decimal("0.4"), 200, 12),
    ]
    # Nothing useful is left for a fourth one, so the user is not asked about it.
    assert len(asked) == 2
    assert (result.status, result.reason) == (RunStatus.FAILED, "budget")
    assert len(result.used) == 3
