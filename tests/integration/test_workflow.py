"""Workflows on top of the harness (T4.1), with a small graph that exists only here."""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import replace
from operator import add
from types import SimpleNamespace
from typing import Annotated, Any
from uuid import UUID

import pytest
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncEngine

from polaris.api.service import Service
from polaris.core.broadcast import Broadcaster
from polaris.core.budget import Budget, BudgetUsage
from polaris.core.events import (
    InvocationStatus,
    ModelResponseRecorded,
    RunStatus,
    ToolInvocationUpdated,
)
from polaris.core.ids import invocation_id
from polaris.core.journal import IdempotencyConflict, Journal
from polaris.core.loop import AgentLoop
from polaris.core.messages import ToolCall, UserMessage
from polaris.core.profiles import PROGRAM
from polaris.core.sessions import Sessions
from polaris.core.worker import Worker
from polaris.db import create_engine
from polaris.model.gateway import ModelGateway
from polaris.model.types import (
    Finish,
    ModelEvent,
    ModelRequest,
    TextDelta,
    ToolCallComplete,
    Usage,
)
from polaris.tools.executor import ToolError, ToolExecutor, ToolUnavailable
from polaris.tools.registry import SideEffect, Tool, ToolArgs, ToolContext, ToolRegistry
from polaris.workflow import graph as graphs
from polaris.workflow.program import program_profile
from polaris.workflow.runs import Runs, StillRunning, Subtask, ToolOutcome, ask
from polaris.workflow.state import WorkflowState, share, total_usage

pytestmark = pytest.mark.integration

USER = "kevin"
RESEARCHER = "researcher"
S = InvocationStatus


class Args(ToolArgs):
    q: str = ""


class Provider:
    """Says "about QUESTION". A question "use TOOL ..." calls that tool first."""

    def __init__(self) -> None:
        self.questions: Counter[str] = Counter()
        self.tools: list[list[str]] = []
        self.gate: asyncio.Event | None = None

    async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelEvent, None]:
        question = next(m.content for m in reversed(request.messages) if m.role == "user")
        self.questions[question] += 1
        self.tools.append([tool["function"]["name"] for tool in request.tools])
        if self.gate:
            await self.gate.wait()
        yield Usage(100, 10)
        words = question.split()
        if words[0] == "use" and request.messages[-1].role != "tool":
            yield ToolCallComplete("c", words[1], {})
            yield Finish("tool_calls")
        else:
            yield TextDelta(f"about {question}")
            yield Finish("stop")


class Setup:
    def __init__(self, engine: AsyncEngine):
        self.engine = engine
        self.provider = Provider()
        self.called: list[str] = []
        self.failures: list[Exception] = []  # of the next calls of ``record`` or ``once``
        self.broadcaster = Broadcaster()
        self.journal = Journal(engine, self.broadcaster.notify)

        def tool(name: str, **options: Any) -> Tool[Args]:
            async def run(args: Args, ctx: ToolContext) -> str:
                self.called.append(f"{name} {args.q}".strip())
                if name in {"record", "once"} and self.failures:
                    raise self.failures.pop(0)
                return f"{name} done"

            options = {"data_egress": False, "untrusted_output": False, **options}
            return Tool(name, "A tool.", Args, run, **options)

        none, local = SideEffect.NONE, SideEffect.LOCAL
        self.chat_tools = ToolRegistry(
            [
                tool("look", side_effect=none),
                tool("web", side_effect=none, untrusted_output=True),
                tool("write", side_effect=local),
                tool("send", side_effect=SideEffect.EXTERNAL, data_egress=True),
            ]
        )
        self.program_tools = self.chat_tools.extended(
            [
                tool("record", side_effect=local, retry_safe=True),
                tool("once", side_effect=local),
            ]
        )

    def loop(self, tools: ToolRegistry) -> AgentLoop:
        return AgentLoop(ModelGateway(self.provider), ToolExecutor(tools))

    @asynccontextmanager
    async def working(
        self, *, researcher: bool = True, scope: Sequence[str] = ("look", "web")
    ) -> AsyncIterator[Runs]:
        limited = self.loop(self.chat_tools.subset(scope))
        profiles: dict[str, Any] = {PROGRAM: program_profile(self.program_tools)}
        if researcher:
            profiles[RESEARCHER] = lambda given: limited
        worker = Worker(
            self.engine,
            self.loop(self.chat_tools),
            journal=self.journal,
            profiles=profiles,
            retry_delay_s=0.01,
            takeover_delay_s=0.0,
            lock_wait_s=2.0,
        )
        task = asyncio.create_task(worker.run())
        try:
            async with asyncio.timeout(20):
                yield Runs(
                    self.journal,
                    self.broadcaster,
                    worker.submit,
                    retry_delays_s=(0.01, 0.02),
                )
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def decide(self, run_id: UUID, decision: InvocationStatus, about: S) -> None:
        [call] = await self.journal.invocations(run_id, user_id=USER)
        await self.journal.decide(run_id, call.id, decision, user_id=USER, about=about)

    async def count(self, table: str) -> int:
        async with self.engine.connect() as conn:
            query = text(f"SELECT count(*) FROM {table}")
            return int((await conn.execute(query)).scalar_one())


@pytest.fixture
async def setup(new_database: Callable[..., str]) -> AsyncIterator[Setup]:
    engine = create_engine(new_database())
    yield Setup(engine)
    await engine.dispose()


def task(item: str = "i", *, tainted: bool = False, **options: Any) -> Subtask:
    return Subtask("t", "n", item, USER, tainted, **options)


def question(content: str) -> list[UserMessage]:
    return [UserMessage(content=content)]


# --- runs ---


async def test_the_same_place_is_done_once_also_at_the_same_time(setup: Setup) -> None:
    async with setup.working() as runs:

        async def once(content: str = "q") -> Any:
            return await runs.run(task(), question(content), profile=RESEARCHER, budget=Budget())

        results = await asyncio.gather(*(once() for _ in range(5)))
        again = await once()
        with pytest.raises(IdempotencyConflict, match="input"):
            await once("another")
        with pytest.raises(IdempotencyConflict, match="profile"):
            await runs.run(task(), question("q"), profile="chat", budget=Budget())
        other = await runs.run(task(attempt=2), question("q"), profile=RESEARCHER, budget=Budget())

    assert {r.run_id for r in results} == {again.run_id}
    assert (again.status, again.text) == (RunStatus.SUCCEEDED, "about q")
    assert total_usage(again.used).tokens.total == 110
    assert other.run_id != again.run_id
    assert setup.provider.questions == {"q": 2}  # one for each attempt


async def test_waiting_has_a_limit_and_the_run_goes_on(setup: Setup) -> None:
    setup.provider.gate = asyncio.Event()
    async with setup.working() as runs:
        runs._timeout_s = 0.1
        with pytest.raises(StillRunning):
            await runs.run(task(), question("q"), profile=RESEARCHER, budget=Budget())
        setup.provider.gate.set()
        runs._timeout_s = 10
        done = await runs.run(task(), question("q"), profile=RESEARCHER, budget=Budget())
    assert done.text == "about q"
    assert setup.provider.questions["q"] == 1


async def test_waiting_ends_at_once_and_reads_little(
    setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup.provider.gate = asyncio.Event()
    reads = 0
    get_run = setup.journal.get_run

    async def counting(run_id: UUID, *, user_id: str | None) -> Any:
        nonlocal reads
        reads += 1
        return await get_run(run_id, user_id=user_id)

    async with setup.working() as runs:
        runs._poll_s = 1000  # only the writes wake it
        waiting = asyncio.create_task(
            runs.run(task(), question("q"), profile=RESEARCHER, budget=Budget())
        )
        await asyncio.sleep(0.3)
        monkeypatch.setattr(setup.journal, "get_run", counting)
        await asyncio.sleep(0.3)
        assert reads == 0
        setup.provider.gate.set()
        assert (await waiting).status is RunStatus.SUCCEEDED
        assert reads <= 5


async def died_after_asking(setup: Setup, tool: str, known: bool = False) -> Subtask:
    """The worker died after the model had asked for the tool. No registry had it then, or it
    was harmless (``known``)."""

    async def nothing(args: Args, ctx: ToolContext) -> str:
        return ""

    harmless = Tool(tool, "A tool.", Args, nothing, side_effect=SideEffect.NONE)
    then = ToolRegistry([harmless] if known else [])
    place, call = task(), ToolCall(id="c", name=tool)
    await setup.journal.create_run(
        place.run_id(),
        question(f"use {tool}"),
        user_id=USER,
        budget=Budget(),
        parent_ref="t:n:i",
        profile=RESEARCHER,
    )
    await setup.journal.set_status(place.run_id(), RunStatus.RUNNING)
    pending = ToolInvocationUpdated(
        invocation_id=invocation_id(place.run_id(), 1, 0),
        step_no=1,
        call_index=0,
        tool_name=tool,
        status=S.PENDING,
    )
    asked = ModelResponseRecorded(
        step_no=1,
        tool_calls=(call,),
        finish_reason="tool_calls",
        run_usage=BudgetUsage(steps=1),
    )
    await setup.journal.sink(place.run_id(), then)(asked, pending)
    return place


async def test_the_scope_of_the_tools_holds_after_a_crash(setup: Setup) -> None:
    """The worker died after the model had asked for a tool that the run must not have."""
    place = await died_after_asking(setup, "write")
    async with setup.working() as runs:
        done = await runs.run(place, question("use write"), profile=RESEARCHER, budget=Budget())
    [stored] = await setup.journal.invocations(done.run_id, user_id=USER)
    assert stored.result and stored.result.error_code == "unknown_tool"
    assert setup.called == []
    assert setup.provider.tools == [["look", "web"]]  # and the first answer is not asked for again


@pytest.mark.parametrize("known", [False, True])
async def test_a_call_counts_as_what_it_was_when_it_started(setup: Setup, known: bool) -> None:
    """Else a write that was unknown, or harmless, when the model asked for it could be repeated."""
    place = await died_after_asking(setup, "write", known)
    setup.chat_tools = ToolRegistry(
        [t for name in ("look", "write") if (t := setup.chat_tools.get(name))]
    )
    async with setup.working(scope=("look", "write")) as runs:
        await runs.run(place, question("use write"), profile=RESEARCHER, budget=Budget())
    [stored] = await setup.journal.invocations(place.run_id(), user_id=USER)
    assert setup.called == ["write"]
    assert (stored.side_effect, stored.retry_safe) == (SideEffect.LOCAL, False)


async def test_an_unknown_profile_fails_and_gets_no_other_one(setup: Setup) -> None:
    async with setup.working(researcher=False) as runs:
        done = await runs.run(task(), question("q"), profile=RESEARCHER, budget=Budget())
    assert (done.status, done.reason) == (RunStatus.FAILED, "unknown_profile:researcher")
    assert not setup.provider.questions


async def test_subtasks_are_no_part_of_the_conversation(setup: Setup) -> None:
    sessions = Sessions(setup.engine, setup.journal)
    session = await sessions.create(user_id=USER)
    async with setup.working() as runs:
        place = task(session_id=session.id)
        await runs.run(place, question("q"), profile=RESEARCHER, budget=Budget())
        await runs.call_tool(replace(place, item="tool"), "look", {})
    assert await setup.count("runs WHERE session_id IS NOT NULL") == 2
    assert await setup.count("messages") == 0
    assert await setup.count("run_memories") == 0
    assert (await sessions.get(session.id, user_id=USER)).active_run_id is None


# --- program runs ---


async def test_a_program_run_calls_its_one_tool(setup: Setup) -> None:
    async with setup.working() as runs:
        done = await runs.call_tool(task(), "record", {"q": "x"})
        again = await runs.call_tool(task(), "record", {"q": "x"})
        with pytest.raises(IdempotencyConflict):
            await runs.call_tool(task(), "record", {"q": "y"})
    assert done == again
    assert (done.outcome, done.tainted) == (ToolOutcome.OK, False)
    assert done.result and done.result.content == "record done"
    assert total_usage(done.used).tokens.total == 0 and len(done.used) == 1
    assert setup.called == ["record x"]
    run = await setup.journal.get_run(task().run_id(1), user_id=USER)
    assert (run.profile, run.status, run.parent_ref) == ("program", "succeeded", "t:n:i")
    assert not setup.provider.questions


async def test_a_model_cannot_reach_a_tool_for_programs(setup: Setup) -> None:
    async with setup.working() as runs:
        done = await runs.run(task(), question("use record"), profile="chat", budget=Budget())
    [call] = await setup.journal.invocations(done.run_id, user_id=USER)
    assert call.result and call.result.error_code == "unknown_tool"


@pytest.mark.parametrize(
    ("tool", "failures", "outcome", "reason", "transient", "calls"),
    [
        ("record", [ToolUnavailable("down")], "ok", "", False, 2),
        ("record", [ToolUnavailable("down")] * 3, "failed", "unavailable", True, 3),
        ("record", [ValueError("x"), TimeoutError()], "ok", "", False, 3),
        ("record", [ToolError("no")], "failed", "tool_failed", False, 1),
        ("once", [ToolUnavailable("down")], "failed", "unavailable", False, 1),
        ("missing", [], "failed", "unknown_tool", False, 1),
    ],
)
async def test_only_a_passing_failure_is_tried_again(
    setup: Setup,
    tool: str,
    failures: list[Exception],
    outcome: str,
    reason: str,
    transient: bool,
    calls: int,
) -> None:
    setup.failures = list(failures)
    async with setup.working() as runs:
        done = await runs.call_tool(task(), tool, {}, has_key=True)
        made = len(setup.called)
        assert await runs.call_tool(task(), tool, {}, has_key=True) == done  # the node runs again
    assert (done.outcome, done.reason, done.transient) == (outcome, reason, transient)
    assert await setup.count("runs") == calls
    assert len(setup.called) == made


async def test_a_wrong_argument_is_not_tried_again(setup: Setup) -> None:
    async with setup.working() as runs:
        done = await runs.call_tool(task(), "record", {"nonsense": 1})
    assert (done.outcome, done.reason) == (ToolOutcome.FAILED, "invalid_arguments")
    assert await setup.count("runs") == 1


async def test_a_write_without_a_key_of_its_own_is_made_once(setup: Setup) -> None:
    """Such a note was stored, but the answer got lost. Another run would store another one."""
    setup.failures = [ConnectionError("lost")]
    async with setup.working() as runs:
        done = await runs.call_tool(task(), "record", {})
    assert (done.outcome, done.reason) == (ToolOutcome.FAILED, "internal_error")
    assert setup.called == ["record"]


async def test_the_taint_of_a_failed_call_stays(setup: Setup) -> None:
    calls = 0
    started_tainted: list[bool] = []

    async def flaky(args: Args, ctx: ToolContext) -> str:
        nonlocal calls
        calls += 1
        run = await setup.journal.get_run(ctx.run_id, user_id=None)
        started_tainted.append(run.tainted)
        if calls == 1:
            await asyncio.sleep(5)
        raise ToolError("no")

    options: dict[str, Any] = {
        "side_effect": SideEffect.NONE,
        "data_egress": False,
        "timeout_s": 0.05,
    }
    setup.program_tools.register(Tool("flaky", "A tool.", Args, flaky, **options))
    async with setup.working() as runs:
        done = await runs.call_tool(task(), "flaky", {})
    assert started_tainted == [False, True]  # so its permission was checked with it
    [timed_out] = await setup.journal.invocations(task().run_id(1), user_id=USER)
    assert timed_out.result and timed_out.result.error_code == "timeout"
    assert (done.reason, done.tainted, len(done.used)) == ("tool_failed", True, 2)


async def test_a_result_that_cannot_be_used_is_no_success(setup: Setup) -> None:
    async def odd(args: Args, ctx: ToolContext) -> Any:
        return 7

    setup.program_tools.register(Tool("odd", "A tool.", Args, odd, side_effect=SideEffect.NONE))
    async with setup.working() as runs:
        done = await runs.call_tool(task(), "odd", {})
    assert (done.outcome, done.reason) == (ToolOutcome.FAILED, "invalid_output")


# --- the graph ---


class State(WorkflowState):
    topics: list[str]
    items: list[str]
    answers: Annotated[list[str], add]
    confirmed: bool
    record: str
    parallel: Budget | None


class Demo:
    """plan -> confirm (asks) -> research (one run for each topic) -> record (a tool) -> end"""

    def __init__(
        self,
        runs: Runs,
        tool: str = "record",
        die_after: Sequence[str] = (),
        total: Budget | None = None,
    ):
        self.runs, self.tool = runs, tool
        self.die_after = set(die_after)
        self.total = total or Budget()
        self.entered: Counter[str] = Counter()

    def _task(self, state: Any, node: str, item: str = "") -> Subtask:
        return Subtask("demo", node, item, USER, state["tainted"])

    def _maybe_die(self, node: str) -> None:
        self.entered[node] += 1
        if node in self.die_after:  # the runs are done, but the graph does not know yet
            self.die_after.remove(node)
            raise ConnectionError("the process died")

    async def plan(self, state: State) -> dict[str, Any]:
        done = await self.runs.run(
            self._task(state, "plan"), question("plan"), profile=RESEARCHER, budget=Budget()
        )
        self._maybe_die("plan")
        return {**done.state, "items": state["topics"]}

    async def confirm(self, state: State) -> dict[str, Any]:
        return {"confirmed": ask("plan", items=state["items"])}

    def fan_out(self, state: State) -> list[Send] | str:
        budget = share(self.total, state["used"], len(state["items"]))
        if not state["confirmed"] or budget is None:
            return END
        return [
            Send("research", {"item": i, "tainted": state["tainted"], "budget": budget})
            for i in state["items"]
        ]

    async def research(self, given: dict[str, Any]) -> dict[str, Any]:
        done = await self.runs.run(
            self._task(given, "research", given["item"]),
            question(given["item"]),
            profile=RESEARCHER,
            budget=given["budget"],
        )
        self._maybe_die(f"research {given['item']}")
        return {**done.state, "answers": [done.text]}

    async def record(self, state: State) -> dict[str, Any]:
        done = await self.runs.call_tool(self._task(state, "record"), self.tool, {})
        self._maybe_die("record")
        return {**done.state, "record": done.outcome.value}

    def build(self, saver: Any) -> Any:
        builder = StateGraph(State)
        builder.add_node("plan", self.plan)
        builder.add_node("confirm", self.confirm)
        builder.add_node("research", self.research)  # type: ignore[arg-type]
        builder.add_node("record", self.record)
        builder.add_edge(START, "plan")
        builder.add_edge("plan", "confirm")
        builder.add_conditional_edges("confirm", self.fan_out, ["research", END])
        builder.add_edge("research", "record")
        builder.add_edge("record", END)
        return builder.compile(checkpointer=saver)


def libpq(engine: AsyncEngine) -> str:
    url = make_url(engine.url).set(drivername="postgresql")
    return url.render_as_string(hide_password=False)


async def test_the_demo_from_start_to_end(setup: Setup) -> None:
    async with setup.working() as runs, graphs.checkpointer(libpq(setup.engine)) as saver:
        graph = Demo(runs).build(saver)
        waiting = await graphs.start(graph, "demo", {"topics": ["a", "b"]})
        [asked] = waiting["__interrupt__"]
        assert asked.value == {"about": "plan", "items": ["a", "b"]}
        with pytest.raises(ValueError, match="does not wait"):
            await graphs.resume(graph, "demo", {"other": True})
        done = await graphs.resume(graph, "demo", {"plan": True})

    assert sorted(done["answers"]) == ["about a", "about b"]
    assert (done["record"], done["tainted"]) == ("ok", False)
    assert (
        total_usage(done["used"]).tokens.total == 330 and total_usage(done["used"]).tool_calls == 1
    )
    assert setup.provider.questions == {"plan": 1, "a": 1, "b": 1}
    async with setup.engine.connect() as conn:
        rows = await conn.execute(
            text(
                "SELECT budget_json->>'max_total_tokens' FROM runs "
                "WHERE parent_ref LIKE '%research%'"
            )
        )
        # 80 percent of what the plan has left of 200000, for two.
        assert [int(tokens) for (tokens,) in rows] == [79_956, 79_956]


@pytest.mark.parametrize("node", ["plan", "research a", "research b", "record"])
async def test_a_node_that_runs_again_repeats_no_work(setup: Setup, node: str) -> None:
    """The graph dies after the work of the node and before it is stored in the state."""
    async with setup.working() as runs, graphs.checkpointer(libpq(setup.engine)) as saver:
        demo = Demo(runs, die_after=[node])

        async def until_it_dies() -> None:
            await graphs.start(demo.build(saver), "demo", {"topics": ["a", "b"]})
            await graphs.resume(demo.build(saver), "demo", {"plan": True})

        with pytest.raises(ConnectionError):
            await until_it_dies()
    # Another process, with nothing but the database.
    async with setup.working() as runs, graphs.checkpointer(libpq(setup.engine)) as saver:
        second = Demo(runs)
        done = await graphs.go_on(second.build(saver), "demo")
        if "__interrupt__" in done:
            done = await graphs.resume(second.build(saver), "demo", {"plan": True})
        assert second.entered[node] == 1
    assert sorted(done["answers"]) == ["about a", "about b"]
    assert total_usage(done["used"]).tokens.total == 330
    assert setup.provider.questions == {"plan": 1, "a": 1, "b": 1}
    assert setup.called == ["record"]


@pytest.mark.parametrize("allowed", [True, False])
async def test_an_approval_stops_the_graph_as_well(setup: Setup, allowed: bool) -> None:
    async with setup.working() as runs, graphs.checkpointer(libpq(setup.engine)) as saver:
        graph = Demo(runs, tool="send").build(saver)
        await graphs.start(graph, "demo", {"topics": ["a"]})
        waiting = await graphs.resume(graph, "demo", {"plan": True})
        [asked] = waiting["__interrupt__"]
        run_id = UUID(asked.value["run_id"])
        assert asked.value["action"] == "approve" and setup.called == []

        # Nobody has decided yet, so it asks the same again.
        waiting = await graphs.resume(graph, "demo", {asked.value["about"]: None})
        [again] = waiting["__interrupt__"]
        assert again.value == asked.value

        await setup.decide(run_id, S.PENDING if allowed else S.DENIED, S.AWAITING_APPROVAL)
        done = await graphs.resume(graph, "demo", {again.value["about"]: None})
    assert done["record"] == ("ok" if allowed else "failed")
    assert setup.called == (["send"] if allowed else [])


async def test_taint_goes_down_and_up(setup: Setup) -> None:
    async with setup.working() as runs, graphs.checkpointer(libpq(setup.engine)) as saver:
        graph = Demo(runs, tool="send").build(saver)
        await graphs.start(graph, "demo", {"topics": ["use web", "b"]})
        waiting = await graphs.resume(graph, "demo", {"plan": True})
        run_id = UUID(waiting["__interrupt__"][0].value["run_id"])
        snapshot = await graph.aget_state(graphs.config_for("demo"))
        assert snapshot.values["tainted"]  # from one of the two runs
        assert (await setup.journal.get_run(run_id, user_id=None)).tainted
        clean = Subtask("demo", "research", "b", USER, False)
        assert not (await setup.journal.get_run(clean.run_id(), user_id=None)).tainted
        await runs.call_tool(task(tainted=True), "look", {})
    assert (await setup.journal.get_run(task().run_id(1), user_id=None)).tainted


async def test_an_ended_run_becomes_tainted_with_its_workflow(setup: Setup) -> None:
    async with setup.working() as runs:
        first = await runs.call_tool(task(), "look", {})
        second = await runs.call_tool(task(tainted=True), "look", {})
    assert (first.tainted, second.tainted) == (False, True)


async def test_too_little_budget_starts_no_more_runs(setup: Setup) -> None:
    async with setup.working() as runs, graphs.checkpointer(libpq(setup.engine)) as saver:
        graph = Demo(runs, total=Budget(max_total_tokens=9_000)).build(saver)
        await graphs.start(graph, "demo", {"topics": ["a", "b"]})
        done = await graphs.resume(graph, "demo", {"plan": True})
    assert "record" not in done and setup.provider.questions == {"plan": 1}


async def test_an_unclear_outcome_waits_for_the_user(setup: Setup) -> None:
    async def lost(args: Args, ctx: ToolContext) -> str:
        setup.called.append("lost")
        raise RuntimeError("the connection broke")

    setup.program_tools.register(
        Tool("lost", "A tool.", Args, lost, side_effect=SideEffect.LOCAL, data_egress=False)
    )
    async with setup.working() as runs, graphs.checkpointer(libpq(setup.engine)) as saver:
        graph = Demo(runs, tool="lost").build(saver)
        await graphs.start(graph, "demo", {"topics": ["a"]})
        waiting = await graphs.resume(graph, "demo", {"plan": True})
        [asked] = waiting["__interrupt__"]
        assert asked.value["action"] == "decide"
        await setup.decide(UUID(asked.value["run_id"]), S.SUCCEEDED, S.UNKNOWN)
        done = await graphs.resume(graph, "demo", {asked.value["about"]: None})
    assert done["record"] == "ok" and setup.called == ["lost"]


async def test_a_cancelled_run_is_not_a_failure(setup: Setup) -> None:
    async with setup.working() as runs, graphs.checkpointer(libpq(setup.engine)) as saver:
        graph = Demo(runs, tool="send").build(saver)
        await graphs.start(graph, "demo", {"topics": ["a"]})
        waiting = await graphs.resume(graph, "demo", {"plan": True})
        [asked] = waiting["__interrupt__"]
        await setup.journal.request_cancel(UUID(asked.value["run_id"]), user_id=USER)
        done = await graphs.resume(graph, "demo", {asked.value["about"]: None})
    assert done["record"] == "cancelled"


async def test_two_branches_wait_for_different_answers(setup: Setup) -> None:
    class Two(WorkflowState):
        done: Annotated[list[str], add]

    async with setup.working() as runs, graphs.checkpointer(libpq(setup.engine)) as saver:

        async def call(given: dict[str, Any]) -> dict[str, Any]:
            place = Subtask("two", "call", given["item"], USER, False)
            result = await runs.call_tool(place, "send", {"q": given["item"]})
            return {**result.state, "done": [f"{given['item']} {result.outcome}"]}

        builder = StateGraph(Two)
        builder.add_node("call", call)  # type: ignore[arg-type]
        builder.add_conditional_edges(
            START, lambda state: [Send("call", {"item": item}) for item in "ab"], ["call"]
        )
        builder.add_edge("call", END)
        graph = builder.compile(checkpointer=saver)
        waiting = await graphs.start(graph, "two", {"done": []})
        ids = {item: Subtask("two", "call", item, USER, False).run_id(1) for item in ("a", "b")}
        asked = {i.value["run_id"]: i.value["about"] for i in waiting["__interrupt__"]}
        assert set(asked) == {str(run_id) for run_id in ids.values()}

        await setup.decide(ids["b"], S.PENDING, S.AWAITING_APPROVAL)
        waiting = await graphs.resume(graph, "two", {asked[str(ids["b"])]: None})
        assert [i.value["run_id"] for i in waiting["__interrupt__"]] == [str(ids["a"])]
        assert setup.called == ["send b"]
        await setup.decide(ids["a"], S.DENIED, S.AWAITING_APPROVAL)
        done = await graphs.resume(graph, "two", {asked[str(ids["a"])]: None})
    assert sorted(done["done"]) == ["a failed", "b ok"]
    assert setup.called == ["send b"]


async def test_an_answer_to_an_earlier_question_is_not_taken_for_a_later_one(
    setup: Setup,
) -> None:
    """When the node runs again after the approval, only the second question is left."""

    class One(WorkflowState):
        said: str

    async with setup.working() as runs, graphs.checkpointer(libpq(setup.engine)) as saver:

        async def node(state: One) -> dict[str, Any]:
            await runs.call_tool(Subtask("one", "node", "", USER, False), "send", {})
            return {"said": ask("next", hint="retry or skip")}

        builder = StateGraph(One)
        builder.add_node("node", node)
        builder.add_edge(START, "node")
        graph = builder.compile(checkpointer=saver)
        waiting = await graphs.start(graph, "one", {"said": ""})
        asked = waiting["__interrupt__"][0].value
        await setup.decide(UUID(asked["run_id"]), S.PENDING, S.AWAITING_APPROVAL)
        waiting = await graphs.resume(graph, "one", {asked["about"]: "approved"})
        assert waiting["__interrupt__"][0].value["about"] == "next"
        assert (await graphs.resume(graph, "one", {"next": "skip"}))["said"] == "skip"


async def test_the_server_gives_programs_the_tools_that_no_model_has(setup: Setup) -> None:
    record = setup.program_tools.get("record")
    assert record

    async def nothing() -> None:
        pass

    host: Any = SimpleNamespace(tools=[], program_tools=[record], start=nothing, stop=nothing)
    service = Service(setup.engine, setup.loop(ToolRegistry()), mcp=host)
    await service.start()
    try:
        runs = Runs(service.journal, service.broadcaster, service.worker.submit)
        async with asyncio.timeout(20):
            done = await runs.call_tool(task(), "record", {})
            note = await runs.call_tool(task("note"), "save_note", {"title": "t", "body": "b"})
    finally:
        await service.stop()
    assert done.outcome is ToolOutcome.OK and setup.called == ["record"]
    assert note.outcome is ToolOutcome.OK  # also those that a model has
    assert "record" not in service.registry.names


async def test_the_state_is_stored_before_the_next_node_starts(setup: Setup) -> None:
    """A kill leaves nothing to clean up, so what a node was started with must be there."""
    seen: list[Any] = []

    async with graphs.checkpointer(libpq(setup.engine)) as saver:

        async def one(state: WorkflowState) -> dict[str, Any]:
            return {"tainted": True}

        async def two(state: WorkflowState) -> dict[str, Any]:
            async with graphs.checkpointer(libpq(setup.engine)) as other:
                stored = await other.aget_tuple(graphs.config_for("kill"))
            seen.append(stored and stored.checkpoint["channel_values"].get("tainted"))
            return {}

        builder = StateGraph(WorkflowState)
        builder.add_node("one", one)
        builder.add_node("two", two)
        builder.add_edge(START, "one")
        builder.add_edge("one", "two")
        await graphs.start(builder.compile(checkpointer=saver), "kill", {"tainted": False})
    assert seen == [True]


async def test_a_decision_before_the_question_was_stored_is_found(setup: Setup) -> None:
    async with setup.working() as runs, graphs.checkpointer(libpq(setup.engine)) as saver:
        graph = Demo(runs, tool="send").build(saver)
        waiting = await graphs.start(graph, "demo", {"topics": ["a"]})
        assert await runs.decided(waiting) == {}  # a question of the graph itself
        waiting = await graphs.resume(graph, "demo", {"plan": True})
        assert await runs.decided(waiting) == {}
        asked = waiting["__interrupt__"][0].value
        await setup.decide(UUID(asked["run_id"]), S.DENIED, S.AWAITING_APPROVAL)
        assert await runs.decided(waiting) == {asked["about"]: None}
        done = await graphs.resume(graph, "demo", await runs.decided(waiting))
    assert done["record"] == "failed"


async def test_a_settled_question_is_found_although_the_run_has_the_next_one(setup: Setup) -> None:
    async def breaks(args: Args, ctx: ToolContext) -> str:
        raise RuntimeError("the connection broke")

    setup.program_tools.register(
        Tool("breaks", "A tool.", Args, breaks, side_effect=SideEffect.EXTERNAL)
    )
    async with setup.working() as runs, graphs.checkpointer(libpq(setup.engine)) as saver:
        graph = Demo(runs, tool="breaks").build(saver)
        await graphs.start(graph, "demo", {"topics": ["a"]})
        waiting = await graphs.resume(graph, "demo", {"plan": True})
        approval = waiting["__interrupt__"][0].value
        run_id = UUID(approval["run_id"])
        await setup.decide(run_id, S.PENDING, S.AWAITING_APPROVAL)
        async with asyncio.timeout(20):
            while (await setup.journal.get_run(run_id, user_id=None)).status in {
                RunStatus.PAUSED,
                RunStatus.QUEUED,
                RunStatus.RUNNING,
            }:
                await asyncio.sleep(0.02)
        waiting = await graphs.resume(graph, "demo", await runs.decided(waiting))
        [decision] = waiting["__interrupt__"]
        assert (approval["action"], decision.value["action"]) == ("approve", "decide")
        assert await runs.decided(waiting) == {}


async def test_only_questions_of_runs_are_answered_by_runs(setup: Setup) -> None:
    async with setup.working() as runs:
        done = await runs.call_tool(task(), "look", {})
        [run_id] = done.used
        own = SimpleNamespace(value={"about": "retry", "run_id": run_id})
        assert await runs.decided({"__interrupt__": [own]}) == {}
    with pytest.raises(ValueError, match="questions of runs"):
        ask("run:x")


async def test_two_branches_can_wait_for_the_same_run(setup: Setup) -> None:
    async with setup.working() as runs, graphs.checkpointer(libpq(setup.engine)) as saver:

        async def call(given: dict[str, Any]) -> dict[str, Any]:
            return dict((await runs.call_tool(task(), "send", {})).state)

        builder = StateGraph(WorkflowState)
        builder.add_node("call", call)  # type: ignore[arg-type]
        builder.add_conditional_edges(START, lambda state: [Send("call", {})] * 2, ["call"])
        graph = builder.compile(checkpointer=saver)
        waiting = await graphs.start(graph, "same", {"tainted": False})
        assert len(waiting["__interrupt__"]) == 2
        await setup.decide(task().run_id(1), S.PENDING, S.AWAITING_APPROVAL)
        done = await graphs.resume(graph, "same", await runs.decided(waiting))
    assert "__interrupt__" not in done and len(setup.called) == 1


async def test_the_same_topic_twice_is_paid_once(setup: Setup) -> None:
    async with setup.working() as runs, graphs.checkpointer(libpq(setup.engine)) as saver:
        graph = Demo(runs).build(saver)
        await graphs.start(graph, "demo", {"topics": ["a", "a"]})
        done = await graphs.resume(graph, "demo", {"plan": True})
    assert setup.provider.questions["a"] == 1
    assert total_usage(done["used"]).tokens.total == 220


async def test_an_answer_goes_to_one_question_and_only_once(setup: Setup) -> None:
    entered = 0

    async def node(state: dict[str, Any]) -> dict[str, Any]:
        nonlocal entered
        answer = ask(state["about"])
        entered += 1
        await asyncio.sleep(0.05)
        return {"tainted": bool(answer)}

    def build(saver: Any, *abouts: str) -> Any:
        builder = StateGraph(WorkflowState)
        # mypy sees an error here or not, depending on the order in which it reads the files.
        untyped: Any = node
        builder.add_node("node", untyped)
        builder.add_conditional_edges(
            START, lambda state: [Send("node", {"about": about}) for about in abouts], ["node"]
        )
        return builder.compile(checkpointer=saver)

    async with graphs.checkpointer(libpq(setup.engine)) as saver:
        same = build(saver, "x", "x")
        await graphs.start(same, "same", {"tainted": False})
        with pytest.raises(ValueError, match="both about 'x'"):
            await graphs.resume(same, "same", {"x": True})
        one = build(saver, "x")
        await graphs.start(one, "one", {"tainted": False})
        results = await asyncio.gather(
            *(graphs.resume(one, "one", {"x": True}) for _ in range(2)), return_exceptions=True
        )
    assert entered == 1
    assert sorted(type(result).__name__ for result in results) == ["ValueError", "dict"]
