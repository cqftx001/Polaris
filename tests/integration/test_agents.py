"""把任务交给另一个 Agent (core/agents.py): 让位, 唤醒, 取消, 超时, 以及谁可以委派."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone
from typing import Any
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import pytest
from sqlalchemy import select, text, update
from sqlalchemy.exc import OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeout
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from polaris.core import agents as agents_module
from polaris.core import journal as journal_module
from polaris.core.agents import MAX_RESULT_CHARS, Agent, Agents, child_run_id
from polaris.core.budget import Budget
from polaris.core.events import InvocationStatus, RunStatus, RunStatusChanged, ToolInvocationUpdated
from polaris.core.journal import Journal, StaleWorker
from polaris.core.loop import AgentLoop, invocation_id
from polaris.core.messages import ToolCall as MessageCall
from polaris.core.messages import UserMessage
from polaris.core.scheduler import PoolOptions
from polaris.core.worker import Worker
from polaris.db import agent_calls, create_engine, runs
from polaris.model.gateway import ModelGateway
from polaris.model.mock import MockProvider, Text, ToolCall
from polaris.model.types import ModelEvent, ModelRequest
from polaris.security.permissions import Permission
from polaris.security.rules import Rules
from polaris.tools.executor import ToolErrorCode, ToolExecutor
from polaris.tools.registry import SideEffect, Tool, ToolArgs, ToolContext
from tests.integration.api_server import SCRIPTS, Running, running_server
from tests.integration.test_citations import NOTES, chunk_ids, marks
from tests.integration.test_search import gateway, upload
from tests.integration.test_worker import USER, Args, Setup

pytestmark = pytest.mark.integration

R, S = RunStatus, InvocationStatus
RULES = "You read for somebody else."


def report(conclusion: str, *gaps: str) -> Text:
    return Text(json.dumps({"conclusion": conclusion, "gaps": gaps}, ensure_ascii=False))


class Task(ToolArgs):
    task: str


class Script:
    """主 Agent 按问题, 子 Agent 按任务取脚本. ``on_child`` 在子 Agent 的每次请求之前运行."""

    def __init__(self) -> None:
        self.turns: dict[str, list[list[Any]]] = {}
        self.parents: list[ModelRequest] = []
        self.children: list[ModelRequest] = []
        self.on_child: Callable[[str], Awaitable[None]] | None = None

    async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelEvent, None]:
        child = RULES in request.messages[0].content
        asked = next(m.content for m in request.messages if m.role == "user")
        step = sum(m.role == "assistant" for m in request.messages)
        (self.children if child else self.parents).append(request)
        if child and self.on_child:
            await self.on_child(asked)
        turns = self.turns.get(asked, [[report(f"{asked} is fine")]])
        async for event in MockProvider([turns[min(step, len(turns) - 1)]]).stream(request):
            yield event


class Team(Setup):
    """``reader`` 是虚构的, 说明加一个 Agent 不用改循环. ``send`` 有副作用."""

    def __init__(self, engine: AsyncEngine, *, pool: bool = False):
        super().__init__(engine)
        self.pool = pool
        self.script = Script()
        self.agent = Agent(
            "reader",
            "Reads.",
            Task,
            lambda args: args.task,
            RULES,
            (
                Tool(
                    "look",
                    "Look.",
                    Args,
                    self._look,
                    side_effect=SideEffect.NONE,
                    data_egress=False,
                ),
            ),
            timeout_s=30,
        )
        # After an agent the run is tainted, so a tool that could send something would ask.
        self.tools = self.tools.subset(["send"]).extended(self.agent.tools)
        self.offered = True
        self.local_time: Callable[[datetime], datetime] | None = None

    async def _look(self, args: Args, ctx: ToolContext) -> str:
        return "seen"

    def worker(self, **options: Any) -> Worker:
        loop = AgentLoop(ModelGateway(self.script), ToolExecutor(self.tools))
        self.agents = Agents(self.engine, self.journal, [self.agent])
        if self.pool and "pool" not in options:
            slots = options.pop("concurrency", 4)
            options["pool"] = PoolOptions(concurrency=slots, per_user=slots, lease_s=6)
        return Worker(
            self.engine,
            loop.with_agents(self.agents.tools, offered=self.offered),
            **{
                "retry_delay_s": 0.01,
                "lock_wait_s": 1.0,
                "takeover_delay_s": 0.0,
                "journal": self.journal,
                "profiles": self.agents.profiles(loop),
                "agents": self.agents,
                "local_time": self.local_time,
                **options,
            },
        )

    def asks(self, question: str, *calls: ToolCall, then: str = "done") -> None:
        """一步里叫这些工具, 然后回答."""
        self.script.turns[question] = [list(calls), [Text(then)]]

    async def ask(self, worker: Worker, question: str, **options: Any) -> UUID:
        run_id = uuid4()
        given = {"user_id": USER, "budget": Budget(), **options}
        await self.journal.create_run(run_id, [UserMessage(content=question)], **given)
        worker.submit(run_id)
        return run_id

    async def call(self, run_id: UUID, index: int = 0) -> Any:
        return (await self.journal.invocations(run_id, user_id=None))[index]

    async def events(self, run_id: UUID) -> Sequence[Any]:
        return (await self.journal.events_page(run_id, 0, user_id=None, limit=1000))[1]

    async def results(self, run_id: UUID) -> list[str]:
        calls = await self.journal.invocations(run_id, user_id=None)
        return [call.result.content for call in calls if call.result]

    async def rows(self) -> Sequence[Any]:
        async with self.engine.connect() as conn:
            query = select(agent_calls).order_by(agent_calls.c.created_at)
            return (await conn.execute(query)).all()

    async def child(self, run_id: UUID, index: int = 0) -> UUID:
        return child_run_id((await self.call(run_id, index)).id)

    def hold_children(self) -> tuple[asyncio.Event, asyncio.Event]:
        """子 Agent 到了模型那里, 等放行."""
        there, go = asyncio.Event(), asyncio.Event()

        async def hold(task: str) -> None:
            there.set()
            await go.wait()

        self.script.on_child = hold
        return there, go


READ = ToolCall("reader", {"task": "part one"})


@pytest.fixture(params=["solo", "pool"])
async def team(
    new_database: Callable[[], str], request: pytest.FixtureRequest
) -> AsyncIterator[Team]:
    engine = create_engine(new_database())
    yield Team(engine, pool=request.param == "pool")
    await engine.dispose()


def no_follow_up(worker: Worker) -> None:
    """子 run 结束的通知都丢了. 主 run 启动它的通知还在."""
    usual = worker._follow_up

    async def only_of_questions(run_id: UUID) -> None:
        if (await worker.journal.get_run(run_id, user_id=None)).profile == "chat":
            await usual(run_id)

    worker._follow_up = only_of_questions  # type: ignore[method-assign]


# --- 正常流程 ---


async def test_the_answer_comes_back_as_the_result_of_the_call(team: Team) -> None:
    team.asks("q", READ)
    team.script.turns["part one"] = [
        [ToolCall("look")],
        [report("All is well [c7].", "the weather")],
    ]
    async with team.running() as worker:
        run_id = await team.ask(worker, "q")
        run = await team.wait(run_id, R.SUCCEEDED, R.FAILED)
    assert run.status is R.SUCCEEDED
    call = await team.call(run_id)
    assert (call.status, call.attempts) == (S.SUCCEEDED, 1)
    assert "All is well" in call.result.content and "- the weather" in call.result.content
    assert "[c7]" not in call.result.content  # nobody has shown it that passage
    assert call.result.content in [m.content for m in team.script.parents[-1].messages]
    assert run.tainted

    child = await team.get(await team.child(run_id))
    assert (child.status, child.profile, child.session_id) == (R.SUCCEEDED, "agent:reader", None)
    assert child.parent_ref == f"agent:{call.id}"
    # Its steps are its own. What it took is known, and no longer reserved.
    assert (run.usage.steps, run.usage.tool_calls, child.usage.steps) == (2, 1, 2)
    [row] = await team.rows()
    assert row.settled_at and row.tokens == child.usage.tokens.total < team.agent.max_tokens
    # It has its own rules and tools, and is not told of the conversation.
    first = team.script.children[0]
    assert [tool["function"]["name"] for tool in first.tools] == ["look"]
    assert [m.role for m in first.messages] == ["system", "user"]
    changes = [
        e.payload.to_status
        for e in await team.events(run_id)
        if isinstance(e.payload, RunStatusChanged)
    ]
    assert changes == [R.QUEUED, R.RUNNING, R.WAITING, R.QUEUED, R.RUNNING, R.SUCCEEDED]


async def test_those_that_wait_take_no_place(team: Team) -> None:
    """否则一个位置就会死锁: 主 run 占着它, 等一个没有位置的子 run."""
    for index in range(4):
        team.asks(f"q{index}", ToolCall("reader", {"task": f"t{index}"}))
    async with team.running(concurrency=1) as worker:
        ids = [await team.ask(worker, f"q{index}") for index in range(4)]
        for run_id in ids:
            await team.wait(run_id, R.SUCCEEDED)
    assert len(team.script.children) == 4


async def test_several_agents_of_one_step(team: Team) -> None:
    team.asks("q", READ, ToolCall("reader", {"task": "part two"}))
    async with team.running() as worker:
        run_id = await team.ask(worker, "q")
        await team.wait(run_id, R.SUCCEEDED)
    results = await team.results(run_id)
    assert ["part one is fine" in results[0], "part two is fine" in results[1]] == [True, True]


async def test_what_changes_something_waits_for_the_result(team: Team) -> None:
    """``send`` 在前面的照常执行, 而且只有一次. 在后面的是没看到结果就要求的, 不执行."""
    team.asks("q", ToolCall("send"), READ, ToolCall("look"), ToolCall("send"))
    async with team.running() as worker:
        run_id = await team.ask(worker, "q")
        await team.wait(run_id, R.SUCCEEDED)
    calls = await team.journal.invocations(run_id, user_id=None)
    assert [c.status for c in calls] == [S.SUCCEEDED, S.SUCCEEDED, S.SUCCEEDED, S.FAILED]
    assert team.sent == [calls[0].id]
    refused = calls[3].result
    assert refused and refused.error_code == ToolErrorCode.NOT_EXECUTED
    assert "before you had the result of reader" in refused.content


async def test_an_answer_in_the_wrong_form_is_asked_for_again(team: Team) -> None:
    team.asks("q", READ, ToolCall("reader", {"task": "hopeless"}))
    team.script.turns["part one"] = [[Text("It is fine.")], [report("It is fine.")]]
    team.script.turns["hopeless"] = [[Text("secret words")]]
    async with team.running() as worker:
        run_id = await team.ask(worker, "q")
        await team.wait(run_id, R.SUCCEEDED)
    assert (await team.call(run_id, 1)).status is S.FAILED
    first, second = await team.results(run_id)
    assert "It is fine." in first
    assert "could not be used" in second and "secret" not in second


async def test_the_model_is_told_when_the_question_was_asked(team: Team) -> None:
    zone = timezone(timedelta(hours=-8))
    team.local_time = lambda moment: moment.astimezone(zone)
    team.asks("q", READ)
    async with team.running() as worker:
        run_id = uuid4()
        given = [UserMessage(content="q")]
        await team.journal.create_run(run_id, given, user_id=USER, budget=Budget())
        asked = datetime(2027, 1, 2, 7, 30, tzinfo=UTC)
        async with team.engine.begin() as conn:
            await conn.execute(update(runs).where(runs.c.id == run_id).values(created_at=asked))
        worker.submit(run_id)
        while not team.script.parents:
            await asyncio.sleep(0.01)
    told = team.script.parents[0].messages[1].content
    assert "on Friday, 2027-01-01 at 23:30 (UTC-08:00)" in told and told.endswith("\nq")
    assert "2027" not in team.script.parents[0].messages[0].content  # the rules stay the same


# --- 崩溃, 丢失的通知, 重复的通知 ---


async def test_a_lost_notice_is_made_up_for(team: Team) -> None:
    team.asks("q", READ)
    async with team.running(scan_s=0.05) as worker:
        no_follow_up(worker)
        run_id = await team.ask(worker, "q")
        await team.wait(run_id, R.SUCCEEDED)
    assert (await team.call(run_id)).status is S.SUCCEEDED


async def test_another_process_goes_on(team: Team) -> None:
    """子 run 做完之后, 结果写入之前进程死了. 下一个进程启动时补上, 子 run 不重做."""
    team.asks("q", READ)
    async with team.running(scan_s=60) as worker:
        no_follow_up(worker)
        run_id = await team.ask(worker, "q")
        await team.wait(run_id, R.WAITING)
        await team.wait(await team.child(run_id), R.SUCCEEDED)
    await team.pretend_it_crashed()
    assert (await team.get(run_id)).status is R.WAITING
    async with team.running(scan_s=60):
        await team.wait(run_id, R.SUCCEEDED)
    assert len(team.script.children) == 1


async def test_a_crash_in_the_middle_of_the_agent(team: Team) -> None:
    team.asks("q", READ)
    there, go = team.hold_children()
    async with team.running() as worker:
        run_id = await team.ask(worker, "q")
        await there.wait()
    await team.pretend_it_crashed()
    go.set()
    async with team.running():
        await team.wait(run_id, R.SUCCEEDED)
    assert len(await team.rows()) == 1


async def test_it_is_started_whole_or_not_at_all(
    team: Team, monkeypatch: pytest.MonkeyPatch
) -> None:
    """事务在最后一步失败: 没有子 run, 主 run 也没有停在 WAITING. 重试之后只有一个."""
    team.asks("q", READ)
    change, seen = journal_module._change_status, list[int]()

    async def broken(conn: Any, run_id: UUID, current: RunStatus, event: Any) -> None:
        await change(conn, run_id, current, event)
        if event.to_status is R.WAITING and not seen:
            seen.append((await conn.execute(text("SELECT count(*) FROM runs"))).scalar_one())
            raise OperationalError("UPDATE", {}, Exception("gone"))

    monkeypatch.setattr("polaris.core.agents._change_status", broken)
    async with team.running() as worker:
        run_id = await team.ask(worker, "q")
        await team.wait(run_id, R.SUCCEEDED)
    assert seen == [2] and len(await team.rows()) == 1
    async with team.engine.connect() as conn:
        assert (await conn.execute(text("SELECT count(*) FROM runs"))).scalar_one() == 2


async def test_settling_at_once_from_many_sides(team: Team) -> None:
    team.asks("q", READ)
    async with team.running(scan_s=60) as worker:
        no_follow_up(worker)
        run_id = await team.ask(worker, "q")
        await team.wait(run_id, R.WAITING)
        call = (await team.call(run_id)).id
        await team.wait(child_run_id(call), R.SUCCEEDED)
        settled = await asyncio.gather(*(team.agents.settle(call) for _ in range(6)))
        assert [s.queue for s in settled if s.queue] == [run_id]
        worker.submit(run_id)
        await team.wait(run_id, R.SUCCEEDED)
        before = await team.events(run_id)
        assert (await team.agents.settle(call)).queue is None  # also long afterwards
        assert await team.events(run_id) == before


# --- 超时和失败 ---


async def test_one_that_takes_too_long(team: Team) -> None:
    team.agent = replace(team.agent, timeout_s=0.3)
    team.asks("q", READ)
    team.hold_children()
    async with team.running(scan_s=0.05) as worker:
        run_id = await team.ask(worker, "q")
        await team.wait(run_id, R.SUCCEEDED)
        call = await team.call(run_id)
        assert (call.status, call.result.error_code) == (S.FAILED, ToolErrorCode.TIMEOUT)
        assert (await team.get(run_id)).tainted
        await team.wait(await team.child(run_id), R.CANCELLED, R.FAILED)
        while not (await team.rows())[0].settled_at:  # what it took is counted afterwards
            await asyncio.sleep(0.01)
    assert await team.call(run_id) == call


async def test_done_in_time_but_noticed_late(team: Team) -> None:
    team.agent = replace(team.agent, timeout_s=0.5)
    team.asks("q", READ)
    async with team.running(scan_s=60) as worker:
        no_follow_up(worker)
        run_id = await team.ask(worker, "q")
        await team.wait(run_id, R.WAITING)
        call = (await team.call(run_id)).id
        await team.wait(child_run_id(call), R.SUCCEEDED)
        await asyncio.sleep(0.6)
        await team.agents.settle(call)
    assert (await team.call(run_id)).status is S.SUCCEEDED


async def test_an_agent_that_fails(team: Team) -> None:
    team.agent = replace(team.agent, max_steps=1)
    team.asks("q", READ)
    team.script.turns["part one"] = [[ToolCall("look")]]
    async with team.running() as worker:
        run_id = await team.ask(worker, "q")
        await team.wait(run_id, R.SUCCEEDED)
    call = await team.call(run_id)
    assert call.status is S.FAILED and "used up what it was given" in call.result.content


async def test_an_answer_that_cannot_be_read(team: Team, monkeypatch: pytest.MonkeyPatch) -> None:
    team.asks("q", READ)
    broken = AsyncMock(side_effect=ValueError("secret"))
    monkeypatch.setattr("polaris.core.agents.Citations.of_run", broken)
    async with team.running() as worker:
        run_id = await team.ask(worker, "q")
        await team.wait(run_id, R.SUCCEEDED)
    [result] = await team.results(run_id)
    assert "could not be read" in result and "secret" not in result


async def test_an_answer_that_the_database_does_not_take(team: Team) -> None:
    """JSON 里的 \\u0000 在原始回答里只是六个字符, 解析之后才是存不了的 NUL."""
    team.asks("q", READ)
    team.script.turns["part one"] = [[Text('{"conclusion": "a\\u0000b", "gaps": ["c\\u0000"]}')]]
    async with team.running() as worker:
        run_id = await team.ask(worker, "q")
        await team.wait(run_id, R.SUCCEEDED)
    assert "a\ufffdb" in (await team.results(run_id))[0]


async def test_a_busy_database_does_not_spoil_an_answer(
    team: Team, monkeypatch: pytest.MonkeyPatch
) -> None:
    team.asks("q", READ)
    usual, tries = Agents._settle, list[int]()

    async def busy(self: Agents, *args: Any) -> Any:
        if args[2] is not None:
            tries.append(1)
            if len(tries) == 1:
                raise PoolTimeout("no connection is free")
        return await usual(self, *args)

    monkeypatch.setattr(Agents, "_settle", busy)
    async with team.running(scan_s=0.05) as worker:
        run_id = await team.ask(worker, "q")
        await team.wait(run_id, R.SUCCEEDED)
    assert len(tries) >= 2 and (await team.call(run_id)).status is S.SUCCEEDED


async def test_one_that_cannot_be_stored_holds_up_nobody(
    team: Team, monkeypatch: pytest.MonkeyPatch
) -> None:
    """以后再有这类内容: 主 run 得到一条固定的失败, 后面的委派照常, 重启也不受影响."""

    def broken(child: UUID, report: Any, passages: Any) -> Any:
        return agents_module._Result("NUL \x00" if "t0" in report.conclusion else "stored")

    monkeypatch.setattr(agents_module, "_compose", broken)
    for index in range(2):
        team.asks(f"q{index}", ToolCall("reader", {"task": f"t{index}"}))
    async with team.running(scan_s=60) as worker:
        no_follow_up(worker)
        ids = [await team.ask(worker, f"q{index}") for index in range(2)]
        for run_id in ids:
            await team.wait(run_id, R.WAITING)
            await team.wait(await team.child(run_id), R.SUCCEEDED)
    await team.pretend_it_crashed()
    async with team.running():
        for run_id in ids:
            await team.wait(run_id, R.SUCCEEDED)
    assert "could not be stored" in (await team.results(ids[0]))[0]
    assert await team.results(ids[1]) == ["stored"]


# --- 取消 ---


async def test_cancelling_the_question_stops_the_agent(team: Team) -> None:
    team.asks("q", READ)
    there, _ = team.hold_children()
    async with team.running(scan_s=60) as worker:
        run_id = await team.ask(worker, "q")
        await there.wait()
        await team.wait(run_id, R.WAITING)
        assert await worker.cancel(run_id, user_id=USER)
        assert (await team.get(run_id)).status is R.CANCELLED  # at once
        child = await team.child(run_id)
        await team.wait(child, R.CANCELLED)
        while not (await team.rows())[0].settled_at:
            await asyncio.sleep(0.01)
    assert (await team.get(run_id)).status is R.CANCELLED
    assert (await team.call(run_id)).status is S.FAILED


async def test_an_agent_nobody_waits_for_does_not_ask_the_model(team: Team) -> None:
    """取消之后, 通知之前进程死了. 子 run 还在排队, 不应该再花钱."""
    team.asks("q", READ)
    other, _ = team.hold_children()
    async with team.running(concurrency=1, scan_s=60) as worker:
        no_follow_up(worker)
        team.script.turns["block"] = [[READ]]
        run_id = await team.ask(worker, "q")
        await other.wait()
        await team.journal.request_cancel(run_id, user_id=USER)
    await team.pretend_it_crashed()
    asked = len(team.script.children)
    async with team.running(scan_s=60):
        await team.wait(await team.child(run_id), R.CANCELLED)
    assert len(team.script.children) == asked


# --- 谁可以, 可以多少 ---


@pytest.mark.parametrize("options", [{"parent_ref": "workflow:x"}, {"profile": "trial"}])
async def test_only_a_conversation_may(team: Team, options: dict[str, Any]) -> None:
    team.asks("q", READ)
    loop = AgentLoop(ModelGateway(team.script), ToolExecutor(team.tools))
    team.worker()
    with_agents = loop.with_agents(
        team.agents.tools, offered=True
    )  # as if it got the tool by mistake
    async with team.running(profiles={"trial": lambda given: with_agents}) as worker:
        run_id = await team.ask(worker, "q", **options)
        await team.wait(run_id, R.SUCCEEDED)
    call = await team.call(run_id)
    assert call.status is S.DENIED and "Only a conversation" in call.result.content
    assert not await team.rows()


async def test_the_rules_of_the_user_apply(team: Team) -> None:
    await Rules(team.engine).set("reader", Permission.DENY, user_id=USER)
    team.asks("q", READ)
    async with team.running() as worker:
        run_id = await team.ask(worker, "q")
        await team.wait(run_id, R.SUCCEEDED)
    assert "do not allow" in (await team.call(run_id)).result.content
    assert not await team.rows()


async def test_an_agent_can_only_read(team: Team) -> None:
    send = team.tools.get("send")
    assert send
    with pytest.raises(ValueError, match="may only read"):
        replace(team.agent, tools=(send,))


async def test_an_agent_asks_nobody(team: Team) -> None:
    """规则要求每次问用户: 子 Agent 问不了, 所以直接拒绝, 不会停在那里."""
    await Rules(team.engine).set("look", Permission.ASK, user_id=USER)
    team.asks("q", READ)
    team.script.turns["part one"] = [[ToolCall("look")], [report("nothing")]]
    async with team.running() as worker:
        run_id = await team.ask(worker, "q")
        await team.wait(run_id, R.SUCCEEDED)
    look = await team.call(await team.child(run_id))
    assert look.status is S.DENIED and "cannot ask for one" in look.result.content


async def test_how_many_and_how_much(team: Team) -> None:
    team.asks("q", *(ToolCall("reader", {"task": f"t{i}"}) for i in range(5)))
    team.asks("poor", READ)
    async with team.running() as worker:
        run_id = await team.ask(worker, "q")
        poor = await team.ask(worker, "poor", budget=Budget(max_total_tokens=45_000))
        await team.wait(run_id, R.SUCCEEDED)
        await team.wait(poor, R.SUCCEEDED)
    calls = await team.journal.invocations(run_id, user_id=None)
    assert [c.status for c in calls] == [S.SUCCEEDED] * 4 + [S.DENIED]
    assert "which is the limit" in (await team.results(run_id))[4]
    assert "Too little of the budget" in (await team.call(poor)).result.content


async def test_what_agents_take_counts_for_the_question(team: Team) -> None:
    """主 run 剩下的预算要减去子 run 用掉的."""
    team.asks("q", READ)
    async with team.running(scan_s=60) as worker:
        no_follow_up(worker)
        run_id = await team.ask(worker, "q", budget=Budget(max_total_tokens=100_000))
        await team.wait(run_id, R.WAITING)
        child = await team.child(run_id)
        assert (await team.get(child)).budget.max_total_tokens == team.agent.max_tokens
        await team.wait(child, R.SUCCEEDED)
        usage = {"steps": 2, "tokens": {"input_tokens": 120_000, "output_tokens": 0}}
        async with team.engine.begin() as conn:
            await conn.execute(update(runs).where(runs.c.id == child).values(usage_json=usage))
        await team.agents.settle((await team.call(run_id)).id)
        worker.submit(run_id)
        run = await team.wait(run_id, R.SUCCEEDED, R.FAILED)
    assert run.status is R.FAILED and run.status_reason == "budget:tokens"
    assert run.usage.tokens.total < 100_000


# --- 多个进程 ---


async def test_in_two_processes(team: Team) -> None:
    """每个用户只有一个位置, 也不会死锁."""
    engine = create_engine(team.engine.url.render_as_string(hide_password=False))
    for index in range(3):
        team.asks(f"q{index}", ToolCall("reader", {"task": f"t{index}"}))
    journals = (team.journal, Journal(engine))
    workers = [
        team.worker(
            journal=journal,
            pool=PoolOptions(role=role, concurrency=1, per_user=1),
            scan_s=0.05,
        )
        for journal, role in zip(journals, ("api", "worker"), strict=True)
    ]
    tasks = [asyncio.create_task(worker.run()) for worker in workers]
    try:
        async with asyncio.timeout(20):
            ids = [await team.ask(workers[0], f"q{index}") for index in range(3)]
            for run_id in ids:
                await team.wait(run_id, R.SUCCEEDED)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await engine.dispose()
    assert len(team.script.children) == 3


# --- 审批, 开关, 失去租约的进程 ---


async def approved(team: Team, run_id: UUID, *, yes: bool = True) -> None:
    await team.wait(run_id, R.PAUSED)
    [call] = await team.journal.pending_approvals(run_id, user_id=USER)
    assert not await team.rows()  # nothing starts before the user has decided
    await team.journal.decide(
        run_id,
        call.invocation_id,
        S.PENDING if yes else S.DENIED,
        user_id=USER,
        about=S.AWAITING_APPROVAL,
    )


async def test_an_approval_comes_before_the_agent(team: Team) -> None:
    await Rules(team.engine).set("reader", Permission.ASK, user_id=USER)
    team.asks("q", READ)
    async with team.running(scan_s=60) as worker:
        run_id = await team.ask(worker, "q")
        await approved(team, run_id)
    async with team.running():
        await team.wait(run_id, R.SUCCEEDED)
    assert len(await team.rows()) == 1 and (await team.call(run_id)).status is S.SUCCEEDED


@pytest.mark.parametrize("yes", [True, False])
async def test_an_approval_that_does_not_hold(team: Team, yes: bool) -> None:
    """用户不同意; 或者同意之后, 开始之前, 规则改成了不允许."""
    rules = Rules(team.engine)
    await rules.set("reader", Permission.ASK, user_id=USER)
    team.asks("q", READ)
    async with team.running(scan_s=60) as worker:
        run_id = await team.ask(worker, "q")
        await approved(team, run_id, yes=yes)
    await rules.set("reader", Permission.DENY, user_id=USER)
    async with team.running():
        await team.wait(run_id, R.SUCCEEDED)
    assert not await team.rows() and (await team.call(run_id)).status is S.DENIED


async def test_denied_and_then_switched_off(team: Team) -> None:
    """没有启动过, 新进程里也没有这个工具: 后面的写操作仍然不执行."""
    await Rules(team.engine).set("reader", Permission.ASK, user_id=USER)
    team.asks("q", READ, ToolCall("send"))
    async with team.running(scan_s=60) as worker:
        run_id = await team.ask(worker, "q")
        await team.wait(run_id, R.PAUSED)
    [call] = await team.journal.pending_approvals(run_id, user_id=USER)
    await team.journal.decide(
        run_id, call.invocation_id, S.DENIED, user_id=USER, about=S.AWAITING_APPROVAL
    )
    team.offered = False
    async with team.running():
        await team.wait(run_id, R.SUCCEEDED)
    assert not team.sent and (await team.call(run_id, 1)).status is S.FAILED


async def test_switched_off_in_the_meantime(team: Team) -> None:
    """关掉开关再重启: 已经交出去的照样做完, 以后不再提供这个工具."""
    team.asks("q", READ)
    there, go = team.hold_children()
    async with team.running(scan_s=60) as worker:
        run_id = await team.ask(worker, "q")
        await there.wait()
        await team.wait(run_id, R.WAITING)
    team.offered = False
    go.set()
    async with team.running():
        await team.wait(run_id, R.SUCCEEDED)
    assert (await team.call(run_id)).status is S.SUCCEEDED
    assert "reader" not in {t["function"]["name"] for t in team.script.parents[-1].tools}


async def test_cancelled_just_as_the_agent_ends(team: Team) -> None:
    """两件事同时提交, 不管谁先, 主 run 不会复活."""
    for index in range(6):
        team.asks(f"q{index}", ToolCall("reader", {"task": f"t{index}"}))
    async with team.running(scan_s=60) as worker:
        no_follow_up(worker)
        ids = [await team.ask(worker, f"q{index}") for index in range(6)]
        for run_id in ids:
            await team.wait(run_id, R.WAITING)
            await team.wait(await team.child(run_id), R.SUCCEEDED)
        for run_id in ids:
            call = (await team.call(run_id)).id
            await asyncio.gather(worker.cancel(run_id, user_id=USER), team.agents.settle(call))
        for run_id in ids:
            assert (await team.get(run_id)).status is R.CANCELLED
    assert all(row.settled_at for row in await team.rows())


async def test_with_few_connections(new_database: Callable[[], str]) -> None:
    engine = create_async_engine(new_database(), pool_size=2, max_overflow=0, pool_timeout=5)
    team = Team(engine)
    for index in range(4):
        team.asks(f"q{index}", ToolCall("reader", {"task": f"t{index}"}))
    async with team.running() as worker:
        ids = [await team.ask(worker, f"q{index}") for index in range(4)]
        for run_id in ids:
            await team.wait(run_id, R.SUCCEEDED)
    await engine.dispose()


async def test_a_process_that_lost_the_run_starts_nothing(team: Team) -> None:
    run_id = await team.new_run(running=True)
    async with team.engine.begin() as conn:
        await conn.execute(update(runs).where(runs.c.id == run_id).values(worker_epoch=7))
    team.worker()
    tools = team.tools.extended(team.agents.tools)
    sink = team.journal.sink(run_id, tools, epoch=6)
    call = MessageCall(id="c", name="reader", arguments={"task": "t"})
    running = ToolInvocationUpdated(
        invocation_id=invocation_id(run_id, 1, 0),
        step_no=1,
        call_index=0,
        tool_name="reader",
        status=S.RUNNING,
    )
    with pytest.raises(StaleWorker):
        await sink.start_call(call, running, None)
    assert not await team.rows()


# --- 真正的资料检索 Agent, 整个服务 ---


@pytest.fixture
async def server(new_database: Callable[..., str]) -> AsyncIterator[Running]:
    async with running_server(new_database(), embeddings=gateway(), agents=True) as running:
        yield running


async def test_research_with_passages_to_cite(
    server: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    await upload(server, server.api, NOTES)
    ids = await chunk_ids(server, server.api)
    [document] = (await server.api.call("GET", "/v1/documents"))["documents"]
    mark, other = f"c{ids['事务']}", f"c{ids['索引']}"
    question = "比较事务和索引"
    monkeypatch.setitem(
        SCRIPTS,
        question,
        [
            [ToolCall("search_documents", {"query": "事务的隔离级别", "limit": 10})],
            [report(f"隔离级别有四种[{mark}]，另有[c999]。", "锁")],
        ],
    )
    says = f"有四种[{mark}]。索引见[{other}]。"
    call = ToolCall("research_agent", {"question": question})
    monkeypatch.setitem(SCRIPTS, "ask", [[call], [Text(says)]])
    run = await server.api.wait(await server.api.ask("ask"), "succeeded", "failed")
    assert run["answer"] == says
    # Only what came back was shown to this conversation, and not all that the agent has read.
    assert marks(run["citations"]) == {mark: "valid", other: "unknown"}
    assert run["citations"][0]["title"] == "notes.md"
    [shown] = [m for m in server.provider.requests[-1].messages if m.role == "tool"]
    assert f'chunk="{ids["事务"]}"' in shown.content and "c999" not in shown.content
    assert "&lt;untrusted 之后的原文也在" in shown.content
    assert len(shown.content) <= MAX_RESULT_CHARS

    # It never sees a resume, whatever it asks for.
    await server.api.call("PATCH", f"/v1/documents/{document['id']}", json={"collection": "resume"})
    run = await server.api.wait(await server.api.ask("ask"), "succeeded", "failed")
    found = [m.content for m in server.provider.requests[-2].messages if m.role == "tool"]
    assert found and found[0].startswith("No passages found.")
    assert marks(run["citations"]) == {mark: "unknown", other: "unknown"}


def offered(server: Running) -> set[str]:
    return {tool["function"]["name"] for tool in server.provider.requests[-1].tools}


async def test_who_is_offered_the_agents(server: Running, new_database: Callable[..., str]) -> None:
    await server.api.wait(await server.api.ask("hello"), "succeeded", "failed")
    assert "research_agent" in {
        tool["function"]["name"] for tool in server.provider.requests[-1].tools
    }
    async with running_server(new_database()) as without:
        await without.api.wait(await without.api.ask("hello"), "succeeded", "failed")
        assert "research_agent" not in offered(without)


async def test_the_stream_stays_open_while_another_agent_works(
    server: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    await upload(server, server.api, NOTES)
    monkeypatch.setitem(SCRIPTS, "r", [[report("nothing")]])
    call = ToolCall("research_agent", {"question": "r"})
    monkeypatch.setitem(SCRIPTS, "ask", [[call], [Text("done")]])
    run = await server.api.ask("ask")
    async with server.api.events(run) as events:
        seen = [event async for event in events]
    assert seen[-1].event == "end" and not any(e.event == "waiting" for e in seen)
    assert any('"waiting"' in json.dumps(e.data) for e in seen)
