"""The worker and the user's decisions, in one process (T1.6). Crashes: test_crash.py."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from polaris.core.budget import Budget, BudgetUsage
from polaris.core.events import (
    InvocationStatus,
    ModelResponseRecorded,
    RunStatus,
    TextDelta,
    ToolInvocationUpdated,
)
from polaris.core.journal import Journal, JournalError, RunNotFound, RunRecord
from polaris.core.loop import AgentLoop, invocation_id
from polaris.core.messages import ToolCall, ToolMessage, UserMessage
from polaris.core.worker import Worker, WorkerAlreadyRunning
from polaris.db import create_engine
from polaris.model.gateway import ModelGateway
from polaris.model.types import Finish, ModelEvent, ModelRequest
from polaris.model.types import TextDelta as ModelText
from polaris.tools.executor import ToolExecutor
from polaris.tools.registry import SideEffect, Tool, ToolArgs, ToolContext, ToolRegistry

pytestmark = pytest.mark.integration

USER = "kevin"
S = InvocationStatus


class Args(ToolArgs):
    pass


class Provider:
    """Answers "ok"; ``on_call`` may do something else first, chosen by the question."""

    def __init__(self) -> None:
        self.questions: list[str] = []
        self.requests: list[ModelRequest] = []
        self.on_call: Callable[[str], Awaitable[None]] | None = None

    async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelEvent, None]:
        question = request.messages[0].content
        self.questions.append(question)
        self.requests.append(request)
        if self.on_call:
            await self.on_call(question)
        yield ModelText("ok")
        yield Finish("stop")


class Setup:
    """A database of its own, a scripted model, and a ``send`` tool with a side effect."""

    def __init__(self, engine: AsyncEngine):
        self.engine = engine
        self.journal = Journal(engine)
        self.provider = Provider()
        self.sent: list[UUID] = []

        async def send(args: Args, ctx: ToolContext) -> str:
            self.sent.append(ctx.invocation_id)
            return "sent"

        async def look(args: Args, ctx: ToolContext) -> str:
            return "seen"

        self.tools = ToolRegistry(
            [
                Tool("send", "Send.", Args, send),
                Tool("look", "Look.", Args, look, side_effect=SideEffect.NONE),
            ]
        )

    def worker(self, **options: Any) -> Worker:
        loop = AgentLoop(ModelGateway(self.provider), ToolExecutor(self.tools))
        options = {"retry_delay_s": 0.01, "lock_wait_s": 1.0, **options}
        return Worker(self.engine, loop, **options)

    @asynccontextmanager
    async def running(self, **options: Any) -> AsyncIterator[Worker]:
        worker = self.worker(**options)
        task = asyncio.create_task(worker.run())
        try:
            async with asyncio.timeout(15):
                yield worker
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def new_run(self, question: str = "q", *, running: bool = False) -> UUID:
        run_id = uuid4()
        await self.journal.create_run(
            run_id, [UserMessage(content=question)], user_id=USER, budget=Budget()
        )
        if running:
            await self.journal.set_status(run_id, RunStatus.RUNNING)
        return run_id

    async def interrupted(self, *statuses: InvocationStatus, tool: str = "send") -> UUID:
        """A RUNNING run whose first response asked for one call per status."""
        run_id = await self.new_run(running=True)
        calls = [ToolCall(id=f"c{i}", name=tool) for i in range(len(statuses))]

        def update(index: int, status: InvocationStatus) -> ToolInvocationUpdated:
            return ToolInvocationUpdated(
                invocation_id=invocation_id(run_id, 1, index),
                step_no=1,
                call_index=index,
                tool_name=tool,
                status=status,
            )

        await self.journal.sink(run_id, self.tools)(
            ModelResponseRecorded(
                step_no=1,
                tool_calls=tuple(calls),
                finish_reason="tool_calls",
                run_usage=BudgetUsage(steps=1),
            ),
            *(update(i, S.PENDING) for i in range(len(statuses))),
            *(update(i, s) for i, s in enumerate(statuses) if s is not S.PENDING),
        )
        return run_id

    async def get(self, run_id: UUID) -> RunRecord:
        return await self.journal.get_run(run_id, user_id=None)

    async def wait(self, run_id: UUID, *statuses: RunStatus) -> RunRecord:
        while (run := await self.get(run_id)).status not in statuses:
            await asyncio.sleep(0.01)
        return run

    async def call_statuses(self, run_id: UUID) -> list[InvocationStatus]:
        return [i.status for i in await self.journal.invocations(run_id, user_id=None)]


@pytest.fixture
async def setup(new_database: Callable[[], str]) -> AsyncIterator[Setup]:
    engine = create_engine(new_database())
    yield Setup(engine)
    await engine.dispose()


# --- startup and queue ---


async def test_unfinished_runs_are_processed_oldest_first_and_others_left_alone(
    setup: Setup,
) -> None:
    first = await setup.new_run("1")
    second = await setup.new_run("2", running=True)
    third = await setup.new_run("3")
    others = {}
    for status in (RunStatus.PAUSED, RunStatus.NEEDS_ATTENTION, RunStatus.CANCELLED):
        run_id = await setup.new_run(running=True)
        await setup.journal.set_status(run_id, status)
        others[run_id] = await setup.get(run_id)

    async with setup.running(concurrency=1) as worker:
        for run_id in (first, second, third):
            await setup.wait(run_id, RunStatus.SUCCEEDED)
        later = await setup.new_run("4")
        worker.submit(later)
        worker.submit(later)
        await setup.wait(later, RunStatus.SUCCEEDED)
    assert setup.provider.questions == ["1", "2", "3", "4"]
    assert {run_id: await setup.get(run_id) for run_id in others} == others


async def test_shutdown_leaves_the_run_for_the_next_start(setup: Setup) -> None:
    run_id = await setup.new_run()
    started = asyncio.Event()

    async def hang(question: str) -> None:
        started.set()
        await asyncio.sleep(60)

    setup.provider.on_call = hang
    async with setup.running():
        await started.wait()
    assert (await setup.get(run_id)).status is RunStatus.RUNNING
    setup.provider.on_call = None
    async with setup.running():
        run = await setup.wait(run_id, RunStatus.SUCCEEDED)
    assert run.usage.steps == 1


async def test_only_one_worker_may_run(setup: Setup) -> None:
    async with setup.running():
        async with asyncio.timeout(5):
            while not await holds_lock(setup):
                await asyncio.sleep(0.01)
            with pytest.raises(WorkerAlreadyRunning):
                await setup.worker(lock_wait_s=0.2).run()
    run_id = await setup.new_run()
    async with setup.running():  # the lock is free again
        await setup.wait(run_id, RunStatus.SUCCEEDED)


LOCK_HOLDERS = """
    SELECT pid FROM pg_locks JOIN pg_database d ON d.oid = database
    WHERE locktype = 'advisory' AND d.datname = current_database()
"""


async def holds_lock(setup: Setup) -> int | None:
    async with setup.engine.connect() as conn:
        pid: int | None = (await conn.execute(text(LOCK_HOLDERS))).scalar_one_or_none()
        return pid


async def test_a_broken_lock_connection_is_replaced(setup: Setup) -> None:
    async with setup.running(lock_check_s=0.02) as worker:
        while not (pid := await holds_lock(setup)):
            await asyncio.sleep(0.01)
        async with setup.engine.connect() as conn:
            await conn.execute(text("SELECT pg_terminate_backend(:pid)"), {"pid": pid})
        while (await holds_lock(setup)) in {None, pid}:
            await asyncio.sleep(0.01)
        run_id = await setup.new_run()
        worker.submit(run_id)
        await setup.wait(run_id, RunStatus.SUCCEEDED)


async def test_a_run_submitted_while_in_progress_is_not_run_twice(setup: Setup) -> None:
    run_id = await setup.new_run()
    started, finish = asyncio.Event(), asyncio.Event()

    async def block(question: str) -> None:
        started.set()
        await finish.wait()

    setup.provider.on_call = block
    async with setup.running() as worker:
        await started.wait()
        worker.submit(run_id)
        other = await setup.new_run("other")
        worker.submit(other)
        while "other" not in setup.provider.questions:  # so the second submit was handled
            await asyncio.sleep(0.01)
        finish.set()
        await setup.wait(run_id, RunStatus.SUCCEEDED)
        await setup.wait(other, RunStatus.SUCCEEDED)
    assert setup.provider.questions == ["q", "other"]


async def test_a_run_requeued_while_its_execution_ends_is_not_lost(
    setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id = await setup.interrupted(S.RUNNING)
    ending, finish = asyncio.Event(), asyncio.Event()
    run_loop = AgentLoop.run

    async def end_slowly(self: AgentLoop, *args: Any, **kwargs: Any) -> Any:
        outcome = await run_loop(self, *args, **kwargs)
        ending.set()
        await finish.wait()
        return outcome

    monkeypatch.setattr(AgentLoop, "run", end_slowly)
    async with setup.running() as worker:
        await ending.wait()
        call = invocation_id(run_id, 1, 0)
        await setup.journal.decide(run_id, call, S.SUCCEEDED, user_id=USER)
        worker.submit(run_id)
        while not worker._again:
            await asyncio.sleep(0.01)
        finish.set()
        await setup.wait(run_id, RunStatus.SUCCEEDED)


# --- failures ---


@pytest.mark.parametrize("error", [RuntimeError("bug"), asyncio.CancelledError()])
async def test_a_run_that_always_fails_is_given_up_without_hurting_others(
    setup: Setup, error: BaseException
) -> None:
    async def fail(question: str) -> None:
        if question == "bad":
            raise error

    setup.provider.on_call = fail
    bad, good = await setup.new_run("bad"), await setup.new_run("good")
    async with setup.running(concurrency=1, max_resumes=2):
        run = await setup.wait(bad, RunStatus.FAILED)
        await setup.wait(good, RunStatus.SUCCEEDED)
    assert run.status_reason == "recovery_failed"
    assert setup.provider.questions.count("bad") == 3


async def test_an_unreadable_run_is_given_up_too(setup: Setup) -> None:
    bad, good = await setup.new_run(), await setup.new_run()
    broken = text('UPDATE runs SET input_json = \'[{"role": "alien"}]\' WHERE id = :id')
    async with setup.engine.begin() as conn:
        await conn.execute(broken, {"id": bad})
    async with setup.running(max_resumes=1):
        await setup.wait(good, RunStatus.SUCCEEDED)
        query = text("SELECT status FROM runs WHERE id = :id")
        status = None
        while status != RunStatus.FAILED:
            await asyncio.sleep(0.01)
            async with setup.engine.connect() as conn:
                status = (await conn.execute(query, {"id": bad})).scalar_one()


async def test_a_failed_write_is_recovered_without_a_restart(
    setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id = await setup.new_run()
    append = Journal._append
    failed = False

    async def fail_once(self: Journal, run: UUID, payloads: Any, tools: Any) -> None:
        nonlocal failed
        if not failed and isinstance(payloads[0], TextDelta):
            failed = True
            raise OSError("connection lost")
        await append(self, run, payloads, tools)

    monkeypatch.setattr(Journal, "_append", fail_once)
    async with setup.running():
        run = await setup.wait(run_id, RunStatus.SUCCEEDED)
    assert failed
    assert run.resume_count == 0  # it got further after resuming


async def test_giving_up_answers_every_open_call(setup: Setup) -> None:
    safe = await setup.interrupted(S.RUNNING, S.PENDING, tool="look")
    unsafe = await setup.interrupted(S.RUNNING, S.PENDING, tool="send")
    assert await setup.journal.abandon_run(safe, "x") is RunStatus.FAILED
    assert await setup.journal.abandon_run(unsafe, "x") is RunStatus.NEEDS_ATTENTION
    assert await setup.call_statuses(safe) == [S.FAILED, S.FAILED]
    assert await setup.call_statuses(unsafe) == [S.UNKNOWN, S.FAILED]
    results = [i.result for i in await setup.journal.invocations(unsafe, user_id=None)]
    assert [r and (r.call_id, r.error_code) for r in results] == [
        ("c0", "outcome_unknown"),
        ("c1", "not_executed"),
    ]


# --- cancelling ---


async def test_a_running_run_can_be_cancelled(setup: Setup) -> None:
    run_id = await setup.new_run()
    started = asyncio.Event()

    async def hang(question: str) -> None:
        started.set()
        await asyncio.sleep(60)

    setup.provider.on_call = hang
    async with setup.running() as worker:
        await started.wait()
        with pytest.raises(RunNotFound):
            await worker.cancel(run_id, user_id="someone else")
        assert await worker.cancel(run_id, user_id=USER)
        await setup.wait(run_id, RunStatus.CANCELLED)
        assert not await worker.cancel(run_id, user_id=USER)


@pytest.mark.parametrize("running", [False, True])
async def test_a_run_cancelled_while_no_worker_ran_is_not_continued(
    setup: Setup, running: bool
) -> None:
    run_id = await setup.new_run(running=running)
    await setup.journal.request_cancel(run_id, user_id=USER)
    async with setup.running():
        await setup.wait(run_id, RunStatus.CANCELLED)
    assert setup.provider.questions == []


@pytest.mark.parametrize(
    ("tool", "first"), [("look", S.FAILED), ("send", S.UNKNOWN)], ids=["safe", "unsafe"]
)
async def test_cancelling_an_interrupted_run_answers_its_calls_and_runs_none(
    setup: Setup, tool: str, first: InvocationStatus
) -> None:
    run_id = await setup.interrupted(S.RUNNING, S.PENDING, tool=tool)
    await setup.journal.request_cancel(run_id, user_id=USER)
    async with setup.running():
        await setup.wait(run_id, RunStatus.CANCELLED)
    assert await setup.call_statuses(run_id) == [first, S.FAILED]
    assert (setup.sent, setup.provider.questions) == ([], [])


# --- the user's decisions ---


async def needs_attention(setup: Setup) -> tuple[UUID, UUID]:
    run_id = await setup.interrupted(S.RUNNING, S.PENDING)
    async with setup.running():
        await setup.wait(run_id, RunStatus.NEEDS_ATTENTION)
    assert await setup.call_statuses(run_id) == [S.UNKNOWN, S.FAILED]
    return run_id, invocation_id(run_id, 1, 0)


@pytest.mark.parametrize(
    ("decision", "note", "shown", "is_error", "sent"),
    [
        (S.SUCCEEDED, "已送达\x00", "已送达\ufffd", False, 0),
        (S.SUCCEEDED, "", "The user confirmed that the call took effect.", False, 0),
        (S.FAILED, "", "The user confirmed that the call did not take effect.", True, 0),
        (S.PENDING, "", "sent", False, 1),
    ],
)
async def test_a_decision_lets_the_run_continue(
    setup: Setup, decision: InvocationStatus, note: str, shown: str, is_error: bool, sent: int
) -> None:
    run_id, call = await needs_attention(setup)
    seq = len(await setup.journal.events_after(run_id, user_id=USER))
    status = await setup.journal.decide(run_id, call, decision, user_id=USER, note=note)
    assert status is RunStatus.QUEUED
    events = await setup.journal.events_after(run_id, seq, user_id=USER)
    assert [e.payload.type for e in events] == ["tool_invocation", "run_status_changed"]

    async with setup.running():
        await setup.wait(run_id, RunStatus.SUCCEEDED)
    assert setup.sent == [call] * sent
    message = setup.provider.requests[-1].messages[2]
    assert isinstance(message, ToolMessage)
    assert (message.tool_call_id, message.content, message.is_error) == ("c0", shown, is_error)


async def test_invalid_decisions_change_nothing(setup: Setup) -> None:
    run_id, call = await needs_attention(setup)
    decide = setup.journal.decide

    async def state() -> tuple[Any, ...]:
        return (
            await setup.get(run_id),
            await setup.journal.invocations(run_id, user_id=None),
            await setup.journal.events_after(run_id, user_id=None),
        )

    before = await state()
    with pytest.raises(RunNotFound):
        await decide(run_id, call, S.SUCCEEDED, user_id="someone else")
    with pytest.raises(JournalError):
        await decide(run_id, call, S.RUNNING, user_id=USER)
    with pytest.raises(JournalError):  # already closed, not waiting
        await decide(run_id, invocation_id(run_id, 1, 1), S.SUCCEEDED, user_id=USER)
    assert await state() == before
    await decide(run_id, call, S.SUCCEEDED, user_id=USER)
    with pytest.raises(JournalError):  # decided already
        await decide(run_id, call, S.FAILED, user_id=USER)
