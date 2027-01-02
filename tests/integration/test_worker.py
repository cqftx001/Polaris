"""The worker and the user's decisions, in one process (T1.6). Crashes: test_crash.py."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import AsyncMock, Mock
from uuid import UUID, uuid4

import pytest
from sqlalchemy import text, update
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncEngine

from polaris.core import worker as worker_module
from polaris.core.budget import Budget, BudgetUsage
from polaris.core.events import (
    InvocationStatus,
    ModelResponseRecorded,
    RunStatus,
    TextDelta,
    ToolInvocationUpdated,
)
from polaris.core.journal import Journal, JournalError, RunNotFound, RunRecord, StaleWorker
from polaris.core.loop import AgentLoop, invocation_id
from polaris.core.messages import ToolCall, ToolMessage, ToolResult, UserMessage
from polaris.core.worker import Worker, WorkerAlreadyRunning
from polaris.db import create_engine, worker_state
from polaris.model.gateway import ModelGateway
from polaris.model.types import Finish, ModelEvent, ModelRequest
from polaris.model.types import TextDelta as ModelText
from polaris.tools.executor import ToolExecutor
from polaris.tools.registry import SideEffect, Tool, ToolArgs, ToolContext, ToolRegistry
from tests.integration.writing import Writer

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
        question = request.messages[1].content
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
                Tool("send", "Send.", Args, send, side_effect=SideEffect.LOCAL),
                Tool("look", "Look.", Args, look, side_effect=SideEffect.NONE),
            ]
        )

    def worker(self, **options: Any) -> Worker:
        loop = AgentLoop(ModelGateway(self.provider), ToolExecutor(self.tools))
        options = {"retry_delay_s": 0.01, "lock_wait_s": 1.0, "takeover_delay_s": 0.0, **options}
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

        await Writer(self.journal, run_id, self.tools)(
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

    async def pretend_it_crashed(self) -> None:
        """Forget that the last worker of this database was shut down properly."""
        async with self.engine.begin() as conn:
            if (await conn.execute(text("SELECT to_regclass('worker_state')"))).scalar_one():
                await conn.execute(text("UPDATE worker_state SET released = false"))

    async def call_statuses(self, run_id: UUID) -> list[InvocationStatus]:
        return [i.status for i in await self.journal.invocations(run_id, user_id=None)]


@pytest.fixture
async def setup(new_database: Callable[[], str]) -> AsyncIterator[Setup]:
    engine = create_engine(new_database())
    yield Setup(engine)
    await engine.dispose()


# --- startup and queue ---


async def test_a_run_that_nobody_submitted_is_found(setup: Setup) -> None:
    """Its request may have failed after the commit."""
    async with setup.running(scan_s=0.05) as worker:
        await worker._idle.wait()  # the scan at the start is over
        run_id = await setup.new_run()
        await setup.wait(run_id, RunStatus.SUCCEEDED)


async def test_a_run_that_nobody_submitted_is_found_although_others_wait(setup: Setup) -> None:
    """With a queue that never gets empty it would wait for good."""
    busy = asyncio.Event()
    next_: list[UUID] = []

    async def keep_busy(question: str) -> None:
        """Each run is replaced by a new one before it ends."""
        if question == "busy":
            next_.append(await setup.new_run("busy"))
            worker.submit(next_[-1])
            busy.set()
            await asyncio.sleep(0.05)

    setup.provider.on_call = keep_busy
    async with setup.running(concurrency=1, scan_s=0.02) as worker:
        for _ in range(2):
            worker.submit(await setup.new_run("busy"))
        await busy.wait()
        run_id = await setup.new_run("lost")
        await setup.wait(run_id, RunStatus.SUCCEEDED)
        # Many scans have seen the same waiting runs, and each is in the queue once.
        assert setup.provider.questions.count("lost") == 1 and len(worker._queue) <= 3


async def test_a_scan_leaves_a_suspect_where_it_is(
    setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run that may have brought the process down twice has to run alone."""
    suspect = await setup.new_run("suspect")
    unfinished = AsyncMock(return_value=[(suspect, RunStatus.QUEUED, 2)])
    started, finish = asyncio.Event(), asyncio.Event()

    async def block(question: str) -> None:
        if question == "other":
            started.set()
            await finish.wait()

    setup.provider.on_call = block
    other = await setup.new_run("other")
    async with setup.running(scan_s=0.02, journal=setup.journal) as worker:
        monkeypatch.setattr(setup.journal, "unfinished_runs", unfinished)
        worker.submit(other)
        await started.wait()
        await asyncio.sleep(0.2)  # some scans
        assert setup.provider.questions == ["other"]
        finish.set()
        await setup.wait(suspect, RunStatus.SUCCEEDED)


async def test_a_scan_leaves_a_run_that_waits_for_its_next_attempt(
    setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    claims = AsyncMock(side_effect=OperationalError("SELECT", {}, Exception("gone")))
    monkeypatch.setattr(setup.journal, "claim_run", claims)
    run_id = await setup.new_run()  # and stays QUEUED
    options: Any = {"journal": setup.journal, "scan_s": 0.02, "retry_delay_s": 60}
    async with setup.running(**options) as worker:
        while run_id not in worker._retrying:
            await asyncio.sleep(0.01)
        submit = Mock(wraps=worker.submit)
        monkeypatch.setattr(worker, "submit", submit)
        await asyncio.sleep(0.2)  # some scans
        submit.assert_not_called()


async def test_a_database_error_while_starting_is_survived(
    setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id = await setup.new_run()
    real, failures = setup.journal.unfinished_runs, 0

    async def unfinished_runs() -> Any:
        nonlocal failures
        failures += 1
        if failures < 3:
            raise OperationalError("SELECT", {}, Exception("the connection is gone"))
        return await real()

    async with setup.running(journal=setup.journal):
        monkeypatch.setattr(setup.journal, "unfinished_runs", unfinished_runs)
        await setup.wait(run_id, RunStatus.SUCCEEDED)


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
    async with setup.running() as worker:
        async with asyncio.timeout(5):
            await worker.ready.wait()
            with pytest.raises(WorkerAlreadyRunning):
                await setup.worker(lock_wait_s=0.2).run()
    run_id = await setup.new_run()
    async with setup.running():  # the lock is free again
        await setup.wait(run_id, RunStatus.SUCCEEDED)


LOCK_HOLDERS = """
    SELECT pid FROM pg_locks JOIN pg_database d ON d.oid = database
    WHERE locktype = 'advisory' AND granted AND d.datname = current_database()
"""


async def holds_lock(setup: Setup) -> int | None:
    async with setup.engine.connect() as conn:
        pid: int | None = (await conn.execute(text(LOCK_HOLDERS))).scalar_one_or_none()
        return pid


async def waits_for_lock(setup: Setup) -> bool:
    query = LOCK_HOLDERS.replace("AND granted", "AND NOT granted")
    async with setup.engine.connect() as conn:
        return (await conn.execute(text(query))).first() is not None


async def kill_lock_holder(setup: Setup, worker: Worker) -> int:
    """Only once ``worker`` is running: PostgreSQL shows the lock a little earlier, and an
    error at the first start ends the worker, as it should."""
    await worker.ready.wait()
    pid = await holds_lock(setup)
    assert pid
    async with setup.engine.connect() as conn:
        await conn.execute(text("SELECT pg_terminate_backend(:pid)"), {"pid": pid})
    return pid


@asynccontextmanager
async def taken_over(setup: Setup, old: Worker) -> AsyncIterator[Worker]:
    """``old`` loses its lock to the worker that this yields.

    Without the wait, ``old`` may get the lock back before its successor has asked for it.
    """
    successor = setup.worker(lock_check_s=0.2, lock_wait_s=10.0, takeover_delay_s=None)
    acquire = old._acquire_lock

    async def after_the_successor() -> Any:
        await successor.ready.wait()
        return await acquire()

    await old.ready.wait()
    old._acquire_lock = after_the_successor  # type: ignore[method-assign]
    await kill_lock_holder(setup, old)
    task = asyncio.create_task(successor.run())
    try:
        yield successor
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_a_broken_lock_connection_is_replaced(setup: Setup) -> None:
    async with setup.running(lock_check_s=0.2) as worker:
        pid = await kill_lock_holder(setup, worker)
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

    async def fail_once(self: Journal, run: UUID, payloads: Any, *args: Any) -> None:
        nonlocal failed
        if not failed and isinstance(payloads[0], TextDelta):
            failed = True
            raise OSError("connection lost")
        await append(self, run, payloads, *args)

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
    message = setup.provider.requests[-1].messages[3]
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


# --- findings of the T1.6 review ---


async def test_a_stopped_retry_is_not_reported_as_never_executed(setup: Setup) -> None:
    run_id, call = await needs_attention(setup)
    await setup.journal.decide(run_id, call, S.PENDING, user_id=USER)
    await setup.journal.request_cancel(run_id, user_id=USER)
    async with setup.running():
        await setup.wait(run_id, RunStatus.CANCELLED)
    first = (await setup.journal.invocations(run_id, user_id=None))[0]
    assert first.result
    assert (first.status, first.result.error_code) == (S.UNKNOWN, "outcome_unknown")
    assert "may already have taken effect" in first.result.content
    assert setup.sent == []


@pytest.mark.parametrize("cancelled", [False, True])
async def test_giving_up_a_retry_keeps_its_outcome_unknown(setup: Setup, cancelled: bool) -> None:
    run_id, call = await needs_attention(setup)
    await setup.journal.decide(run_id, call, S.PENDING, user_id=USER)
    await setup.journal.set_status(run_id, RunStatus.RUNNING)
    if cancelled:
        await setup.journal.request_cancel(run_id, user_id=USER)
    epoch = (await setup.get(run_id)).worker_epoch
    status = await setup.journal.abandon_run(run_id, "x", epoch=epoch)
    assert status is (RunStatus.CANCELLED if cancelled else RunStatus.NEEDS_ATTENTION)
    assert await setup.call_statuses(run_id) == [S.UNKNOWN, S.FAILED]
    with pytest.raises(JournalError):  # the same request again
        await setup.journal.decide(run_id, call, S.PENDING, user_id=USER)


async def test_an_unsafe_tool_runs_once_although_the_lock_was_lost(
    setup: Setup, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both workers load the run while its unsafe call is still PENDING."""
    run_id = await setup.interrupted(S.PENDING)
    load = Journal.progress
    loaded: list[str] = []
    both = asyncio.Event()

    async def load_and_wait(self: Journal, run: UUID) -> Any:
        progress = await load(self, run)
        loaded.append("x")
        if len(loaded) == 2:
            both.set()
        await both.wait()
        return progress

    monkeypatch.setattr(Journal, "progress", load_and_wait)
    old_worker = setup.worker(lock_check_s=0.2, lock_wait_s=0.1)
    old = asyncio.create_task(old_worker.run())
    async with asyncio.timeout(15):
        while not loaded:
            await asyncio.sleep(0.01)
        async with taken_over(setup, old_worker):
            await setup.wait(run_id, RunStatus.SUCCEEDED)
            with pytest.raises(WorkerAlreadyRunning):
                await old
    assert len(setup.sent) == 1


async def test_one_run_that_kills_the_process_does_not_take_others_with_it(setup: Setup) -> None:
    healthy = [await setup.new_run("healthy") for _ in range(2)]
    poison = await setup.new_run("poison")
    crash = asyncio.Event()

    async def on_call(question: str) -> None:
        if question == "poison":
            crash.set()
            await asyncio.sleep(60)
        await asyncio.sleep(0.2)  # longer than the poison needs

    setup.provider.on_call = on_call
    for _ in range(12):
        crash.clear()
        async with setup.running(max_resumes=3):
            crashed = asyncio.create_task(crash.wait())
            ended = asyncio.create_task(setup.wait(poison, RunStatus.FAILED))
            await asyncio.wait({crashed, ended}, return_when=asyncio.FIRST_COMPLETED)
            crashed.cancel()
            ended.cancel()
        await setup.pretend_it_crashed()
        if (await setup.get(poison)).status is RunStatus.FAILED:
            break
    assert (await setup.get(poison)).status is RunStatus.FAILED
    async with setup.running():
        for run_id in healthy:
            await setup.wait(run_id, RunStatus.SUCCEEDED, RunStatus.FAILED)
    assert [(await setup.get(r)).status for r in healthy] == [RunStatus.SUCCEEDED] * 2


async def test_submitting_a_failed_run_again_does_not_use_up_a_resume(setup: Setup) -> None:
    run_id = await setup.new_run()

    async def fail(question: str) -> None:
        raise RuntimeError("bug")

    setup.provider.on_call = fail
    async with setup.running(retry_delay_s=30.0) as worker:
        while not setup.provider.questions:
            await asyncio.sleep(0.01)
        for _ in range(3):
            worker.submit(run_id)
        await worker._idle.wait()  # it has looked at all of them
    assert len(setup.provider.questions) == 1
    assert (await setup.get(run_id)).resume_count == 0


async def test_a_graceful_restart_does_not_use_up_a_resume(setup: Setup) -> None:
    run_id = await setup.new_run()
    started = asyncio.Event()

    async def hang(question: str) -> None:
        started.set()
        await asyncio.sleep(60)

    setup.provider.on_call = hang
    counts = []
    for crashed in (False, False, True, False):
        started.clear()
        async with setup.running():
            await started.wait()
        counts.append((await setup.get(run_id)).resume_count)
        if crashed:
            await setup.pretend_it_crashed()
    assert counts == [0, 0, 0, 1]


async def test_a_tool_result_counts_as_getting_further(setup: Setup) -> None:
    run_id = await setup.interrupted(S.RUNNING, tool="look")
    async with setup.engine.begin() as conn:
        await conn.execute(text("UPDATE runs SET resume_count = 4"))
    await Writer(setup.journal, run_id, setup.tools)(
        ToolInvocationUpdated(
            invocation_id=invocation_id(run_id, 1, 0),
            step_no=1,
            call_index=0,
            tool_name="look",
            status=S.SUCCEEDED,
            result=ToolResult(call_id="c0", name="look", status="ok", content="x"),
        )
    )
    assert (await setup.get(run_id)).resume_count == 0


async def test_losing_the_lock_for_good_is_reported_as_such(setup: Setup) -> None:
    worker = setup.worker(lock_check_s=0.1, lock_wait_s=0.1)
    old = asyncio.create_task(worker.run())
    async with asyncio.timeout(10), setup.engine.connect() as conn:
        await worker.ready.wait()
        # First in the queue, so that the worker cannot get the lock back.
        query = text("SELECT pg_advisory_lock(:k)")
        other = asyncio.create_task(conn.execute(query, {"k": worker_module._WORKER_LOCK}))
        while not await waits_for_lock(setup):
            await asyncio.sleep(0.01)
        await kill_lock_holder(setup, worker)
        await other
        # A worker says so as soon as it has the lock.
        await conn.execute(update(worker_state).values(epoch=worker_state.c.epoch + 1))
        await conn.commit()
        with pytest.raises(WorkerAlreadyRunning):
            await old
        await conn.invalidate()


async def test_the_old_connection_still_has_the_lock(setup: Setup) -> None:
    """The network was gone, and the server has not noticed. There is no other worker."""
    async with (
        setup.engine.connect() as conn,
        setup.running(lock_check_s=0.1, lock_wait_s=0.1) as worker,
    ):
        await worker.ready.wait()
        query = text("SELECT pg_advisory_lock(:k)")
        other = asyncio.create_task(conn.execute(query, {"k": worker_module._WORKER_LOCK}))
        async with asyncio.timeout(10):
            while not await waits_for_lock(setup):
                await asyncio.sleep(0.01)
            await kill_lock_holder(setup, worker)
            await other
            await asyncio.sleep(0.5)  # it has asked more than once
            assert not worker.ready.is_set()
            await conn.invalidate()
            run_id = await setup.new_run()
            await setup.wait(run_id, RunStatus.SUCCEEDED)


async def test_a_worker_stops_its_runs_before_a_successor_starts_them(setup: Setup) -> None:
    """Also if it cannot get the lock back, and without help from the epochs."""
    run_id = await setup.new_run()
    times: dict[str, float] = {}
    started = asyncio.Event()

    async def hang(question: str) -> None:
        if started.is_set():
            times["successor started"] = asyncio.get_running_loop().time()
            return
        started.set()
        try:
            await asyncio.sleep(60)
        finally:
            times["stopped"] = asyncio.get_running_loop().time()

    setup.provider.on_call = hang
    old_worker = setup.worker(lock_check_s=0.2, lock_wait_s=0.1)
    old = asyncio.create_task(old_worker.run())
    async with asyncio.timeout(15):
        await started.wait()
        async with taken_over(setup, old_worker):
            await setup.wait(run_id, RunStatus.SUCCEEDED)
            with pytest.raises(WorkerAlreadyRunning):
                await old
    assert times["stopped"] < times["successor started"]


async def test_a_worker_that_was_taken_over_cannot_write(setup: Setup) -> None:
    run_id = await setup.interrupted(S.PENDING)
    journal = setup.journal
    assert await journal.claim_run(run_id, epoch=1) == 1
    old = Writer(journal, run_id, setup.tools, epoch=1)
    assert await journal.claim_run(run_id, epoch=2) == 2
    running = ToolInvocationUpdated(
        invocation_id=invocation_id(run_id, 1, 0),
        step_no=1,
        call_index=0,
        tool_name="send",
        status=S.RUNNING,
    )
    with pytest.raises(StaleWorker):
        await old(running)
    with pytest.raises(StaleWorker):
        await journal.claim_run(run_id, epoch=1)
    with pytest.raises(StaleWorker):
        await journal.abandon_run(run_id, "x", epoch=1)
    assert await setup.call_statuses(run_id) == [S.PENDING]
    await Writer(journal, run_id, setup.tools, epoch=2)(running)


async def test_a_worker_stopped_while_it_waits_does_not_vouch_for_the_last_one(
    setup: Setup,
) -> None:
    await setup.pretend_it_crashed()
    async with setup.running(takeover_delay_s=30.0) as worker:
        await worker.ready.wait()  # it holds the lock and waits
    async with setup.engine.connect() as conn:
        assert (await conn.execute(text("SELECT released FROM worker_state"))).scalar_one() is False


async def test_a_suspect_runs_only_after_everything_else(setup: Setup) -> None:
    suspects = [await setup.new_run("suspect", running=True) for _ in range(2)]
    async with setup.engine.begin() as conn:
        await conn.execute(text("UPDATE runs SET resume_count = 2"))
    others = [await setup.new_run("other") for _ in range(3)]
    active: list[str] = []
    seen: list[list[str]] = []

    async def on_call(question: str) -> None:
        active.append(question)
        seen.append(list(active))
        await asyncio.sleep(0.05)
        active.remove(question)

    setup.provider.on_call = on_call
    async with setup.running(concurrency=2):
        for run_id in [*suspects, *others]:
            await setup.wait(run_id, RunStatus.SUCCEEDED)
    assert setup.provider.questions == ["other"] * 3 + ["suspect"] * 2
    assert seen[-2:] == [["suspect"], ["suspect"]]


async def test_a_worker_that_gets_its_own_lock_back_need_not_wait(setup: Setup) -> None:
    run_id = await setup.new_run()
    calls = 0

    async def hang_once(question: str) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            await asyncio.sleep(60)

    setup.provider.on_call = hang_once
    async with setup.running(lock_check_s=0.2, takeover_delay_s=60.0) as worker:
        while not calls:
            await asyncio.sleep(0.01)
        await kill_lock_holder(setup, worker)
        run = await setup.wait(run_id, RunStatus.SUCCEEDED)
    assert run.worker_epoch == 2


async def test_a_call_that_never_started_cannot_have_an_unknown_outcome(setup: Setup) -> None:
    run_id = await setup.interrupted(S.PENDING)
    unknown = ToolInvocationUpdated(
        invocation_id=invocation_id(run_id, 1, 0),
        step_no=1,
        call_index=0,
        tool_name="send",
        status=S.UNKNOWN,
    )
    with pytest.raises(JournalError):
        await Writer(setup.journal, run_id, setup.tools)(unknown)
