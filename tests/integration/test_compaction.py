"""Acceptance for T2.3 with the database: compactions, inputs and large tool results."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy import text

from polaris.context.builder import Compacted, RunInput
from polaris.context.compaction import ContextLimits
from polaris.core.budget import Budget
from polaris.core.events import ContextCompacted, RunStatus
from polaris.core.ids import invocation_id
from polaris.core.journal import IdempotencyConflict, Journal, JournalError, RunRecord
from polaris.core.loop import AgentLoop
from polaris.core.messages import ToolMessage, UserMessage
from polaris.core.sessions import Sessions
from polaris.core.worker import Recall, Worker
from polaris.db import create_engine
from polaris.ext.hooks import Hooks
from polaris.model.gateway import ModelGateway
from polaris.model.mock import EmitUsage, Fail, MockProvider, Text, ToolCall, Turn
from polaris.model.openai_compat import to_wire_messages
from polaris.model.types import ModelErrorKind, ModelEvent, ModelRequest
from polaris.security.permissions import AskReason, Permission
from polaris.security.rules import Rules
from polaris.tools.executor import ToolExecutor
from polaris.tools.registry import READ_TOOL, SideEffect, Tool, ToolArgs, ToolContext, ToolRegistry
from polaris.tools.results import ToolResults, read_tool
from tests.unit.context.test_context import check

pytestmark = pytest.mark.integration

ANN, EVE = "ann", "eve"
SUCCEEDED, FAILED = RunStatus.SUCCEEDED, RunStatus.FAILED
DONE: Turn = [Text("done"), EmitUsage(10, 1)]


class Args(ToolArgs):
    q: str = ""
    size: int = 900


def look(n: int, size: int = 900) -> Turn:
    return [ToolCall("look", {"size": size, "q": str(n)}), EmitUsage(10, 1)]


def read(id_: Any, offset: int = 0) -> Turn:
    return [ToolCall(READ_TOOL, {"id": str(id_), "offset": offset})]


class Setup:
    """``turns``: what the model answers, one after the other. Summaries are not in it."""

    def __init__(self, engine: Any):
        self.limits = ContextLimits(8_000)
        self.readable = True
        self.hooks = Hooks()
        self.recall: Recall | None = None
        self.engine = engine
        self.journal = Journal(engine)
        self.sessions = Sessions(engine, self.journal)
        self.turns: list[Turn] = []
        self.requests: list[ModelRequest] = []
        self.summaries: list[ModelRequest] = []

        async def look(args: Args, ctx: ToolContext) -> str:
            return "数" * args.size

        async def mail(args: Args, ctx: ToolContext) -> str:
            return "sent"

        plain: dict[str, Any] = {"side_effect": SideEffect.NONE, "data_egress": False}
        tools: list[Tool[Any]] = [
            Tool("look", "L.", Args, look, untrusted_output=False, max_output_chars=5_000, **plain),
            Tool("browse", "B.", Args, look, **plain),
            Tool("mail", "M.", Args, mail, untrusted_output=False),
            read_tool(ToolResults(engine)),
        ]
        self.tools = ToolRegistry(tools)

    async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelEvent, None]:
        check(request.messages)
        turn: Turn = [Text("They looked around."), EmitUsage(100, 5)]
        if request.tools:
            self.requests.append(request)
            turn = self.turns.pop(0)
        else:
            self.summaries.append(request)
        async for event in MockProvider([turn]).stream(request):
            yield event

    @asynccontextmanager
    async def worker(self) -> AsyncIterator[Worker]:
        async def no_sleep(seconds: float) -> None: ...

        loop = AgentLoop(
            ModelGateway(self, sleep=no_sleep),
            ToolExecutor(self.tools if self.readable else self.tools.subset(["look"])),
            limits=self.limits,
            hooks=self.hooks,
        )
        worker = Worker(
            self.engine,
            loop,
            journal=self.journal,
            takeover_delay_s=0,
            lock_wait_s=10,
            scan_s=60,
            recall=self.recall,
        )
        task = asyncio.create_task(worker.run())
        try:
            async with asyncio.timeout(20):
                yield worker
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def work(self, run_id: UUID, status: RunStatus = SUCCEEDED) -> RunRecord:
        async with self.worker():
            while True:
                run = await self.journal.get_run(run_id, user_id=None)
                if run.status in {status, SUCCEEDED, FAILED, RunStatus.CANCELLED}:
                    assert run.status is status, run.status_reason
                    return run
                await asyncio.sleep(0.01)

    async def new_session(self, user: str = ANN) -> UUID:
        return (await self.sessions.create(user_id=user)).id

    async def start(self, session: UUID, question: str, *turns: Turn, user: str = ANN) -> UUID:
        self.turns = list(turns)
        run_id, _ = await self.sessions.start_run(
            session, question, user_id=user, budget=Budget(max_steps=50)
        )
        return run_id

    async def ask(
        self,
        session: UUID,
        question: str,
        *turns: Turn,
        status: RunStatus = SUCCEEDED,
        user: str = ANN,
    ) -> UUID:
        run_id = await self.start(session, question, *turns, user=user)
        await self.work(run_id, status)
        return run_id

    async def compactions(self, run_id: UUID) -> list[ContextCompacted]:
        events = await self.journal.events_after(run_id, user_id=None)
        return [e.payload for e in events if isinstance(e.payload, ContextCompacted)]

    async def sql(self, statement: str, **values: Any) -> list[Any]:
        async with self.engine.begin() as conn:
            result = await conn.execute(text(statement), values)
            return list(result.all()) if result.returns_rows else []

    def seen(self, request: int = -1) -> str:
        return "\n".join(m.content for m in self.requests[request].messages)

    def results(self) -> list[str]:
        return [m.content for m in self.requests[-1].messages if isinstance(m, ToolMessage)]


@pytest.fixture
async def setup(new_database: Callable[[], str]) -> AsyncIterator[Setup]:
    engine = create_engine(new_database())
    yield Setup(engine)
    await engine.dispose()


# --- across runs ---


async def test_the_next_run_goes_on_from_the_compaction(setup: Setup) -> None:
    session = await setup.new_session()
    first = await setup.ask(session, "first question", *map(look, range(12)), DONE)
    compacted = await setup.compactions(first)
    assert compacted
    assert compacted[-1].summarized_messages
    assert len(setup.summaries) >= 1

    summaries, last = len(setup.summaries), setup.requests[-1]
    second = await setup.ask(session, "second question", DONE)
    # The request of the next run begins with the last one of the run before, byte for byte:
    # the database does not keep the order of the arguments.
    sent, before = (to_wire_messages(r.messages) for r in (setup.requests[-1], last))
    assert json.dumps(sent[: len(before)]) == json.dumps(before)
    assert len(setup.summaries) == summaries
    assert setup.seen().endswith("second question")
    loaded = await setup.journal.run_input(second)
    # Only what is not covered is read from the database.
    assert not any(loaded.compacted.covered.covers(entry) for entry in loaded.entries)
    assert len(loaded.compacted.ledger.lines) > 3

    # The history of the session still has everything.
    history = await setup.sessions.messages(session, user_id=ANN, limit=100)
    assert len(history) == 1 + 2 * 12 + 1 + 2
    assert sum(m.message.content == "数" * 900 for m in history) == 12


async def test_many_runs_are_compacted_again_and_again(setup: Setup) -> None:
    session = await setup.new_session()
    for n in range(8):
        await setup.ask(session, f"question {n}", *map(look, range(4)), DONE)
        assert f"question {n}" in setup.seen()
    assert len(await setup.sql("SELECT 1 FROM compactions")) >= 3
    assert "question 0" in setup.seen()  # in the ledger


async def test_runs_do_not_copy_the_history(setup: Setup) -> None:
    session = await setup.new_session()
    for n in range(4):
        await setup.ask(session, f"question {n}", look(n, 400), DONE)
    rows = await setup.sql("SELECT input_json, input_msg_id FROM runs")
    assert all(row.input_json is None and row.input_msg_id for row in rows)
    [[count]] = await setup.sql("SELECT count(*) FROM messages")
    assert count == 4 * 4


async def test_the_same_key_finds_the_same_run(setup: Setup) -> None:
    session = await setup.new_session()
    given: dict[str, Any] = {"user_id": ANN, "budget": Budget(), "idempotency_key": "k"}
    setup.turns = [DONE]
    run_id, created = await setup.sessions.start_run(session, "q", **given)
    await setup.work(run_id)
    assert created
    assert await setup.sessions.start_run(session, "q", **given) == (run_id, False)
    with pytest.raises(IdempotencyConflict):
        await setup.sessions.start_run(session, "other", **given)


# --- crashes ---


@pytest.mark.parametrize("when", ["before", "after"])
async def test_a_crash_around_the_commit_of_a_compaction(
    setup: Setup, monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    store = Journal._compacted

    async def dies(self: Journal, *args: Any) -> None:
        if when == "after":
            await store(self, *args)
        raise asyncio.CancelledError  # as if the process had ended here

    setup.readable = False  # so that every compaction needs a summary
    session = await setup.new_session()
    run_id = await setup.start(session, "the question", *map(look, range(12)), DONE)
    monkeypatch.setattr(Journal, "_compacted", dies)
    async with setup.worker():
        while not setup.summaries:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.1)
    steps, asked = len(setup.requests), len(setup.summaries)
    stored = await setup.compactions(run_id)
    assert len(stored) == (1 if when == "after" else 0)
    assert (await setup.journal.get_run(run_id, user_id=None)).status is RunStatus.RUNNING

    monkeypatch.setattr(Journal, "_compacted", store)
    run = await setup.work(run_id)
    # No step was done twice.
    assert run.usage.steps == len(setup.requests) == 13
    after = [e.step_no for e in await setup.compactions(run_id)]
    assert len(after) == len(set(after))
    assert after[0] == steps + 1
    again = [s for s in setup.summaries[asked:] if s.messages == setup.summaries[0].messages]
    if when == "after":
        assert len(setup.summaries) == len(after)  # each summary was made once
        assert not again
        assert "They looked around." in setup.seen(steps)
    assert "the question" in setup.seen()


async def test_only_the_worker_of_a_running_run_can_store_a_compaction(setup: Setup) -> None:
    run_id = await setup.start(await setup.new_session(), "q")
    event = ContextCompacted(
        step_no=1, summarized_messages=0, cleared_results=0, tokens_before=2, tokens_after=1
    )
    with pytest.raises(JournalError, match="cannot be compacted"):  # it is still queued
        await setup.journal.sink(run_id, setup.tools).compacted(event, Compacted())
    await setup.journal.set_status(run_id, RunStatus.RUNNING)
    with pytest.raises(JournalError):  # another worker has it
        await setup.journal.sink(run_id, setup.tools, epoch=99).compacted(event, Compacted())
    assert await setup.sql("SELECT 1 FROM compactions") == []
    assert await setup.compactions(run_id) == []


# --- large results ---


async def test_a_large_result_is_kept_apart_and_can_be_read(setup: Setup) -> None:
    setup.limits = ContextLimits(64_000)
    session = await setup.new_session()
    run_id = await setup.ask(session, "q", look(1, 40_000), DONE)
    id_ = invocation_id(run_id, 1, 0)
    [shown] = setup.results()
    assert str(id_) in shown and len(shown) == 5_000

    assert not (await setup.journal.get_run(run_id, user_id=ANN)).tainted
    reader = await setup.ask(session, "more", read(id_, 14_000), DONE)
    assert (await setup.journal.get_run(reader, user_id=ANN)).tainted
    part = setup.results()[-1]
    assert part.startswith(
        "Characters 14000 to 29000 of 40000. For the next part, use offset 29000."
    )
    assert part.count("数") == 15_000
    assert (await setup.sql("SELECT length(content) FROM tool_outputs"))[0][0] == 40_000
    rows = await setup.sql("SELECT payload_json::text FROM run_events")
    assert all(row[0].count("数") <= 20_000 for row in rows)
    # A result that was short enough is read from the call itself.
    await setup.ask(session, "small", look(2, 700), DONE)
    [[small]] = await setup.sql("SELECT id FROM tool_invocations WHERE args_json->>'size' = '700'")
    await setup.ask(session, "again", read(small), DONE)
    assert setup.results()[-1].startswith("Characters 0 to 700 of 700.\n")


async def test_only_the_same_user_and_session_can_read_a_result(setup: Setup) -> None:
    session = await setup.new_session()
    run_id = await setup.ask(session, "q", look(1, 40_000), DONE)
    id_ = invocation_id(run_id, 1, 0)
    answers = []
    for user, wanted in ((ANN, id_), (EVE, id_), (ANN, uuid4()), (ANN, "nonsense")):
        await setup.ask(await setup.new_session(user), "q", read(wanted), DONE, user=user)
        answers.append(setup.results()[-1])
    assert len(set(answers)) == 1
    assert "no tool result with this id" in answers[0]

    # Without sessions, each run is on its own.
    one, two = uuid4(), uuid4()
    for run, turn in ((one, look(1, 40_000)), (two, read(invocation_id(one, 1, 0)))):
        setup.turns = [turn, DONE]
        await setup.journal.create_run(
            run, [UserMessage(content="q")], user_id=ANN, budget=Budget()
        )
        await setup.work(run)
    assert setup.results()[-1] == answers[0]
    results = ToolResults(setup.engine)
    assert await results.read(id_, 0, 9, user_id=EVE, run_id=run_id) is None
    assert await results.read(id_, 0, 9, user_id=ANN, run_id=run_id) is not None


# --- taint ---


async def test_a_session_stays_tainted_after_the_source_was_compacted(setup: Setup) -> None:
    await Rules(setup.engine).set("mail", Permission.ALLOW, user_id=ANN)
    session = await setup.new_session()
    browse: Turn = [ToolCall("browse")]
    run_id = await setup.ask(session, "q", browse, *map(look, range(12)), DONE)
    assert (await setup.compactions(run_id))[-1].summarized_messages
    assert "browse" in setup.seen()  # in the ledger, wrapped as untrusted
    assert not any(m.name == "browse" for m in setup.requests[-1].messages if m.role == "tool")

    second = await setup.start(session, "mail it", [ToolCall("mail")], DONE)
    await setup.work(second, RunStatus.PAUSED)
    [pending] = await setup.journal.pending_approvals(second, user_id=ANN)
    assert pending.reason is AskReason.TAINT


# --- rejected requests ---


async def test_a_rejected_run_does_not_block_its_session(setup: Setup) -> None:
    session = await setup.new_session()
    await setup.ask(session, "good", DONE)
    rejected = await setup.ask(
        session,
        "forbidden words",
        *map(look, range(9)),
        [Fail(ModelErrorKind.REJECTED)],
        status=FAILED,
    )
    assert await setup.compactions(rejected)
    await setup.ask(session, "next", DONE)
    seen = setup.seen()
    assert "forbidden words" not in seen and "数" not in seen and "looked around" not in seen
    assert "good" in seen and "A message was left out here" in seen
    history = await setup.sessions.messages(session, user_id=ANN, limit=100)
    assert "forbidden words" in [m.message.content for m in history]


async def test_what_a_rejected_run_did_is_not_forgotten(setup: Setup) -> None:
    """Otherwise the model could do it again."""
    await Rules(setup.engine).set("mail", Permission.ALLOW, user_id=ANN)
    session = await setup.new_session()
    mail: Turn = [ToolCall("mail", {"q": "secret plans"})]
    wrong: Turn = [ToolCall("mail", {"nope": 1})]
    end: Turn = [Fail(ModelErrorKind.REJECTED)]
    await setup.ask(session, "mail it", mail, wrong, end, status=FAILED)
    await setup.ask(session, "did it work?", DONE)
    assert "mail (1 done, 1 failed or not confirmed)" in setup.seen()
    assert "secret plans" not in setup.seen()


async def test_an_account_problem_removes_nothing(setup: Setup) -> None:
    session = await setup.new_session()
    await setup.ask(session, "my question", [Fail(ModelErrorKind.FATAL)], status=FAILED)
    await setup.ask(session, "next", DONE)
    assert "my question" in setup.seen()


async def test_what_a_run_starts_with(setup: Setup) -> None:
    """A subtask in a session does not get the messages of the session."""
    session = await setup.new_session()
    await setup.ask(session, "q", DONE)
    run_id = uuid4()
    await setup.journal.create_run(
        run_id,
        [UserMessage(content="subtask")],
        user_id=ANN,
        budget=Budget(),
        session_id=session,
        parent_ref="t:n:s",
    )
    given = await setup.journal.run_input(run_id)
    assert isinstance(given, RunInput)
    assert [e.message.content for e in given.entries] == ["subtask"]
