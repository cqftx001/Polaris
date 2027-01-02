"""The journal against a real PostgreSQL (T1.5)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncEngine

from polaris.core.budget import Budget, BudgetUsage, Pricing, TokenUsage
from polaris.core.events import (
    EventPayload,
    InvocationStatus,
    ModelResponseRecorded,
    RunCreated,
    RunStatus,
    RunStatusChanged,
    TextDelta,
    TextReset,
    ToolInvocationUpdated,
)
from polaris.core.journal import (
    IdempotencyConflict,
    Journal,
    JournalError,
    RunNotFound,
    content_hash,
)
from polaris.core.loop import AgentLoop, RunOutcome, invocation_id
from polaris.core.messages import (
    AssistantMessage,
    Message,
    SystemMessage,
    ToolCall,
    ToolMessage,
    ToolResult,
    UserMessage,
)
from polaris.core.sessions import Sessions
from polaris.core.text import storable
from polaris.model.gateway import ModelGateway
from polaris.model.mock import EmitUsage, Fail, MockProvider, Text, Turn
from polaris.model.mock import ToolCall as ScriptedCall
from polaris.model.types import ModelErrorKind
from polaris.security.permissions import Permission
from polaris.security.rules import Rules
from polaris.tools.executor import ToolExecutor
from polaris.tools.registry import (
    SideEffect,
    Tool,
    ToolArgs,
    ToolContext,
    ToolOutput,
    ToolRegistry,
)
from tests.integration.writing import ALLOWED, Writer

pytestmark = pytest.mark.integration

USER = "kevin"
QUESTION: list[Message] = [
    SystemMessage(content="Be brief."),
    UserMessage(content="B+ 树是什么 🌲"),
]
NO_TOOLS = ALLOWED


class Args(ToolArgs):
    q: str = ""


@pytest.fixture
def journal(engine: AsyncEngine) -> Journal:
    return Journal(engine)


async def new_run(journal: Journal, status: RunStatus = RunStatus.RUNNING) -> UUID:
    run_id = uuid4()
    await journal.create_run(run_id, QUESTION, user_id=USER, budget=Budget())
    if status is not RunStatus.QUEUED:
        await journal.set_status(run_id, RunStatus.RUNNING)
    if status not in {RunStatus.QUEUED, RunStatus.RUNNING}:
        await journal.set_status(run_id, status)
    return run_id


def update(
    run_id: UUID, status: InvocationStatus, *, index: int = 0, result: ToolResult | None = None
) -> ToolInvocationUpdated:
    return ToolInvocationUpdated(
        invocation_id=invocation_id(run_id, 1, index),
        step_no=1,
        call_index=index,
        tool_name="look",
        status=status,
        result=result,
    )


def response(*calls: ToolCall) -> ModelResponseRecorded:
    return ModelResponseRecorded(step_no=1, tool_calls=calls, finish_reason="tool_calls")


CALL = ToolCall(id="c1", name="look", arguments={"q": "x"})


async def stored(journal: Journal, run_id: UUID) -> tuple[Any, ...]:
    """Everything stored about a run, to check that a failed write changed nothing."""
    return (
        await journal.get_run(run_id, user_id=None),
        await journal.events_after(run_id, user_id=None),
        await journal.responses(run_id, user_id=None),
        await journal.invocations(run_id, user_id=None),
    )


async def given(journal: Journal, run_id: UUID) -> list[Message]:
    return [entry.message for entry in (await journal.run_input(run_id)).entries]


# --- creating runs ---


async def test_a_new_run_is_queued_and_keeps_its_input(journal: Journal) -> None:
    run_id = uuid4()
    session = await Sessions(journal._engine, journal).create(user_id=USER)
    budget = Budget(max_steps=3, max_cost_usd=Decimal("0.10"))
    run, created = await journal.create_run(
        run_id, QUESTION, user_id=USER, budget=budget, session_id=session.id, parent_ref="t:n:s"
    )
    assert created
    assert await journal.get_run(run_id, user_id=USER) == run
    assert await given(journal, run_id) == QUESTION
    assert (run.status, run.budget, run.usage) == (RunStatus.QUEUED, budget, BudgetUsage())
    assert (run.session_id, run.parent_ref) == (session.id, "t:n:s")
    assert (run.cancel_requested, run.tainted) == (False, False)
    events = await journal.events_after(run_id, user_id=USER)
    assert [(e.seq, e.payload) for e in events] == [
        (1, RunCreated(input_hash=run.input_hash)),
        (2, RunStatusChanged(from_status=None, to_status=RunStatus.QUEUED)),
    ]


async def test_creating_a_run_again_returns_the_first_one(journal: Journal) -> None:
    run_id = await new_run(journal)
    before = await stored(journal, run_id)
    run, created = await journal.create_run(
        run_id, QUESTION, user_id=USER, budget=Budget(max_steps=1)
    )
    assert (created, run) == (False, before[0])
    assert await stored(journal, run_id) == before


@pytest.mark.parametrize(
    ("messages", "user"), [([UserMessage(content="other")], USER), (QUESTION, "someone else")]
)
async def test_the_same_id_with_other_input_is_a_conflict(
    journal: Journal, messages: list[Message], user: str
) -> None:
    run_id = await new_run(journal)
    before = await stored(journal, run_id)
    with pytest.raises(IdempotencyConflict):
        await journal.create_run(run_id, messages, user_id=user, budget=Budget())
    assert await stored(journal, run_id) == before


async def test_concurrent_creation_creates_one_run(journal: Journal) -> None:
    run_id = uuid4()
    results = await asyncio.gather(
        *(journal.create_run(run_id, QUESTION, user_id=USER, budget=Budget()) for _ in range(8))
    )
    assert sum(created for _, created in results) == 1
    assert len(await journal.events_after(run_id, user_id=USER)) == 2


async def test_input_with_nul_characters_can_be_stored(journal: Journal) -> None:
    run, _ = await journal.create_run(
        uuid4(), [UserMessage(content="a\x00b")], user_id=USER, budget=Budget()
    )
    assert await given(journal, run.id) == [UserMessage(content="a\ufffdb")]


async def test_a_run_can_be_created_tainted(journal: Journal) -> None:
    run, _ = await journal.create_run(
        uuid4(), QUESTION, user_id=USER, budget=Budget(), tainted=True
    )
    assert (run.tainted, run.version) == (True, 1)  # part of the insert, not a later change


@pytest.mark.parametrize("status", [RunStatus.QUEUED, RunStatus.SUCCEEDED])
async def test_taint_is_added_to_an_existing_run_and_never_lost(
    journal: Journal, status: RunStatus
) -> None:
    run_id = await new_run(journal, status)

    async def create(tainted: bool) -> tuple[bool, bool]:
        run, created = await journal.create_run(
            run_id, QUESTION, user_id=USER, budget=Budget(), tainted=tainted
        )
        assert run == await journal.get_run(run_id, user_id=USER)
        return run.tainted, created

    assert [await create(t) for t in (False, True, False)] == [
        (False, False),
        (True, False),
        (True, False),
    ]


async def test_a_conflicting_create_does_not_taint_the_run(journal: Journal) -> None:
    run_id = await new_run(journal)
    with pytest.raises(IdempotencyConflict):
        await journal.create_run(
            run_id, [UserMessage(content="other")], user_id=USER, budget=Budget(), tainted=True
        )
    assert not (await journal.get_run(run_id, user_id=USER)).tainted


async def test_a_run_and_its_events_are_stored_together(
    journal: Journal, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id = await new_run(journal, RunStatus.QUEUED)
    before = await stored(journal, run_id)

    async def fail(*args: Any) -> None:
        raise OSError("connection lost")

    with monkeypatch.context() as patch:
        patch.setattr("polaris.core.journal._write_events", fail)
        new = uuid4()
        with pytest.raises(OSError):
            await journal.create_run(new, QUESTION, user_id=USER, budget=Budget())
        with pytest.raises(OSError):
            await journal.set_status(run_id, RunStatus.RUNNING)
    with pytest.raises(RunNotFound):
        await journal.get_run(new, user_id=None)
    assert await stored(journal, run_id) == before


# --- appending ---


async def test_every_event_type_round_trips(journal: Journal) -> None:
    run_id = await new_run(journal)
    usage = BudgetUsage(
        steps=1, tokens=TokenUsage(input_tokens=9), cost_usd=Decimal("0.01"), wall_seconds=0.1
    )
    ok = ToolResult(
        call_id="c1", name="look", status="ok", content="命中 🌲", data={"n": [1, None]}
    )
    payloads: list[EventPayload] = [
        TextDelta(step_no=1, text='引用 "x" 🌲\n'),
        TextReset(step_no=1, attempt=2),
        response(CALL).model_copy(update={"content": "查一下", "run_usage": usage}),
        update(run_id, InvocationStatus.PENDING),
        update(run_id, InvocationStatus.RUNNING),
        update(run_id, InvocationStatus.SUCCEEDED, result=ok),
        RunStatusChanged(
            from_status=RunStatus.RUNNING, to_status=RunStatus.FAILED, reason="budget:steps"
        ),
    ]
    await Writer(journal, run_id, NO_TOOLS)(*payloads)

    events = await journal.events_after(run_id, seq=3, user_id=USER)
    assert [e.payload for e in events] == payloads
    assert [e.seq for e in events] == list(range(4, 11))
    assert await journal.responses(run_id, user_id=USER) == [payloads[2]]
    assert (await journal.get_run(run_id, user_id=USER)).usage == usage


async def test_a_response_needs_exactly_one_matching_invocation_per_call(
    journal: Journal,
) -> None:
    run_id = await new_run(journal)
    emit = Writer(journal, run_id, NO_TOOLS)
    before = await stored(journal, run_id)
    second = ToolCall(id="c2", name="look")
    pending = update(run_id, InvocationStatus.PENDING)
    for payloads in (
        [response(CALL)],
        [response(CALL, second), pending],
        [response(), pending],
        [pending, response(CALL)],
        [response(CALL), pending.model_copy(update={"invocation_id": uuid4()})],
        [response(CALL), pending.model_copy(update={"tool_name": "other"})],
    ):
        with pytest.raises(JournalError):
            await emit(*payloads)
        assert await stored(journal, run_id) == before
    await emit(response(CALL), pending)


async def test_a_run_cannot_change_the_invocation_of_another(journal: Journal) -> None:
    victim, other = await new_run(journal), await new_run(journal)
    await Writer(journal, victim, NO_TOOLS)(
        response(CALL), update(victim, InvocationStatus.PENDING)
    )
    before = await stored(journal, victim)
    with pytest.raises(JournalError):
        await Writer(journal, other, NO_TOOLS)(update(victim, InvocationStatus.RUNNING))
    assert await stored(journal, victim) == before


@pytest.mark.parametrize("bad", ["duplicate", "orphan", "illegal"])
async def test_a_failure_in_the_middle_stores_nothing(journal: Journal, bad: str) -> None:
    run_id = await new_run(journal)
    before = await stored(journal, run_id)
    last = {
        "duplicate": update(run_id, InvocationStatus.PENDING),
        "orphan": update(run_id, InvocationStatus.PENDING, index=1),
        "illegal": update(run_id, InvocationStatus.SUCCEEDED),
    }[bad]
    with pytest.raises((IntegrityError, JournalError)):
        await Writer(journal, run_id, NO_TOOLS)(
            TextDelta(step_no=1, text="x"),
            response(CALL).model_copy(update={"run_usage": BudgetUsage(steps=1)}),
            update(run_id, InvocationStatus.PENDING),
            last,
        )
    assert await stored(journal, run_id) == before


async def test_concurrent_writers_get_gapless_numbers(journal: Journal) -> None:
    run_id = await new_run(journal)
    emit = Writer(journal, run_id, NO_TOOLS)

    async def write(n: int) -> None:
        await emit(TextDelta(step_no=1, text=f"{n}a"), TextDelta(step_no=1, text=f"{n}b"))

    await asyncio.gather(*(write(n) for n in range(20)))
    events = (await journal.events_after(run_id, user_id=USER))[3:]
    assert [e.seq for e in events] == list(range(4, 44))
    texts = [e.payload.text for e in events if isinstance(e.payload, TextDelta)]
    # Payloads written together stay together.
    assert all(a[:-1] == b[:-1] for a, b in zip(texts[::2], texts[1::2], strict=True))


async def test_replay_starts_after_the_given_number(journal: Journal) -> None:
    run_id = await new_run(journal)
    assert [e.seq for e in await journal.events_after(run_id, 1, user_id=USER)] == [2, 3]
    assert [e.seq for e in await journal.events_after(run_id, 1, user_id=USER, limit=1)] == [2]
    assert await journal.events_after(run_id, 3, user_id=USER) == []


async def test_unusable_numbers_in_tool_data_do_not_break_the_write(journal: Journal) -> None:
    run_id = await new_run(journal)
    result = ToolResult(
        call_id="c1", name="look", status="ok", content="", data={"x": float("nan")}
    )
    await Writer(journal, run_id, NO_TOOLS)(
        response(CALL),
        update(run_id, InvocationStatus.PENDING),
        update(run_id, InvocationStatus.RUNNING),
        update(run_id, InvocationStatus.SUCCEEDED, result=result),
    )
    [invocation] = await journal.invocations(run_id, user_id=USER)
    assert invocation.result is not None
    assert invocation.result.data == {"x": None}


# --- numbers and hashes ---

NUMBERS: list[Any] = [
    1e16,
    -2.5e17,
    1.5e300,
    1.7976931348623157e308,
    -0.0,
    0.0,
    1.0,
    1e15,
    0.1 + 0.2,
    1e-7,
    5e-324,
    10**30,
    True,
    float("inf"),
    float("nan"),
]


async def test_storable_predicts_what_the_database_returns(engine: AsyncEngine) -> None:
    clean = storable(NUMBERS)
    async with engine.connect() as conn:
        query = text("SELECT CAST(:v AS jsonb)")
        returned = (await conn.execute(query, {"v": json.dumps(clean)})).scalar_one()
        # The raw finite numbers end up as the same values.
        raw = (await conn.execute(query, {"v": json.dumps(NUMBERS[:-2])})).scalar_one()
    assert repr(returned) == repr(clean)  # repr tells 1 from 1.0 and -0.0 from 0.0
    assert repr(raw) == repr(clean[:-2])


async def test_executed_stored_and_hashed_arguments_agree(journal: Journal) -> None:
    executed: list[Any] = []

    class Numbers(ToolArgs):
        n: list[Any]

    async def look(args: Numbers, ctx: ToolContext) -> ToolOutput:
        executed.append(args.n)
        return ToolOutput("ok", data=args.n)

    tools = ToolRegistry([Tool("look", "Look.", Numbers, look, side_effect=SideEffect.NONE)])
    run_id, _ = await run_agent(
        journal, [[ScriptedCall("look", {"n": NUMBERS})], [Text("ok")]], tools
    )
    [invocation] = await journal.invocations(run_id, user_id=USER)
    [response, _] = await journal.responses(run_id, user_id=USER)
    assert repr(invocation.arguments["n"]) == repr(executed[0])
    assert repr(response.tool_calls[0].arguments["n"]) == repr(executed[0])
    assert invocation.args_hash == content_hash(invocation.arguments)
    assert invocation.args_hash == content_hash({"n": executed[0]})


async def test_a_run_can_be_created_again_from_its_stored_messages(journal: Journal) -> None:
    call = ToolCall(id="c", name="look", arguments={"n": NUMBERS[:-2], "s": "a\x00"})
    messages = [
        *QUESTION,
        AssistantMessage(tool_calls=(call,)),
        ToolMessage(tool_call_id="c", name="look", content="ok"),
    ]
    run_id = uuid4()
    run, _ = await journal.create_run(run_id, messages, user_id=USER, budget=Budget())
    for again in (await given(journal, run_id), messages):
        found, created = await journal.create_run(run_id, again, user_id=USER, budget=Budget())
        assert (found, created) == (run, False)


# --- states ---


@pytest.mark.parametrize(
    ("start", "to"),
    [
        (RunStatus.QUEUED, RunStatus.SUCCEEDED),
        (RunStatus.RUNNING, RunStatus.QUEUED),
        (RunStatus.RUNNING, RunStatus.RUNNING),
        (RunStatus.SUCCEEDED, RunStatus.RUNNING),
        (RunStatus.FAILED, RunStatus.QUEUED),
        (RunStatus.CANCELLED, RunStatus.RUNNING),
        (RunStatus.PAUSED, RunStatus.SUCCEEDED),
    ],
)
async def test_illegal_run_transitions_store_nothing(
    journal: Journal, start: RunStatus, to: RunStatus
) -> None:
    run_id = await new_run(journal, start)
    before = await stored(journal, run_id)
    with pytest.raises(JournalError):
        await journal.set_status(run_id, to)
    assert await stored(journal, run_id) == before


async def test_a_reason_with_unstorable_characters_does_not_block_the_change(
    journal: Journal,
) -> None:
    run_id = await new_run(journal)
    await journal.set_status(run_id, RunStatus.FAILED, "a\x00b\ud800")
    run = await journal.get_run(run_id, user_id=USER)
    assert (run.status, run.status_reason) == (RunStatus.FAILED, "a\ufffdb\ufffd")


@pytest.mark.parametrize("waiting", [RunStatus.PAUSED, RunStatus.NEEDS_ATTENTION])
async def test_a_waiting_run_goes_back_to_the_queue(journal: Journal, waiting: RunStatus) -> None:
    run_id = await new_run(journal, waiting)
    await journal.set_status(run_id, RunStatus.QUEUED, "approved")
    run = await journal.get_run(run_id, user_id=USER)
    assert (run.status, run.status_reason) == (RunStatus.QUEUED, "approved")


async def test_only_one_worker_can_start_a_run(journal: Journal) -> None:
    run_id = await new_run(journal, RunStatus.QUEUED)
    results = await asyncio.gather(
        *(journal.set_status(run_id, RunStatus.RUNNING) for _ in range(5)), return_exceptions=True
    )
    assert [type(r) for r in results if r is not None] == [JournalError] * 4


async def test_a_stale_status_change_is_rejected(journal: Journal) -> None:
    run_id = await new_run(journal)
    stale = RunStatusChanged(from_status=RunStatus.QUEUED, to_status=RunStatus.FAILED)
    with pytest.raises(JournalError):
        await Writer(journal, run_id, NO_TOOLS)(stale)


@pytest.mark.parametrize("status", [RunStatus.QUEUED, RunStatus.CANCELLED])
async def test_a_run_that_is_not_running_takes_no_events(
    journal: Journal, status: RunStatus
) -> None:
    run_id = await new_run(journal, status)
    with pytest.raises(JournalError):
        await Writer(journal, run_id, NO_TOOLS)(TextDelta(step_no=1, text="late"))


S = InvocationStatus


@pytest.mark.parametrize(
    "path",
    [
        [S.SUCCEEDED],
        [S.UNKNOWN],
        [S.RUNNING, S.AWAITING_APPROVAL],
        [S.RUNNING, S.SUCCEEDED, S.RUNNING],
        [S.FAILED, S.RUNNING],
        [S.DENIED, S.RUNNING],
        [S.AWAITING_APPROVAL, S.DENIED],  # only the user can answer, not the loop
    ],
)
async def test_illegal_invocation_transitions_are_rejected(
    journal: Journal, path: list[InvocationStatus]
) -> None:
    run_id = await new_run(journal)
    emit = Writer(journal, run_id, NO_TOOLS)
    await emit(response(CALL), *(update(run_id, s) for s in [S.PENDING, *path[:-1]]))
    before = await stored(journal, run_id)
    with pytest.raises(JournalError):
        await emit(update(run_id, path[-1]))
    assert await stored(journal, run_id) == before


async def test_the_version_increases_with_every_change(journal: Journal) -> None:
    run_id = await new_run(journal, RunStatus.QUEUED)

    async def version() -> int:
        return (await journal.get_run(run_id, user_id=None)).version

    versions = [await version()]
    await journal.set_status(run_id, RunStatus.RUNNING)
    versions.append(await version())
    await journal.mark_tainted(run_id)
    versions.append(await version())
    assert await journal.request_cancel(run_id, user_id=USER)
    versions.append(await version())
    await Writer(journal, run_id, NO_TOOLS)(
        response().model_copy(update={"run_usage": BudgetUsage(steps=1)})
    )
    versions.append(await version())
    assert versions == sorted(set(versions))
    run = await journal.get_run(run_id, user_id=USER)
    assert (run.tainted, run.cancel_requested) == (True, True)


async def test_a_finished_run_cannot_be_cancelled(journal: Journal) -> None:
    run_id = await new_run(journal, RunStatus.SUCCEEDED)
    assert not await journal.request_cancel(run_id, user_id=USER)
    assert not (await journal.get_run(run_id, user_id=USER)).cancel_requested


# --- reading ---


async def test_other_users_do_not_see_the_run(journal: Journal) -> None:
    run_id = await new_run(journal)
    calls = (journal.get_run, journal.events_after, journal.responses, journal.invocations)
    for read in (*calls, journal.request_cancel):
        with pytest.raises(RunNotFound):
            await read(run_id, user_id="someone else")
        with pytest.raises(RunNotFound):
            await read(uuid4(), user_id=USER)
    assert not (await journal.get_run(run_id, user_id=USER)).cancel_requested


async def test_runs_with_a_status_come_oldest_first(journal: Journal) -> None:
    ids = [await new_run(journal, RunStatus.QUEUED) for _ in range(3)]
    running = await new_run(journal)
    found = [r.id for r in await journal.runs_with_status(RunStatus.QUEUED)]
    assert [i for i in found if i in ids] == ids  # other tests leave runs behind too
    assert running not in found


# --- with the agent loop ---


async def run_agent(
    journal: Journal, turns: Sequence[Turn], tools: ToolRegistry, budget: Budget | None = None
) -> tuple[UUID, RunOutcome]:
    run_id = uuid4()
    run, _ = await journal.create_run(run_id, QUESTION, user_id=USER, budget=budget or Budget())
    await journal.set_status(run_id, RunStatus.RUNNING)

    async def no_sleep(seconds: float) -> None:
        pass

    loop = AgentLoop(
        ModelGateway(MockProvider(turns), sleep=no_sleep),
        ToolExecutor(tools),
        pricing=Pricing(usd_per_million_input=Decimal(1), usd_per_million_output=Decimal(3)),
    )
    outcome = await loop.run(
        run_id, QUESTION, user_id="u", budget=run.budget, emit=journal.sink(run_id, tools)
    )
    return run_id, outcome


async def test_stored_state_matches_the_outcome_of_a_run(journal: Journal) -> None:
    async def look(args: Args, ctx: ToolContext) -> ToolOutput:
        return ToolOutput(f"saw {args.q}", data={"q": args.q})

    async def send(args: Args, ctx: ToolContext) -> str:
        raise RuntimeError("connection lost")

    tools = ToolRegistry(
        [
            Tool(
                "look",
                "Look.",
                Args,
                look,
                side_effect=SideEffect.NONE,
                data_egress=False,
                untrusted_output=False,
            ),
            Tool("send", "Send.", Args, send),
        ]
    )
    await Rules(journal._engine).set("send", Permission.ALLOW, user_id=USER)
    run_id, outcome = await run_agent(
        journal,
        [
            [Text("half"), EmitUsage(50, 5), Fail(ModelErrorKind.STREAM_INTERRUPTED)],
            [Text("查一下"), ScriptedCall("look", {"q": "树"}), EmitUsage(100, 10)],
            [
                ScriptedCall("nope", {"b": 1, "a": 2}),
                ScriptedCall("send"),
                ScriptedCall("look"),
                EmitUsage(200, 20),
            ],
        ],
        tools,
    )

    run = await journal.get_run(run_id, user_id=USER)
    assert outcome.status is RunStatus.NEEDS_ATTENTION
    assert (run.status, run.status_reason) == (outcome.status, "outcome_unknown:send")
    assert run.usage == outcome.usage
    assert (run.usage.steps, run.usage.tool_calls) == (2, 3)
    assert run.usage.cost_usd == Decimal("0.000455")  # with the attempt that broke off

    # The history can be rebuilt from the input, the responses and the results.
    responses = await journal.responses(run_id, user_id=USER)
    invocations = await journal.invocations(run_id, user_id=USER)
    results = [i.result for i in invocations]
    assert [r.tool_calls for r in responses] == [
        m.tool_calls for m in outcome.messages if m.role == "assistant"
    ]
    assert [r.to_message() for r in results if r] == [
        m for m in outcome.messages if m.role == "tool"
    ]

    assert [(i.tool_name, i.side_effect, i.data_egress) for i in invocations] == [
        ("look", SideEffect.NONE, False),
        ("nope", None, None),
        ("send", SideEffect.EXTERNAL, True),
        ("look", SideEffect.NONE, False),
    ]
    assert [(i.status, i.attempts) for i in invocations] == [
        (S.SUCCEEDED, 1),
        (S.FAILED, 0),  # there is no such tool, so it never started
        (S.UNKNOWN, 1),
        (S.FAILED, 0),
    ]
    assert [i.arguments for i in invocations] == [{"q": "树"}, {"a": 2, "b": 1}, {}, {}]
    assert invocations[2].args_hash == invocations[3].args_hash != invocations[0].args_hash
    assert all(i.finished_at for i in invocations)
    assert [i.started_at is None for i in invocations] == [False, True, False, True]


async def test_the_intent_and_usage_are_stored_before_the_tool_runs(journal: Journal) -> None:
    """What recovery finds if the process dies inside a tool."""
    seen: list[tuple[Any, ...]] = []

    async def look(args: Args, ctx: ToolContext) -> str:
        seen.append(await stored(journal, ctx.run_id))
        return "ok"

    tools = ToolRegistry([Tool("look", "Look.", Args, look, side_effect=SideEffect.NONE)])
    await run_agent(
        journal,
        [[ScriptedCall("look"), ScriptedCall("look", {"q": "b"}), EmitUsage(5, 5)], [Text("ok")]],
        tools,
    )
    run, _, responses, invocations = seen[0]
    assert run.status is RunStatus.RUNNING
    assert len(responses) == 1
    assert [i.status for i in invocations] == [S.RUNNING, S.PENDING]
    assert (run.usage.steps, run.usage.tool_calls, run.usage.tokens.total) == (1, 1, 10)
    assert run.usage.cost_usd == Decimal("0.00002")
    assert run.usage.wall_seconds > 0


async def test_deleting_a_run_deletes_everything_about_it(
    journal: Journal, engine: AsyncEngine
) -> None:
    run_id = await new_run(journal)
    await Writer(journal, run_id, NO_TOOLS)(response(CALL), update(run_id, S.PENDING))
    async with engine.begin() as conn:
        await conn.execute(text("DELETE FROM runs WHERE id = :id"), {"id": run_id})
        for table in ("run_events", "steps", "tool_invocations"):
            count = await conn.execute(
                text(f"SELECT count(*) FROM {table} WHERE run_id = :id"), {"id": run_id}
            )
            assert count.scalar_one() == 0
