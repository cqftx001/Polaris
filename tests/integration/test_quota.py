"""The daily tokens (T7.5): the ledger, and what happens when they are used up."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from dataclasses import replace
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid4
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from polaris.core.budget import Pricing, TokenUsage
from polaris.core.messages import UserMessage
from polaris.core.quota import DayUsage, Quota, QuotaOptions
from polaris.db import create_engine
from polaris.memory.curator import MemoryOptions
from polaris.model.gateway import ModelGateway
from polaris.model.mock import EmitUsage, Fail, MockProvider, Text
from polaris.model.types import (
    CallPurpose,
    ModelErrorKind,
    ModelEvent,
    ModelRequest,
    Payer,
    QuotaExceeded,
)
from tests.integration.api_server import SCRIPTS, Running, ScriptedProvider, running_server
from tests.integration.test_lecture import Class, lesson

__all__ = ["lesson"]

pytestmark = pytest.mark.integration

ANN, EVE = Payer("ann", CallPurpose.ANSWER), Payer("eve", CallPurpose.ANSWER)
OUT_OF_TOKENS = "budget:daily_tokens"
USED_UP = QuotaOptions(daily_tokens=1)


def tokens(input: int, output: int = 0) -> TokenUsage:
    return TokenUsage(input_tokens=input, output_tokens=output)


@pytest.fixture
async def engine(new_database: Callable[..., str]) -> AsyncIterator[AsyncEngine]:
    engine = create_engine(new_database())
    yield engine
    await check_sums(engine)
    await engine.dispose()


async def check_sums(engine: AsyncEngine) -> None:
    """Whatever has happened, the sums of a day are those of its calls."""
    query = """
        SELECT d.used, d.held, coalesce(sum(c.charged), 0) AS charged,
               coalesce(sum(c.reserved) FILTER (WHERE c.status = 'held'), 0) AS reserved
        FROM token_days d LEFT JOIN model_calls c USING (user_id, day)
        GROUP BY d.user_id, d.day
    """
    async with engine.connect() as conn:
        for row in await conn.execute(text(query)):
            assert (row.used, row.held) == (row.charged, row.reserved)


async def call(quota: Quota, reserved: int, payer: Payer = ANN) -> UUID:
    id_ = uuid4()
    await quota.reserve(id_, payer, "m", tokens(reserved))
    return id_


async def sums(quota: Quota, user: str = "ann") -> tuple[int, int]:
    today = await quota.today(user_id=user)
    return today.used, today.held


async def test_what_is_set_aside_is_replaced_by_what_was_used(engine: AsyncEngine) -> None:
    prices = Pricing(usd_per_million_input=Decimal(2), usd_per_million_output=Decimal(10))
    quota = Quota(engine, QuotaOptions(1_000), prices)
    first, second = await call(quota, 400), await call(quota, 500)
    assert await sums(quota) == (0, 900)
    with pytest.raises(QuotaExceeded):
        await call(quota, 101)
    await quota.settle(first, tokens(100, 50), estimated=False)
    await quota.settle(first, tokens(100, 50), estimated=False)  # counts once
    await quota.settle(second, None, estimated=False)  # refused by the provider
    await quota.settle(uuid4(), tokens(5), estimated=False)  # nobody knows it
    await quota.settle(
        await call(quota, 10, replace(ANN, purpose=CallPurpose.MEMORY)), tokens(20), estimated=True
    )
    today = await quota.today(user_id="ann")
    assert (today.used, today.held, today.limit) == (170, 0, 1_000)
    assert today.by_purpose == {CallPurpose.ANSWER: 150, CallPurpose.MEMORY: 20}
    assert today.cost_usd == Decimal("0.00074")
    await call(quota, 1_000, EVE)  # each user has their own
    assert await sums(quota, "eve") == (0, 1_000)


async def test_many_at_the_same_time_do_not_pass_the_limit(engine: AsyncEngine) -> None:
    quota = Quota(engine, QuotaOptions(1_000))
    tried = await asyncio.gather(*(call(quota, 100) for _ in range(40)), return_exceptions=True)
    passed = [id_ for id_ in tried if isinstance(id_, UUID)]
    assert len(passed) == 10
    assert all(isinstance(e, UUID | QuotaExceeded) for e in tried)
    await asyncio.gather(*(quota.settle(id_, tokens(30), estimated=False) for id_ in passed))
    assert await sums(quota) == (300, 0)


BACKGROUND = replace(ANN, purpose=CallPurpose.SKILL, share=0.5)


async def test_a_share_ends_earlier_than_the_day(engine: AsyncEngine) -> None:
    quota = Quota(engine, QuotaOptions(1_000))
    await quota.settle(await call(quota, 499), tokens(499), estimated=False)
    # Many at the same time: one may begin, as what it sets aside counts for the others.
    tried = await asyncio.gather(
        *(call(quota, 10, BACKGROUND) for _ in range(20)), return_exceptions=True
    )
    [begun] = [id_ for id_ in tried if isinstance(id_, UUID)]
    assert sum(isinstance(error, QuotaExceeded) for error in tried) == 19
    await quota.settle(begun, tokens(1), estimated=False)
    assert await sums(quota) == (500, 0)
    with pytest.raises(QuotaExceeded):
        await call(quota, 1, BACKGROUND)
    await call(quota, 500)  # all of the rest is for the user
    await call(Quota(engine), 10, BACKGROUND)  # without a limit there is no share of it


async def test_a_share_also_counts_for_what_is_tried_again(engine: AsyncEngine) -> None:
    quota = Quota(engine, QuotaOptions(100_000, output_tokens=6_000))
    await quota.settle(await call(quota, 1), tokens(49_990), estimated=False)
    provider = MockProvider(
        [[Text("x" * 90), Fail(ModelErrorKind.STREAM_INTERRUPTED)], [Text("ok")]]
    )

    async def no_sleep(seconds: float) -> None: ...

    gateway = ModelGateway(provider, sleep=no_sleep).metered(quota)
    with pytest.raises(QuotaExceeded):
        await gateway.complete(ModelRequest([UserMessage(content="hi")], payer=BACKGROUND))
    assert len(provider.requests) == 1


async def test_a_dead_process_has_used_what_it_set_aside(engine: AsyncEngine) -> None:
    options = QuotaOptions(1_000)
    dead, alive = Quota(engine, options), Quota(engine, options)
    lost, other = await call(dead, 300), await call(dead, 200)
    await call(dead, 50, EVE)
    mine = await call(alive, 100)
    assert await alive.give_up_lost() == 3
    assert await alive.give_up_lost() == 0
    assert (await sums(alive), await sums(alive, "eve")) == ((500, 100), (50, 0))
    # It was only slow. Now it is known what the calls have used.
    await dead.settle(lost, tokens(10), estimated=False)
    await dead.settle(lost, tokens(10), estimated=False)
    await dead.settle(other, None, estimated=False)
    await alive.settle(mine, tokens(100), estimated=False)
    assert await sums(alive) == (110, 0)


async def test_what_a_dead_process_set_aside_has_a_cost(engine: AsyncEngine) -> None:
    prices = Pricing(usd_per_million_input=Decimal(2), usd_per_million_output=Decimal(10))
    dead, alive = Quota(engine, pricing=prices), Quota(engine, pricing=prices)
    id_ = uuid4()
    await dead.reserve(id_, ANN, "m", tokens(1_000, 400))
    assert (await alive.today(user_id="ann")).cost_usd == 0
    await alive.give_up_lost()
    today = await alive.today(user_id="ann")
    assert (today.used, today.cost_usd) == (1_400, Decimal("0.006"))
    await dead.settle(id_, tokens(1_000, 10), estimated=False)  # it was only slow
    assert (await alive.today(user_id="ann")).cost_usd == Decimal("0.0021")

    await dead.reserve(uuid4(), EVE, "m", tokens(5))
    await Quota(engine).give_up_lost()
    async with engine.connect() as conn:  # without prices it is not known, and not zero
        query = text("SELECT cost_usd FROM model_calls WHERE user_id = 'eve'")
        assert (await conn.execute(query)).scalar_one() is None


async def test_a_day_begins_at_midnight_of_the_user(engine: AsyncEngine) -> None:
    zone = ZoneInfo("America/Los_Angeles")
    now = datetime(2026, 12, 29, 7, 59, tzinfo=UTC)  # a minute before midnight there
    quota = Quota(engine, QuotaOptions(100, zone), now=lambda: now)
    late = await call(quota, 100)
    today = await quota.today(user_id="ann")
    assert (today.day, today.resets_at) == (
        date(2026, 12, 28),
        datetime(2026, 12, 29, 8, 0, tzinfo=UTC),
    )
    now = datetime(2026, 12, 29, 8, 0, tzinfo=UTC)
    assert await sums(quota) == (0, 0)
    await call(quota, 100)
    await quota.settle(late, tokens(80), estimated=False)  # counts for the day it began on
    assert await sums(quota) == (0, 100)


async def test_without_a_limit_they_are_counted(engine: AsyncEngine) -> None:
    quota = Quota(engine)
    await quota.settle(await call(quota, 10**7), tokens(10**7), estimated=False)
    today = await quota.today(user_id="ann")
    assert (today.used, today.limit, today.cost_usd) == (10**7, None, None)


# --- in the server ---


class Talker(ScriptedProvider):
    """Says what it used, and answers the questions of the memory too."""

    async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelEvent, None]:
        events = super().stream(request)
        if request.messages[-1].content not in SCRIPTS and request.messages[0].role == "system":
            asks_for_json = "JSON list only" in request.messages[0].content
            answer = "[]" if asks_for_json else "- They talked."
            events = MockProvider([[Text(answer), EmitUsage(40, 2)]]).stream(request)
        async for event in events:
            yield event


async def usage(server: Running) -> DayUsage:
    return DayUsage.model_validate(await server.api.call("GET", "/v1/usage"))


async def test_a_conversation_stops_and_goes_on_the_next_day(
    new_database: Callable[..., str],
) -> None:
    async with running_server(new_database(), quota=USED_UP) as server:
        session = await server.api.session()
        run = await server.api.wait(await server.api.ask("hello", session), "failed", "succeeded")
        assert (run["status"], run["status_reason"]) == ("failed", OUT_OF_TOKENS)
        assert server.provider.requests == []
        assert (await usage(server)).used == 0
        server.service.quota._options = QuotaOptions(daily_tokens=100_000)
        await server.api.wait(await server.api.ask("hello", session), "succeeded")
        today = await usage(server)
        assert today.used > 0 and today.held == 0
        assert set(today.by_purpose) == {CallPurpose.ANSWER}
        assert (await server.bob.call("GET", "/v1/usage"))["used"] == 0


async def test_the_work_in_the_background_counts_too(new_database: Callable[..., str]) -> None:
    async with running_server(
        new_database(), memory=MemoryOptions(UTC), provider=Talker()
    ) as server:
        session = await server.api.session()
        await server.api.wait(await server.api.ask("hello", session), "succeeded")
        await server.api.call("POST", f"/v1/sessions/{session}/close")
        async with asyncio.timeout(10):  # the summary, and the search for facts in it
            while (await usage(server)).by_purpose.get(CallPurpose.MEMORY) != 84:
                await asyncio.sleep(0.02)


async def test_a_new_server_counts_what_a_dead_one_left(new_database: Callable[..., str]) -> None:
    url = new_database()
    engine = create_engine(url)
    dead = Quota(engine)
    await dead.reserve(uuid4(), Payer("alice", CallPurpose.ANSWER), "m", tokens(700))
    async with running_server(url) as server:
        today = await usage(server)
        assert (today.used, today.held) == (700, 0)
    await check_sums(engine)
    await engine.dispose()


async def test_a_cancelled_answer_leaves_nothing_set_aside(
    new_database: Callable[..., str],
) -> None:
    async with running_server(new_database()) as server:
        run_id = await server.api.ask("hang")
        async with asyncio.timeout(10):
            while not server.provider.requests:
                await asyncio.sleep(0.01)
        await server.api.call("POST", f"/v1/runs/{run_id}/cancel", 202)
        await server.api.wait(run_id, "cancelled")
        today = await usage(server)
        assert today.used > 0 and today.held == 0  # the model has read the question


async def test_a_cancellation_while_the_tokens_are_counted(
    new_database: Callable[..., str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The user stops at the moment in which the ledger is written."""
    counting, goes_on = asyncio.Event(), asyncio.Event()
    count = Quota._count

    async def slow(self: Quota, *args: Any) -> None:  # within the transaction
        counting.set()
        await goes_on.wait()
        await count(self, *args)

    monkeypatch.setattr(Quota, "_count", slow)
    async with running_server(new_database()) as server:
        run_id = await server.api.ask("hello")
        await counting.wait()
        await server.api.call("POST", f"/v1/runs/{run_id}/cancel", 202)
        await asyncio.sleep(0.1)
        goes_on.set()
        await server.api.wait(run_id, "cancelled", "succeeded")
        today = await usage(server)
        assert today.used > 0 and today.held == 0


async def test_a_workflow_waits_for_the_next_day(lesson: Class) -> None:
    async with lesson.open(quota=USED_UP):
        quota = lesson.running.service.quota
        workflow_id = await lesson.begin()
        [first] = await lesson.until(workflow_id, "quota:plan:*")
        questions: list[Any] = (await lesson.get(workflow_id))["questions"]
        assert questions[0]["problem"] == OUT_OF_TOKENS
        assert questions[0]["options"] == ["retry", "stop"]
        await lesson.answer(workflow_id, first, "skip", 422)
        await lesson.answer(workflow_id, first, "retry")  # too early
        [second] = await lesson.until(workflow_id, first.removesuffix("1") + "2")
        quota._options = QuotaOptions()
        await lesson.answer(workflow_id, second, "retry")
        await lesson.until(workflow_id, "path:*")  # it goes on as if nothing had happened
        # Each one had what the ones before had left. Here they only took time.
        query = "SELECT budget_json FROM runs WHERE profile <> 'program' ORDER BY created_at"
        budgets = [row.budget_json["max_wall_seconds"] for row in await lesson.sql(query)]
        assert budgets[0] > budgets[1] > budgets[2]

        quota._options = USED_UP
        workflow_id = await lesson.begin()
        [about] = await lesson.until(workflow_id, "quota:plan:*")
        await lesson.answer(workflow_id, about, "stop")
        await lesson.end(workflow_id, "aborted", "stopped")
