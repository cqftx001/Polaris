from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
from contextlib import suppress
from dataclasses import replace
from typing import Any
from uuid import UUID

import httpx2
import pytest

from polaris.context.tokens import estimate_message, estimate_tokens
from polaris.core.budget import TokenUsage
from polaris.core.messages import UserMessage
from polaris.model.gateway import (
    OUTPUT_ALLOWANCE,
    IncompleteResponse,
    ModelGateway,
    RetryPolicy,
    Spent,
)
from polaris.model.mock import Delay, EmitUsage, Fail, MockProvider, Text, ToolCall, Turn
from polaris.model.openai_compat import OpenAICompatProvider, ProviderConfig
from polaris.model.types import (
    BudgetSpent,
    CallPurpose,
    Finish,
    GatewayEvent,
    ModelErrorKind,
    ModelEvent,
    ModelProviderError,
    ModelRequest,
    Payer,
    QuotaExceeded,
    StreamReset,
    TextDelta,
)
from tests.unit.model.sse import broken_response, chunk, client_for, sse_response, usage_chunk

REQ = ModelRequest(messages=[UserMessage(content="hi")])


class FakeSleep:
    def __init__(self) -> None:
        self.calls: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)


def gateway(
    provider: MockProvider | OpenAICompatProvider, **policy: float
) -> tuple[ModelGateway, FakeSleep]:
    sleep = FakeSleep()
    gw = ModelGateway(provider, RetryPolicy(**policy), sleep=sleep, rng=lambda: 1.0)  # type: ignore[arg-type]
    return gw, sleep


async def events(gw: ModelGateway) -> list[GatewayEvent]:
    return [e async for e in gw.stream(REQ)]


async def test_success_needs_no_retry() -> None:
    gw, sleep = gateway(MockProvider([[Text("ok"), EmitUsage(5, 1)]]))

    resp = await gw.complete(REQ)

    assert (resp.content, resp.usage, resp.finish_reason, resp.attempts) == (
        "ok",
        TokenUsage(input_tokens=5, output_tokens=1),
        "stop",
        1,
    )
    assert sleep.calls == []


async def test_rate_limit_waits_retry_after_and_emits_no_reset_when_nothing_streamed() -> None:
    mock = MockProvider([[Fail(ModelErrorKind.RATE_LIMIT, retry_after=2.0)], [Text("ok")]])
    gw, sleep = gateway(mock)

    out = await events(gw)

    assert out == [TextDelta("ok"), Finish("stop")]
    assert sleep.calls == [2.0]
    assert len(mock.requests) == 2


async def test_retry_after_is_capped() -> None:
    gw, sleep = gateway(
        MockProvider([[Fail(ModelErrorKind.RATE_LIMIT, retry_after=120)], [Text("ok")]])
    )
    await events(gw)
    assert sleep.calls == [30.0]


async def test_exponential_backoff_with_jitter() -> None:
    mock = MockProvider(
        [[Fail(ModelErrorKind.RETRYABLE)], [Fail(ModelErrorKind.RETRYABLE)], [Text("ok")]]
    )
    gw, sleep = gateway(mock)  # rng=1.0 gives the jitter cap

    resp = await gw.complete(REQ)

    assert sleep.calls == [0.5, 1.0]
    assert resp.attempts == 1  # no output was streamed before the failures


async def test_jitter_is_random_within_cap() -> None:
    sleep = FakeSleep()
    gw = ModelGateway(
        MockProvider([[Fail(ModelErrorKind.RETRYABLE)], [Text("ok")]]),
        RetryPolicy(),
        sleep=sleep,
        rng=lambda: 0.25,
    )
    await gw.complete(REQ)
    assert sleep.calls == [0.125]


async def test_stream_interrupted_mid_text_resets_and_restarts() -> None:
    mock = MockProvider(
        [
            [Text("旧的半截", chunk_size=2), Fail(ModelErrorKind.STREAM_INTERRUPTED)],
            [Text("新的完整回答")],
        ]
    )
    gw, _ = gateway(mock)

    out = await events(gw)
    assert StreamReset(attempt=2, reason=ModelErrorKind.STREAM_INTERRUPTED) in out

    gw2, _ = gateway(
        MockProvider(
            [
                [Text("旧的半截", chunk_size=2), Fail(ModelErrorKind.STREAM_INTERRUPTED)],
                [Text("新的完整回答")],
            ]
        )
    )
    resp = await gw2.complete(REQ)
    assert resp.content == "新的完整回答"
    assert resp.attempts == 2


async def test_partial_tool_calls_do_not_survive_a_reset() -> None:
    mock = MockProvider(
        [
            [ToolCall("search", {"q": "a"}), Fail(ModelErrorKind.STREAM_INTERRUPTED)],
            [ToolCall("search", {"q": "b"})],
        ]
    )
    gw, _ = gateway(mock)

    resp = await gw.complete(REQ)

    assert [c.arguments for c in resp.tool_calls] == [{"q": "b"}]


async def test_fatal_is_raised_immediately() -> None:
    mock = MockProvider([[Fail(ModelErrorKind.FATAL)], [Text("never")]])
    gw, sleep = gateway(mock)

    with pytest.raises(ModelProviderError):
        await gw.complete(REQ)

    assert sleep.calls == []
    assert len(mock.requests) == 1


async def test_gives_up_after_max_attempts_with_last_error() -> None:
    mock = MockProvider(
        [
            [Fail(ModelErrorKind.RETRYABLE, "1")],
            [Fail(ModelErrorKind.RETRYABLE, "2")],
            [Fail(ModelErrorKind.RATE_LIMIT, "3")],
        ]
    )
    gw, sleep = gateway(mock)

    with pytest.raises(ModelProviderError) as info:
        await gw.complete(REQ)

    assert str(info.value) == "3"
    assert len(sleep.calls) == 2


async def test_incomplete_stream_is_an_error() -> None:
    class NoFinish:
        async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelEvent, None]:
            yield TextDelta("x")

    gw = ModelGateway(NoFinish(), sleep=FakeSleep())
    with pytest.raises(IncompleteResponse):
        await gw.complete(REQ)


async def test_streams_are_closed_as_soon_as_the_consumer_stops() -> None:
    closed: list[str] = []

    class Tracked:
        async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelEvent, None]:
            try:
                yield TextDelta("x")
                yield Finish("stop")
                yield TextDelta("never read")
            finally:
                closed.append("provider")

    async def fail(event: GatewayEvent) -> None:
        raise OSError("sink failed")

    gw = ModelGateway(Tracked(), sleep=FakeSleep())
    assert (await gw.complete(REQ)).content == "x"
    assert closed == ["provider"]
    # Keeping the exception keeps its frames alive, so garbage collection cannot help.
    with pytest.raises(OSError) as info:
        await gw.complete(REQ, fail)
    assert closed == ["provider"] * 2, info


def test_policy_validation() -> None:
    with pytest.raises(ValueError):
        RetryPolicy(max_attempts=0)


async def test_end_to_end_500_then_broken_stream_then_success_over_http() -> None:
    """Acceptance for T1.2: real provider + gateway against a fake HTTP endpoint."""
    responses = [
        httpx2.Response(500, json={"error": {"message": "upstream"}}),
        broken_response([chunk(content="half")]),
        sse_response([chunk(content="完整"), chunk(finish_reason="stop"), usage_chunk(7, 2)]),
    ]
    calls: list[int] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        calls.append(1)
        return responses[len(calls) - 1]

    config = ProviderConfig(name="t", base_url="http://llm.test/v1", api_key="k", model="m")
    gw, sleep = gateway(OpenAICompatProvider(config, http_client=client_for(handler)))

    resp = await gw.complete(REQ)

    assert resp.content == "完整"
    # The first two do not say what they took, so that is an estimate.
    asked = 2 * estimate_message(REQ.messages[0])
    assert resp.usage == TokenUsage(input_tokens=asked + 7, output_tokens=2 + 2)
    assert resp.attempts == 3
    assert len(calls) == 3
    assert sleep.calls == [0.5, 1.0]


# --- the daily tokens ---

PAID = ModelRequest([UserMessage(content="hi")], payer=Payer("ann", CallPurpose.ANSWER))
# The message, and the allowance for an answer.
ASKED = estimate_message(PAID.messages[0])
HELD = ASKED + OUTPUT_ALLOWANCE


class FakeMeter:
    def __init__(self, left: int = 100_000, max_output_tokens: int | None = None) -> None:
        self.left = left
        self.max_output_tokens = max_output_tokens
        self.held: list[int] = []
        self.taken: list[tuple[int, bool]] = []

    def largest(self, share: float) -> int | None:
        return self.left

    async def reserve(
        self, id_: UUID, payer: Payer, model: str | None, expected: TokenUsage
    ) -> None:
        tokens = expected.total
        if tokens > self.left:
            raise QuotaExceeded
        self.left -= tokens
        self.held.append(tokens)

    async def settle(self, id_: UUID, usage: TokenUsage | None, *, estimated: bool) -> None:
        self.taken.append((usage.total if usage else 0, estimated))


async def test_each_attempt_is_paid_for() -> None:
    """The first is refused and takes nothing. The second breaks off, which no provider counts for
    us. The third says what it took."""
    gw, _ = gateway(
        MockProvider(
            [
                [Fail(ModelErrorKind.RATE_LIMIT)],
                [Text("你好"), Fail(ModelErrorKind.STREAM_INTERRUPTED)],
                [Text("ok"), EmitUsage(50, 7)],
            ]
        )
    )
    meter = FakeMeter()
    await gw.metered(meter).complete(PAID)
    assert meter.held == [HELD] * 3
    assert meter.taken == [(0, False), (ASKED + 2, True), (57, False)]


async def test_whether_a_request_fits_is_told_by_the_same_estimate() -> None:
    gw, _ = gateway(MockProvider([[Text("ok")]]))
    assert gw.fits(PAID)  # nobody counts
    assert not gw.metered(FakeMeter(HELD - 1)).fits(PAID)
    meter = FakeMeter(HELD)
    assert gw.metered(meter).fits(PAID)
    assert meter.held == []  # that was only a question
    await gw.metered(meter).complete(PAID)
    assert meter.held == [HELD]
    assert gw.metered(FakeMeter(ASKED + 500, max_output_tokens=500)).fits(PAID)


async def test_a_run_counts_what_the_ledger_counts() -> None:
    turns: list[Turn] = [
        [Fail(ModelErrorKind.RATE_LIMIT)],
        [Text("你好"), Fail(ModelErrorKind.STREAM_INTERRUPTED)],
        [Text("ok")],  # and it does not say what it took
    ]
    for metered in (False, True):
        gw, _ = gateway(MockProvider(turns))
        meter = FakeMeter()
        gw = gw.metered(meter) if metered else gw
        response = await gw.complete(PAID)
        assert response.usage == TokenUsage(input_tokens=2 * ASKED, output_tokens=3)
        if metered:
            assert sum(tokens for tokens, _ in meter.taken) == response.usage.total


async def test_a_call_that_fails_says_what_it_took() -> None:
    interrupted: Turn = [Text("你好"), Fail(ModelErrorKind.STREAM_INTERRUPTED)]
    gw, _ = gateway(MockProvider([interrupted, [EmitUsage(50, 7), *interrupted]]), max_attempts=2)
    spent = Spent()
    with pytest.raises(ModelProviderError):
        await gw.complete(PAID, spent=spent)
    assert spent.usage == TokenUsage(input_tokens=ASKED + 50, output_tokens=2 + 7)


async def test_only_a_certain_refusal_takes_nothing() -> None:
    """After a timeout nobody knows if the model has worked."""
    retryable = ModelErrorKind.RETRYABLE
    turns = [[Fail(retryable)], [Fail(retryable, refused=True)], [Fail(ModelErrorKind.FATAL)]]
    meter = FakeMeter()
    with pytest.raises(ModelProviderError):
        await gateway(MockProvider(turns))[0].metered(meter).complete(PAID)
    assert meter.taken == [(ASKED, True), (0, False), (0, False)]


async def test_without_enough_tokens_nothing_is_sent() -> None:
    provider = MockProvider([[Text("ok")]])
    meter = FakeMeter(HELD - 1)
    with pytest.raises(QuotaExceeded):
        await gateway(provider)[0].metered(meter).complete(PAID)
    assert (provider.requests, meter.taken) == ([], [])


async def test_the_answer_may_be_limited() -> None:
    meter = FakeMeter()
    provider = MockProvider([[Text("ok"), EmitUsage(1, 1)]])
    await gateway(provider)[0].metered(meter).complete(replace(PAID, max_output_tokens=10))
    assert meter.held == [ASKED + 10]


async def test_an_answer_cannot_be_longer_than_what_was_set_aside() -> None:
    provider = MockProvider([[Text("ok")]] * 4)
    meter = FakeMeter(max_output_tokens=500)
    gw = gateway(provider)[0]
    await gw.metered(meter).complete(PAID)
    await gw.metered(meter).complete(replace(PAID, max_output_tokens=10))
    await gw.metered(meter).complete(replace(PAID, max_output_tokens=9_000))
    await gw.complete(PAID)
    assert [request.max_output_tokens for request in provider.requests] == [500, 10, 500, None]
    assert meter.held == [ASKED + 500, ASKED + 10, ASKED + 500]


async def test_a_call_that_is_stopped_is_counted_by_an_estimate() -> None:
    meter = FakeMeter()
    provider = MockProvider([[Text("你好"), Delay(600)]])
    seen = asyncio.Event()

    async def on_event(event: GatewayEvent) -> None:
        seen.set()

    call = asyncio.create_task(gateway(provider)[0].metered(meter).complete(PAID, on_event))
    await seen.wait()
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    assert meter.taken == [(ASKED + 2, True)]


async def test_the_estimate_does_not_depend_on_how_the_text_is_cut() -> None:
    answer = "Redis 是一个内存数据库, and it is fast."
    counted = set()
    for size in (1, 2, 7, 100):
        meter = FakeMeter()
        turn: Turn = [Text(answer, chunk_size=size)]
        await gateway(MockProvider([turn]))[0].metered(meter).complete(PAID)
        counted.add(meter.taken[0])
    assert counted == {(ASKED + estimate_tokens(answer), True)}


async def test_no_retry_once_too_much_is_spent() -> None:
    broken: Turn = [EmitUsage(900, 100), Fail(ModelErrorKind.STREAM_INTERRUPTED)]
    provider = MockProvider([broken] * 3)
    gw, sleep = gateway(provider)
    spent = Spent(too_much=lambda usage: usage.total >= 2_000)
    seen: list[GatewayEvent] = []

    async def on_event(event: GatewayEvent) -> None:
        seen.append(event)

    with pytest.raises(BudgetSpent) as info:
        await gw.complete(PAID, on_event, spent)
    assert isinstance(info.value.__cause__, ModelProviderError)
    assert (len(provider.requests), spent.usage.total, len(sleep.calls)) == (2, 2_000, 1)
    assert sum(isinstance(event, StreamReset) for event in seen) == 1


@pytest.mark.parametrize("cancels", [1, 3])
@pytest.mark.parametrize("during", ["reserve", "settle"])
async def test_a_cancellation_does_not_cut_off_the_ledger(during: str, cancels: int) -> None:
    """Else the tokens could stay set aside until the next start."""
    entered, goes_on = asyncio.Event(), asyncio.Event()

    class Slow(FakeMeter):
        async def pause(self, name: str) -> None:
            if name == during:
                entered.set()
                await goes_on.wait()

        async def reserve(self, *args: Any) -> None:
            await self.pause("reserve")
            await super().reserve(*args)

        async def settle(self, *args: Any, **kwargs: Any) -> None:
            await self.pause("settle")
            await super().settle(*args, **kwargs)

    meter = Slow()
    provider = MockProvider([[Text("ok"), EmitUsage(50, 7)]])
    call = asyncio.create_task(gateway(provider)[0].metered(meter).complete(PAID))
    await entered.wait()
    for _ in range(cancels):
        call.cancel()
        await asyncio.sleep(0.01)
    assert not call.done()
    goes_on.set()
    with pytest.raises(asyncio.CancelledError):
        await call
    assert meter.held == [HELD]
    assert meter.taken == ([(0, False)] if during == "reserve" else [(57, False)])
    assert len(provider.requests) == (0 if during == "reserve" else 1)


@pytest.mark.parametrize("when", ["reserving", "answering", "counting"])
async def test_a_database_that_hangs_does_not_hold_up_a_cancellation(
    when: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """There is one deadline for all that is left to do, wherever the cancellation comes."""
    monkeypatch.setattr("polaris.model.gateway._SETTLE_S", 0.1)
    entered = asyncio.Event()

    class Hanging(FakeMeter):
        async def reserve(self, *args: Any) -> None:
            await super().reserve(*args)
            if when == "reserving":
                entered.set()
                await asyncio.Event().wait()

        async def settle(self, *args: Any, **kwargs: Any) -> None:
            entered.set()
            while True:  # not even the cancellation of the query gets through
                with suppress(asyncio.CancelledError):
                    await asyncio.sleep(0.5)
                    return

    async def on_event(event: GatewayEvent) -> None:
        if when == "answering":
            entered.set()

    turn: Turn = [Text("ok"), Delay(600)] if when == "answering" else [Text("ok")]
    gw = gateway(MockProvider([turn]))[0].metered(Hanging())
    call = asyncio.create_task(gw.complete(PAID, on_event))
    await entered.wait()
    call.cancel()
    started = asyncio.get_running_loop().time()
    with pytest.raises(asyncio.CancelledError):
        await call
    assert asyncio.get_running_loop().time() - started < 0.3


async def test_a_database_that_hangs_does_not_hold_up_the_answer(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr("polaris.model.gateway._SETTLE_S", 0.01)

    class Hanging(FakeMeter):
        async def settle(self, *args: Any, **kwargs: Any) -> None:
            await asyncio.Event().wait()

    async with asyncio.timeout(2):
        answer = await gateway(MockProvider([[Text("ok")]]))[0].metered(Hanging()).complete(PAID)
    assert answer.content == "ok"
    assert "could not count the tokens" in caplog.text


async def test_a_call_that_nobody_pays_for_is_a_bug() -> None:
    gw = gateway(MockProvider([[Text("ok")]]))[0]
    with pytest.raises(TypeError):
        await gw.metered(FakeMeter()).complete(REQ)
    await gw.complete(REQ)  # the first one has no meter still


async def test_the_answer_counts_more_than_the_ledger() -> None:
    class Broken(FakeMeter):
        async def settle(self, *args: object, **kwargs: object) -> None:
            raise ConnectionError

    answer = await gateway(MockProvider([[Text("ok")]]))[0].metered(Broken()).complete(PAID)
    assert answer.content == "ok"
