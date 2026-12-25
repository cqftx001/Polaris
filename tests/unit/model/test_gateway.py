from __future__ import annotations

from collections.abc import AsyncGenerator

import httpx2
import pytest

from polaris.core.budget import TokenUsage
from polaris.core.messages import UserMessage
from polaris.model.gateway import IncompleteResponse, ModelGateway, RetryPolicy
from polaris.model.mock import EmitUsage, Fail, MockProvider, Text, ToolCall
from polaris.model.openai_compat import OpenAICompatProvider, ProviderConfig
from polaris.model.types import (
    Finish,
    GatewayEvent,
    ModelErrorKind,
    ModelEvent,
    ModelProviderError,
    ModelRequest,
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
    assert resp.usage == TokenUsage(input_tokens=7, output_tokens=2)
    assert resp.attempts == 3
    assert len(calls) == 3
    assert sleep.calls == [0.5, 1.0]
