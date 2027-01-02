from __future__ import annotations

import asyncio

import pytest

from polaris.core.messages import UserMessage
from polaris.model.mock import (
    Delay,
    EmitUsage,
    Fail,
    MockProvider,
    ScriptExhausted,
    Text,
    ToolCall,
    collect,
)
from polaris.model.provider import ModelProvider
from polaris.model.types import (
    Finish,
    ModelErrorKind,
    ModelEvent,
    ModelProviderError,
    ModelRequest,
    TextDelta,
    ToolCallComplete,
    Usage,
)

REQ = ModelRequest(messages=[UserMessage(content="hi")])


def test_mock_satisfies_provider_protocol() -> None:
    provider: ModelProvider = MockProvider([])
    assert provider is not None


async def test_text_is_streamed_in_chunks_and_request_is_recorded() -> None:
    provider = MockProvider([[Text("hello world", chunk_size=4)]])

    events = await collect(provider.stream(REQ))

    assert events == [
        TextDelta("hell"),
        TextDelta("o wo"),
        TextDelta("rld"),
        Finish("stop"),
    ]
    assert provider.requests == [REQ]


async def test_tool_calls_get_deterministic_ids_and_tool_calls_finish() -> None:
    args = {"query": "B+ tree"}
    provider = MockProvider(
        [[ToolCall("search", args), ToolCall("read_file", {"path": "a.md"}, call_id="custom")]]
    )

    events = await collect(provider.stream(REQ))

    assert events == [
        ToolCallComplete("call_1_0", "search", {"query": "B+ tree"}),
        ToolCallComplete("custom", "read_file", {"path": "a.md"}),
        Finish("tool_calls"),
    ]
    # The script's dict is copied, so the caller can't mutate the script.
    first = events[0]
    assert isinstance(first, ToolCallComplete)
    first.arguments["query"] = "changed"
    assert args == {"query": "B+ tree"}


async def test_usage_event() -> None:
    provider = MockProvider([[Text("ok"), EmitUsage(input_tokens=12, output_tokens=3)]])

    events = await collect(provider.stream(REQ))

    assert Usage(12, 3) in events


async def test_rate_limit_before_any_output() -> None:
    provider = MockProvider([[Fail(ModelErrorKind.RATE_LIMIT, "429", retry_after=1.5)]])
    seen: list[ModelEvent] = []

    with pytest.raises(ModelProviderError) as info:
        async for event in provider.stream(REQ):
            seen.append(event)

    assert seen == []
    assert info.value.kind is ModelErrorKind.RATE_LIMIT
    assert info.value.retry_after == 1.5
    assert info.value.retryable is True


async def test_stream_interrupted_after_partial_output_has_no_finish() -> None:
    provider = MockProvider(
        [[Text("partial answer", chunk_size=7), Fail(ModelErrorKind.STREAM_INTERRUPTED)]]
    )
    seen: list[ModelEvent] = []

    with pytest.raises(ModelProviderError) as info:
        async for event in provider.stream(REQ):
            seen.append(event)

    assert seen == [TextDelta("partial"), TextDelta(" answer")]
    assert info.value.kind is ModelErrorKind.STREAM_INTERRUPTED
    assert not any(isinstance(e, Finish) for e in seen)


async def test_fatal_error_is_not_retryable() -> None:
    provider = MockProvider([[Fail(ModelErrorKind.FATAL, "400 bad request")]])

    with pytest.raises(ModelProviderError) as info:
        await collect(provider.stream(REQ))

    assert info.value.retryable is False


async def test_delay_can_trigger_a_timeout() -> None:
    slow = MockProvider([[Delay(0.2), Text("late")]])
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(collect(slow.stream(REQ)), timeout=0.05)

    fast = MockProvider([[Delay(0.01), Text("ok")]])
    events = await asyncio.wait_for(collect(fast.stream(REQ)), timeout=1)
    assert events[-1] == Finish("stop")


async def test_turns_are_consumed_in_order_then_exhausted() -> None:
    provider = MockProvider([[ToolCall("search", {"q": "x"})], [Text("done")]])

    first = await collect(provider.stream(REQ))
    second = await collect(provider.stream(REQ))

    assert first[-1] == Finish("tool_calls")
    assert second == [TextDelta("done"), Finish("stop")]
    assert provider.remaining_turns == 0

    with pytest.raises(ScriptExhausted):
        await collect(provider.stream(REQ))
    assert len(provider.requests) == 3


def test_chunk_size_must_be_positive() -> None:
    with pytest.raises(ValueError):
        Text("x", chunk_size=0)
