import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any
from uuid import UUID

import pytest
from pydantic import Field, field_validator

from polaris.core.messages import ToolCall
from polaris.model.gateway import ModelGateway
from polaris.model.mock import MockProvider
from polaris.model.mock import ToolCall as ScriptedCall
from polaris.model.types import ModelRequest, ToolCallComplete
from polaris.tools.executor import MAX_STORED_CHARS, ToolError, ToolExecutor, truncate
from polaris.tools.registry import (
    READ_TOOL,
    SideEffect,
    Tool,
    ToolArgs,
    ToolContext,
    ToolOutput,
    ToolRegistry,
)

CTX = ToolContext(user_id="u", run_id=UUID(int=1), invocation_id=UUID(int=2))


class Args(ToolArgs):
    query: str
    limit: int = Field(default=5, ge=1, le=10)


Handler = Callable[[Args, ToolContext], Awaitable[str | ToolOutput]]


def executor(handler: Handler, **declared: Any) -> ToolExecutor:
    declared.setdefault("side_effect", SideEffect.NONE)
    return ToolExecutor(ToolRegistry([Tool("search", "Search.", Args, handler, **declared)]))


def call(name: str = "search", **arguments: Any) -> ToolCall:
    return ToolCall(id="c1", name=name, arguments=arguments)


async def echo(args: Args, ctx: ToolContext) -> str:
    return f"{args.query}/{args.limit}/{ctx.invocation_id.int}"


async def must_not_run(args: Args, ctx: ToolContext) -> str:
    raise AssertionError("handler ran")


async def test_success_passes_validated_args_and_context() -> None:
    result = await executor(echo).execute(call(query="x", limit=3), CTX)
    assert (result.status, result.content) == ("ok", "x/3/2")
    assert (result.call_id, result.name) == ("c1", "search")


async def test_structured_output_is_kept() -> None:
    async def handler(args: Args, ctx: ToolContext) -> ToolOutput:
        return ToolOutput("one hit", data={"hits": 1})

    result = await executor(handler).execute(call(query="x"), CTX)
    assert (result.content, result.data) == ("one hit", {"hits": 1})


async def test_unknown_tool_lists_the_available_ones() -> None:
    result = await executor(must_not_run).execute(call(name="serch"), CTX)
    assert (result.status, result.error_code) == ("error", "unknown_tool")
    assert "search" in result.content


@pytest.mark.parametrize(
    ("arguments", "field"),
    [
        ({}, "query"),
        ({"query": "x", "limit": 99}, "limit"),
        ({"query": "x", "limit": "many"}, "limit"),
        ({"query": "x", "extra": 1}, "extra"),
    ],
)
async def test_invalid_arguments_never_reach_the_handler(
    arguments: dict[str, Any], field: str
) -> None:
    result = await executor(must_not_run).execute(call(**arguments), CTX)
    assert (result.status, result.error_code) == ("error", "invalid_arguments")
    assert f"- {field}:" in result.content


async def test_malformed_json_from_the_model_is_rejected_and_reported_back() -> None:
    """Acceptance: bad arguments are refused and the reason goes back to the model."""
    event = ToolCallComplete("c1", "search", {}, invalid_arguments='{"query": ')
    result = await executor(must_not_run).execute(event.to_tool_call(), CTX)
    message = result.to_message()
    assert result.error_code == "invalid_arguments"
    assert message.is_error
    assert message.tool_call_id == "c1"
    assert '{"query": ' in message.content


async def test_model_response_to_tool_message() -> None:
    gateway = ModelGateway(MockProvider([[ScriptedCall("search", {"query": "hi"})]]))
    response = await gateway.complete(ModelRequest(messages=[]))
    result = await executor(echo).execute(response.tool_calls[0].to_tool_call(), CTX)
    assert result.to_message().content == "hi/5/2"


async def test_timeout_cancels_the_handler() -> None:
    cancelled = False

    async def slow(args: Args, ctx: ToolContext) -> str:
        nonlocal cancelled
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled = True
            raise
        return "late"

    result = await executor(slow, timeout_s=0.01).execute(call(query="x"), CTX)
    assert result.error_code == "timeout"
    assert cancelled


async def test_timeout_error_raised_by_the_handler_is_not_the_executor_timeout() -> None:
    async def handler(args: Args, ctx: ToolContext) -> str:
        raise TimeoutError

    result = await executor(handler).execute(call(query="x"), CTX)
    assert result.error_code == "internal_error"


async def test_tool_error_message_reaches_the_model() -> None:
    async def handler(args: Args, ctx: ToolContext) -> str:
        raise ToolError("document 7 does not exist")

    # A ToolError is a definite failure, even for a tool with side effects.
    result = await executor(handler, side_effect=SideEffect.EXTERNAL).execute(call(query="x"), CTX)
    assert (result.error_code, result.content) == ("tool_failed", "document 7 does not exist")


async def test_unexpected_error_is_logged_but_not_shown(caplog: pytest.LogCaptureFixture) -> None:
    async def handler(args: Args, ctx: ToolContext) -> str:
        raise RuntimeError("postgresql://user:secret@db")

    with caplog.at_level(logging.ERROR):
        result = await executor(handler).execute(call(query="x"), CTX)
    assert result.error_code == "internal_error"
    assert "RuntimeError" in result.content
    assert "secret" not in result.content
    assert "secret" in caplog.text


async def _hang(args: Args, ctx: ToolContext) -> str:
    await asyncio.sleep(60)
    return "late"


async def _drop(args: Args, ctx: ToolContext) -> str:
    raise ConnectionError("response lost")


@pytest.mark.parametrize("handler", [_hang, _drop])
@pytest.mark.parametrize("retry_safe", [False, True])
async def test_side_effect_with_unclear_outcome(handler: Handler, retry_safe: bool) -> None:
    tools = executor(
        handler, side_effect=SideEffect.EXTERNAL, retry_safe=retry_safe, timeout_s=0.01
    )
    result = await tools.execute(call(query="x"), CTX)
    assert (result.error_code == "outcome_unknown") is not retry_safe
    # Even if recovery may re-run this invocation, a new call would repeat the effect.
    assert "may already have taken effect" in result.content


async def test_cancelling_the_run_propagates() -> None:
    started = asyncio.Event()

    async def handler(args: Args, ctx: ToolContext) -> str:
        started.set()
        await asyncio.sleep(60)
        return "late"

    task = asyncio.create_task(executor(handler).execute(call(query="x"), CTX))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_long_output_is_truncated() -> None:
    async def handler(args: Args, ctx: ToolContext) -> str:
        return "START" + "a" * 5_000 + "END"

    result = await executor(handler, max_output_chars=400).execute(call(query="x"), CTX)
    assert result.truncated
    assert len(result.content) == 400
    assert result.full_content is None  # without the tool to read it
    assert "5008 characters in total" in result.content
    assert result.content.startswith("START")
    assert result.content.endswith("END")


async def test_the_whole_of_a_long_output_is_kept_apart() -> None:
    async def handler(args: Args, ctx: ToolContext) -> str:
        return args.query * 1_500_000

    tools = [
        Tool("search", "S.", Args, handler, max_output_chars=400),
        Tool(READ_TOOL, "R.", Args, handler),
    ]
    result = await ToolExecutor(ToolRegistry(tools)).execute(call(query="x"), CTX)
    assert result.full_content == "x" * MAX_STORED_CHARS
    assert len(result.content) == 400
    assert str(CTX.invocation_id) in result.content
    assert "only the first 1000000 were kept" in result.content
    # So it cannot get into an event, a log or the stream to the client.
    assert "full_content" not in result.model_dump_json() + repr(result)


def test_truncate_keeps_text_at_the_limit() -> None:
    assert truncate("a" * 200, 200) == ("a" * 200, False)


async def test_error_messages_and_raw_argument_previews_are_bounded() -> None:
    async def handler(args: Args, ctx: ToolContext) -> str:
        raise ToolError("e" * 10_000)

    failed = await executor(handler).execute(call(query="x"), CTX)
    assert failed.truncated
    assert len(failed.content) == 2_000

    bad = ToolCall(id="c1", name="search", invalid_arguments="[" * 10_000)
    rejected = await executor(must_not_run).execute(bad, CTX)
    assert rejected.content.count("[") == 200


@pytest.mark.parametrize("swallow", [False, True])
async def test_run_cancellation_wins_over_what_the_handler_does_with_it(swallow: bool) -> None:
    started = asyncio.Event()

    async def handler(args: Args, ctx: ToolContext) -> str:
        started.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            if swallow:
                return "partial"
            raise ConnectionError("close failed") from None
        return "late"

    task = asyncio.create_task(executor(handler).execute(call(query="x"), CTX))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_cancelled_subtask_of_the_handler_does_not_cancel_the_run() -> None:
    async def handler(args: Args, ctx: ToolContext) -> str:
        subtask = asyncio.create_task(asyncio.sleep(60))
        subtask.cancel()
        await subtask
        return "done"

    result = await executor(handler).execute(call(query="x"), CTX)
    assert result.error_code == "internal_error"


async def test_tool_error_after_the_deadline_is_not_a_definite_failure() -> None:
    async def handler(args: Args, ctx: ToolContext) -> str:
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            raise ToolError("request aborted") from None
        return "late"

    tools = executor(handler, side_effect=SideEffect.EXTERNAL, timeout_s=0.01)
    assert (await tools.execute(call(query="x"), CTX)).error_code == "outcome_unknown"


@pytest.mark.parametrize("output", [None, ToolOutput("saved", data=object())])  # type: ignore[arg-type]
async def test_unusable_output_still_reports_that_the_tool_completed(output: Any) -> None:
    async def handler(args: Args, ctx: ToolContext) -> Any:
        return output

    tools = executor(handler, side_effect=SideEffect.EXTERNAL)
    result = await tools.execute(call(query="x"), CTX)
    assert result.error_code == "invalid_output"
    assert "effect did happen" in result.content


async def test_validator_crash_becomes_an_error_result() -> None:
    class Units(ToolArgs):
        unit: str

        @field_validator("unit")
        @classmethod
        def _expand(cls, value: str) -> str:
            return {"s": "seconds"}[value]

    async def handler(args: Units, ctx: ToolContext) -> str:
        raise AssertionError("handler ran")

    tools = ToolExecutor(ToolRegistry([Tool("search", "Search.", Units, handler)]))
    result = await tools.execute(call(unit="zz"), CTX)
    assert result.error_code == "invalid_arguments"


async def test_output_is_always_storable() -> None:
    async def handler(args: Args, ctx: ToolContext) -> ToolOutput:
        return ToolOutput("a\x00b\ud800", data={"k\x00": ["\udfff"]})

    result = await executor(handler).execute(call(query="x"), CTX)
    assert result.content == "a\ufffdb\ufffd"
    assert result.data == {"k\ufffd": ["\ufffd"]}
    result.model_dump_json()


@pytest.mark.parametrize("name", ["functions.search", ""])
async def test_malformed_tool_name_is_answered_as_unknown(name: str) -> None:
    event = ToolCallComplete("c1", name, {"query": "x"})
    result = await executor(must_not_run).execute(event.to_tool_call(), CTX)
    assert result.error_code == "unknown_tool"
    assert "search" in result.content
