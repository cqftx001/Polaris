import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any
from uuid import UUID

import pytest
from pydantic import Field

from polaris.core.messages import ToolCall
from polaris.model.gateway import ModelGateway
from polaris.model.mock import MockProvider
from polaris.model.mock import ToolCall as ScriptedCall
from polaris.model.types import ModelRequest, ToolCallComplete
from polaris.tools.executor import ToolError, ToolExecutor, truncate
from polaris.tools.registry import (
    SideEffect,
    Tool,
    ToolArgs,
    ToolContext,
    ToolOutput,
    ToolRegistry,
)

CTX = ToolContext(run_id=UUID(int=1), invocation_id=UUID(int=2))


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
        return "a" * 5_000 + "END"

    result = await executor(handler, max_output_chars=300).execute(call(query="x"), CTX)
    assert result.truncated
    assert len(result.content) == 300
    assert "5003 characters in total" in result.content
    assert result.content.endswith("END")


def test_truncate_keeps_text_at_the_limit() -> None:
    assert truncate("a" * 200, 200) == ("a" * 200, False)
