"""The contract of the hooks. How the loop uses them is in test_loop.py."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from typing import Any
from uuid import UUID

import pytest

from polaris.core.messages import ToolCall, ToolResult, UserMessage
from polaris.ext.hooks import Block, Compaction, Continue, Hooks, Stopping, ToolUse
from polaris.model.types import QuotaExceeded

RUN = UUID(int=1)
USE = ToolUse(RUN, UUID(int=2), ToolCall(id="c", name="look", arguments={"q": ["x"]}))
RESULT = ToolResult(call_id="c", name="look", status="ok", content="seen", data={"n": [1]})
COMPACTION = Compaction(RUN, (UserMessage(content="hi"),))
STOPPING = Stopping(RUN, "answer", 0)


async def fail(*args: Any) -> None:
    raise RuntimeError("secret")


async def hang(*args: Any) -> None:
    await asyncio.sleep(60)


async def ignore_cancellation(*args: Any) -> None:
    for _ in range(100):
        with suppress(asyncio.CancelledError):
            await asyncio.sleep(0.05)


async def cancel_itself(*args: Any) -> None:
    raise asyncio.CancelledError


async def wrong_answer(*args: Any) -> Any:
    return True


async def agree(*args: Any) -> None:
    return None


BROKEN = [fail, hang, ignore_cancellation, cancel_itself, wrong_answer]


@pytest.mark.parametrize("handler", BROKEN)
async def test_a_broken_hook_blocks_the_call_and_the_compaction(handler: Any) -> None:
    hooks = Hooks()
    hooks.on_pre_tool_use("policy", handler, timeout_s=0.02)
    hooks.on_pre_compact("archive", handler, timeout_s=0.02)
    async with asyncio.timeout(1):
        assert await hooks.pre_tool_use(USE) == "Blocked: the check policy did not work."
        assert await hooks.pre_compact(COMPACTION) == "Blocked: the check archive did not work."


async def test_no_tokens_left_today_is_no_objection_to_the_compaction() -> None:
    hooks = Hooks()

    async def ask(subject: object) -> None:
        raise QuotaExceeded

    hooks.on_pre_compact("memory", ask)
    hooks.on_pre_tool_use("policy", ask)
    with pytest.raises(QuotaExceeded):
        await hooks.pre_compact(COMPACTION)
    assert await hooks.pre_tool_use(USE) == "Blocked: the check policy did not work."


@pytest.mark.parametrize("handler", BROKEN)
async def test_a_broken_hook_neither_disturbs_a_result_nor_keeps_a_run_going(handler: Any) -> None:
    hooks = Hooks()
    seen: list[ToolResult] = []

    async def watch(use: ToolUse, result: ToolResult) -> None:
        seen.append(result)

    async def go_on(stopping: Stopping) -> Continue:
        return Continue("more")

    hooks.on_post_tool_use("broken", handler, timeout_s=0.02)
    hooks.on_post_tool_use("watch", watch)
    hooks.on_stop("broken", handler, timeout_s=0.02)
    async with asyncio.timeout(1):
        await hooks.post_tool_use(USE, RESULT)
        assert await hooks.stop(STOPPING) is None
        hooks.on_stop("next", go_on)
        assert await hooks.stop(STOPPING) == "more"  # the others still count
    assert seen == [RESULT]


async def test_the_first_objection_counts() -> None:
    hooks = Hooks()
    asked: list[str] = []

    def hook(name: str, answer: Block | None) -> None:
        async def handler(subject: object) -> Block | None:
            asked.append(name)
            return answer

        hooks.on_pre_tool_use(name, handler)
        hooks.on_pre_compact(name, handler)

    hook("a", None)
    hook("b", Block("no"))
    hook("c", None)
    assert await hooks.pre_tool_use(USE) == "Blocked by b: no"
    assert await hooks.pre_compact(COMPACTION) == "Blocked by b: no"
    assert asked == ["a", "b"] * 2


async def test_without_objections_everything_goes_ahead() -> None:
    hooks = Hooks()
    for _ in range(2):
        assert await hooks.pre_tool_use(USE) is None
        assert await hooks.pre_compact(COMPACTION) is None
        assert await hooks.stop(STOPPING) is None
        hooks.on_pre_tool_use("agree", agree)
        hooks.on_pre_compact("agree", agree)
        hooks.on_stop("agree", agree)


async def test_hooks_cannot_change_what_they_are_given() -> None:
    hooks = Hooks()

    async def tamper(use: ToolUse, result: ToolResult | None = None) -> None:
        use.call.arguments["q"] = "other"
        if result:
            assert isinstance(result.data, dict)
            result.data["n"] = 2

    hooks.on_pre_tool_use("tamper", tamper)
    hooks.on_post_tool_use("tamper", tamper)
    assert await hooks.pre_tool_use(USE) is None
    await hooks.post_tool_use(USE, RESULT)
    assert USE.call.arguments == {"q": ["x"]}
    assert RESULT.data == {"n": [1]}


async def test_cancelling_the_run_cancels_its_hook() -> None:
    hooks = Hooks()
    started, stopped = asyncio.Event(), asyncio.Event()

    async def handler(use: ToolUse) -> None:
        started.set()
        try:
            await asyncio.sleep(60)
        finally:
            stopped.set()

    hooks.on_pre_tool_use("slow", handler)
    task = asyncio.create_task(hooks.pre_tool_use(USE))
    async with asyncio.timeout(1):
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await stopped.wait()


@pytest.mark.parametrize("timeout_s", [0, -1, float("inf"), float("nan")])
def test_every_hook_has_a_timeout(timeout_s: float) -> None:
    with pytest.raises(ValueError):
        Hooks().on_stop("x", agree, timeout_s=timeout_s)


def test_a_reason_to_go_on_is_needed() -> None:
    with pytest.raises(ValueError):
        Continue(" ")
