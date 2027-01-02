"""Hooks: the operator's own code at four points of a run (Plan.md §6.5, T1.8).

=============  ==========================  ===============================================
Event          The hook may                If it fails or takes too long
=============  ==========================  ===============================================
PreToolUse     block the call              the call is blocked
PostToolUse    only watch                  nothing happens
PreCompact     block the compaction        the compaction is abandoned (§14.6). Without
                                           daily tokens (QuotaExceeded) the run ends
Stop           ask the model to go on      the run ends as it would have
=============  ==========================  ===============================================

Permissions are not a hook. A PreToolUse hook has no way to say "allow": it can only add
a refusal, and the permission check follows whatever it returns. Hooks get copies, so
changing what they were given has no effect.

Hooks run again if a crash or an approval interrupted the run before their outcome was
stored, so they must tolerate that. They share the event loop: one that blocks it, instead
of awaiting, cannot be timed out.
"""

from __future__ import annotations

import asyncio
import copy
import logging
import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from polaris.core.messages import Message, ToolCall, ToolResult
from polaris.model.types import QuotaExceeded

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_S = 5.0
MAX_CONTINUATIONS = 3  # how often Stop hooks can keep one run going


@dataclass(frozen=True)
class ToolUse:
    run_id: UUID
    invocation_id: UUID
    call: ToolCall


@dataclass(frozen=True)
class Compaction:
    run_id: UUID
    messages: tuple[Message, ...]  # what is about to be summarized


@dataclass(frozen=True)
class Stopping:
    run_id: UUID
    answer: str
    continuations: int  # how often the run has been asked to go on already


@dataclass(frozen=True)
class Block:
    reason: str  # for PreToolUse, the model sees it


@dataclass(frozen=True)
class Continue:
    message: str  # tells the model what is missing

    def __post_init__(self) -> None:
        if not self.message.strip():
            raise ValueError("say what the model is to do")


type PreToolUse = Callable[[ToolUse], Awaitable[Block | None]]
type PostToolUse = Callable[[ToolUse, ToolResult], Awaitable[None]]
type PreCompact = Callable[[Compaction], Awaitable[Block | None]]
type Stop = Callable[[Stopping], Awaitable[Continue | None]]


@dataclass(frozen=True)
class _Hook:
    name: str
    handler: Callable[..., Awaitable[Any]]
    timeout_s: float

    def __post_init__(self) -> None:
        if not (self.timeout_s > 0 and math.isfinite(self.timeout_s)):
            raise ValueError("timeout_s must be finite and > 0")

    async def __call__(self, *args: Any) -> Any:
        """Raises an Exception if the hook does, or if it takes too long."""

        async def call() -> Any:
            return await self.handler(*copy.deepcopy(args))

        # In a task of its own, so that a hook that ignores its cancellation cannot hold
        # up the run, and one that raises CancelledError does not look like a shutdown.
        task = asyncio.create_task(call())
        try:
            await asyncio.wait({task}, timeout=self.timeout_s)
        finally:
            if not task.done():
                task.cancel()
                task.add_done_callback(_ignore_result)
        if not task.done():
            raise TimeoutError(f"no answer after {self.timeout_s:g} seconds")
        if task.cancelled():
            raise RuntimeError("the hook was cancelled")
        return task.result()


def _ignore_result(task: asyncio.Task[Any]) -> None:
    if not task.cancelled():
        task.exception()


class Hooks:
    """Hooks of one event run in the order they were added."""

    def __init__(self) -> None:
        self._pre_tool_use: list[_Hook] = []
        self._post_tool_use: list[_Hook] = []
        self._pre_compact: list[_Hook] = []
        self._stop: list[_Hook] = []

    def copy(self) -> Hooks:
        """Hooks that are added to the copy are not in this one."""
        other = Hooks()
        other._pre_tool_use = list(self._pre_tool_use)
        other._post_tool_use = list(self._post_tool_use)
        other._pre_compact = list(self._pre_compact)
        other._stop = list(self._stop)
        return other

    @property
    def names(self) -> list[list[str]]:
        """Of each event."""
        events = (self._pre_tool_use, self._post_tool_use, self._pre_compact, self._stop)
        return [[hook.name for hook in hooks] for hooks in events]

    def for_tools(self) -> Hooks:
        """Only those about tool calls, for a run in which no model decides."""
        other = self.copy()
        other._pre_compact, other._stop = [], []
        return other

    def on_pre_tool_use(
        self, name: str, handler: PreToolUse, *, timeout_s: float = DEFAULT_TIMEOUT_S
    ) -> None:
        self._pre_tool_use.append(_Hook(name, handler, timeout_s))

    def on_post_tool_use(
        self, name: str, handler: PostToolUse, *, timeout_s: float = DEFAULT_TIMEOUT_S
    ) -> None:
        self._post_tool_use.append(_Hook(name, handler, timeout_s))

    def on_pre_compact(
        self, name: str, handler: PreCompact, *, timeout_s: float = DEFAULT_TIMEOUT_S
    ) -> None:
        self._pre_compact.append(_Hook(name, handler, timeout_s))

    def on_stop(self, name: str, handler: Stop, *, timeout_s: float = DEFAULT_TIMEOUT_S) -> None:
        self._stop.append(_Hook(name, handler, timeout_s))

    async def pre_tool_use(self, use: ToolUse) -> str | None:
        """Why the call must not run, or None if no hook objects."""
        return await _first_objection(self._pre_tool_use, use)

    async def post_tool_use(self, use: ToolUse, result: ToolResult) -> None:
        """After a tool has run, whatever came of it. Not for calls that never started.

        The result is stored first. If the process dies in between, the hook is not told.
        """
        for hook in self._post_tool_use:
            try:
                await hook(use, result)
            except Exception:
                logger.exception("PostToolUse hook %r failed", hook.name)

    async def pre_compact(self, compaction: Compaction) -> str | None:
        """Why the messages must stay as they are, or None if they may be replaced now.

        Raises QuotaExceeded if a hook asks a model and the user has no tokens left today: that is
        no objection, and the run ends for that reason."""
        return await _first_objection(self._pre_compact, compaction, passes=(QuotaExceeded,))

    async def stop(self, stopping: Stopping) -> str | None:
        """What the model is still to do, or None if the run may end."""
        for hook in self._stop:
            try:
                answer = await hook(stopping)
                if isinstance(answer, Continue):
                    return answer.message
                if answer is not None:
                    raise TypeError(f"expected Continue or None, got {type(answer).__name__}")
            except Exception:
                logger.exception("Stop hook %r failed; the run may end", hook.name)
        return None


async def _first_objection(
    hooks: list[_Hook], subject: object, *, passes: tuple[type[Exception], ...] = ()
) -> str | None:
    """Anything but a clear None is an objection, except for the errors in ``passes``."""
    for hook in hooks:
        try:
            answer = await hook(subject)
            if isinstance(answer, Block):
                return f"Blocked by {hook.name}: {answer.reason}"
            if answer is not None:
                raise TypeError(f"expected Block or None, got {type(answer).__name__}")
        except Exception as error:
            if isinstance(error, passes):
                raise
            logger.exception("hook %r failed, which counts as an objection", hook.name)
            return f"Blocked: the check {hook.name} did not work."
    return None
