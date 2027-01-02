"""Writing the states of a call by hand, without the agent loop."""

from __future__ import annotations

from uuid import UUID

from polaris.context.builder import Compacted
from polaris.core.events import (
    ContextCompacted,
    EventPayload,
    InvocationStatus,
    ToolInvocationUpdated,
)
from polaris.core.journal import Journal, JournalError
from polaris.core.loop import Start
from polaris.core.messages import ToolCall
from polaris.tools.registry import SideEffect, Tool, ToolArgs, ToolContext, ToolRegistry


async def _nothing(args: ToolArgs, ctx: ToolContext) -> str:
    return ""


def registry(*, external: bool) -> ToolRegistry:
    """The tools that tests write about. External ones need an approval."""
    effect = SideEffect.EXTERNAL if external else SideEffect.NONE
    return ToolRegistry(
        Tool(name, "x", ToolArgs, _nothing, side_effect=effect, untrusted_output=False)
        for name in ("look", "send")
    )


ALLOWED, ASKED = registry(external=False), registry(external=True)


class Writer:
    """``Journal.sink``, but RUNNING and AWAITING_APPROVAL go through ``start_call``."""

    def __init__(self, journal: Journal, run_id: UUID, tools: ToolRegistry, epoch: int = 0):
        self._journal = journal
        self._run_id = run_id
        self._tools = tools
        self._epoch = epoch

    async def __call__(self, *payloads: EventPayload) -> None:
        batch: list[EventPayload] = []
        for payload in payloads:
            if isinstance(payload, ToolInvocationUpdated) and payload.status in {
                InvocationStatus.RUNNING,
                InvocationStatus.AWAITING_APPROVAL,
            }:
                await self._write(batch)
                batch = []
                await self._start(payload)
            else:
                batch.append(payload)
        await self._write(batch)

    async def compacted(self, event: ContextCompacted, compacted: Compacted) -> None:
        sink = self._journal.sink(self._run_id, self._tools, epoch=self._epoch)
        await sink.compacted(event, compacted)

    async def _write(self, batch: list[EventPayload]) -> None:
        await self._journal.sink(self._run_id, self._tools, epoch=self._epoch)(*batch)

    async def _start(self, payload: ToolInvocationUpdated) -> None:
        asks = payload.status is InvocationStatus.AWAITING_APPROVAL
        running = payload.model_copy(update={"status": InvocationStatus.RUNNING})
        sink = self._journal.sink(self._run_id, ASKED if asks else ALLOWED, epoch=self._epoch)
        call = ToolCall(id="c", name=payload.tool_name)
        started = await sink.start_call(call, running, payload if asks else None)
        if started.start is not (Start.PAUSED if asks else Start.STARTED):
            raise JournalError(f"not written: {started}")
