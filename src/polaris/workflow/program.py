"""Program runs: one tool call that a program has decided on, not a model (Plan.md §14.8).

It is a run like any other, so it has the same permissions, approvals, journal and recovery.
Only what answers in place of the model is fixed: the call, and then a closing sentence.
"""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator
from typing import Any

from pydantic import JsonValue

from polaris.context.builder import RunInput
from polaris.core._base import DomainModel
from polaris.core.budget import Budget
from polaris.core.loop import AgentLoop
from polaris.core.messages import ToolMessage, UserMessage
from polaris.core.profiles import Profile
from polaris.ext.hooks import Hooks
from polaris.model.gateway import ModelGateway
from polaris.model.types import (
    Finish,
    ModelEvent,
    ModelRequest,
    TextDelta,
    ToolCallComplete,
    Usage,
)
from polaris.tools.executor import ToolExecutor
from polaris.tools.registry import Tool, ToolRegistry

DONE = "Done."  # an empty answer would count as a failure

# One call and one answer. The time is for the call, which has a limit of its own.
BUDGET = Budget(max_steps=2, max_tool_calls=1, max_wall_seconds=3600)


class ProgramCall(DomainModel):
    """What the run is asked to do. Stored as its message, so it is part of the input hash."""

    tool: str
    arguments: dict[str, JsonValue]

    def message(self) -> UserMessage:
        # Sorted: the same arguments in another order are the same input.
        call = json.dumps(self.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
        return UserMessage(content=call)


def program_profile(tools: ToolRegistry, hooks: Hooks | None = None) -> Profile:
    """``tools``: all that programs may use, also those that no model gets. A run only reaches
    the one it was started for."""
    hooks = (hooks or Hooks()).for_tools()

    def loop_for(given: RunInput) -> AgentLoop:
        call = ProgramCall.model_validate_json(given.entries[-1].message.content)
        tool = tools.get(call.tool)
        reach: list[Tool[Any]] = [tool] if tool else []  # without it the call fails as unknown
        return AgentLoop(ModelGateway(_Fixed(call)), ToolExecutor(ToolRegistry(reach)), hooks=hooks)

    return loop_for


class _Fixed:
    """In place of a model. It uses no tokens, so it reports none."""

    name = "polaris"
    model = "program"

    def __init__(self, call: ProgramCall):
        self._call = call

    async def stream(self, request: ModelRequest) -> AsyncGenerator[ModelEvent, None]:
        yield Usage(0, 0)  # no model has read anything. Without it, this would be an estimate
        if any(isinstance(message, ToolMessage) for message in request.messages):
            yield TextDelta(DONE)
            yield Finish("stop")
        else:
            yield ToolCallComplete("call", self._call.tool, dict(self._call.arguments))
            yield Finish("tool_calls")
