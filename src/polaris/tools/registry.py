"""Tool declarations and the registry.

A tool declares what it can do to the outside world. The defaults are the
cautious ones, so a tool that forgets to declare itself is treated as an
external, data-leaking, non-retryable call with untrusted output instead of a harmless one.
Permissions (T1.8) and crash recovery (T1.6) read these attributes.
"""

from __future__ import annotations

import math
import re
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Protocol
from uuid import UUID

from pydantic import BaseModel, ConfigDict, JsonValue

from polaris.core.messages import INVALID_TOOL_NAME, TOOL_NAME_PATTERN, ToolCall

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncConnection

    from polaris.core.events import ToolInvocationUpdated

# Reads a result again that is not, or not wholly, in the context (T2.3). The notes that
# take the place of the text only name this tool if it is registered.
READ_TOOL = "read_tool_result"
SKILL_TOOL = "load_skill"  # see ext.skills
SEARCH_TOOL = "search_documents"  # its results are what an answer can cite
# Look into the long-term memory (T9.1). What they return is remembered already.
SEARCH_MEMORY_TOOL = "search_memory"
READ_MEMORY_TOOL = "read_memory"


class SideEffect(StrEnum):
    NONE = "none"
    LOCAL = "local"  # writes to Polaris's own database
    EXTERNAL = "external"  # changes state in another system


class Permission(StrEnum):
    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


class InvalidArguments(ValueError):
    """The message tells the model what is wrong."""


class ArgsModel[A](Protocol):
    """What checks the arguments: a ``ToolArgs`` class, or the JSON Schema of an MCP server."""

    def model_json_schema(self) -> dict[str, Any]: ...

    def model_validate(self, arguments: Any, /) -> A: ...


@dataclass(frozen=True)
class ServerPolicy:
    """What the configuration says about the MCP server of a tool."""

    name: str
    default_permission: Permission | None
    declared: bool  # the side effect of this very tool is in the configuration

    @property
    def prefix(self) -> str:
        """The name of a user's rule for all tools of the server."""
        return f"mcp__{self.name}__*"


class ToolArgs(BaseModel):
    """Base for tool arguments. Unknown arguments are rejected, not ignored.

    Models nested inside the arguments must inherit from this class as well.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


@dataclass(frozen=True)
class ToolContext:
    """What a handler may know about the call it serves."""

    user_id: str  # whose run it is: from the run itself, never from the model
    run_id: UUID
    invocation_id: UUID  # stable across recovery: use it as the idempotency key


@dataclass(frozen=True)
class ToolOutput:
    content: str  # text shown to the model
    data: JsonValue = None  # structured output for programs
    tainted: bool = False  # this one has untrusted text, although ``untrusted_output`` is off


class Launcher(Protocol):
    """Starts another agent in place of a handler. See ``core.agents``."""

    def objection(self, *, profile: str, parent_ref: str | None) -> str | None:
        """Why a run like this may not do it."""
        ...

    async def launch(
        self, conn: AsyncConnection, run_id: UUID, call: ToolCall, started: ToolInvocationUpdated
    ) -> str | None:
        """In the transaction of ``Journal.start_call``, which holds the lock of the run. The run
        is WAITING then. Or returns why it was not done, with nothing changed."""
        ...


@dataclass(frozen=True)
class Tool[A]:
    name: str
    description: str
    args_model: ArgsModel[A]
    handler: Callable[[A, ToolContext], Awaitable[str | ToolOutput]]
    side_effect: SideEffect = SideEffect.EXTERNAL
    data_egress: bool = True
    # Its output, or its error text, can hold what someone else wrote: web pages,
    # documents, answers of MCP servers. Such a result taints the run.
    untrusted_output: bool = True
    retry_safe: bool = False
    # Ask the user once the run has read untrusted content, though nothing leaves Polaris.
    asks_if_tainted: bool = False
    max_reruns: int = 2  # how often recovery may run an interrupted call again
    timeout_s: float = 30.0
    max_output_chars: int = 20_000
    server: ServerPolicy | None = None  # for the tools of MCP servers
    launcher: Launcher | None = None  # the handler is never called then

    def __post_init__(self) -> None:
        if not re.fullmatch(TOOL_NAME_PATTERN, self.name) or self.name == INVALID_TOOL_NAME:
            raise ValueError(f"invalid tool name {self.name!r}")
        if not self.description.strip():
            raise ValueError(f"tool {self.name!r} needs a description")
        if not (self.timeout_s > 0 and math.isfinite(self.timeout_s)):
            raise ValueError("timeout_s must be finite and > 0")
        if self.max_reruns < 0:
            raise ValueError("max_reruns must be >= 0")
        if self.max_output_chars < 400:  # room for the note about the rest
            raise ValueError("max_output_chars must be >= 400")
        if not isinstance(self.args_model, type):
            return  # the schema of a server, which decides itself about unknown fields
        schema = self.args_model.model_json_schema()
        for name, part in {"arguments": schema, **schema.get("$defs", {})}.items():
            if "properties" in part and part.get("additionalProperties") is not False:
                raise ValueError(f"{name} in tool {self.name!r} must reject unknown fields")

    @property
    def failure_is_ambiguous(self) -> bool:
        """True if an interrupted call may have taken effect and must not be repeated."""
        return self.side_effect is not SideEffect.NONE and not self.retry_safe

    def definition(self) -> dict[str, Any]:
        """The OpenAI-compatible function definition sent to the model."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.args_model.model_json_schema(),
            },
        }


class ToolRegistry:
    def __init__(self, tools: Iterable[Tool[Any]] = ()):
        self._tools: dict[str, Tool[Any]] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: Tool[Any]) -> None:
        if tool.name in self._tools:
            raise ValueError(f"tool {tool.name!r} is already registered")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool[Any] | None:
        return self._tools.get(name)

    @property
    def names(self) -> list[str]:
        return sorted(self._tools)

    def extended(self, tools: Iterable[Tool[Any]]) -> ToolRegistry:
        """A new registry with these tools as well."""
        return ToolRegistry([*self._tools.values(), *tools])

    def replacing(self, tool: Tool[Any]) -> ToolRegistry:
        """A new registry with this tool, in place of one with the same name if there is one."""
        return ToolRegistry([*(t for t in self._tools.values() if t.name != tool.name), tool])

    def map(self, change: Callable[[Tool[Any]], Tool[Any]]) -> ToolRegistry:
        """A new registry with what ``change`` makes of each tool."""
        return ToolRegistry(change(tool) for tool in self._tools.values())

    def subset(self, names: Iterable[str]) -> ToolRegistry:
        """A registry limited to ``names``, e.g. a researcher's read-only tools.

        An executor built on the subset cannot run the other tools, even if the
        model guesses their names.
        """
        wanted = set(names)
        if missing := wanted - self._tools.keys():
            raise KeyError(f"unknown tools: {sorted(missing)}")
        return ToolRegistry(self._tools[name] for name in sorted(wanted))

    def definitions(self) -> list[dict[str, Any]]:
        """Definitions sorted by name, so the prompt prefix is stable."""
        return [self._tools[name].definition() for name in self.names]
