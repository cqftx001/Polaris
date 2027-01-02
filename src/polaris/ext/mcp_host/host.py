"""All configured MCP servers, and their tools as tools of Polaris (Plan.md §14.4, §15.4)."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import mcp_types as types

from polaris.ext.mcp_host.config import (
    LOCK_FILE,
    MANY_TOOLS,
    Lock,
    LockedTool,
    SchemaArgs,
    ServerConfig,
    ToolConfig,
    check_declared,
    full_name,
    load_config,
    load_lock,
)
from polaris.ext.mcp_host.connection import Connection, NotReady, ServerState
from polaris.security.untrusted import untrusted
from polaris.tools.executor import OutcomeUnknown, ToolError, ToolUnavailable
from polaris.tools.registry import (
    Permission,
    ServerPolicy,
    SideEffect,
    Tool,
    ToolContext,
    ToolOutput,
)

logger = logging.getLogger(__name__)

START_WAIT_S = 10.0
MAX_DATA_CHARS = 200_000  # of the structured output, which is stored whole


@dataclass(frozen=True)
class ToolStatus:
    name: str
    audience: Literal["model", "program"]
    available: bool


@dataclass(frozen=True)
class ServerStatus:
    name: str
    state: ServerState
    tools: tuple[ToolStatus, ...]


class McpHost:
    """The tools are known from the start and stay the same, whatever the servers do.

    So the prompt stays the same, and a run that is resumed finds its tools again.
    """

    def __init__(self, config: Mapping[str, ServerConfig], lock: Lock):
        self._config = dict(sorted(config.items()))
        self._connections = {
            name: Connection(name, server, lock.get(name, {}))
            for name, server in self._config.items()
        }
        self._tasks: set[asyncio.Task[None]] = set()
        self._tools: dict[str, list[Tool[Any]]] = {"model": [], "program": []}
        for name, server in self._config.items():
            known = self._connections[name].tools
            if not known:
                logger.warning(
                    "MCP server %s is not started, as the lock file has no tools of it: "
                    "run `make mcp-lock`",
                    name,
                )
            else:
                check_declared(name, server, known)
            for tool, locked in sorted(known.items()):
                declared = server.tools.get(tool, ToolConfig())
                self._tools[declared.audience].append(
                    _tool(self._connections[name], server, tool, locked, declared)
                )
        if (count := len(self._tools["model"])) > MANY_TOOLS:
            logger.warning("%d MCP tools: they fill the context and are easy to confuse", count)

    @property
    def tools(self) -> list[Tool[Any]]:
        """For the model."""
        return list(self._tools["model"])

    @property
    def program_tools(self) -> list[Tool[Any]]:
        """Only for steps of a program (§14.8). They must not be in the registry of the model."""
        return list(self._tools["program"])

    @property
    def status(self) -> list[ServerStatus]:
        return [
            ServerStatus(
                name,
                self._connections[name].state,
                tuple(
                    ToolStatus(
                        full_name(name, tool),
                        server.tools.get(tool, ToolConfig()).audience,
                        self._connections[name].available(tool),
                    )
                    for tool in sorted(self._connections[name].tools)
                ),
            )
            for name, server in self._config.items()
        ]

    async def start(self) -> None:
        """Give the servers a moment, so that resumed runs can use them. None is required."""
        logging.getLogger("mcp.client.stdio").addFilter(_no_noise)
        useful = [c for c in self._connections.values() if c.tools]
        self._tasks = {asyncio.create_task(c.run()) for c in useful}
        waiting = [asyncio.create_task(c.settled.wait()) for c in useful]
        if waiting:
            try:
                await asyncio.wait(waiting, timeout=START_WAIT_S)
            finally:
                for task in waiting:
                    task.cancel()

    async def stop(self) -> None:
        """Returns when all child processes are gone."""
        for connection in self._connections.values():
            connection.stop()
        if self._tasks:
            await asyncio.wait(self._tasks)


def _no_noise(record: logging.LogRecord) -> bool:
    """One traceback for each line that is not JSON-RPC: a server could fill the disk."""
    return not str(record.msg).startswith("Failed to parse JSONRPC")


def load_host(path: Path) -> McpHost:
    """Raises ValueError if the configuration or the lock file next to it is wrong."""
    return McpHost(load_config(path), load_lock(path.with_name(LOCK_FILE)))


def _tool(
    connection: Connection,
    server: ServerConfig,
    name: str,
    locked: LockedTool,
    declared: ToolConfig,
) -> Tool[Any]:
    side_effect = declared.side_effect or SideEffect.EXTERNAL
    return Tool(
        full_name(connection.name, name),
        locked.description.strip() or f"The tool {name} of the server {connection.name}.",
        SchemaArgs(locked.input_schema),
        _handler(connection, name, side_effect, declared, send_identity=server.send_identity),
        side_effect=side_effect,
        data_egress=declared.data_egress,
        untrusted_output=declared.untrusted_output,
        retry_safe=declared.retry_safe,
        timeout_s=declared.timeout_s,
        server=ServerPolicy(
            connection.name,
            _default(server.default_permission, declared.permission),
            declared=declared.side_effect is not None,
        ),
    )


def _default(server: Permission | None, tool: Permission | None) -> Permission | None:
    """The more specific one, but a denial holds wherever it is, as in ``decide``."""
    return Permission.DENY if server is Permission.DENY else tool or server


def _handler(
    connection: Connection,
    tool: str,
    side_effect: SideEffect,
    declared: ToolConfig,
    *,
    send_identity: bool,
) -> Callable[[dict[str, Any], ToolContext], Awaitable[ToolOutput]]:
    async def call(arguments: dict[str, Any], ctx: ToolContext) -> ToolOutput:
        outcome = "timed out or cancelled"
        try:
            # Not among the arguments: the model fills those in, and could be talked into
            # another user's id.
            meta = {
                "user_id": ctx.user_id,
                "run_id": str(ctx.run_id),
                "invocation_id": str(ctx.invocation_id),
            }
            result = await connection.call(tool, arguments, meta if send_identity else None)
            outcome = "error" if result.is_error else "ok"
            # A program compares the text, and no model reads it.
            marked = declared.untrusted_output and declared.audience == "model"
            return _output(result, side_effect, marked=marked)
        except NotReady:
            outcome = "not available"
            raise ToolUnavailable(
                "This tool is not available at the moment. Nothing was done. "
                "Go on without it, or try again later."
            ) from None
        except (ToolError, OutcomeUnknown):
            raise
        except Exception as error:
            # Before or after the server acted? The SDK raises the same error for both.
            outcome = "no usable answer"
            raise OutcomeUnknown(
                f"The server of this tool gave no usable answer ({type(error).__name__})."
            ) from error
        finally:
            logger.info("MCP server %s, tool %s: %s", connection.name, tool, outcome)

    return call


def _output(result: types.CallToolResult, side_effect: SideEffect, *, marked: bool) -> ToolOutput:
    """``marked``: the model is told that someone else wrote the text. A long one is cut in the
    middle, so both tags stay."""
    data = result.structured_content
    encoded = "" if data is None else json.dumps(data, ensure_ascii=False)
    text = "\n".join(
        # The model only reads text, and the rest may be large.
        part.text if isinstance(part, types.TextContent) else f"[{part.type}: not shown]"
        for part in result.content
    )
    text = text or encoded
    if text and marked:
        text = untrusted(text, "tool result")
    if not result.is_error:
        return ToolOutput(text or "(no output)", data if len(encoded) <= MAX_DATA_CHARS else None)
    # Only our own servers have local effects, so only their word counts for this.
    refused = (
        side_effect is SideEffect.LOCAL and isinstance(data, dict) and data.get("applied") is False
    )
    if refused and data and data.get("retryable") is True:
        raise ToolUnavailable(text)
    if side_effect is SideEffect.NONE or refused:
        raise ToolError(text)
    raise OutcomeUnknown(f"The tool reported an error: {text}")
