"""One MCP server as a child process: started, watched and restarted (Plan.md §15.4).

A task of its own enters and leaves the SDK's context managers, which have to be closed in the
task that opened them. Calls come from the tasks of the runs.
"""

from __future__ import annotations

import logging
import os
import subprocess
import time
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import asynccontextmanager
from enum import StrEnum
from types import TracebackType
from typing import Any

import anyio
import mcp_types as types
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.shared.message import SessionMessage

from polaris.ext.mcp_host.config import LockedTool, ServerConfig, canonical

logger = logging.getLogger(__name__)

ANSWER_WITHIN_S = 60.0  # to say hello and list the tools; ``uvx`` may have to download first
MAX_PAGES = 20
MAX_TOOLS = 500
_BACKOFF_S = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 60.0)
_STABLE_S = 60.0  # after being ready for this long, a crash counts as the first one again

_now = time.monotonic
_sleep = anyio.sleep


class ServerState(StrEnum):
    STARTING = "starting"  # for the first time
    READY = "ready"
    UNAVAILABLE = "unavailable"  # waiting to be started again


class NotReady(Exception):
    """Nothing was sent to the server."""


class _Watched:
    """The stream from the server, which says when it ends.

    The SDK leaves the stream when the server is gone, but tells nobody who is not waiting for
    an answer just then.
    """

    def __init__(self, stream: Any, on_end: Callable[[], None]):
        self._stream = stream
        self._on_end = on_end

    async def receive(self) -> SessionMessage | Exception:
        return await self._stream.receive()  # type: ignore[no-any-return]

    async def aclose(self) -> None:
        await self._stream.aclose()

    def __aiter__(self) -> _Watched:
        return self

    async def __anext__(self) -> SessionMessage | Exception:
        return await self._stream.__anext__()  # type: ignore[no-any-return]

    async def __aenter__(self) -> _Watched:
        await self._stream.__aenter__()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        trace: TracebackType | None,
    ) -> bool | None:
        self._on_end()
        return await self._stream.__aexit__(exc_type, exc, trace)  # type: ignore[no-any-return]


@asynccontextmanager
async def connect(
    name: str, config: ServerConfig, *, errlog: int | None, on_end: Callable[[], None]
) -> AsyncGenerator[tuple[ClientSession, dict[str, types.Tool]]]:
    """Start the server, and stop it at the end, by force after about four seconds.

    It gets a few harmless variables, see ``mcp.client.stdio``, and those that its
    configuration names. So the keys and the database address of Polaris stay here.
    """
    if missing := [key for key in config.env if key not in os.environ]:
        logger.warning("MCP server %s: not set: %s", name, ", ".join(missing))
    params = StdioServerParameters(
        command=config.command,
        args=list(config.args),
        env={key: os.environ[key] for key in config.env if key in os.environ},
    )
    # The SDK only passes ``errlog`` on to the new process. None: the same stderr as ours.
    async with (
        stdio_client(params, errlog) as (read, write),  # type: ignore[arg-type]
        ClientSession(_Watched(read, on_end), write) as session,
    ):
        with anyio.fail_after(ANSWER_WITHIN_S):
            await session.initialize()
            tools = await _list_tools(session)
        yield session, tools


async def _list_tools(session: ClientSession) -> dict[str, types.Tool]:
    tools: dict[str, types.Tool] = {}
    cursor: str | None = None
    for _ in range(MAX_PAGES):
        params = types.PaginatedRequestParams(cursor=cursor) if cursor else None
        page = await session.list_tools(params=params)
        for tool in page.tools:
            if tool.name in tools or len(tools) == MAX_TOOLS:
                raise ValueError("the server lists a tool twice, or too many")
            tools[tool.name] = tool
        cursor = page.next_cursor
        if not cursor:
            return tools
    raise ValueError("the list of tools does not end")


def locked(tool: types.Tool) -> LockedTool:
    return LockedTool(
        description=tool.description or "",
        input_schema=tool.input_schema,
        output_schema=tool.output_schema,
    )


class Connection:
    def __init__(self, name: str, config: ServerConfig, tools: Mapping[str, LockedTool]):
        self.name = name
        self.tools = tools
        self.settled = anyio.Event()  # the first attempt succeeded or failed
        self._config = config
        self._session: ClientSession | None = None
        self._changed: frozenset[str] = frozenset()
        self._scope: anyio.CancelScope | None = None  # needs a running event loop
        self._stopped = False
        self._ready_since: float | None = None

    @property
    def state(self) -> ServerState:
        if self._session:
            return ServerState.READY
        waiting = self.tools and not self.settled.is_set()
        return ServerState.STARTING if waiting else ServerState.UNAVAILABLE

    def available(self, tool: str) -> bool:
        return self._session is not None and tool not in self._changed

    def stop(self) -> None:
        """``run`` ends once the process has. Cancelling its task could leave the process."""
        self._stopped = True
        if self._scope:
            self._scope.cancel()

    async def run(self) -> None:
        with anyio.CancelScope() as self._scope:
            failures = 0
            while not self._stopped:
                self._ready_since = None
                try:
                    await self._serve()
                    logger.warning("MCP server %s stopped", self.name)
                except Exception as error:  # nothing about one server may hurt the others
                    logger.warning("MCP server %s failed", self.name, exc_info=error)
                finally:
                    self._lost()
                    self.settled.set()
                if self._ready_since is not None and _now() - self._ready_since > _STABLE_S:
                    failures = 0
                await _sleep(_BACKOFF_S[min(failures, len(_BACKOFF_S) - 1)])
                failures += 1

    async def _serve(self) -> None:
        ended = anyio.Event()

        def on_end() -> None:
            self._lost()  # at once, so that no call is sent to a server that is gone
            ended.set()

        # What it prints could be anything, and a full pipe would block it.
        async with connect(self.name, self._config, errlog=subprocess.DEVNULL, on_end=on_end) as (
            session,
            listed,
        ):
            self._changed = self._compare(listed)
            if not ended.is_set():
                self._session = session
                self._ready_since = _now()
                logger.info("MCP server %s is ready", self.name)
            self.settled.set()
            await ended.wait()

    def _lost(self) -> None:
        self._session = None

    def _compare(self, listed: Mapping[str, types.Tool]) -> frozenset[str]:
        """The tools that are not what the lock file says, on every connection."""
        changed = set()
        for name, expected in self.tools.items():
            found = listed.get(name)
            if found is None or canonical(locked(found)) != canonical(expected):
                changed.add(name)
                logger.error(
                    "MCP server %s: tool %s is %s, so it is switched off. Run `make mcp-lock` "
                    "and check the difference",
                    self.name,
                    name,
                    "gone" if found is None else "not the one in the lock file",
                )
        if new := len(listed.keys() - self.tools.keys()):
            logger.warning("MCP server %s has %d tools not in the lock file", self.name, new)
        return frozenset(changed)

    async def call(
        self, tool: str, arguments: dict[str, Any], meta: dict[str, Any] | None
    ) -> types.CallToolResult:
        """Any exception but ``NotReady`` leaves open whether the call took effect."""
        session = self._session
        if session is None or tool in self._changed:
            raise NotReady
        return await session.call_tool(tool, arguments, meta=meta)  # type: ignore[arg-type]
