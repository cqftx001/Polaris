"""Contract test for the MCP Python SDK v2 stdio client (Plan.md §3, T2.5).

Starts a tiny stdio server as a subprocess, lists its tools and calls one.
"""

from __future__ import annotations

import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER = Path(__file__).resolve().parent.parent / "fixtures" / "echo_mcp_server.py"


async def test_stdio_client_lists_and_calls_tool() -> None:
    params = StdioServerParameters(command=sys.executable, args=["-I", str(SERVER)])

    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()

        tools = await session.list_tools()
        assert [tool.name for tool in tools.tools] == ["add"]

        result = await session.call_tool("add", {"a": 2, "b": 3})
        assert result.is_error is False
        assert result.structured_content == {"result": 5}
