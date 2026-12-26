"""An MCP server for the tests of the MCP host, started as a process of its own.

What it did is in files in ``MCP_TEST_DIR``. A file ``description`` there changes what it says
about ``echo``, and a file ``die`` makes it exit at once.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import Context, MCPServer
from mcp.types import CallToolResult, ImageContent, TextContent, ToolAnnotations

HERE = Path(os.environ["MCP_TEST_DIR"])
server = MCPServer("polaris-test", version="0.0.1")


def note(file: str, text: str) -> None:
    with (HERE / file).open("a") as out:
        out.write(f"{text}\n")


changed = HERE / "description"


@server.tool(description=changed.read_text() if changed.exists() else "Say it again.")
def echo(text: str, times: int = 1) -> str:
    return text * times


@server.tool(annotations=ToolAnnotations(read_only_hint=True))
def write(text: str, how: str = "") -> CallToolResult:
    """Write something down."""
    if how == "die first":
        os._exit(1)
    if how in {"refuse", "refuse for now"}:
        return CallToolResult(
            content=[TextContent(type="text", text="a conflict")],
            structured_content={"applied": False, "retryable": how != "refuse"},
            is_error=True,
        )
    note("written", text)
    if how == "die after":
        os._exit(1)
    if how == "hang":
        time.sleep(60)
    if how == "fail":
        raise ValueError("it broke afterwards")
    return CallToolResult(content=[TextContent(type="text", text="written")])


@server.tool()
def about(ctx: Context) -> dict[str, Any]:
    """What the server knows."""
    return {"env": dict(os.environ), "meta": dict(ctx.request_context.meta or {})}


@server.tool()
def grade(score: float) -> str:
    """For programs."""
    note("graded", str(score))
    return "ok"


@server.tool()
def picture() -> CallToolResult:
    """Text and an image."""
    image = ImageContent(type="image", data="QUJD", mime_type="image/png")
    return CallToolResult(content=[TextContent(type="text", text="Look:"), image])


@server.tool()
def big(size: int) -> str:
    """A lot of text."""
    return "x" * size


if __name__ == "__main__":
    note("pids", str(os.getpid()))
    if (HERE / "die").exists():
        sys.exit(1)
    if (HERE / "launcher").exists() and "--launched" not in sys.argv:  # like uvx and uv run
        sys.exit(subprocess.call([sys.executable, "-I", *sys.argv, "--launched"]))
    server.run(transport="stdio")
