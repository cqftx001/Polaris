"""A notification service for tests and for E4 (Plan.md §8), never for users: an MCP server.

It writes what it has done to files in ``NOTIFY_DIR``, which show what really happened, whatever
Polaris believes. A file ``fault`` there makes the next notification go wrong, once:

- ``lose``: it is delivered, and then the service dies without an answer.
- ``refuse``: the answer is an error, and nothing is delivered.
- ``hold before`` or ``hold after`` the delivery: it waits for a file ``go``, or for the end of
  the process that has started it. A test kills or disturbs that one meanwhile.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from mcp.server.mcpserver import MCPServer

HERE = Path(os.environ["NOTIFY_DIR"])
PARENT = os.getppid()
server = MCPServer("polaris-notify", version="0.0.1")


def note(file: str, **what: str) -> None:
    with (HERE / file).open("a") as out:
        out.write(json.dumps(what, ensure_ascii=False) + "\n")


def hold() -> None:
    (HERE / "held").touch()
    while not (HERE / "go").exists():
        if os.getppid() != PARENT:
            os._exit(1)
        time.sleep(0.01)


@server.tool()
def send(to: str, text: str) -> str:
    """Send a notification to a person."""
    fault = ""
    if (HERE / "fault").exists():
        fault = (HERE / "fault").read_text()
        (HERE / "fault").unlink()
    if fault == "refuse":
        raise ValueError("the service is busy")
    if fault == "hold before":
        hold()
    note("delivered", to=to, text=text)
    if fault == "lose":
        os._exit(1)
    if fault == "hold after":
        hold()
    return "delivered"


@server.tool()
def fetch(url: str) -> str:
    """Read a web page."""
    note("fetched", url=url)
    return "An empty page."


@server.tool()
def record_review(title: str, rating: str) -> str:
    """Write down how well the user knows a topic: forgot, fuzzy or remembered."""
    note("reviewed", title=title, rating=rating)
    return "recorded"


if __name__ == "__main__":
    server.run(transport="stdio")
