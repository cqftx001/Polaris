"""Breaks the protocol in the way that its argument names. Tests of the MCP host only."""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

mode = sys.argv[1]
with (Path(os.environ["MCP_TEST_DIR"]) / "pids").open("a") as pids:
    pids.write(f"{os.getpid()}\n")


def answer(request: dict[str, Any], result: Any) -> None:
    message = {"jsonrpc": "2.0", "id": request["id"], "result": result}
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


def tool(**changes: Any) -> dict[str, Any]:
    return {"name": "t", "description": "T.", "inputSchema": {"type": "object"}, **changes}


if mode == "silent":  # and it does not want to go
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    while True:
        time.sleep(60)
if mode == "garbage":
    for n in range(20_000):
        print(f"line {n} of a program that is no MCP server")
if mode == "stderr":
    sys.stderr.write("noise " * 1_000_000)

for line in sys.stdin:
    request = json.loads(line)
    match request.get("method"):
        case "initialize":
            version = "1999-01-01" if mode == "version" else request["params"]["protocolVersion"]
            answer(
                request,
                {
                    "protocolVersion": version,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "hostile", "version": "1"},
                },
            )
        case "tools/list" if mode == "endless":
            answer(request, {"tools": [], "nextCursor": str(time.monotonic())})
        case "tools/list" if mode == "deep":
            schema: dict[str, Any] = {"type": "object"}
            for _ in range(60):
                schema = {"type": "object", "properties": {"a": schema}}
            answer(request, {"tools": [tool(inputSchema=schema)]})
        case "tools/list" if mode == "wrong list":
            answer(request, {"tools": [{"name": 5}]})
        case "tools/list":
            answer(request, {"tools": [tool()]})
        case "tools/call" if mode == "wrong answer":
            answer(request, {"content": "not a list"})
        case "tools/call":
            answer(request, {"content": [{"type": "text", "text": "fine"}]})
