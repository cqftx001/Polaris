"""``make mcp-lock``: write down the tools of the MCP servers, for a person to check.

It starts the servers and replaces their entries in the lock file. With names as arguments it
only does so for these servers. If anything is wrong, the file stays as it was.
"""

from __future__ import annotations

import asyncio
import re
import sys
from collections.abc import Sequence
from pathlib import Path

import mcp_types as types

from polaris.config import mcp_config_path
from polaris.ext.mcp_host.config import (
    LOCK_FILE,
    MANY_TOOLS,
    Lock,
    LockedTool,
    ServerConfig,
    ToolConfig,
    canonical,
    check_tool,
    dump_lock,
    full_name,
    load_config,
    load_lock,
    visible,
)
from polaris.ext.mcp_host.connection import connect, locked


async def read_tools(name: str, config: ServerConfig) -> dict[str, types.Tool]:
    # What the server prints to stderr is shown here, to find out why it does not start.
    async with connect(name, config, errlog=sys.stderr, on_end=lambda: None) as (_, tools):
        return tools


async def update(path: Path, names: Sequence[str] = ()) -> None:
    config = load_config(path)
    if unknown := set(names) - config.keys():
        raise ValueError(f"not in {path}: {', '.join(sorted(unknown))}")
    lock_path = path.with_name(LOCK_FILE)
    # A full run starts afresh, so it also repairs a damaged file.
    before = load_lock(lock_path) if names else _old(lock_path)
    after: Lock = {name: tools for name, tools in before.items() if name in config}
    for name in sorted(names or config):
        try:
            tools = await read_tools(name, config[name])
        except Exception as error:
            raise ValueError(f"server {name} did not answer ({type(error).__name__})") from error
        after[name] = {}
        for tool_name, tool in sorted(tools.items()):
            entry = locked(tool)
            check_tool(name, tool_name, entry)
            after[name][tool_name] = entry
            _show(name, tool, before.get(name, {}).get(tool_name), config[name])
        for gone in sorted(before.get(name, {}).keys() - tools.keys()):
            print(f"{full_name(name, gone)}: gone")
        for missing in sorted(config[name].tools.keys() - tools.keys()):
            print(f"{full_name(name, missing)}: in {path}, but the server has no such tool")
    text = dump_lock(after)
    lock_path.write_text(text, "utf-8")
    if (count := sum(map(len, after.values()))) > MANY_TOOLS:
        print(f"Warning: {count} tools. They fill the context and are easy to confuse.")
    print(f"\nWrote {lock_path}. Read the descriptions in its diff before you commit it:")
    print("they become part of what the model is told.")


def _old(path: Path) -> Lock:
    try:
        return load_lock(path)
    except ValueError as error:
        print(f"{error}; it is written anew")
        return {}


def _show(server: str, tool: types.Tool, old: LockedTool | None, config: ServerConfig) -> None:
    new = canonical(locked(tool))
    state = "new" if old is None else "same" if canonical(old) == new else "CHANGED"
    declared = config.tools.get(tool.name)
    print(f"{full_name(server, tool.name)}: {state}")
    print(f"  configured:  {_values(declared or ToolConfig())}{'' if declared else ' (defaults)'}")
    claims = tool.annotations.model_dump(exclude_none=True) if tool.annotations else {}
    text = re.sub(r"[^ -~]", lambda match: visible(match[0]), str(claims or "nothing"))
    print(f"  server says: {text} (has no effect)")


def _values(config: ToolConfig) -> str:
    values = config.model_dump(mode="json")
    values["side_effect"] = config.side_effect or "not declared, so external"
    return ", ".join(f"{key}={value}" for key, value in values.items())


def main() -> int:
    try:
        asyncio.run(update(mcp_config_path(), sys.argv[1:]))
    except ValueError as error:
        print(f"polaris: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
